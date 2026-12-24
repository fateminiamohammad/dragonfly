"""Single-user loopback chat, explicit feedback, and local model management."""

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import chat_skills
import core_service
import step_workflow
from adapter_routes import catalog, choose, identity, read_profiles, validate
from agent_mode import Batch, parse, project
from chat_tools import ToolBox
from decision_path import Decisions
from file_reader import read_upload
from gemma_trial import META, check_adapter
from holdout import reserved
from incremental import (
    DEFAULT,
    fingerprint,
    lineage,
    recovery_copy,
    suggest,
    valid_name,
)
from runtime import require
from screen_context import inspect_images, visual_evidence
from vision_dashboard import Handler, normalize, read, write

HERE = Path(__file__).resolve().parent


def text_field(value, maxlen):
    require(
        isinstance(value, str)
        and 0 < len(value.strip()) <= maxlen
        and "\0" not in value
        and "<|" not in value
        and "|>" not in value,
        "Invalid or oversized text. Remove special model tokens.",
    )
    return value.strip()


def b64(blob):
    return base64.b64encode(blob).decode() if blob else None


def context(rows):
    # Keep whole recent turns and at most two images. Never discard the latest prompt.
    turns = []
    size = 0
    pics = 0
    for row in reversed(rows):
        q = row["question"]
        if row["attachment"]:
            q += "\n\nAttached file " + row["filename"] + "\n" + row["attachment"]
        size += len(q) + len(row["answer"] or "")
        second = dict(row).get("image2")
        pics += bool(row["image"]) + bool(second)
        if turns and (size > 8500 or pics > 2):
            break
        item = {"question": q, "image": b64(row["image"])}
        if dict(row).get("layout"):
            item["evidence"] = visual_evidence(json.loads(row["layout"]))
        if second:
            item["image2"] = b64(second)
        if row["answer"]:
            item["answer"] = row["answer"]
        turns.append(item)
    return turns[::-1]


class Chat:
    def __init__(self, root, base, parent, vision):
        self.root = root
        self.base = base
        self.parent = parent
        self.vision = vision
        self.baseline = check_adapter(parent)
        self.parent_hash = self.baseline["adapterSHA256"]
        self.resident_count = 0
        self.versions = root / "versions"
        self.versions.mkdir(parents=True, exist_ok=True)
        self.setting = root / "active.json"
        settings = read(self.setting)
        self.active = settings.get("name", DEFAULT)
        self.active_hash = settings.get("hash", self.parent_hash)
        self.accepted = settings.get("accepted", {})
        self.notice = settings.get("notice", "")
        if self.active != DEFAULT:
            self.accepted.setdefault(self.active, self.active_hash)
            try:
                require(
                    check_adapter(self.version(self.active))["adapterSHA256"]
                    == self.active_hash,
                    "Active weights changed",
                )
            except (ValueError, KeyError, OSError, TypeError):
                self.persist(
                    DEFAULT,
                    self.parent_hash,
                    "Invalid active version. Restored Adapter 2.",
                )
        self.db = root / "chat.db"
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.busy = False
        self.batch = None
        self.workflow = None
        self.decisions = Decisions(root)
        candidate = os.getenv("DF_NA_CANDIDATE")
        self.na_candidate = Decisions(root, candidate) if candidate else None
        software = os.getenv("DF_NA_SOFTWARE")
        self.na_software = Decisions(root, software) if software else None
        self.tools = ToolBox(root)
        self.reader = threading.Lock()
        self.phase = "Idle"
        self.error = ""
        self.proc = None
        self.last = 0
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS examples(
              id INTEGER PRIMARY KEY AUTOINCREMENT,thread TEXT,question TEXT,answer TEXT,
              image BLOB,filename TEXT,attachment TEXT,model TEXT,rating INTEGER DEFAULT 0,
              correction TEXT,error TEXT)""")
            chat_skills.create(db)
            columns = {r["name"] for r in db.execute("PRAGMA table_info(examples)")}
            for name, kind in (
                ("image2", "BLOB"),
                ("routing", "TEXT"),
                ("skill", "TEXT"),
                ("layout", "TEXT"),
                ("workflow", "TEXT"),
            ):
                if name not in columns:
                    db.execute(f"ALTER TABLE examples ADD COLUMN {name} {kind}")
            for row in db.execute(
                "SELECT id,workflow FROM examples WHERE workflow IS NOT NULL AND answer IS NULL AND error IS NULL"
            ).fetchall():
                record = json.loads(row["workflow"])
                step_workflow.interrupt(record)
                db.execute(
                    "UPDATE examples SET workflow=? WHERE id=?",
                    (json.dumps(record), row["id"]),
                )
            db.execute(
                "UPDATE examples SET error='Interrupted' WHERE answer IS NULL AND error IS NULL"
            )
        threading.Thread(target=self.idle, daemon=True).start()

    def connect(self):
        db = sqlite3.connect(self.db)
        db.row_factory = sqlite3.Row
        return db

    def versions_meta(self):
        result = {}
        for path in self.versions.glob("joint-*"):
            if valid_name(path.name) and path.resolve().parent == self.versions:
                try:
                    meta = read(path / META)
                    if isinstance(meta, dict) and meta:
                        result[path.name] = meta
                except (OSError, ValueError):
                    continue
        return result

    def persist(self, name, checksum, notice=""):
        accepted = dict(self.accepted)
        if name != DEFAULT:
            accepted[name] = checksum
        write(
            self.setting,
            {"name": name, "hash": checksum, "accepted": accepted, "notice": notice},
        )
        self.active = name
        self.active_hash = checksum
        self.accepted = accepted
        self.notice = notice

    def version(self, name):
        if name == DEFAULT:
            require(
                check_adapter(self.parent)["adapterSHA256"] == self.parent_hash,
                "Adapter 2 changed",
            )
            return self.parent
        chain = lineage(name, self.versions_meta(), self.parent_hash, self.accepted)
        path = self.versions / name
        require(check_adapter(path) == chain[0], "Candidate changed")
        return path

    def idle(self):
        while True:
            time.sleep(30)
            with self.lock:
                if self.proc and not self.busy and time.monotonic() - self.last > 900:
                    self.unload()

    def unload(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait(timeout=45)
            self.proc.stdout.close()
            self.proc = None
        self.resident_count = 0
        self.phase = "Idle"

    def spawn(self, adapter, extra, expected=None):
        require(
            check_adapter(adapter)["adapterSHA256"] == (expected or self.active_hash),
            "Approved weights changed. Select a verified version.",
        )
        with (self.root / "runtime.log").open("a", encoding="utf8") as log:
            return subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(HERE / "unified_worker.py"),
                    str(self.base),
                    str(adapter),
                    *extra,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                encoding="utf8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    def event(self, proc, report=None):
        while True:
            line = proc.stdout.readline()
            require(
                line, "Gemma stopped. Close other GPU sessions and check runtime.log."
            )
            msg = json.loads(line)
            if "delta" in msg:
                if report:
                    report(msg)
                continue
            if "phase" in msg:
                self.phase = msg["phase"]
                continue
            require("error" not in msg, msg.get("error", "Model error"))
            self.resident_count = msg.get("count", self.resident_count)
            return msg

    def routes(self, versions=None):
        return catalog(
            self.active,
            self.baseline,
            self.versions_meta() if versions is None else versions,
            self.accepted,
            read_profiles(self.root),
        )

    def ref(self, name, expected):
        metadata = check_adapter(self.version(name))
        require(metadata["adapterSHA256"] == expected, "Approved weights changed")
        return {"name": name, "identity": identity(metadata)}

    def external_gpu(self):
        return (
            not (self.proc and self.proc.poll() is None)
            and self.base.is_dir()
            and (Path(tempfile.gettempdir()) / "dragonfly-agent-gpu.lock").exists()
        )

    def ensure_model(self, activating=None):
        if self.proc and self.proc.poll() is None:
            return
        require(
            not self.external_gpu(),
            "Another local job holds the GPU. Retry after it finishes.",
        )
        name = activating or self.active
        digest = self.pending_hash if activating else self.active_hash
        current = self.ref(name, digest)
        self.proc = self.spawn(self.version(name), [], digest)
        try:
            msg = self.event(self.proc)
            require(
                msg.get("ready") and msg.get("identity") == current["identity"],
                "Model failed to load",
            )
        except Exception:
            self.unload()
            raise

    def request(self, packet, report=None):
        self.proc.stdin.write(json.dumps(packet) + "\n")
        self.proc.stdin.flush()
        return self.event(self.proc, report)

    def generate(self, turns, *, allow_empty=False, **options):
        report = options.pop("report", None)
        packet = {"turns": turns, **options}
        result = self.request(packet, report) if report else self.request(packet)
        answer = result["answer"]
        if report and result.get("usage"):
            report({"usage": result["usage"]})
        require(
            answer or allow_empty or options.get("classify"), "Model returned no answer"
        )
        return answer

    def routed_answer(
        self, turns, selection, question, previous=None, job=None, **options
    ):
        routes = self.routes()

        def classify(prompt):
            self.phase = "Selecting adapter"
            return self.generate([{"question": prompt}], classify=True)

        current = turns[-1]
        selected = choose(
            selection,
            routes,
            question,
            bool(current.get("image") or current.get("image2")),
            previous,
            classify,
            subject=step_workflow.direct_subject(
                question, bool(current.get("image") or current.get("image2")), routes
            ),
        )
        if job is not None and self.batch.cancel.is_set():
            return ""
        return self.generate_selected(turns, selected, routes, job, **options)

    def generate_selected(self, turns, selected, routes, job=None, **options):
        refs = []
        for name in selected["members"]:
            item = routes["items"][name]
            ident = item["identity"]
            if item["approved"]:
                ref = self.ref(name, ident[0])
            else:
                topic = selected.get("topic")
                require(
                    len(selected["members"]) == 1
                    and topic in item["specialties"]
                    and valid_name(name),
                    "Specialist unavailable for this task",
                )
                path = self.versions / name
                require(path.resolve() == path, "Invalid specialist directory")
                metadata = check_adapter(path)
                fresh = self.routes()["items"].get(name, {})
                require(
                    topic in fresh.get("specialties", [])
                    and fresh.get("identity") == ident,
                    "Specialist permission changed",
                )
                ref = {"name": name, "identity": identity(metadata)}
            require(ref["identity"] == ident, "Adapter changed since selection")
            refs.append(ref)
        identities = [ref["identity"] for ref in refs]
        require(
            selected.get("identities", identities) == identities,
            "Planned adapter changed",
        )
        selected = {**selected, "identities": identities}
        self.phase = "Generating with " + selected["model"]
        if options.get("report"):
            options["report"]({"adapter": selected["model"]})
        if job is not None:
            with self.batch.lock:
                job["routing"] = selected
        answer = self.generate(
            turns,
            refs=refs,
            firstPercent=selected.get("firstPercent"),
            detail=any("evidence" in turn for turn in turns),
            **options,
        )
        if job is not None:
            return answer
        return answer, selected

    def start_flow(self, data, question, selection, *, has_image=False):
        settings = data.get("workflow", {"mode": "direct"})
        tasks = step_workflow.plan(
            question, settings, selection, self.routes(), has_image=has_image
        )
        return step_workflow.StepRun(tasks, settings, selection) if tasks else None

    def run_steps(self, db, turns, flow, skill, *, final_options=None):
        def save():
            if db is None:
                return
            db.execute(
                "UPDATE examples SET workflow=? WHERE thread=? AND id=?",
                (json.dumps(flow.snapshot()), *flow.turn),
            )
            db.commit()

        def generate(step, prompt):
            route = step["routing"]
            routes = self.routes()
            if len(route["members"]) > 1:
                validate({"mode": "hybrid", "id": route["id"]}, routes)
            for name in route["members"]:
                validate({"mode": "force", "id": name}, routes, subject=step["topic"])
            current = [dict(t) for t in turns]
            # Only the final answer consumes the reply-format skill.
            if step["key"] == "final":
                chat_skills.apply(current, skill)
            goal = current[-1]["question"]
            if step["review"]:
                current[-1]["question"] = prompt
            elif step["key"] == "final" and "build" in step["depends"]:
                current[-1]["question"] = step_workflow.implementation_prompt(
                    prompt, goal
                )
            else:
                current[-1]["question"] = (
                    "Overall request and data for context\n" + goal + "\n\n" + prompt
                )
            limit = {"build": 512, "final": 1024}.get(step["key"], 200)
            generation = {"limit": limit, "allow_empty": bool(step["review"])}
            if step["key"] == "final" and final_options:
                generation.update(final_options)
            self.phase = step["title"]
            flow.checkpoint()
            try:
                answer, _ = self.generate_selected(current, route, routes, **generation)
            except ValueError as exc:
                if "Context too long" not in str(exc) or len(current) == 1:
                    raise
                flow.checkpoint()
                answer, _ = self.generate_selected(
                    current[-1:], route, routes, **generation
                )
            return answer

        return flow.execute(generate, self.tools, save, turns[-1]["question"])

    def agent_answer(self, prompt, job):
        self.ensure_model()
        if self.batch.cancel.is_set():
            return ""
        turns = [{"question": prompt}]
        chat_skills.apply(turns, self.batch.skill)
        return self.routed_answer(turns, self.batch.selection, job["task"], job=job)

    def switch_default(self, name):
        ref = self.ref(name, self.pending_hash)
        result = self.request({"activate": ref})
        require(
            result.get("ready") and result.get("identity") == ref["identity"],
            "Adapter switch failed",
        )
        try:
            self.persist(name, self.pending_hash)
        except Exception:
            self.unload()
            raise

    def work(
        self,
        turn=None,
        rows=None,
        activating=None,
        batch=None,
        selection=None,
        skill=None,
        detail=True,
        flow=None,
    ):
        try:
            if flow:
                flow.checkpoint()
            if batch:
                self.phase = "Running agents"
                batch.run(self.agent_answer)
                self.phase = (
                    "Ready" if self.proc and self.proc.poll() is None else "Idle"
                )
            elif rows is not None:
                self.unload()
                self.phase = "Starting joint training"
                image = subprocess.check_output(
                    [
                        "docker",
                        "image",
                        "inspect",
                        "python:3-alpine",
                        "--format",
                        "{{.Id}}",
                    ],
                    text=True,
                    timeout=15,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).strip()
                require(
                    re.fullmatch("sha256:[a-f0-9]{64}", image),
                    "Install the local Docker test image",
                )
                dest = self.versions / ("joint-" + str(time.time_ns()))
                with self.spawn(
                    self.version(self.active),
                    [
                        "--train",
                        str(dest),
                        "--image",
                        image,
                        "--recovery",
                        str(self.version(DEFAULT)),
                    ],
                ) as proc:
                    proc.stdin.write(json.dumps(rows) + "\n")
                    proc.stdin.close()
                    require(self.event(proc).get("done"), "Training failed")
                try:
                    self.version(dest.name)
                except (ValueError, KeyError, OSError, TypeError):
                    self.phase = "Regression blocked. Kept " + self.active
                else:
                    self.phase = "Candidate ready for review"
            else:
                self.ensure_model(activating)
                if activating:
                    self.switch_default(activating)
                self.phase = "Ready"
                if turn:
                    self.phase = "Generating answer"
                    with closing(self.connect()) as db, db:
                        if detail:
                            pictures = db.execute(
                                "SELECT image,image2 FROM examples WHERE thread=? AND id=?",
                                turn,
                            ).fetchone()
                            if pictures[0]:
                                self.phase = "Reading image text and positions locally"
                                with self.reader:
                                    layouts = inspect_images(pictures)
                                db.execute(
                                    "UPDATE examples SET layout=? WHERE id=?",
                                    (json.dumps(layouts), turn[1]),
                                )
                                db.commit()
                                self.phase = "Generating answer"
                        history = db.execute(
                            "SELECT * FROM examples WHERE thread=? AND (answer IS NOT NULL OR id=?) ORDER BY id DESC LIMIT 8",
                            turn,
                        ).fetchall()
                        previous = history[1]["model"] if len(history) > 1 else None
                        turns = context(history[::-1])
                        if flow:
                            answer, route = self.run_steps(db, turns, flow, skill)
                        else:
                            chat_skills.apply(turns, skill)
                            answer, route = self.routed_answer(
                                turns, selection, history[0]["question"], previous
                            )
                        db.execute(
                            "UPDATE examples SET answer=?, model=?, routing=?, workflow=? WHERE id=?",
                            (
                                answer,
                                route["model"],
                                json.dumps(route),
                                json.dumps(flow.snapshot()) if flow else None,
                                turn[1],
                            ),
                        )
                    self.phase = "Ready"
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
            sqlite3.Error,
        ) as exc:
            if activating:
                self.notice = "Activation failed. Kept " + self.active
            message = str(exc)[:350]
            if flow:
                flow.fail(message)
            self.error = "" if flow and flow.cancel.is_set() else message
            self.phase = (
                "Ready" if flow and flow.cancel.is_set() and self.proc else "Stopped"
            )
            if turn:
                with closing(self.connect()) as db, db:
                    db.execute(
                        "UPDATE examples SET error=?, workflow=? WHERE id=?",
                        (
                            message,
                            json.dumps(flow.snapshot()) if flow else None,
                            turn[1],
                        ),
                    )
        finally:
            with self.lock:
                self.last = time.monotonic()
                self.pending_hash = None
                self.workflow = None
                self.busy = False

    def launch(self, **kwargs):
        self.workflow = kwargs.get("flow")
        if self.workflow:
            self.workflow.turn = kwargs["turn"]
        self.busy = True
        self.error = ""
        self.phase = "Starting"
        threading.Thread(target=self.work, kwargs=kwargs, daemon=True).start()

    def state(self, db, thread):
        versions = []
        metadata = self.versions_meta()
        for name, m in sorted(
            metadata.items(), key=lambda pair: pair[1].get("created", 0), reverse=True
        ):
            try:
                lineage(name, metadata, self.parent_hash, self.accepted)
                eligible = True
            except (ValueError, TypeError, KeyError):
                eligible = False
            losses = m.get("losses", [])
            versions.append(
                {
                    "name": name,
                    "eligible": eligible,
                    "parent": m.get("parentName", DEFAULT),
                    "approved": self.accepted.get(name) == m.get("adapterSHA256"),
                    "meanLoss": round(sum(losses) / len(losses), 4) if losses else None,
                    "samples": len(losses),
                    **{
                        k: m.get(k)
                        for k in (
                            "created",
                            "checks",
                            "baseline",
                            "parentChecks",
                            "added",
                            "replay",
                            "trainingSeconds",
                            "optimizerSteps",
                            "changed",
                            "softwareEvaluation",
                            "engineeringEvaluation",
                            "naEvaluation",
                            "petroleumEvaluation",
                            "naPetroleumEvaluation",
                            "screenEvaluation",
                            "detailedScreenEvaluation",
                        )
                    },
                }
            )
        threads = [
            dict(r)
            for r in db.execute(
                "SELECT thread,substr(question,1,64) title FROM examples WHERE id IN (SELECT min(id) FROM examples GROUP BY thread) ORDER BY id DESC"
            )
        ]
        items = [
            dict(r)
            for r in db.execute(
                "SELECT id,question,answer,filename,image IS NOT NULL AS picture,"
                "(image IS NOT NULL)+(image2 IS NOT NULL) AS pictureCount,routing,"
                "rating,correction,model,error,layout,skill,workflow FROM examples WHERE thread=? ORDER BY id",
                (thread,),
            )
        ]
        for item in items:
            if self.workflow and self.workflow.turn == (thread, item["id"]):
                item["workflow"] = self.workflow.snapshot()
            elif item["workflow"]:
                item["workflow"] = json.loads(item["workflow"])
            if item["layout"]:
                item["layout"] = json.loads(item["layout"])
            if item["routing"]:
                item["routing"] = json.loads(item["routing"])
        return {
            "gpuBusy": not self.busy and self.external_gpu(),
            "skills": chat_skills.list_skills(db),
            "routing": self.routes(metadata),
            "residentAdapters": self.resident_count,
            "active": self.active,
            "naCandidate": self.na_candidate is not None,
            "naSoftware": self.na_software is not None,
            "agents": self.batch.snapshot() if self.batch else None,
            "project": project(),
            "notice": self.notice,
            "versions": versions,
            "threads": threads,
            "messages": items,
            "busy": self.busy,
            "phase": self.phase,
            "error": self.error,
            "loaded": bool(self.proc and self.proc.poll() is None),
        }

    def library(self, db):
        images = []
        if (self.vision / "examples.db").is_file():
            with closing(sqlite3.connect(self.vision / "examples.db")) as v:
                v.row_factory = sqlite3.Row
                images = [
                    dict(r)
                    for r in v.execute(
                        "SELECT id,question,answer,hash FROM examples WHERE split='train' ORDER BY id DESC"
                    )
                ]
        corrections = [
            dict(r)
            for r in db.execute(
                "SELECT id,question,correction AS answer FROM examples WHERE correction IS NOT NULL ORDER BY id DESC"
            )
        ]
        rows = {
            "images": images,
            "corrections": corrections,
            "parent": self.active,
            "parentHash": self.active_hash,
        }
        suggest(
            rows,
            lineage(self.active, self.versions_meta(), self.parent_hash, self.accepted),
        )
        rows["snapshot"] = hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest()
        return rows

    def selected(self, db, data):
        require(data.get("approved") is True, "Confirm permission to train")
        images = data.get("images", [])
        corrections = data.get("corrections", [])
        for ids in (images, corrections):
            require(
                isinstance(ids, list)
                and all(type(i) is int for i in ids)
                and len(set(ids)) == len(ids),
                "Invalid selection",
            )
        require(len(images) + len(corrections) <= 100, "Select up to 100 examples")
        require(images or corrections, "Select at least one item")
        library = self.library(db)
        require(
            data.get("snapshot") == library["snapshot"],
            "Dataset changed. Reopen the library.",
        )
        ids = [
            fingerprint(kind, item)
            for kind, keys in (("images", images), ("corrections", corrections))
            for item in library[kind]
            if item["id"] in keys
        ]
        require(
            len(ids) == len(images) + len(corrections),
            "Missing example or held-out image",
        )
        chain = lineage(
            self.active, self.versions_meta(), self.parent_hash, self.accepted
        )
        previous = {key for m in chain for key in m.get("approvedExamples", [])}
        rows = []
        if (self.vision / "examples.db").is_file():
            with closing(sqlite3.connect(self.vision / "examples.db")) as v:
                for i in images:
                    r = v.execute(
                        "SELECT question,answer,image FROM examples WHERE id=? AND split='train'",
                        (i,),
                    ).fetchone()
                    require(r, "Missing training image")
                    rows.append({"question": r[0], "answer": r[1], "image": b64(r[2])})
        for i in corrections:
            r = db.execute(
                "SELECT question,correction FROM examples WHERE id=? AND correction IS NOT NULL AND image IS NULL AND attachment IS NULL",
                (i,),
            ).fetchone()
            require(r, "Missing standalone correction")
            rows.append({"question": r[0], "answer": r[1]})
        require(
            all(not reserved(r["question"], r["answer"]) for r in rows),
            "Reserved evaluation task",
        )
        require(
            data.get("snapshot") == self.library(db)["snapshot"],
            "Dataset changed. Reopen the library and review your selection.",
        )
        return {
            "rows": rows,
            "approvedExamples": ids,
            "parentName": self.active,
            "parentHash": self.active_hash,
            "recoveryHash": self.parent_hash,
            "replay": sum(key in previous for key in ids),
        }

    def teach(self, data):
        with self.lock:
            require(not self.busy, "Wait for the current Gemma job")
            self.busy = True
            self.error = ""
            self.phase = "Requesting Gemma label"
        try:

            def generate(prompt):
                self.ensure_model()
                return self.generate([{"question": prompt, "image": None}])

            return self.decisions.suggest(data, self.active, self.active_hash, generate)
        finally:
            with self.lock:
                self.last = time.monotonic()
                self.phase = (
                    "Ready" if self.proc and self.proc.poll() is None else "Idle"
                )
                self.busy = False

    def attachments(self, data):
        fields = ("image", "source", "attachment")
        if "attachments" in data:
            items = data["attachments"]
            require(
                isinstance(items, list) and len(items) <= 6, "Attach up to six files"
            )
            require(
                not any(data.get(k) is not None for k in fields),
                "Use a single attachment format",
            )
        else:
            items = [data] if any(data.get(k) is not None for k in fields) else []
        images, documents = [], []
        for item in items:
            require(
                isinstance(item, dict)
                and sum(item.get(k) is not None for k in fields) == 1,
                "Invalid attachment",
            )
            if item.get("attachment") is not None:
                name = text_field(item.get("filename"), 160)
                require("\n" not in name and "\r" not in name, "Invalid filename")
                documents.append((name, text_field(item["attachment"], 8000)))
                continue
            require(len(images) < 2, "Attach up to two images")
            if item.get("image") is not None:
                require(isinstance(item["image"], str), "Invalid image")
                images.append(normalize(item["image"], edge=2304))
            else:
                source = item.get("source")
                require(
                    type(source) is int and (self.vision / "examples.db").is_file(),
                    "Invalid saved image",
                )
                with closing(sqlite3.connect(self.vision / "examples.db")) as v:
                    row = v.execute(
                        "SELECT image FROM examples WHERE id=? AND split='train'",
                        (source,),
                    ).fetchone()
                    require(row and row[0], "Saved image unavailable")
                    images.append(row[0])
        name = text = None
        if documents:
            name = ", ".join(n for n, _ in documents)
            text = (
                documents[0][1]
                if len(documents) == 1
                else "\n\n".join(f"--- {n} ---\n{body}" for n, body in documents)
            )
            require(
                len(text) <= 8000,
                "Combined file text exceeds 8,000 characters. Shorten the excerpts.",
            )
        first, second = (images + [None, None])[:2]
        return first, second, name, text

    def handle(self, action, data):
        if action == "extract":
            require(
                self.reader.acquire(False),
                "Another attachment is being read. Try again shortly.",
            )
            try:
                return read_upload(data)
            finally:
                self.reader.release()
        if action in ("tool-settings", "tool-run", "tool-approve", "tool-cancel"):
            return self.tools.handle(action, data)
        if action == "decide":
            variant = data.get("variant", "default")
            require(variant in ("default", "candidate", "software"), "Unknown NA model")
            if variant == "software":
                require(
                    self.na_software is not None, "No NA software candidate configured"
                )
                return self.na_software.predict(data)
            if variant == "candidate":
                require(self.na_candidate is not None, "No NA candidate configured")
                return self.na_candidate.predict(data)
            return self.decisions.predict(data)
        if action == "teach":
            return self.teach(data)
        with self.lock, closing(self.connect()) as db, db:
            if action == "approve-label":
                require(not self.busy, "Wait for the current Gemma job")
                return self.decisions.approve(data)
            thread = data.get("thread", "")
            require(
                isinstance(thread, str) and len(thread) < 80, "Invalid conversation"
            )
            if action == "state":
                return self.state(db, thread)
            if action == "step-plan":
                goal = text_field(data.get("question"), 6000)
                selection = validate(data.get("routing"), self.routes())
                preview = self.start_flow(
                    data, goal, selection, has_image=data.get("hasImage") is True
                )
                return {"steps": preview.snapshot()["steps"] if preview else []}
            if action == "step-control":
                require(
                    self.workflow and self.workflow.turn == (thread, data.get("id")),
                    "No active workflow in this turn",
                )
                return self.workflow.control(data, self.routes())
            if action in {"skills", "skill-open", "skill-save", "skill-delete"}:
                return chat_skills.handle(db, action, data)
            if action == "library":
                return self.library(db)
            if action == "preview":
                require(
                    type(data.get("id")) is int
                    and (self.vision / "examples.db").is_file(),
                    "Missing image",
                )
                with closing(sqlite3.connect(self.vision / "examples.db")) as v:
                    row = v.execute(
                        "SELECT image FROM examples WHERE id=? AND split='train'",
                        (data["id"],),
                    ).fetchone()
                require(row, "Image unavailable")
                return {"image": b64(row[0])}
            if action == "agent":
                require(
                    not data.get("image")
                    and data.get("source") is None
                    and not data.get("attachments"),
                    "Use a text file for agents",
                )
                source = data.get("attachment", "")
                if source != "":
                    text_field(source, 8000)
                    require(len(source) <= 8000, "File too long")
                mode, jobs = parse(text_field(data.get("question"), 6000), source)
                if mode == "stop" and self.batch and self.batch.running:
                    self.batch.stop()
                    self.phase = "Stopping agents"
                elif mode in ("start", "clear"):
                    require(not self.busy, "Please wait for the current job")
                    selection = validate(data.get("routing"), self.routes())
                    self.batch = (
                        Batch(
                            jobs,
                            source,
                            self.active,
                            selection,
                            chat_skills.resolve(db, data.get("skill")),
                        )
                        if jobs
                        else None
                    )
                    if self.batch:
                        self.launch(batch=self.batch)
                return {"agents": self.batch.snapshot() if self.batch else None}
            require(not self.busy, "Please wait for the current job")
            if action in {"send", "retry", "activate", "train", "load"}:
                require(
                    not self.external_gpu(),
                    "Another local job holds the GPU. Retry after it finishes.",
                )
            if action == "retry":
                key = data.get("id")
                selection = validate(data.get("routing"), self.routes())
                skill = chat_skills.resolve(db, data.get("skill"))
                detail = data.get("detail", True)
                require(type(detail) is bool and type(key) is int, "Invalid retry")
                row = db.execute(
                    "SELECT id,error,answer,question,image IS NOT NULL AS has_picture FROM examples WHERE thread=? ORDER BY id DESC LIMIT 1",
                    (thread,),
                ).fetchone()
                require(
                    row and row["id"] == key and row["error"] and not row["answer"],
                    "Only the most recent failed reply can be retried.",
                )
                flow = self.start_flow(
                    data, row["question"], selection, has_image=bool(row["has_picture"])
                )
                db.execute(
                    "UPDATE examples SET error=NULL,layout=NULL,skill=?,model=?,workflow=? WHERE id=?",
                    (
                        skill["name"] if skill else None,
                        self.active,
                        json.dumps(flow.snapshot()) if flow else None,
                        key,
                    ),
                )
                db.commit()
                self.launch(
                    turn=(thread, key),
                    selection=selection,
                    skill=skill,
                    detail=detail,
                    flow=flow,
                )
                return {"thread": thread}
            if action == "send":
                selection = validate(data.get("routing"), self.routes())
                question = text_field(data.get("question"), 6000)
                skill = chat_skills.resolve(db, data.get("skill"))
                detail = data.get("detail", True)
                require(type(detail) is bool, "Invalid image detail mode")
                image, image2, filename, attachment = self.attachments(data)
                flow = self.start_flow(data, question, selection, has_image=bool(image))
                thread = thread or secrets.token_hex(12)
                key = db.execute(
                    "INSERT INTO examples(thread,question,image,image2,filename,attachment,model,skill,workflow) VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        thread,
                        question,
                        image,
                        image2,
                        filename,
                        attachment,
                        self.active,
                        skill["name"] if skill else None,
                        json.dumps(flow.snapshot()) if flow else None,
                    ),
                ).lastrowid
                db.commit()
                self.launch(
                    turn=(thread, key),
                    selection=selection,
                    skill=skill,
                    detail=detail,
                    flow=flow,
                )
                return {"thread": thread}
            if action == "delete":
                db.execute("DELETE FROM examples WHERE thread=?", (thread,))
            elif action == "feedback":
                rating = data.get("rating")
                require(type(rating) is int and rating in [-1, 0, 1], "Invalid vote")
                row = db.execute(
                    "SELECT * FROM examples WHERE thread=? AND id=? AND answer IS NOT NULL",
                    (thread, data.get("id")),
                ).fetchone()
                require(row, "Missing reply")
                correction = data.get("correction", row["correction"])
                if correction:
                    require(
                        not row["image"] and not row["attachment"],
                        "Use Vision Training for labeled images",
                    )
                    correction = text_field(correction, 2000)
                db.execute(
                    "UPDATE examples SET rating=?,correction=? WHERE id=?",
                    (rating, correction or None, row["id"]),
                )
            elif action == "train":
                self.launch(rows=self.selected(db, data))
            elif action == "activate":
                name = data.get("name")
                path = self.version(name)
                self.pending_hash = check_adapter(path)["adapterSHA256"]
                self.launch(activating=name)
            elif action == "load":
                self.launch()
            elif action == "unload":
                self.unload()
                self.error = ""
            else:
                raise ValueError("Unknown action")
            return {}


class ChatHandler(Handler):
    def do_POST(self):
        if self.path in (
            "/internal/completions",
            "/internal/decisions",
            "/internal/preview",
        ):
            return core_service.handle(self, text_field)
        return super().do_POST()

    assets = HERE / "unified_ui"
    extra_assets: ClassVar = {"/steps.js": ("steps.js", "text/javascript")}
    image_slots = 2
    send_limit = 24 * 1024**2


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pilot", type=Path)
    p.add_argument("--port", type=int, default=3213)
    p.add_argument("--load", action="store_true")
    p.add_argument(
        "--restore-board",
        action="store_true",
        help="Restore a completed board once after an operator restart",
    )
    args = p.parse_args()
    pilot = args.pilot.resolve(strict=True)
    require(not pilot.is_relative_to(HERE.parent), "Use an external directory")
    with ThreadingHTTPServer(("127.0.0.1", args.port), ChatHandler) as server:
        studio = Chat(
            pilot / "unified",
            pilot / "gemma12-base",
            recovery_copy(pilot / "unified", pilot / "gemma-round2" / "adapter"),
            pilot / "vision-training",
        )
        if args.restore_board:
            handoff = studio.root / "completed-board.json"
            board = read(handoff)
            require(
                board.get("running") is False, "Only a completed board can be restored"
            )
            studio.batch = Batch(board["jobs"], "", board["adapter"])
            studio.batch.running = False
            handoff.unlink()
        server.studio = studio
        if args.load:
            studio.launch()
        print(f"Unified chat at http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()
