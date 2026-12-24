"""One JSON operation per invocation. The operator owns the configuration."""

import difflib
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

from contract import AgentRun
from holdout import reserved
from runtime import (
    complete,
    eligible,
    load_model,
    model_options,
    require,
    route,
    sandbox,
    select_model,
)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def clean(text):
    require(
        isinstance(text, str) and 0 < len(text) <= 32000 and "\0" not in text,
        "invalid_text",
    )
    require(
        not re.search(
            r"(?i)private key|(?:password|api[_-]?key|secret|token)\s*[:=]|sk-[a-zA-Z0-9_-]{16}",
            text,
        ),
        "sensitive_text",
    )
    return text


def snapshot(project):
    root = Path(project["root"]).resolve(strict=True)
    path = project["file"]
    require(re.fullmatch(r"(?:[\w-]+/)*[\w-]+\.py", path), "invalid_file")
    file = root / path
    require(file.resolve(strict=True) == file and file.is_file(), "invalid_path")

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL
        )

    base = git("rev-parse", "HEAD").decode().strip()
    require(git("ls-tree", base, "--", path).startswith(b"100"), "untracked")
    require(file.stat().st_size <= 32000, "file_too_large")
    source = clean(git("show", base + ":" + path).decode())
    require(
        file.read_text(encoding="utf8") == source and source.endswith("\n"),
        "dirty_source",
    )
    return file, base, source


def patch(path, source, answer):
    old, new = answer["old"], answer["new"]
    require(old and source.count(old) == 1 and old != new, "ambiguous_edit")
    updated = clean(source.replace(old, new))
    require(updated.endswith("\n") and "\r" not in updated, "invalid_newline")
    diff = "".join(
        difflib.unified_diff(
            source.splitlines(True), updated.splitlines(True), "a/" + path, "b/" + path
        )
    )
    return updated, diff


def read_tree(project):
    names = [project["file"], *project.get("modules", [])]
    require(
        1 <= len(names) <= 8 and len({p.casefold() for p in names}) == len(names),
        "invalid_modules",
    )
    if len(names) > 1:
        require(
            names[0] == "solution.py"
            and all(
                re.fullmatch(r"(?:[a-zA-Z_]\w*/)*[a-zA-Z_]\w*\.py", p) for p in names
            ),
            "invalid_module",
        )
    tree = {}
    base = None
    for name in names:
        _, commit, source = snapshot({**project, "file": name})
        if tree:
            require(commit == base, "stale_base")
        else:
            base = commit
        tree[name] = source
    require(sum(len(v.encode()) for v in tree.values()) <= 32000, "context_limit")
    return base, tree


def search_tree(tree, task):
    terms = {s.casefold() for s in re.findall(r"\w{3,}", task)}
    hits = []
    for name, src in tree.items():
        for line, text in enumerate(src.splitlines(), 1):
            score = len(terms.intersection(re.findall(r"\w+", text.casefold())))
            if score:
                hits.append({"file": name, "line": line, "matches": score})
    return sorted(hits, key=lambda v: -v["matches"])[:20]


def omitted(project):
    # Only counts leave the worker. Never send unregistered paths to a model.
    raw = subprocess.check_output(
        [
            "git",
            "-C",
            project["root"],
            "status",
            "--porcelain=v1",
            "-z",
            "--no-renames",
            "--untracked-files=normal",
        ],
        stderr=subprocess.DEVNULL,
    )
    return len([v for v in raw.split(b"\0") if v])


def make_changes(tree, edits):
    require(isinstance(edits, list) and 0 < len(edits) <= len(tree), "invalid_edits")
    seen = set()
    result = tree.copy()
    diff = ""
    inverse = ""
    for edit in edits:
        name = edit["file"]
        require(name in tree and name not in seen, "unregistered_file")
        seen.add(name)
        result[name], part = patch(name, tree[name], edit)
        diff += part
        inverse += "".join(
            difflib.unified_diff(
                result[name].splitlines(True),
                tree[name].splitlines(True),
                "a/" + name,
                "b/" + name,
            )
        )
    with tempfile.TemporaryDirectory() as tmp:
        for name, src in tree.items():
            path = Path(tmp) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(src.encode())
        subprocess.run(
            ["git", "-C", tmp, "apply", "--no-index", "--whitespace=nowarn", "-"],
            input=diff.encode(),
            check=True,
            stderr=subprocess.DEVNULL,
        )
        require(
            all(
                (Path(tmp) / name).read_text(encoding="utf8") == src
                for name, src in result.items()
            ),
            "patch_mismatch",
        )
    return result, diff, inverse


class Agent:
    def __init__(self, cfg, owner, repo):
        self.cfg = cfg
        self.repo = repo
        self.project = cfg["projects"][repo]
        require(
            isinstance(owner, str)
            and owner
            and isinstance(self.project["owners"], list)
            and owner in self.project["owners"],
            "forbidden",
        )
        self.scope = digest(
            json.dumps([owner, repo, self.project["root"], self.project["file"]])
        )
        self.db = sqlite3.connect(cfg["database"], timeout=10, isolation_level=None)
        self.db.executescript("""
CREATE TABLE IF NOT EXISTS runs(scope TEXT,id TEXT,request TEXT,data TEXT,expiry REAL,PRIMARY KEY(scope,id));
CREATE TABLE IF NOT EXISTS memory(scope TEXT,id TEXT,body TEXT,expiry REAL,PRIMARY KEY(scope,id));
CREATE TABLE IF NOT EXISTS provenance(scope TEXT,id TEXT,kind TEXT,source TEXT,PRIMARY KEY(scope,id));
CREATE TRIGGER IF NOT EXISTS purge_source AFTER DELETE ON memory BEGIN
 DELETE FROM provenance WHERE scope=old.scope AND id=old.id;
END;
""")
        for table in ("runs", "memory"):
            self.db.execute(f"DELETE FROM {table} WHERE expiry<?", (time.time(),))

    @contextmanager
    def cancellation(self, id, state):
        stop = Event()
        cancelled = Event()

        def watch():
            db = sqlite3.connect(self.cfg["database"], timeout=2)
            try:
                while not stop.wait(0.2):
                    row = db.execute(
                        "SELECT json_extract(data,'$.state') FROM runs WHERE scope=? AND id=?",
                        (self.scope, id),
                    ).fetchone()
                    if not row or row[0] != state:
                        cancelled.set()
                        return
            finally:
                db.close()

        thread = Thread(target=watch, daemon=True)
        thread.start()
        try:
            yield cancelled
        finally:
            stop.set()
            thread.join(timeout=3)

    def fetch(self, id):
        row = self.db.execute(
            "SELECT data FROM runs WHERE scope=? AND id=?", (self.scope, id)
        ).fetchone()
        require(row, "not_found")
        return json.loads(row[0])

    def save(self, r, previous, status):
        data = json.dumps({**r, "state": status})
        cur = self.db.execute(
            "UPDATE runs SET data=? WHERE scope=? AND id=? AND json_extract(data,'$.state')=?",
            (data, self.scope, r["id"], previous),
        )
        require(cur.rowcount == 1, "stale_transition")
        return json.loads(data)

    def execute(self, op, b):
        id = b.get("id", "")
        if op == "inspect":
            require(self.project.get("enabled", True) is True, "project_disabled")
            require(b.get("kind") in ("files", "git"), "invalid_inspection")
            base, tree = read_tree(self.project)
            if b["kind"] == "files":
                return {"base": base, "files": tree}
            history = subprocess.check_output(
                [
                    "git",
                    "-C",
                    self.project["root"],
                    "log",
                    "-10",
                    "--no-show-signature",
                    "--format=%h %cs %s",
                    base,
                    "--",
                    *tree,
                ],
                timeout=8,
                stderr=subprocess.DEVNULL,
            ).decode("utf8", "replace")
            return {"base": base, "history": clean(history[:6000])}
        if op == "models":
            return model_options(self.cfg, self.project)
        if op == "load":
            return load_model(self.cfg, self.project, b.get("model"))
        if op == "memory":
            return [
                {
                    "id": i,
                    "text": t,
                    "expiry": e,
                    "kind": k or "preference",
                    "source": s or "user",
                    "approved": True,
                }
                for i, t, e, k, s in self.db.execute(
                    "SELECT id,body,expiry,kind,source FROM memory LEFT JOIN provenance USING(scope,id) WHERE scope=? ORDER BY expiry DESC",
                    (self.scope,),
                )
            ]
        if op in ("remember", "preview"):
            text = clean(b["text"])
            require(not reserved(text), "held_out")
            kind = b.get("kind", "preference")
            source = clean(b.get("source", "user"))
            require(
                len(text) <= 500
                and len(source) <= 128
                and kind in ("correction", "preference", "project-fact"),
                "invalid_memory",
            )
            if op == "preview":
                return {"text": text, "kind": kind, "source": source, "approved": False}
            require(b.get("approved") is True, "approval_required")
            id = uuid.uuid4().hex
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute(
                "INSERT INTO memory VALUES(?,?,?,?)",
                (self.scope, id, text, time.time() + 2592000),
            )
            self.db.execute(
                "INSERT INTO provenance VALUES(?,?,?,?)", (self.scope, id, kind, source)
            )
            self.db.commit()
            return {"id": id}
        if op == "forget":
            self.db.execute(
                "DELETE FROM memory WHERE scope=? AND id=?", (self.scope, id)
            )
            return {"deleted": id}
        if op == "list":
            return [
                json.loads(x[0])
                for x in self.db.execute(
                    "SELECT data FROM runs WHERE scope=? ORDER BY expiry DESC LIMIT 20",
                    (self.scope,),
                )
            ]
        if op == "plan":
            require(self.project.get("enabled", True) is True, "project_disabled")
            config = select_model(self.cfg, self.project, b.get("model"))
            task = clean(b["instruction"])
            require(
                len(task) <= 3000 and re.fullmatch("[a-zA-Z0-9_-]{1,80}", id),
                "invalid_request",
            )
            r = {"id": id, "state": "planning", "file": self.project["file"]}
            if b.get("model") is not None:
                r["model"] = b["model"]
            key = digest(json.dumps(b, sort_keys=True))
            cur = self.db.execute(
                "INSERT OR IGNORE INTO runs VALUES(?,?,?,?,?)",
                (self.scope, id, key, json.dumps(r), time.time() + 86400),
            )
            if not cur.rowcount:
                require(
                    self.db.execute(
                        "SELECT request FROM runs WHERE scope=? AND id=?",
                        (self.scope, id),
                    ).fetchone()[0]
                    == key,
                    "id_conflict",
                )
                return self.fetch(id)
            try:
                base, tree = read_tree(self.project)
                src = tree[r["file"]]
                multi = len(tree) > 1
                require(b.get("base", base) == base, "stale_base")
                if b.get("retryOf"):
                    previous = self.fetch(b["retryOf"])
                    require(
                        previous["state"] == "rejected"
                        and previous["base"] == base
                        and not previous.get("retryOf")
                        and id == digest("repair:" + previous["id"]),
                        "invalid_repair",
                    )
                    r["retryOf"] = previous["id"]
                    task = clean(
                        task
                        + "\nThe previous edit failed the independent checks. Try a different fix against the original source. Previous change: "
                        + previous["diff"]
                    )
                r["omittedChanges"] = omitted(self.project)
                r["hits"] = search_tree(tree, task)
                memories = []
                if b.get("memory") is True and not reserved(task, *tree.values()):
                    words = set(task.lower().split())
                    memories = sorted(
                        (
                            m
                            for m in self.execute("memory", {})
                            if words.intersection(m["text"].lower().split())
                        ),
                        key=lambda m: len(
                            words.intersection(m["text"].lower().split())
                        ),
                        reverse=True,
                    )
                    remaining = 512
                    selected_memory = []
                    for memory in memories:
                        cost = len(json.dumps(memory["text"]).encode()) + 2
                        if cost <= remaining:
                            selected_memory.append(memory)
                            remaining -= cost
                        if len(selected_memory) == 3:
                            break
                    memories = selected_memory
                prompt = json.dumps(
                    {
                        "instruction": task,
                        "source": tree if multi else src,
                        **({"matches": r["hits"]} if multi else {}),
                        "preferences": [m["text"] for m in memories],
                    }
                )
                require(self.fetch(id)["state"] == "planning", "cancelled")
                with self.cancellation(id, "planning") as cancel:
                    providers = eligible(config, self.project, prompt, multi, cancel)
                    selected = route(providers, task)
                    require(not cancel.is_set(), "cancelled")
                    answer, metrics = complete(
                        {
                            **providers[selected["provider"]],
                            "multi": multi,
                            "preflight": False,
                            "cancel": cancel,
                        },
                        prompt,
                    )
                r.update(
                    base=base,
                    route=selected,
                    metrics=metrics,
                    plan=clean(answer["plan"]),
                    sources=[m["id"] for m in memories],
                )
                if (
                    self.project.get("trainingAllowed") is True
                    and b.get("trainingConsent") is True
                    and not reserved(task, *tree.values())
                    and not memories
                    and not multi
                    and providers[selected["provider"]].get(
                        "trainingAllowed", selected["provider"] == "local"
                    )
                    is True
                ):
                    r["trainingInstruction"] = task
                if selected["intent"] == "explain":
                    return self.save(r, "planning", "answered")
                edits = (
                    answer["edits"]
                    if multi
                    else [
                        {"file": r["file"], "old": answer["old"], "new": answer["new"]}
                    ]
                )
                _, diff, _ = make_changes(tree, edits)
                r.update(diff=diff, digest=digest(diff), edits=edits, files=list(tree))
                if not multi:
                    r.update(old=answer["old"], new=answer["new"])
                r["verification"] = (
                    "Docker Python function checks on base and two fresh candidate containers"
                )
                r["verifyCommand"] = ["python", "agent/cli.py", self.repo, "verify", id]
                return self.save(r, "planning", "proposed")
            except Exception:
                if self.fetch(id)["state"] == "planning":
                    self.save(r, "planning", "failed")
                raise
        r = self.fetch(id)
        if op == "get":
            return r
        if op == "repair":
            require(r["state"] == "rejected" and not r.get("retryOf"), "invalid_repair")
            return self.execute(
                "plan",
                {
                    "id": digest("repair:" + id),
                    "instruction": b["instruction"],
                    "retryOf": id,
                    "base": r["base"],
                    "model": b["model"]
                    if b.get("model") is not None
                    else r.get("model"),
                },
            )
        if op == "cancel":
            require(
                r["state"]
                in ("planning", "proposed", "verifying", "verified", "rejected"),
                "stale_transition",
            )
            return self.save(r, r["state"], "cancelled")
        require(op in ("verify", "approve", "export"), "invalid_action")
        base, tree = read_tree(self.project)
        require(list(tree) == r.get("files", [r["file"]]), "changed_registration")
        src = tree[r["file"]]
        require(base == r["base"], "stale_base")
        updated, diff, inverse = make_changes(tree, r.get("edits", [r]))
        require(digest(diff) == r["digest"], "digest_mismatch")
        profile = digest(
            self.project["image"] + json.dumps(self.project["tests"], sort_keys=True)
        )
        if op == "verify":
            self.save(r, "proposed", "verifying")
            try:

                def check(code):
                    require(self.fetch(id)["state"] == "verifying", "cancelled")
                    with self.cancellation(id, "verifying") as cancel:
                        return sandbox(
                            self.project["image"],
                            code if len(code) > 1 else code[r["file"]],
                            self.project["tests"],
                            cancel=cancel,
                        )

                r["profile"] = profile
                r["baseline"] = check(tree)
                r["checks"] = []
                for _ in range(2):
                    r["checks"].append(check(updated))
                return self.save(
                    r, "verifying", "verified" if all(r["checks"]) else "rejected"
                )
            except Exception as exc:
                r["verificationError"] = (
                    str(exc)
                    if type(exc) == ValueError and re.fullmatch("[a-z_]+", str(exc))
                    else "worker_failed"
                )
                if self.fetch(id)["state"] == "verifying":
                    self.save(r, "verifying", "failed")
                raise
        require(
            r["state"] == "verified"
            and b["digest"] == r["digest"]
            and b["base"] == base
            and r["profile"] == profile,
            "stale_approval",
        )
        if op == "export":
            require(
                b.get("trainingConsent") is True
                and self.project.get("trainingAllowed") is True
                and not r["baseline"]
                and r.get("trainingInstruction"),
                "consent_required",
            )
            return {
                "scope": self.scope,
                "repository": digest(
                    str(Path(self.project["root"]).resolve()).casefold()
                ),
                "id": id,
                "base": base,
                "model": r["route"]["model"],
                "profile": profile,
                "checks": r["checks"],
                "baseline": r["baseline"],
                "provider": r["route"]["provider"],
                "revision": r["route"]["revision"],
                "actions": [
                    "snapshot",
                    "propose",
                    "verify",
                    "verify",
                    "approve-export",
                ],
                "source": src,
                "answer": {k: r[k] for k in ("plan", "old", "new")},
                "digest": r["digest"],
                "instruction": r["trainingInstruction"],
                "consent": True,
                "file": r["file"],
            }
        require(self.project.get("apply") is True, "apply_disabled")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.save(r, "verified", "applying")
            require(read_tree(self.project) == (base, tree), "stale_base")
            subprocess.run(
                [
                    "git",
                    "-C",
                    self.project["root"],
                    "apply",
                    "--whitespace=nowarn",
                    "-",
                ],
                input=diff.encode(),
                check=True,
            )
            r["inverse"] = inverse
            result = self.save(r, "applying", "applied")
            self.db.commit()
            return result
        except Exception:
            self.db.rollback()
            raise


if __name__ == "__main__":
    try:
        message = json.loads(sys.stdin.buffer.read())
        cfg = json.loads(
            Path(os.environ["DRAGONFLY_AGENT_CONFIG"]).read_text(encoding="utf-8-sig")
        )
        agent = Agent(cfg, message["owner"], message["repo"])
        result = agent.execute(message["action"], message["body"])
        if message["action"] in (
            "list",
            "plan",
            "get",
            "verify",
            "repair",
            "cancel",
            "approve",
        ):

            def public_run(run):
                return {
                    key: value
                    for key, value in run.items()
                    if key in AgentRun.__annotations__
                }

            result = (
                [public_run(row) for row in result]
                if isinstance(result, list)
                else public_run(result)
            )
        print(json.dumps(result))
    except Exception as exc:  # noqa: BLE001 - redact unexpected failures at the process boundary
        print(
            json.dumps(
                {
                    "error": str(exc)
                    if type(exc) == ValueError and re.fullmatch("[a-z_]+", str(exc))
                    else "agent_error"
                }
            )
        )
