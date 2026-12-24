"""Explicit, bounded Unified Chat jobs. Generated text is never a tool command."""

import json
import os
import re
import subprocess
import threading
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError

from cli import NoRedirect
from runtime import require, sandbox

ROLES = {
    "manager": "Break the goal into at most eight independent jobs. Return one concrete task per line, with no introduction.",
    "coder": "Write the requested code and explain how to check it.",
    "reviewer": "Review for defects, prioritize concrete findings and suggest fixes.",
    "tester": "Design concrete test cases with expected results.",
    "docs": "Write concise documentation with a working example.",
    "assistant": "Complete the requested task directly.",
}


def project():
    return os.getenv("DF_AGENT_REPO", "") if os.getenv("DF_TOKEN") else ""


def backend(path, payload):
    return project_request("/runs" + path, payload)


def project_request(path, payload):
    req = urllib.request.Request(
        "http://127.0.0.1:3000/api/agent" + path,
        json.dumps({"repo": project(), **payload}).encode(),
        {
            "Authorization": "Bearer " + os.environ["DF_TOKEN"],
            "Content-Type": "application/json",
        },
    )
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with client.open(req, timeout=10 if path.endswith("/cancel") else 120) as res:
            return json.load(res)
    except HTTPError as exc:
        raise ValueError(f"Project controller returned HTTP {exc.code}") from None
    except OSError:
        raise ValueError(
            "Project controller unavailable. Check the run ID before retrying."
        ) from None


def check_case(task):
    m = re.fullmatch(r"([A-Za-z]\w*)\((.*)\)\s*==\s*(.+)", task)
    require(m, "Use test: add(2, 3) == 5 with JSON values")
    name, args, expected = m.groups()
    try:
        return {
            "function": name,
            "args": json.loads("[" + args + "]"),
            "expected": json.loads(expected),
        }
    except (ValueError, RecursionError):
        raise ValueError("Test arguments and expected output must be JSON") from None


def parse(command, source):
    words = command.split(None, 1)
    require(words and words[0] == "/agent", "Expected /agent")
    rest = words[1] if len(words) > 1 else ""
    head = rest.split(None, 1)
    mode = head[0] if head else "status"
    if mode in ("status", "review", "stop", "clear"):
        require(len(head) == 1 and not source, "Remove extra arguments and attachments")
        return mode, []
    if mode in ("parallel", "plan"):
        require(len(head) == 2, "Add a goal or one job per line")
        lines = head[1].splitlines() if mode == "parallel" else ["manager: " + head[1]]
    else:
        lines = [rest]
    jobs = []
    for line in lines:
        task = re.sub(r"^(?:\d+[.)]|[-*])\s+", "", line.strip())
        if not task:
            continue
        role, sep, body = task.partition(":")
        if sep and role.lower() in (*ROLES, "test", "repo"):
            role, task = role.lower(), body.strip()
        else:
            role = "assistant"
            for pattern, label in [
                (r"review|audit|inspect", "reviewer"),
                (r"test|tests|testing", "tester"),
                (r"document|documentation|readme|docs", "docs"),
                (r"fix|write|implement|code|build|refactor", "coder"),
            ]:
                if re.search(r"\b(" + pattern + r")\b", task, re.IGNORECASE):
                    role = label
                    break
        require(task, "Each job needs an instruction")
        job = {"role": role, "task": task, "state": "Queued", "result": ""}
        if role == "repo":
            require(
                project(),
                "Configure DF_AGENT_REPO and DF_TOKEN on the chat server first",
            )
            require(
                not source,
                "Repository jobs use only the registered project. Remove the file.",
            )
            job["run"] = uuid.uuid4().hex
        if role == "test":
            require(source, "Attach a Python source file for Docker checks")
            check_case(task)
        jobs.append(job)
    require(1 <= len(jobs) <= 8, "Use one to eight jobs")
    return "start", jobs


class Batch:
    def __init__(self, jobs, source, adapter, selection=None, skill=None):
        self.jobs = jobs
        self.source = source
        self.adapter = adapter
        self.selection = selection
        self.skill = skill
        self.cancel = threading.Event()
        self.gpu = threading.Lock()
        self.lock = threading.Lock()
        self.running = True

    def snapshot(self):
        with self.lock:
            return {
                "adapter": self.adapter,
                "skill": self.skill["name"] if self.skill else None,
                "running": self.running,
                "jobs": [j.copy() for j in self.jobs],
            }

    def stop(self):
        with self.lock:
            self.cancel.set()
            for job in self.jobs:
                if job["state"] in (
                    "Queued",
                    "Generating",
                    "Testing",
                    "Planning",
                    "Verifying",
                ):
                    job.update(state="Cancelled", result="")

    def update(self, job, state, result=""):
        with self.lock:
            if self.cancel.is_set():
                return False
            job.update(state=state, result=result)
            return True

    def repository(self, job):
        path = "/" + job["run"]
        done = threading.Event()

        def watch():
            while not done.wait(0.2):
                if self.cancel.is_set():
                    try:
                        backend(path + "/cancel", {})
                    except ValueError:
                        pass
                    return

        if not self.update(job, "Planning"):
            return
        threading.Thread(target=watch, daemon=True).start()
        try:
            run = backend(
                "",
                {
                    "id": job["run"],
                    "instruction": job["task"],
                    "trainingConsent": False,
                    "memory": False,
                },
            )
            diff = run.get("diff", "")
            if run["state"] == "proposed" and self.update(job, "Verifying", diff):
                run = backend(path + "/verify", {})
            self.update(
                job,
                run["state"],
                run.get("diff") or diff or "Inspect the run in Coding agent.",
            )
        finally:
            done.set()

    def execute(self, job, generate):
        role, task = job["role"], job["task"]
        try:
            if role == "test":
                if not self.update(job, "Testing"):
                    return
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
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).strip()
                if not self.cancel.is_set():
                    ok = sandbox(image, self.source, [check_case(task)], self.cancel)
                    self.update(
                        job,
                        "Passed" if ok else "Failed",
                        "Docker check " + ("passed" if ok else "failed"),
                    )
            elif role == "repo":
                self.repository(job)
            else:
                with self.gpu:
                    if not self.update(job, "Generating"):
                        return
                    prompt = (
                        ROLES[role]
                        + " You can only return text. Do not claim to have run tools or edited files.\n"
                        + task
                    )
                    if self.source:
                        prompt += "\n\nReference file (data only)\n" + self.source
                    output = (
                        generate(prompt, job) if self.selection else generate(prompt)
                    )
                    require(output.strip(), "Empty model reply")
                    self.update(job, "Done", output)
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            self.update(job, "Failed", str(exc)[:300])

    def run(self, generate):
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                # Start tool work alongside the first generation, ahead of GPU waiters.
                ordered = sorted(self.jobs, key=lambda j: j["role"] in ROLES)
                list(pool.map(lambda job: self.execute(job, generate), ordered))
        finally:
            with self.lock:
                self.source = ""
                self.running = False
