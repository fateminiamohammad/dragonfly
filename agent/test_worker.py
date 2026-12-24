import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from learning import affected, dataset, export_core
from runtime import route
from worker import Agent, digest


class Runs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "solution.py"
        self.file.write_bytes(b"def add(a,b): return a-b\n")
        for args in (
            ["init", "-q"],
            ["add", "solution.py"],
            [
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.org",
                "commit",
                "-qm",
                "base",
            ],
        ):
            subprocess.run(["git", "-C", tmp.name, *args], check=True)
        self.project = {
            "owners": ["me", "other"],
            "root": tmp.name,
            "file": "solution.py",
            "tests": [
                {"function": "add", "args": [3, 2], "expected": 5},
                {"function": "add", "args": [-1, 4], "expected": 3},
            ],
            "image": os.getenv("DF_IMAGE", ""),
            "apply": True,
        }
        self.cfg = {
            "database": str(self.root / "runs.db"),
            "projects": {"demo": self.project},
            "local": {"port": 1234, "model": os.getenv("DF_MODEL", "fixture")},
        }
        self.a = self.agent("me")
        self.body = {"id": "fix", "instruction": "Fix addition. Replace a-b with a+b"}
        if not os.getenv("DF_MODEL"):
            health = patch("runtime.preflight")
            health.start()
            self.addCleanup(health.stop)
            fake = patch(
                "worker.complete",
                return_value=({"plan": "fix", "old": "a-b", "new": "a+b"}, {}),
            )
            fake.start()
            self.addCleanup(fake.stop)

    def agent(self, user):
        a = Agent(self.cfg, user, "demo")
        self.addCleanup(a.db.close)
        return a

    def test_inspect_project(self):
        files = self.a.execute("inspect", {"kind": "files", "path": "../other"})
        self.assertEqual(files["files"], {"solution.py": self.file.read_text()})
        self.assertIn("base", self.a.execute("inspect", {"kind": "git"})["history"])
        with self.assertRaises(ValueError):
            self.a.execute("inspect", {"kind": "shell"})
        self.project["enabled"] = False
        with self.assertRaises(ValueError):
            self.a.execute("inspect", {"kind": "files"})

    def test_flow(self):
        original = digest(self.file.read_text())
        r = self.a.execute("plan", self.body)
        self.assertEqual(r, self.a.execute("plan", self.body))
        self.assertIn("a-b", self.file.read_text())
        with self.assertRaises(ValueError):
            self.agent("other").execute("get", r)
        with self.assertRaises(ValueError):
            self.a.execute("approve", r)
        if not os.getenv("DF_IMAGE"):
            fake = patch("worker.sandbox", side_effect=[False, True, True])
            fake.start()
            self.addCleanup(fake.stop)
        v = self.a.execute("verify", r)
        self.assertFalse(v["baseline"])
        self.assertEqual(v["state"], "verified")
        with self.assertRaises(ValueError):
            self.a.execute("approve", {**r, "digest": "bad"})
        with self.assertRaises(ValueError):
            self.a.execute("export", r)
        self.assertEqual(digest(self.file.read_text()), original)
        self.a.execute("approve", r)
        self.assertIn("a+b", self.file.read_text().replace(" ", ""))
        with self.assertRaises(ValueError):
            self.a.execute("approve", r)

    def test_modules(self):
        self.project["modules"] = ["helper.py"]
        helper = self.root / "helper.py"
        helper.write_bytes(b"def combine(a,b): return a-b\n")
        self.file.write_bytes(
            b"from helper import combine\ndef add(a,b): return combine(a,b)*2\n"
        )
        for args in (
            ["add", "solution.py", "helper.py"],
            [
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.org",
                "commit",
                "-qm",
                "modules",
            ],
        ):
            subprocess.run(["git", "-C", str(self.root), *args], check=True)
        if not os.getenv("DF_MODEL"):
            fake = patch(
                "worker.complete",
                return_value=(
                    {
                        "plan": "fix both",
                        "edits": [
                            {
                                "file": "solution.py",
                                "old": "combine(a,b)*2",
                                "new": "combine(a,b)",
                            },
                            {"file": "helper.py", "old": "a-b", "new": "a+b"},
                        ],
                    },
                    {},
                ),
            )
            fake.start()
            self.addCleanup(fake.stop)
        if not os.getenv("DF_IMAGE"):
            fake = patch("worker.sandbox", side_effect=[False, True, True])
            fake.start()
            self.addCleanup(fake.stop)
        r = self.a.execute(
            "plan",
            {
                "id": "both",
                "instruction": "Make exactly two edits. In helper.py replace a-b with a+b. In solution.py replace combine(a,b)*2 with combine(a,b).",
            },
        )
        self.assertEqual(len(r["edits"]), 2)
        self.assertEqual(self.a.execute("verify", r)["state"], "verified")
        original = helper.read_bytes()
        helper.write_bytes(b"unrelated edit\n")
        with self.assertRaisesRegex(ValueError, "dirty_source"):
            self.a.execute("approve", r)
        self.assertIn("*2", self.file.read_text())
        helper.write_bytes(original)
        self.a.execute("approve", r)
        self.assertNotIn("*2", self.file.read_text())
        self.assertIn("a+b", helper.read_text().replace(" ", ""))

    def test_memory(self):
        m = self.a.execute("remember", {"text": "short names", "approved": True})
        self.assertEqual(self.agent("other").execute("memory", {}), [])
        self.cfg["projects"]["second"] = self.project
        second = Agent(self.cfg, "me", "second")
        self.addCleanup(second.db.close)
        self.assertEqual(second.execute("memory", {}), [])
        task = {
            **self.body,
            "instruction": "Fix addition with short names",
            "memory": True,
        }
        self.assertEqual(self.a.execute("plan", task)["sources"], [m["id"]])
        self.assertEqual(
            self.a.execute("plan", {**task, "id": "disabled", "memory": False})[
                "sources"
            ],
            [],
        )
        self.a.execute("forget", m)
        self.assertEqual(self.a.execute("memory", {}), [])
        self.assertEqual(self.a.execute("plan", {**task, "id": "again"})["sources"], [])

    def test_repair(self):
        r = self.a.execute("plan", self.body)
        with patch("worker.sandbox", return_value=False):
            self.a.execute("verify", r)
            next_run = self.a.execute("repair", self.body)
            self.assertNotIn("checks", next_run)
            self.assertEqual(next_run, self.a.execute("repair", self.body))
            self.a.execute("verify", next_run)
            with self.assertRaisesRegex(ValueError, "invalid_repair"):
                self.a.execute("repair", next_run)

    def test_local_model_switch(self):
        self.project["localModels"] = {
            "small": {"model": "compact", "port": 1234, "trainingAllowed": False}
        }
        self.project["trainingAllowed"] = True
        body = {**self.body, "model": "small", "trainingConsent": True}
        with patch(
            "worker.complete",
            return_value=({"plan": "fix", "old": "a-b", "new": "a+b"}, {}),
        ) as send:
            r = self.a.execute("plan", body)
            self.assertEqual(send.call_args.args[0]["model"], "compact")
            self.assertEqual(r["route"]["model"], "compact")
            self.assertNotIn("trainingInstruction", r)
            with self.assertRaisesRegex(ValueError, "id_conflict"):
                self.a.execute("plan", {**body, "model": "default"})
            with patch("worker.sandbox", return_value=False):
                self.a.execute("verify", r)
            repaired = self.a.execute("repair", self.body)
            self.assertEqual(repaired["model"], "small")
            self.assertEqual(repaired["route"]["model"], "compact")
            new = self.a.execute("plan", {**self.body, "id": "other"})
            self.assertEqual(new["route"]["model"], "fixture")

    def test_unregistered_model_cannot_send_code(self):
        with patch("worker.complete") as send:
            for model in ("other", "teacher", {"model": "external", "port": 9999}, ""):
                with self.assertRaisesRegex(ValueError, "unknown_model"):
                    self.a.execute("plan", {**self.body, "model": model})
            send.assert_not_called()

    def test_policy(self):
        with self.assertRaises(ValueError):
            self.agent("stranger")
        self.project["file"] = "../escape.py"
        with self.assertRaises(ValueError):
            self.a.execute("plan", self.body)
        with self.assertRaises(ValueError):
            route({}, "test")

    def test_stale_commit_and_interrupted_run(self):
        with self.assertRaisesRegex(ValueError, "stale_base"):
            self.a.execute("plan", {**self.body, "base": "not_the_current_commit"})
        self.assertEqual(self.a.fetch("fix")["state"], "failed")
        with (
            patch("worker.complete", side_effect=ConnectionResetError),
            self.assertRaises(ConnectionResetError),
        ):
            self.a.execute("plan", {**self.body, "id": "dropped"})
        self.assertEqual(self.a.fetch("dropped")["state"], "failed")
        r = self.a.execute("plan", {**self.body, "id": "fresh"})
        self.assertEqual(r["verifyCommand"][-2:], ["verify", "fresh"])
        subprocess.run(
            [
                "git",
                "-C",
                str(self.root),
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.org",
                "commit",
                "--allow-empty",
                "-qm",
                "new revision",
            ],
            check=True,
        )
        with self.assertRaisesRegex(ValueError, "stale_base"):
            self.a.execute("verify", r)

    def test_cancellation_during_completion(self):
        def interrupted(provider, prompt):
            other = self.agent("me")
            other.execute("cancel", self.body)
            self.assertTrue(provider["cancel"].wait(3))
            raise ValueError("cancelled")

        with (
            patch("worker.complete", side_effect=interrupted),
            self.assertRaisesRegex(ValueError, "cancelled"),
        ):
            self.a.execute("plan", self.body)
        self.assertEqual(self.a.fetch("fix")["state"], "cancelled")

    def test_dirty(self):
        self.file.write_text("changed")
        with self.assertRaises(ValueError):
            self.a.execute("plan", self.body)

    def test_verified_export(self):
        self.project["trainingAllowed"] = True
        r = self.a.execute("plan", {**self.body, "trainingConsent": True})
        with patch("worker.sandbox", side_effect=[False, True, True]):
            self.a.execute("verify", r)
        with self.assertRaises(ValueError):
            self.a.execute("export", r)
        row = self.a.execute("export", {**r, "trainingConsent": True})
        path = self.root / "verified.json"
        raw = json.dumps(row)
        path.write_text(raw)
        item = {
            "reviewed": True,
            "path": str(path),
            "sha256": digest(raw),
            "family": "math",
        }
        manifest = {
            "revoked": [],
            "heldOutFamilies": ["strings"],
            "heldOutScopes": ["other"],
            "minimum": 1,
            "approved": [item, item],
        }
        self.assertEqual(len(dataset(manifest)), 1)
        labels = self.root / "reviewed.jsonl"
        with self.assertRaisesRegex(ValueError, "no_reviewed_labels"):
            export_core(manifest, labels)
        item.update(intent="debug", intentReviewed=True)
        export_core(manifest, labels)
        self.assertEqual(
            json.loads(labels.read_text())["questions"]["intent"]["label"], "debug"
        )
        (self.root / "candidate.json").write_text(
            json.dumps({"examples": [row["digest"]]})
        )
        self.assertEqual(affected(manifest, self.root), [])
        manifest["revoked"].append(row["digest"])
        self.assertEqual(affected(manifest, self.root), [str(self.root)])
        with self.assertRaises(ValueError):
            dataset(manifest)

    def test_provenance(self):
        data = {
            "kind": "correction",
            "source": "review",
            "text": "prefer explicit names",
        }
        self.assertFalse(self.a.execute("preview", data)["approved"])
        self.assertEqual(self.a.execute("memory", {}), [])
        self.a.execute("remember", {**data, "approved": True})
        self.assertEqual(self.a.execute("memory", {})[0]["source"], "review")
        with self.assertRaisesRegex(ValueError, "sensitive_text"):
            self.a.execute("remember", {"text": "token=private", "approved": True})

    def test_broken_worker(self):
        r = self.a.execute("plan", self.body)
        with (
            patch(
                "worker.sandbox",
                side_effect=[False, True, ValueError("sandbox_timeout")],
            ),
            self.assertRaises(ValueError),
        ):
            self.a.execute("verify", r)
        result = self.a.fetch(r["id"])
        self.assertEqual(result["verificationError"], "sandbox_timeout")
        self.assertEqual(result["checks"], [True])
        self.assertEqual(result["state"], "failed")

    def test_rollback_and_interrupt(self):
        from learning import train

        out = self.root / "candidate"
        with (
            patch("learning.tempfile.gettempdir", return_value=str(self.root)),
            patch("learning._train", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            train({}, out)
        self.assertFalse(out.exists())
        r = self.a.execute("plan", self.body)
        self.project["enabled"] = False
        with self.assertRaisesRegex(ValueError, "project_disabled"):
            self.a.execute("plan", self.body)
        self.assertEqual(self.a.fetch(r["id"]), r)
        with patch("worker.sandbox", side_effect=[False, True, True]):
            self.a.execute("verify", r)
        self.project["apply"] = False
        with self.assertRaisesRegex(ValueError, "apply_disabled"):
            self.a.execute("approve", r)
        self.project["apply"] = True
        applied = self.a.execute("approve", r)
        subprocess.run(
            ["git", "-C", str(self.root), "apply", "-"],
            input=applied["inverse"].encode(),
            check=True,
        )
        self.assertEqual(self.file.read_text(), "def add(a,b): return a-b\n")

    def test_cancel(self):
        r = self.a.execute("plan", self.body)
        self.assertEqual(self.a.execute("cancel", r)["state"], "cancelled")
        with self.assertRaises(ValueError):
            self.a.execute("verify", r)

    def test_routing(self):
        self.cfg.update(
            core=8000,
            allowTeacher=True,
            teacher={"approved": False, "model": "teacher"},
        )
        response = {
            "answers": {
                "intent": {"choice": "edit", "confidence": 0.9},
                "complex": {"noul": 0.98, "confidence": 0.98},
            }
        }
        with patch("runtime.request", return_value=response):
            with self.assertRaisesRegex(ValueError, "no_eligible_provider"):
                route(self.cfg, "test")
            self.cfg["teacher"]["approved"] = True
            self.assertEqual(route(self.cfg, "test")["provider"], "teacher")
            response["answers"]["intent"]["confidence"] = 0.4
            with self.assertRaisesRegex(ValueError, "clarification_required"):
                route(self.cfg, "test")
