import os
import threading
import unittest
from unittest.mock import patch

from agent_mode import Batch, parse


class AgentTests(unittest.TestCase):
    def batch(self, tasks, source=""):
        return Batch(parse("/agent parallel\n" + tasks, source)[1], source, "Adapter 2")

    def test_roles_and_limits(self):
        batch = self.batch(
            "1. Fix a bug\n2. Review the design\n3. Write tests\n4. Update documentation"
        )
        self.assertEqual(
            [j["role"] for j in batch.jobs], ["coder", "reviewer", "tester", "docs"]
        )
        self.assertEqual(parse("/agent plan goal", "")[1][0]["role"], "manager")
        for text in ["test: f() == 1", "docs:", "work\n" * 9]:
            with self.assertRaises(ValueError):
                self.batch(text)
        with self.assertRaises(ValueError):
            self.batch("test: print(open('file')) == 1", "pass")

    def test_overlap_and_isolation(self):
        meet = threading.Barrier(2, timeout=3)

        def generate(prompt):
            meet.wait()
            return "ok"

        def sandbox(*args):
            meet.wait()
            return False

        batch = self.batch(
            "docs: Explain\ntest: add(1,2) == 3", "def add(a,b): return a-b"
        )
        with (
            patch("agent_mode.sandbox", sandbox),
            patch("agent_mode.subprocess.check_output", return_value="image"),
        ):
            batch.run(generate)
        self.assertEqual([j["state"] for j in batch.jobs], ["Done", "Failed"])
        self.assertFalse(batch.running)
        self.assertEqual(batch.source, "")

    def test_stop_blocks_late_answer_and_queued_generations(self):
        batch = self.batch("a\nb\nc")
        calls = []

        def generate(prompt):
            calls.append(prompt)
            batch.stop()
            return "late"

        batch.run(generate)
        self.assertEqual(len(calls), 1)
        self.assertTrue(
            all(j["state"] == "Cancelled" and not j["result"] for j in batch.jobs)
        )

    def test_project_opt_in(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            self.batch("repo: Fix addition")
        with patch.dict(os.environ, DF_AGENT_REPO="demo", DF_TOKEN="fake"):
            batch = self.batch("repo: Fix addition")
            with patch(
                "agent_mode.backend",
                side_effect=[
                    {"state": "proposed", "diff": "change"},
                    {"state": "verified"},
                ],
            ) as api:
                batch.run(None)
            self.assertEqual(
                [c.args[0] for c in api.call_args_list],
                ["", "/" + batch.jobs[0]["run"] + "/verify"],
            )
            self.assertEqual(batch.jobs[0]["result"], "change")
            self.assertNotIn("fake", str(batch.snapshot()))
