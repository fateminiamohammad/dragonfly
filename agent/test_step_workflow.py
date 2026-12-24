"""Workflow routing, handoffs, permissions, history and cancellation without a GPU."""

import json
import threading
from contextlib import closing
from unittest.mock import patch

import step_workflow
from incremental import DEFAULT
from test_adapter_routes import ACTIVE, AUTO, Fixture

GOAL = "Develop a C# application for petroleum reservoir production analysis."
REQUEST = {"question": GOAL, "workflow": {"mode": "auto"}, "routing": AUTO}
PIN = {"mode": "force", "id": ACTIVE}


class WorkflowTests(Fixture):
    def setUp(self):
        super().setUp()
        self.studio = self.chat()
        self.api = self.studio.handle

    def start(self, data=None):
        with patch("unified_chat.threading.Thread.start"):
            thread = self.api("send", data or REQUEST)
        self.thread = thread
        self.flow = self.studio.workflow

    def state(self):
        return self.api("state", self.thread)["messages"][0]

    def control(self, change, **data):
        return self.api(
            "step-control",
            {
                **self.thread,
                "id": self.flow.turn[1],
                "run": self.flow.data["run"],
                "change": change,
                **data,
            },
        )

    def execute(self, output):
        with (
            patch.object(self.studio, "ensure_model"),
            patch.object(self.studio, "generate", side_effect=output) as gen,
        ):
            self.studio.work(flow=self.flow, turn=self.flow.turn)
        return gen

    def test_planning_has_no_effects_and_simple_chat_keeps_its_path(self):
        with patch.object(self.studio, "generate") as gen:
            steps = self.api("step-plan", REQUEST)["steps"]
            self.assertEqual(
                [s["key"] for s in steps],
                [
                    "inputs",
                    "method",
                    "design",
                    "build",
                    "check-domain",
                    "review",
                    "final",
                ],
            )
            self.assertEqual(steps[3]["routing"]["model"], DEFAULT)
            self.assertEqual(steps[5]["routing"]["model"], ACTIVE)
            self.assertTrue(steps[5]["crossCheck"])
            self.assertFalse(gen.called or self.studio.busy)
            self.assertFalse(self.api("state", {})["threads"])
            for data in [
                {"question": GOAL},
                {**REQUEST, "question": "What is C#?"},
                {**REQUEST, "workflow": {"mode": "direct"}},
            ]:
                self.assertFalse(self.api("step-plan", data)["steps"])

    def test_explicit_tasks_and_bounded_decomposition(self):
        data = {
            **REQUEST,
            "question": "List the risks; propose tests; then summarize the findings",
            "workflow": {"mode": "steps"},
        }
        steps = self.api("step-plan", data)["steps"]
        self.assertIn("propose tests", [s["title"] for s in steps])
        self.assertLessEqual(
            len(step_workflow.decompose("then ".join(["example "] * 30), "steps")), 8
        )

    def test_memory_reaches_review_and_final_only_final_becomes_chat_answer(self):
        before = self.studio.setting.read_bytes()
        self.start()
        prompts = []

        def answer(turns, **options):
            prompts.append(turns[-1]["question"])
            self.assertTrue(options["refs"])
            if len(prompts) in (5, 6):
                return f"Output {len(prompts)}: Check how zero volumes are handled."
            return f"Output {len(prompts)}"

        self.execute(answer)
        self.assertIn("Output 4", prompts[4])
        self.assertIn("Output 4", prompts[5])
        self.assertIn("Output 6", prompts[6])
        self.assertIn("counterexample", prompts[5])
        self.assertIn("software tester", prompts[5])
        self.assertTrue(prompts[-1].endswith(GOAL))
        result = self.state()
        self.assertEqual(result["answer"], "Output 7")
        trace = result["workflow"]
        self.assertEqual(trace["state"], "done")
        self.assertEqual(trace["steps"][3]["output"], "Output 4")
        self.assertEqual(
            trace["steps"][3]["routing"]["identities"],
            [self.profiles["profiles"][DEFAULT]["identity"]],
        )
        self.assertEqual(result["model"], ACTIVE)
        self.assertEqual(before, self.studio.setting.read_bytes())
        self.assertFalse(self.studio.busy)
        self.assertEqual(
            self.chat().handle("state", self.thread)["messages"][0]["workflow"], trace
        )
        self.api("delete", self.thread)
        self.assertFalse(self.api("state", self.thread)["messages"])

    def test_copied_review_retries_once_and_warns_without_repeating_draft(self):
        self.start()
        draft = "A lengthy draft with an unsupported numerical assumption"
        finding = "There is no guard for a negative volume. Reject it before division."
        gen = self.execute(
            [
                "inputs",
                "method",
                "design",
                draft,
                f"```text\n{draft}\n```",
                finding,
                finding,
                "",
                "answer",
            ]
        )
        steps = self.state()["workflow"]["steps"]
        self.assertEqual(gen.call_count, 9)
        self.assertEqual(steps[4]["output"], finding)
        self.assertEqual(steps[4]["attempts"], 2)
        self.assertNotIn("warning", steps[4])
        self.assertEqual(steps[5]["warning"], "Review needed")
        self.assertEqual(steps[5]["attempts"], 2)
        self.assertIn("Inconclusive review", gen.call_args.args[0][-1]["question"])
        self.assertNotIn(finding, steps[5]["output"])
        self.assertTrue(
            step_workflow.missing_review(
                "```python\nprint('Something entirely different')\n```", []
            )
        )

    def test_worker_empty_review_can_retry_but_empty_direct_reply_fails(self):
        with (
            patch.object(self.studio, "request", return_value={"answer": ""}),
            self.assertRaisesRegex(ValueError, "no answer"),
        ):
            self.studio.generate([])
        self.start()
        output = [
            "inputs",
            "method",
            "design",
            "draft",
            "",
            "Require volume in the same units for the ratio.",
            "Check whether both volumes are finite and nonnegative.",
            "answer",
        ]
        with (
            patch.object(self.studio, "ensure_model"),
            patch.object(
                self.studio, "request", side_effect=[{"answer": a} for a in output]
            ) as worker,
        ):
            self.studio.work(flow=self.flow, turn=self.flow.turn)
        self.assertEqual(worker.call_count, 8)
        self.assertEqual(self.state()["workflow"]["steps"][4]["attempts"], 2)
        self.assertEqual(self.state()["answer"], "answer")

    def test_pin_override_and_live_queued_updates(self):
        self.start({**REQUEST, "routing": PIN})
        self.assertFalse(self.state()["workflow"]["steps"][5]["crossCheck"])
        self.control("route", key="build", selection={"mode": "force", "id": DEFAULT})
        self.assertTrue(self.state()["workflow"]["steps"][5]["crossCheck"])
        with self.assertRaises(ValueError):
            self.control(
                "route", key="build", selection={"mode": "force", "id": "joint-004"}
            )
        with self.assertRaises(ValueError):
            self.control("stop", run="old")
        with self.assertRaises(ValueError):
            self.control("stop", thread="other")

        def answer(turns, **kw):
            with self.assertRaises(ValueError):
                self.control("route", key="inputs", selection=AUTO)
            return "Output"

        self.execute(answer)
        self.assertEqual(
            self.state()["workflow"]["steps"][3]["routing"]["model"], DEFAULT
        )

    def test_block_unapproved_overrides_and_tool_injection(self):
        for value in [
            {
                "mode": "auto",
                "overrides": {"build": {"mode": "force", "id": "joint-004"}},
            },
            {"mode": "auto", "overrides": {"build": {"mode": "force", "id": "../foo"}}},
            {"mode": "steps", "overrides": {"shell": AUTO}},
            {
                "mode": "steps",
                "search": {"query": "abc", "session": "id", "kind": "terminal"},
            },
            {"mode": "unknown"},
        ]:
            with self.assertRaises(ValueError):
                self.api("send", {**REQUEST, "workflow": value})
        self.assertFalse(self.api("state", {})["threads"])

    def test_cancel_during_generation_never_commits_late_output(self):
        self.start()

        def answer(*args, **kw):
            self.control("stop")
            return "late"

        gen = self.execute(answer)
        self.assertEqual(gen.call_count, 1)
        record = self.state()
        self.assertEqual(record["workflow"]["state"], "cancelled")
        self.assertNotIn("late", str(record))
        self.assertFalse(record["answer"])
        self.assertFalse(self.studio.busy)

    def test_failed_review_and_interrupted_history(self):
        self.start()
        self.execute(["inputs", "method", ValueError("revoked")])
        record = self.state()
        self.assertEqual(record["workflow"]["state"], "failed")
        self.assertEqual(record["workflow"]["steps"][2]["error"], "revoked")
        self.assertIsNone(record["answer"])
        self.start()
        restarted = self.chat()
        item = restarted.handle("state", self.thread)["messages"][0]
        self.assertEqual(item["workflow"]["state"], "cancelled")
        self.assertEqual(item["error"], "Interrupted")

    def test_search_uses_only_explicit_query_and_never_stores_session(self):
        for mode, action in [("manual", "approve"), ("manual", "skip"), ("auto", None)]:
            settings = self.api("tool-settings", {"modes": {"search": mode}})
            session = settings["session"]
            search = {"session": session, "query": "synthetic public query"}
            self.start({**REQUEST, "workflow": {"mode": "steps", "search": search}})
            with patch("chat_tools.execute", return_value="public result") as tool:
                if action:
                    entered = threading.Event()

                    def decide(
                        timeout, entered=entered, action=action, session=session
                    ):
                        entered.set()
                        self.assertFalse(tool.called)
                        with self.assertRaises(ValueError):
                            self.control("approve", session="wrong")
                        self.control(action, session=session)
                        return True

                    with patch.object(self.flow.decision, "wait", side_effect=decide):
                        gen = self.execute(["/terminal unsafe"] * 9)
                    self.assertTrue(entered.is_set())
                else:
                    gen = self.execute(["/terminal unsafe"] * 9)
                if action == "skip":
                    self.assertFalse(tool.called)
                else:
                    tool.assert_called_once_with(self.root, "search", search["query"])
                    self.assertIn(
                        "public result", gen.call_args.args[0][-1]["question"]
                    )
                self.assertNotIn(session, json.dumps(self.state()))
                with closing(self.studio.connect()) as db:
                    self.assertNotIn(
                        session,
                        db.execute(
                            "SELECT workflow FROM examples WHERE thread=?",
                            (self.thread["thread"],),
                        ).fetchone()[0],
                    )
