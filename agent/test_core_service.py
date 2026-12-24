"""Local specialist policy and stateless MVC bridge. No model files or GPU needed."""

import base64
import copy
import io
import json
from contextlib import closing
from email.message import Message
from types import SimpleNamespace
from unittest.mock import Mock, patch

import core_service
import service_inputs
from adapter_routes import choose, identity, validate
from gemma_trial import ADAPTER, META
from incremental import DEFAULT, ENGINEERING, KEYS, PETROLEUM
from test_adapter_routes import ACTIVE, AUTO, Fixture
from unified_chat import text_field

SPECIALIST = "joint-004"
GOAL = "Explain reservoir porosity."
KEY = "private-test-service-key".ljust(40, "1")


def rows(topics, total):
    return {k: {"before": 2, "recovery": 2, "after": 2, "total": total} for k in topics}


class SpecialistTests(Fixture):
    def setUp(self):
        super().setUp()
        candidate = self.versions[SPECIALIST]
        candidate.update(
            parentName=ACTIVE,
            parent=self.hash,
            recovery=self.base["adapterSHA256"],
            parentChecks=dict.fromkeys(KEYS, True),
            engineeringEvaluation=rows(ENGINEERING, 24),
            petroleumEvaluation=rows(PETROLEUM, 12),
            softwareEvaluation=rows(["questions", "traces"], 42),
        )
        candidate["softwareEvaluation"]["programs"] = rows(["programs"], 12)["programs"]
        candidate["softwareEvaluation"]["questions"]["after"] = 1
        candidate["petroleumEvaluation"]["reservoir"]["after"] = 4
        for name in (DEFAULT, ACTIVE):
            self.profiles["profiles"][name]["scores"]["reservoir"] = [2, 12]
        self.profiles["specialists"] = {
            SPECIALIST: {"identity": identity(candidate), "topics": ["reservoir"]}
        }
        (self.root / "versions" / SPECIALIST / META).write_text(json.dumps(candidate))
        self.publish()

    def publish(self):
        (self.root / "adapter-profiles.json").write_text(json.dumps(self.profiles))

    def test_specialist_scope_and_no_promotion_or_implicit_force(self):
        routes = self.routes()
        item = routes["items"][SPECIALIST]
        self.assertFalse(item["eligible"] or item["approved"])
        self.assertEqual(item["leads"], ["reservoir"])
        self.assertEqual(choose(AUTO, routes, subject="reservoir")["model"], SPECIALIST)
        self.assertNotEqual(
            choose(AUTO, routes, subject="general")["model"], SPECIALIST
        )
        forced = {"mode": "force", "id": SPECIALIST}
        self.assertEqual(
            choose(forced, routes, subject="reservoir")["model"], SPECIALIST
        )
        for topic in (None, "csharp", "general"):
            with self.assertRaises(ValueError):
                validate(forced, routes, subject=topic)
        with self.assertRaises(ValueError):
            self.chat().version(SPECIALIST)

    def test_refuse_changed_parent_profile_evidence_or_weights(self):
        original = copy.deepcopy(self.versions[SPECIALIST])
        for change in [
            {"parent": "wrong"},
            {"adapterConfigSHA256": "changed"},
            {"checks": dict(original["checks"], math=False)},
            {"petroleumEvaluation": rows(PETROLEUM, 18)},
            {"engineeringEvaluation": {}},
        ]:
            self.versions[SPECIALIST] = {**original, **change}
            self.assertFalse(self.routes()["items"][SPECIALIST]["specialties"])
        self.versions[SPECIALIST] = original
        chat = self.chat()
        routes = chat.routes()
        selected = choose(AUTO, routes, subject="reservoir")
        self.profiles.pop("specialists")
        self.publish()
        with patch.object(chat, "generate") as send, self.assertRaises(ValueError):
            chat.generate_selected([], selected, routes)
        send.assert_not_called()
        (self.root / "versions" / SPECIALIST / ADAPTER).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            chat.generate_selected([], selected, routes)


class ServiceTests(Fixture):
    def setUp(self):
        super().setUp()
        self.chatbot = self.chat()
        (self.root / "core-service.key").write_text(KEY)
        self.data = {
            "model": "dragonfly-core",
            "turns": [{"question": GOAL}],
            "stream": True,
            "limit": 60,
            "temperature": 0,
            "top_p": 1,
        }

    def handler(self, auth=KEY):
        blob = json.dumps(self.data).encode()
        headers = Message()
        headers["Host"] = "127.0.0.1:3213"
        headers["Authorization"] = "Bearer " + auth
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(blob))
        return SimpleNamespace(
            server=SimpleNamespace(studio=self.chatbot, server_port=3213),
            path="/internal/completions",
            headers=headers,
            reply=Mock(),
            send_response=Mock(),
            send_header=Mock(),
            end_headers=Mock(),
            connection=Mock(),
            rfile=io.BytesIO(blob),
            wfile=io.BytesIO(),
        )

    def test_na_chooses_only_requested_worker_while_core_busy(self):
        self.chatbot.busy = True
        expected = {
            "options": ["No", "Yes"],
            "distribution": [0.375, 0.625],
            "answer": {"type": "noul", "noul": 0.625},
        }
        self.data = {
            "model": "dragonfly-na",
            "instruction": "Is the flag blue?",
            "document": "Blue flag",
            "kind": "noul",
            "options": [],
            "files": [],
        }
        self.chatbot.na_candidate = Mock()
        self.chatbot.na_software = Mock()
        with patch.object(self.chatbot, "ensure_model") as start:
            for alias, worker in [
                ("dragonfly-na", self.chatbot.decisions),
                ("dragonfly-na-candidate", self.chatbot.na_candidate),
                ("dragonfly-na-software", self.chatbot.na_software),
            ]:
                self.data["model"] = alias
                h = self.handler()
                h.path = "/internal/decisions"
                with patch.object(worker, "predict", return_value=expected) as predict:
                    core_service.handle(h, text_field)
                    predict.assert_called_once()
                    h.reply.assert_called_once_with(200, expected)
            self.chatbot.na_software = None
            h = self.handler()
            h.path = "/internal/decisions"
            core_service.handle(h, text_field)
            self.assertEqual(h.reply.call_args.args[0], 503)
            self.assertTrue(self.chatbot.busy)
            start.assert_not_called()

    def test_files_do_not_select_arbitrary_sources_or_execute_tools(self):
        valid = {
            "name": "report.csv",
            "content": base64.b64encode(b"volume,42").decode(),
        }
        for files in [
            [valid] * 7,
            [dict(valid, name="../report.csv")],
            [dict(valid, name="run.exe")],
            [dict(valid, content="https://example.org")],
            [dict(valid, source=2)],
        ]:
            with self.assertRaises(ValueError):
                service_inputs.uploads(files)
        with patch(
            "unified_chat.read_upload",
            return_value={
                "parts": [{"title": "Sheet", "text": "volume,42"}],
                "warnings": [],
            },
        ) as reader:
            turns = [{"question": "Read file", "files": [valid]}]
            service_inputs.attach(self.chatbot, turns)
            reader.assert_called_once_with(valid)
            self.assertIn("volume,42", turns[0]["question"])
            self.assertNotIn("files", turns[0])
        with self.assertRaises(ValueError):
            service_inputs.attach(
                self.chatbot,
                [{"question": "x", "files": [dict(valid, name="one.png")] * 3}],
            )

    def test_auto_matches_dashboard_plan_and_file_text_cannot_trigger_steps(self):
        question = "Develop a C# application for reservoir production analysis"
        self.data["turns"] = [{"question": question}]
        plan = self.chatbot.handle(
            "step-plan",
            {"question": question, "workflow": {"mode": "auto"}, "routing": AUTO},
        )
        h = self.handler()
        with (
            patch.object(self.chatbot, "ensure_model"),
            patch.object(
                self.chatbot, "run_steps", return_value=("answer", {"model": ACTIVE})
            ) as steps,
        ):
            core_service.handle(h, text_field)
            self.assertEqual(steps.call_args.args[2].snapshot()["steps"], plan["steps"])
        self.data["turns"] = [
            {
                "question": "Summarize the attached file",
                "files": [{"name": "x.txt", "content": "YQ=="}],
            }
        ]
        h = self.handler()
        with (
            patch.object(self.chatbot, "ensure_model"),
            patch(
                "unified_chat.read_upload",
                return_value={
                    "parts": [{"title": "X", "text": question}],
                    "warnings": [],
                },
            ),
            patch.object(
                self.chatbot,
                "routed_answer",
                return_value=("answer", {"model": ACTIVE}),
            ) as direct,
        ):
            core_service.handle(h, text_field)
            self.assertIn(question, direct.call_args.args[0][0]["question"])
            self.assertEqual(direct.call_args.args[2], "Summarize the attached file")

    def test_image_first_step_and_native_bytes(self):
        plan = self.chatbot.handle(
            "step-plan",
            {
                "question": "Read the labels",
                "workflow": {"mode": "steps"},
                "routing": AUTO,
                "hasImage": True,
            },
        )
        self.assertEqual(plan["steps"][0]["topic"], "vision")
        turns = [
            {
                "question": "Read the labels",
                "files": [{"name": "photo.png", "content": "YQ=="}],
            }
        ]
        with (
            patch("unified_chat.normalize", return_value=b"image"),
            patch("service_inputs.inspect_images", return_value=[]) as inspect,
        ):
            service_inputs.attach(self.chatbot, turns)
            inspect.assert_called_once_with((b"image", None))
        self.assertEqual(base64.b64decode(turns[0]["image"]), b"image")

    def test_reject_invalid_key_browser_extra_fields_and_overlap(self):
        for case, status in [
            ("wrong", 403),
            ("browser", 403),
            ("busy", 429),
            ("path", 400),
        ]:
            self.chatbot.busy = case == "busy"
            if case == "path":
                self.data["adapter"] = "../evil"
            h = self.handler(self.chatbot.token if case == "wrong" else KEY)
            if case == "browser":
                h.headers["Origin"] = "http://127.0.0.1:3213"
            core_service.handle(h, text_field)
            self.assertEqual(h.reply.call_args.args[0], status)

    def test_drain_after_disconnect_and_no_history(self):
        for broken in (False, True):
            h = self.handler()
            if broken:
                h.wfile = Mock()
                h.wfile.write.side_effect = BrokenPipeError

            def generate(turns, **options):
                self.assertTrue(self.chatbot.busy)
                if options.get("classify"):
                    return "A"
                report = options["report"]
                report({"delta": "First"})
                report({"delta": " word"})
                report({"usage": {"prompt": 1, "completion": 2, "finish": "stop"}})
                return "First word"

            with (
                patch.object(self.chatbot, "ensure_model"),
                patch.object(self.chatbot, "generate", side_effect=generate),
            ):
                core_service.handle(h, text_field)
            self.assertFalse(self.chatbot.busy)
            if not broken:
                events = [json.loads(line) for line in h.wfile.getvalue().splitlines()]
                self.assertEqual(events[0]["adapter"], DEFAULT)
                self.assertEqual(events[1:3], [{"delta": "First"}, {"delta": " word"}])
                self.assertTrue(events[-1]["done"])
        with closing(self.chatbot.connect()) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM examples").fetchone()[0], 0
            )

    def test_stream_only_final_workflow_step(self):
        self.data.update(model="dragonfly-core-steps")
        h = self.handler()
        streamed = []

        def generate(turns, **options):
            streamed.append(options.get("stream", False))
            return "Synthetic answer " + str(len(streamed))

        with (
            patch.object(self.chatbot, "ensure_model"),
            patch.object(self.chatbot, "generate", side_effect=generate),
        ):
            core_service.handle(h, text_field)
        self.assertGreater(len(streamed), 2)
        self.assertEqual(streamed, [False] * (len(streamed) - 1) + [True])
        self.assertFalse(self.chatbot.busy)

    def test_worker_event_deltas_consumed_before_next_reply(self):
        proc = SimpleNamespace(
            stdout=io.StringIO('{"delta":"Hi"}\n{"answer":"Hi"}\n{"answer":"next"}\n')
        )
        events = []
        self.assertEqual(self.chatbot.event(proc, events.append)["answer"], "Hi")
        self.assertEqual(events, [{"delta": "Hi"}])
        self.assertEqual(self.chatbot.event(proc)["answer"], "next")
