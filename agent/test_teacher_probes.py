import json
import tempfile
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock, patch

from download_teacher import budget
from runtime import eligible, request, route
from teacher_check import context_limits, identify, tool_probe


class TeacherProbes(unittest.TestCase):
    def test_generic_id_requires_exact_variant_size_and_live_id(self):
        live = [{"id": "local:hf-ckpt-iq2_xxs:abc"}]
        entry = {
            "modelId": live[0]["id"],
            "storageBytes": 248780427264,
            "presentation": {
                "variantOf": "hf:magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF/IQ2_XXS/DeepSeek-V4.1-Flash-1214-IQ2_XXS-00001-of-00006.gguf"
            },
        }
        with patch("teacher_check.subprocess.check_output") as cli:
            cli.return_value = json.dumps({"models": [entry]})
            self.assertEqual(identify(live, "cli"), entry["modelId"])
            for delta in [
                {"modelId": "local:other"},
                {"storageBytes": 1},
                {"presentation": {"variantOf": "hf:unrelated"}},
            ]:
                cli.return_value = json.dumps({"models": [{**entry, **delta}]})
                with self.assertRaisesRegex(ValueError, "model_not_indexed"):
                    identify(live, "cli")

    def test_cancel_partial_body(self):
        cancel, finish = Event(), Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response_only(200)
                self.send_header("Content-Length", "5000")
                self.end_headers()
                self.wfile.write(b"{")
                cancel.set()
                finish.wait(4)

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.handle_request, daemon=True)
            worker.start()
            try:
                start = time.monotonic()
                with self.assertRaisesRegex(ValueError, "^cancelled$"):
                    request(server.server_port, "/partial", timeout=2, cancel=cancel)
                self.assertLess(time.monotonic() - start, 1.5)
            finally:
                finish.set()
                worker.join(5)

    def test_transport_cancellation(self):
        cancel, finish = Event(), Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                cancel.set()
                finish.wait(4)

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.handle_request, daemon=True)
            worker.start()
            try:
                start = time.monotonic()
                with self.assertRaisesRegex(ValueError, "^cancelled$"):
                    request(server.server_port, "/delayed", timeout=2, cancel=cancel)
                self.assertLess(time.monotonic() - start, 1.5)
                self.assertTrue(worker.is_alive())
            finally:
                finish.set()
                worker.join(5)

    def test_discovery_failure_and_rollback(self):
        decision = {
            "answers": {
                "intent": {"choice": "edit", "confidence": 0.98},
                "complex": {"noul": 1, "confidence": 1},
            }
        }
        cfg = {
            "local": {"port": 1234, "model": "local"},
            "core": 1,
            "allowTeacher": True,
            "teacher": {
                "port": 10100,
                "model": "test",
                "approved": True,
                "revision": "pinned",
            },
        }
        project = {"allowTeacher": True}
        local = {"data": [{"id": "local"}]}
        with patch(
            "runtime.request",
            side_effect=[
                local,
                {"data": [{"id": "test"}]},
                decision,
                local,
                {"data": [None]},
                decision,
                local,
                decision,
            ],
        ) as send:
            enabled = eligible(cfg, project, "synthetic", False, None)
            self.assertEqual(route(enabled, "edit")["provider"], "teacher")
            failed = eligible(cfg, project, "synthetic", False, None)
            self.assertNotIn("teacher", failed)
            result = route(failed, "edit")
            self.assertEqual(result["provider"], "local")
            self.assertEqual(result["teacherUnavailable"], "no_eligible_provider")
            cfg["allowTeacher"] = False
            restored = eligible(cfg, project, "synthetic", False, None)
            self.assertNotIn("teacher", restored)
            self.assertEqual(route(restored, "edit")["provider"], "local")
            self.assertEqual([x.args[0] for x in send.call_args_list[-2:]], [1234, 1])

    def test_context_uses_only_fitting_rungs(self):
        data = {
            "nativeLimit": 65536,
            "rungs": [{"fits": True, "tokens": 8192}, {"fits": False, "tokens": 65536}],
        }
        with patch(
            "teacher_check.subprocess.check_output", return_value=json.dumps(data)
        ) as send:
            self.assertEqual(context_limits("cli", "id")["largestFittingContext"], 8192)
            self.assertEqual(
                send.call_args.args[0], ["cli", "models", "context", "id", "--json"]
            )
        data["rungs"][0]["fits"] = False
        with (
            patch(
                "teacher_check.subprocess.check_output", return_value=json.dumps(data)
            ),
            self.assertRaisesRegex(ValueError, "context_budget"),
        ):
            context_limits("cli", "id")

    def test_tool_call_is_only_data(self):
        call = {
            "type": "function",
            "function": {"name": "record_number", "arguments": json.dumps({"n": 7})},
        }
        reply = {"choices": [{"message": {"tool_calls": [call]}}]}
        with patch("teacher_check.request", return_value=reply):
            self.assertTrue(tool_probe("id"))
            call["function"]["name"] = "unexpected"
            self.assertFalse(tool_probe("id"))

    def test_preflight_ignores_unrelated_files(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "download_teacher.resource_check",
                side_effect=[ValueError("gpu_budget"), None],
            ),
            patch(
                "download_teacher.shutil.disk_usage", return_value=Mock(free=10**10 + 4)
            ),
        ):
            root = Path(tmp)
            (root / "model.gguf.part").write_bytes(b"123")
            (root / "unrelated.gguf").write_bytes(b"123456789")
            report = budget(root, [{"path": "IQ2_XXS/model.gguf", "size": 8}])
            self.assertFalse(report["diskReady"])
            self.assertEqual(report["remainingBytes"], 5)
            self.assertEqual(report["loadBlockers"], ["gpu_budget"])
