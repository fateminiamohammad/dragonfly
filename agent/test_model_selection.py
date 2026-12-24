import unittest
from unittest.mock import patch

from runtime import (
    eligible,
    load_model,
    model_options,
    output_limit,
    preflight,
    select_model,
)


class Selection(unittest.TestCase):
    def test_output_budget_is_bounded_and_reserved(self):
        self.assertEqual(output_limit({}), 2048)
        self.assertEqual(output_limit({"maxTokens": 4096}), 4096)
        for invalid in [True, 0, 4097, "4096"]:
            with self.assertRaisesRegex(ValueError, "invalid_output_budget"):
                output_limit({"maxTokens": invalid})
        with (
            patch("runtime.request") as send,
            self.assertRaisesRegex(ValueError, "context_budget"),
        ):
            preflight({"maxTokens": 4096, "context": 4096, "model": "demo"}, "edit")
        send.assert_not_called()

    def setUp(self):
        self.cfg = {
            "core": 8100,
            "allowTeacher": True,
            "local": {"model": "large", "port": 1234, "key": "sensitive"},
            "teacher": {"model": "teacher", "approved": True, "port": 10100},
        }
        self.small = {
            "model": "compact",
            "port": 1234,
            "lmStudioLoadBudget": {"minFreeVRAMMiB": 6656},
        }
        self.project = {"localModels": {"small": self.small}, "allowTeacher": True}

    def test_manual_selection_suppresses_escalation(self):
        self.assertIs(select_model(self.cfg, self.project, None), self.cfg)
        with patch("runtime.preflight") as check:
            for alias in ("default", "small"):
                cfg = select_model(self.cfg, self.project, alias)
                filtered = eligible(cfg, self.project, "prompt", False, None)
                self.assertNotIn("teacher", filtered)
                self.assertFalse(filtered["allowTeacher"])
            self.assertEqual(check.call_count, 2)
        self.assertTrue(self.cfg["allowTeacher"])
        with self.assertRaisesRegex(ValueError, "unknown_model"):
            select_model(self.cfg, {}, "small")

    def test_load_is_opt_in_and_project_scoped(self):
        with patch("runtime.request") as send:
            with self.assertRaisesRegex(ValueError, "model_load_disabled"):
                load_model(self.cfg, self.project, "small")
            self.project["allowModelLoad"] = True
            for alias in [None, "teacher", "unlisted", {"port": 1234}]:
                with self.assertRaisesRegex(ValueError, "unknown_model"):
                    load_model(self.cfg, self.project, alias)
            self.project["enabled"] = False
            with self.assertRaisesRegex(ValueError, "project_disabled"):
                load_model(self.cfg, self.project, "small")
            send.assert_not_called()

    def test_explicit_load_requires_confirmed_residency(self):
        self.project["allowModelLoad"] = True
        idle = {"models": [{"key": "compact", "type": "llm", "loaded_instances": []}]}
        ready = {
            "models": [
                {
                    "key": "compact",
                    "type": "llm",
                    "loaded_instances": [{"id": "compact"}],
                }
            ]
        }
        available = {"data": [{"id": "compact"}]}
        self.small["context"] = 6144
        with (
            patch("runtime.subprocess.check_output", return_value=b"9000"),
            patch(
                "runtime.request",
                side_effect=[
                    idle,
                    {},
                    ready,
                    available,
                    ready,
                    available,
                    idle,
                    {},
                    idle,
                ],
            ) as send,
        ):
            for _ in range(2):
                result = load_model(self.cfg, self.project, "small")
                self.assertTrue(result["loaded"])
            payloads = [
                call.args
                for call in send.call_args_list
                if call.args[1].endswith("/load")
            ]
            self.assertEqual(
                payloads,
                [
                    (
                        1234,
                        "/api/v1/models/load",
                        {"model": "compact", "context_length": 6144},
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "model_not_loaded"):
                load_model(self.cfg, self.project, "small")

    def test_blocked_load_sends_no_post(self):
        self.project["allowModelLoad"] = True
        with (
            patch("runtime.subprocess.check_output", return_value=b"1000"),
            patch("runtime.request", return_value={"models": []}) as send,
        ):
            with self.assertRaisesRegex(ValueError, "gpu_budget"):
                load_model(self.cfg, self.project, "small")
            self.assertEqual(send.call_count, 1)
            self.assertEqual(send.call_args.args[1], "/api/v1/models")

    def test_selection_rechecks_volatile_memory(self):
        inventory = {"models": [{"loaded_instances": []}]}
        models = {"data": [{"id": "large"}, {"id": "compact"}]}
        with (
            patch(
                "runtime.request", side_effect=[models, inventory, models, inventory]
            ),
            patch("runtime.subprocess.check_output", side_effect=[b"8000", b"500"]),
        ):
            options = model_options(self.cfg, self.project)
            self.assertTrue(all(o["available"] for o in options))
            self.assertNotIn("sensitive", str(options))
            with self.assertRaisesRegex(ValueError, "gpu_budget"):
                eligible(
                    select_model(self.cfg, self.project, "small"),
                    self.project,
                    "prompt",
                    False,
                    None,
                )

    def test_resident_model_uses_loaded_context(self):
        inventory = {
            "models": [
                {
                    "loaded_instances": [
                        {"id": "compact", "config": {"context_length": 4096}}
                    ]
                }
            ]
        }
        cfg = select_model(self.cfg, self.project, "small")
        with (
            patch(
                "runtime.request",
                side_effect=[inventory, {"data": [{"id": "compact"}]}, inventory],
            ),
            patch("runtime.subprocess.check_output") as smi,
        ):
            self.assertEqual(
                eligible(cfg, self.project, "ok", False, None)["local"]["model"],
                "compact",
            )
            with self.assertRaises(ValueError):
                eligible(cfg, self.project, "x" * 5000, False, None)
            smi.assert_not_called()

    def test_unavailable_option_does_not_hide_smaller_one(self):
        self.cfg["local"]["enabled"] = False
        with (
            patch(
                "runtime.request",
                side_effect=[{"models": []}, {"data": [{"id": "compact"}]}],
            ),
            patch("runtime.subprocess.check_output", return_value=b"7000"),
        ):
            rows = model_options(self.cfg, self.project)
            self.assertEqual(rows[0]["reason"], "model_disabled")
            self.assertTrue(rows[1]["available"])
