import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from distill import enqueue, generate
from holdout import CASES
from learning import dataset, export_coding
from runtime import eligible
from teacher_check import REV, identify, ready


class Policy(unittest.TestCase):
    def setUp(self):
        self.policy = {
            "image": "fixture",
            "core": 1,
            "local": {"model": "small", "port": 2},
            "teacher": {
                "approved": True,
                "model": "large",
                "port": 3,
                "revision": "r",
                "trainingAllowed": True,
            },
            "allowTeacher": True,
            "heldOutRepositories": ["reserved"],
            "heldOutFamilies": ["time"],
            "heldOutScopes": ["private"],
            "trainingRepositories": ["demo"],
            "revoked": [],
        }
        self.task = {
            "repository": "demo",
            "family": "numbers",
            "scope": "sample",
            "instruction": "Return the sum",
            "source": "def add(a,b): return a-b\n",
            "tests": [],
            "reuseAllowed": True,
        }
        self.answer = {
            "plan": "use plus",
            "old": "a-b",
            "new": "a+b",
            "hidden": "discard",
        }

    def test_eligibility(self):
        with patch(
            "runtime.request", return_value={"data": [{"id": "small"}]}
        ) as health:
            self.assertFalse(
                eligible(self.policy, {}, "ok", False, None)["allowTeacher"]
            )
            self.assertEqual(health.call_count, 1)
            self.assertFalse(
                eligible(self.policy, {"allowTeacher": True}, "ok", False, None)[
                    "allowTeacher"
                ]
            )
            with self.assertRaisesRegex(ValueError, "no_eligible_provider"):
                eligible(self.policy, {"maxSeconds": 1}, "ok", False, None)
            self.policy["local"]["context"] = 2048
            with self.assertRaisesRegex(ValueError, "no_eligible_provider"):
                eligible(self.policy, {}, "message", False, None)
            self.policy["local"].update(context=5000, structured=False)
            with self.assertRaisesRegex(ValueError, "no_eligible_provider"):
                eligible(self.policy, {}, "message", False, None)

    def test_cold_teacher_budget(self):
        self.policy["teacher"]["minFreeVRAMMiB"] = 18000
        with (
            patch("runtime.request", return_value={"data": [{"id": "small"}]}),
            patch("subprocess.check_output", return_value=b"1200"),
        ):
            filtered = eligible(self.policy, {"allowTeacher": True}, "ok", False, None)
            self.assertEqual(filtered["unavailable"]["teacher"], "gpu_budget")
            self.assertFalse(filtered["allowTeacher"])

    def test_restricted_inputs_never_leave(self):
        with patch("distill.complete") as send, patch("distill.sandbox") as run:
            for override in [
                {"reuseAllowed": False},
                {"repository": "private"},
                {"scope": "private"},
                {"instruction": "token=secret"},
                {"source": CASES[0]["source"]},
                {"family": "duration"},
            ]:
                with self.assertRaises(ValueError):
                    generate(self.policy, {**self.task, **override})
            send.assert_not_called()
            run.assert_not_called()

    def test_review_queue(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("distill.complete", return_value=(self.answer, {})),
            patch(
                "distill.sandbox",
                side_effect=[False, True, False, False, True, True, False, True, True],
            ),
        ):
            folder = Path(tmp)
            result = enqueue(self.policy, [self.task] * 3, folder)
            self.assertEqual(result[0]["skipped"], "verification_failed")
            self.assertEqual(result[2]["skipped"], "duplicate")
            item = result[1]
            self.assertNotIn(
                "hidden", json.loads(Path(item["path"]).read_text())["answer"]
            )
            manifest = {**self.policy, "minimum": 1, "approved": [item]}
            with self.assertRaises(ValueError):
                dataset(manifest)
            item["reviewed"] = True
            self.assertEqual(len(export_coding(manifest, folder / "coding.jsonl")), 64)
            manifest["exportsEnabled"] = False
            with self.assertRaisesRegex(ValueError, "exports_paused"):
                dataset(manifest)

    def test_only_finished_teacher_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = [
                {
                    "size": 4,
                    "path": f"IQ2_XXS/DeepSeek-V4.1-Flash-1214-IQ2_XXS-{n:05d}-of-00006.gguf",
                }
                for n in range(1, 7)
            ]
            (root / "manifest.json").write_text(
                json.dumps({"items": items, "revision": REV})
            )
            self.assertFalse(ready(root))
            for item in items:
                (root / Path(item["path"]).name).write_bytes(b"GGUF")
            self.assertTrue(ready(root))
            (root / Path(items[0]["path"]).name).write_bytes(b"bad!")
            with self.assertRaisesRegex(ValueError, "invalid_gguf"):
                ready(root)
        model = {"id": "local:deepseek-v4-1-flash-1214-iq2_xxs:123"}
        self.assertEqual(identify([model]), model["id"])
        with self.assertRaisesRegex(ValueError, "model_not_indexed"):
            identify([model, model])
