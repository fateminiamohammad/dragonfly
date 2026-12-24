import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from decision_path import Decisions, decision
from holdout import CASES


class DecisionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.d = Decisions(self.root)
        self.row = {
            "document": "A parcel arrived",
            "instruction": "Was it delivered?",
            "kind": "noul",
        }
        self.path = self.root / "core-reviewed.jsonl"

    def test_validation(self):
        for change in [
            {"kind": "chat"},
            {"document": ""},
            {"kind": "choice", "options": ["a", "a"]},
            {"kind": "score", "options": ["one"]},
            {"kind": "choice", "options": ["x"] * 33},
        ]:
            with self.assertRaises(ValueError):
                decision({**self.row, **change})

    def test_missing_checkpoint_never_starts_gemma(self):
        self.d.checkpoint = self.root
        with (
            patch("decision_path.subprocess.Popen") as spawn,
            self.assertRaisesRegex(ValueError, "checkpoint"),
        ):
            self.d.predict(self.row)
        spawn.assert_not_called()

    def test_review_corrects_all_label_types(self):
        for kind, expected in [("choice", "yes"), ("score", 1), ("noul", True)]:
            result = self.d.suggest(
                {**self.row, "kind": kind, "options": ["no", "yes"]},
                "joint-123",
                "sha",
                lambda prompt: "0",
            )
            approval = {"ticket": result["ticket"], "index": 1, "approved": True}
            for change in [
                {"ticket": "expired"},
                {"approved": False},
                {"index": -1},
                {"index": True},
            ]:
                with self.assertRaises(ValueError):
                    self.d.approve({**approval, **change})
            self.d.approve(approval)
            with self.assertRaises(ValueError):
                self.d.approve(approval)
            row = json.loads(self.path.read_text().splitlines()[-1])
            self.assertEqual(row["questions"]["decision"]["label"], expected)
            self.assertEqual(row["_meta"]["adapterSHA256"], "sha")
            self.assertEqual(row["_meta"]["suggestedIndex"], 0)
        self.assertEqual(len(self.path.read_text().splitlines()), 3)

    def test_no_auto_save_or_heldout(self):
        generate = Mock(return_value="1")
        with self.assertRaises(ValueError):
            self.d.suggest(
                {**self.row, "document": CASES[0]["source"]}, "a", "s", generate
            )
        generate.assert_not_called()
        for reply in ["yes", "2", "1.0"]:
            with self.assertRaises(ValueError):
                self.d.suggest(self.row, "a", "s", Mock(return_value=reply))
        self.d.suggest(self.row, "a", "s", generate)
        self.assertFalse(self.path.exists())
