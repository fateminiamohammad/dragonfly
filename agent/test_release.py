import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from release import evaluate, gate, switch


class Release(unittest.TestCase):
    def test_release(self):
        cfg = {
            "local": {"model": "a", "port": 1234},
            "candidate": {"model": "b", "port": 1234, "approved": True},
        }
        suite = {
            "cases": [{"id": "bug", "critical": True}],
            "image": "fixture",
            "maxSeconds": 15,
        }
        with patch(
            "release.run_case",
            side_effect=[
                {"passed": False, "seconds": 1},
                {"passed": True, "seconds": 1},
            ],
        ):
            report = evaluate(cfg, suite)
        gate(cfg, suite, report)
        with self.assertRaisesRegex(ValueError, "incomplete_evaluation"):
            gate(cfg, suite, {**report, "rows": report["rows"][:1]})
        with self.assertRaisesRegex(ValueError, "stale_evidence"):
            gate(
                {**cfg, "candidate": {**cfg["candidate"], "revision": "another-build"}},
                suite,
                report,
            )
        report["rows"][1]["passed"] = False
        with self.assertRaisesRegex(ValueError, "regression"):
            gate(cfg, suite, report)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("release.request", return_value={"data": [{"id": "a"}, {"id": "b"}]}),
        ):
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "approval_required"):
                switch(path, cfg, "candidate", "c")
            switch(path, cfg, "candidate", "b")
            updated = json.loads(path.read_text())
            self.assertEqual(updated["local"]["model"], "b")
            switch(path, updated, "previous", "a")
            self.assertEqual(json.loads(path.read_text())["local"]["model"], "a")
