import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from gemma_benchmark import lessons, suite
from publish_benchmark import generated, snapshot, standalone
from runtime import sandbox
from worker import digest


class BenchmarkTests(unittest.TestCase):
    def test_html_embeds_data_without_script_injection(self):
        with tempfile.TemporaryDirectory() as td:
            build = Path(td)
            (build / "assets").mkdir()
            (build / "demo.html").write_text(
                '<body><script type="module" crossorigin src="/assets/demo-123.js"></script><link rel="stylesheet" crossorigin href="/assets/demo-123.css"></body>'
            )
            (build / "assets/demo-123.js").write_text('"benchmark-data"')
            (build / "assets/demo-123.css").write_text("body{}")
            html = standalone(build, json.dumps({"q": "</script><script>alert()"}))
            self.assertNotIn('src="/assets', html)
            self.assertNotIn("<script>alert()", html)
            self.assertIn("body{}", html)

    def test_generation_settings_must_match(self):
        with self.assertRaisesRegex(ValueError, "different_settings"):
            generated({}, {"image": "a"}, {"image": "b"})

    def test_holdout(self):
        cases = suite()
        self.assertEqual(len(lessons()), 400)
        self.assertEqual(
            Counter(c["category"] for c in cases),
            {"Math": 150, "Python": 200, "Reasoning": 150},
        )
        self.assertEqual(
            Counter(c["answer"] for c in cases), dict.fromkeys("ABCD", 125)
        )
        self.assertEqual(suite(), cases)
        self.assertEqual(len({c["question"].split("\nA.")[0] for c in cases}), 500)

    def test_export(self):
        cases = suite()
        report = {
            "suite": digest(json.dumps(cases, sort_keys=True)),
            "cases": cases,
            "private": "hidden",
            "runs": [
                {"model": m, "answers": ["A"] * 500, "seconds": 3.4, "hidden": "secret"}
                for m in ["base", "default", "round2"]
            ],
        }
        self.assertNotIn("hidden", json.dumps(snapshot(report)))
        report["runs"][0]["answers"][0] = "invalid"
        with self.assertRaises(ValueError):
            snapshot(report)
        cases[0]["question"] = "replacement"
        with self.assertRaisesRegex(ValueError, "suite_mismatch"):
            snapshot(report)

    @unittest.skipUnless(os.environ.get("DF_IMAGE"), "requires Docker")
    def test_all_python_answers(self):
        cases = [c for c in suite() if c["category"] == "Python"]
        for start in range(0, len(cases), 100):
            code = []
            checks = []
            for i, c in enumerate(cases[start : start + 100]):
                lines = c["question"].splitlines()
                code.append(f"def probe{i}(): return {lines[1]}")
                checks.append(
                    {
                        "function": f"probe{i}",
                        "args": [],
                        "expected": int(lines[2 + "ABCD".index(c["answer"])][3:]),
                    }
                )
            self.assertTrue(sandbox(os.environ["DF_IMAGE"], "\n".join(code), checks))
