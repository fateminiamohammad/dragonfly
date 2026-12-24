import ast
import io
import json
import math
import os
import re
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import fetch_gemma
import gemma_tasks as tasks
import gemma_trial as trial
from gemma_choices import rotations
from gemma_questions import questions
from holdout import key
from learning import training_lock


class GemmaTrial(unittest.TestCase):
    def test_choice_positions(self):
        cases = questions()
        self.assertEqual(len(cases), 20)
        for case in cases:
            rendered = list(rotations(case))
            self.assertEqual(len(set(rendered)), 4)
            for position in range(4):
                column = [q.splitlines()[-4 + position][3:] for q in rendered]
                self.assertEqual(set(column), set(case[3]))
                self.assertEqual(column[(-position) % 4], case[3][0])

    @unittest.skipUnless(os.environ.get("DF_IMAGE"), "requires pinned Docker image")
    def test_trace_answers(self):
        functions = []
        tests = []
        for i, (_, task, q, choices) in enumerate(questions()):
            if task == "code":
                name = f"probe_{i}"
                functions.append(q.split("\n", 1)[1].replace("probe()", name + "()"))
                tests.append(
                    {
                        "function": name,
                        "args": [],
                        "expected": ast.literal_eval(choices[0]),
                    }
                )
        self.assertEqual(len(tests), 10)
        self.assertTrue(
            tasks.sandbox(os.environ["DF_IMAGE"], "\n".join(functions), tests)
        )

    def test_transfer_checks_content_before_installing(self):
        item = {
            "rfilename": fetch_gemma.WEIGHTS,
            "size": 3,
            "lfs": {"sha256": trial.digest("abc")},
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dest = root / fetch_gemma.WEIGHTS
            for data in [b"bad", b"abc"]:
                response = io.BytesIO(data)
                response.status = 206
                response.headers = {"Content-Range": "bytes 0-2/3"}
                with patch(
                    "fetch_gemma.urllib.request.urlopen", return_value=response
                ) as get:
                    if data == b"bad":
                        with self.assertRaisesRegex(ValueError, "checksum_failed"):
                            fetch_gemma.fetch(root, item)
                        self.assertFalse(dest.exists())
                    else:
                        fetch_gemma.fetch(root, item)
                        self.assertEqual(dest.read_bytes(), data)
                    self.assertEqual(
                        get.call_args.args[0].get_header("Range"), "bytes=0-2"
                    )

    @patch("builtins.print")
    @patch(
        "builtins.input",
        side_effect=["/base", "first", "/adapter", "/math", "second", "/quit"],
    )
    @patch("gemma_trial.generate", return_value=["answer"])
    def test_interactive_toggles(self, generate, _input, _print):
        model = MagicMock()
        trial.interactive(None, model)
        model.disable_adapter.assert_called_once()
        self.assertEqual(
            [c.args[2:4] for c in generate.call_args_list],
            [(tasks.CODE, ["first"]), (tasks.MATH, ["second"])],
        )

    def test_training_excludes_evaluation(self):
        rows = tasks.training()
        self.assertEqual(len(rows), 160)
        queries = {key(q) for _, q, _ in rows}
        self.assertEqual(len(queries), len(rows))
        cases = tasks.evaluation()
        self.assertEqual(len(cases), 18)
        self.assertFalse(queries.intersection(key(q) for _, _, q, _ in cases))
        for system, q, answer in rows:
            if system == tasks.EDIT:
                self.assertTrue(
                    json.loads(q)["source"].count(json.loads(answer)["old"]) == 1
                )

    def test_numeric_labels_from_questions(self):
        # Recompute each value from the rendered problem, independently of the generator.
        def recompute(j, ns):
            if j == 0:
                b, a, total = ns
                return Fraction(total - a, b)
            if j == 1:
                a, b, c, d = ns
                return Fraction(a * d + c * b, b * d)
            if j == 2:
                a, b, c, d = ns
                return a * c - b * c + d
            if j == 3:
                price, discount = ns
                return price - Fraction(price * discount, 100)
            if j == 4:
                k, n = ns
                return math.perm(n, k) // math.factorial(k)
            if j == 5:
                n, a, step = ns
                return sum(range(a, a + step * n, step))
            if j == 6:
                b, c, a, d = ns

                def poly(x):
                    return (b * x + c) * (a * x - d)

                return (poly(1) + poly(-1) - 2 * poly(0)) // 2
            if j == 7:
                a, b = ns
                return Fraction(math.comb(b, 2), math.comb(a + b, 2))
            if j == 8:
                a, b = ns
                return 1 / (Fraction(1, a) + Fraction(1, b))
            a, power, b, x = ns

            def f(n):
                return a * n**power - b * n

            return Fraction(f(x + 1) - f(x - 1), 2) - a

        for i, (q, _, answer) in enumerate(tasks.math_rows()):
            nums = list(map(int, re.findall(r"-?\d+", q)))
            self.assertEqual(recompute(i % 10, nums), answer, q)

    def test_exact_answers(self):
        for good in ["0.5", "1/2", "4 / 8\nFinal = 1/2"]:
            self.assertEqual(trial.score(None, tasks.MATH, good, "1/2"), "pass")
        for bad in [
            "Final = 4\nFinal = 1/2",
            "1/2 and 3",
            "Final = 1/2\n0",
            "0.50001",
            "1/0",
            "NaN",
            "2**2000",
            "",
        ]:
            self.assertNotEqual(trial.score(None, tasks.MATH, bad, "1/2"), "pass")
        self.assertEqual(
            trial.score(None, tasks.MATH, "Final = 5", "1/2"), "wrong_number"
        )

    @patch("gemma_trial.sandbox", return_value=True)
    def test_generated_code_only_goes_to_sandbox(self, box):
        expected = {"source": "def f(): return 2\n", "tests": [{}]}
        self.assertEqual(trial.score("img", tasks.EDIT, "{}", expected), "invalid_edit")
        box.assert_not_called()
        raw = json.dumps({"plan": "change", "old": "2", "new": "3"})
        self.assertEqual(trial.score("img", tasks.EDIT, raw, expected), "pass")
        box.assert_called_once_with("img", "def f(): return 3\n", [{}])
        code = "\x60\x60\x60python\ndef f(): return 1\n\x60\x60\x60"
        self.assertEqual(trial.score("img", tasks.CODE, code, expected), "pass")
        box.assert_called_with("img", "def f(): return 1", [{}])

    def test_loss_masks(self):
        tok = Mock()
        tok.encode.side_effect = [[2, 5, 6], [7, 9]]
        tok.convert_tokens_to_ids.return_value = 106
        encoded = trial.encode(tok, ("sys", "ask", "answer"))
        out = trial.padded([encoded, ([2, 9], [-100, 9])], 0)
        self.assertEqual(
            out["labels"],
            [[-100, -100, -100, 7, 9, 106], [-100, 9, -100, -100, -100, -100]],
        )
        self.assertEqual(out["attention_mask"][1], [1, 1, 0, 0, 0, 0])

    def test_checksums(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / fetch_gemma.WEIGHTS).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "unexpected_checkpoint"):
                trial.check_base(root)
            (root / trial.ADAPTER).write_bytes(b"sample")
            conf = root / "adapter_config.json"
            conf.write_text("{}")
            meta = {
                "baseSHA256": fetch_gemma.SHA,
                "revision": fetch_gemma.REVISION,
                "adapterSHA256": trial.sha(root / trial.ADAPTER),
                "adapterConfigSHA256": trial.sha(conf),
            }
            (root / trial.META).write_text(json.dumps(meta))
            self.assertEqual(trial.check_adapter(root), meta)
            conf.write_text("changed")
            with self.assertRaisesRegex(ValueError, "adapter_mismatch"):
                trial.check_adapter(root)

    def test_lock(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch("learning.tempfile.gettempdir", return_value=td),
        ):
            with training_lock(), self.assertRaises(FileExistsError), training_lock():
                self.fail("second trainer acquired the lock")
            self.assertEqual(list(Path(td).iterdir()), [])

    @unittest.skipUnless(os.environ.get("DF_IMAGE"), "requires pinned Docker image")
    def test_references(self):
        self.assertEqual(len(tasks.verify(os.environ["DF_IMAGE"])), 64)
