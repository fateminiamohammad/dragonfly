"""Deterministic multiple choice benchmark. Never execute generated expressions."""

import json
import random
import time
from contextlib import nullcontext
from math import comb

from gemma_choices import LETTERS, SYSTEM
from gemma_tasks import MATH, training
from gemma_trial import batches, prompt
from runtime import require
from worker import digest


def choice(rng, q, value, position):
    options = set()
    while len(options) < 3:
        options.add(value + rng.choice([-5, -3, -2, -1, 1, 2, 3, 5]))
    answers = sorted(options)
    rng.shuffle(answers)
    answers.insert(position, value)
    text = (
        q
        + "\n"
        + "\n".join(
            f"{letter}. {v}" for letter, v in zip(LETTERS, answers, strict=True)
        )
    )
    return text, LETTERS[position]


def lessons():
    rows = training()
    rng = random.Random(812)
    for i in range(30):
        a, b, c = i + 5, rng.randrange(2, 10), rng.randrange(1, 8)
        for j, (q, n) in enumerate(
            [
                (f"What does Python print? print(({a} + {c}) * {b})", (a + c) * b),
                (f"What does Python print? print(len([0] * {a}) + {b})", a + b),
                (f"What does Python print? print(max({a}, {b}) - {c})", max(a, b) - c),
                (
                    f"Find the perimeter of a rectangle measuring {a} by {b}.",
                    2 * (a + b),
                ),
                (
                    f"If {b} identical tickets cost {a * b}, what do {c} tickets cost?",
                    a * c,
                ),
                (f"What integer lies halfway between {a} and {a + 2 * b}?", a + b),
            ]
        ):
            rows.append((SYSTEM, *choice(rng, q, n, (i + j) % 4)))
        rows.extend(
            [
                (
                    MATH,
                    f"Find the sum of consecutive integers from {a} through {a + 2 * b}.",
                    f"Count = {2 * b + 1}\nMean = {a + b}\nFinal = {(2 * b + 1) * (a + b)}",
                ),
                (
                    MATH,
                    f"A square has area {a * a}. Find its perimeter.",
                    f"Side = {a}\nPerimeter = 4 * {a}\nFinal = {4 * a}",
                ),
            ]
        )
    return rows


def suite():
    rng = random.Random(1206)
    cases = []
    for i in range(25):
        a, b, c = i + 11, rng.randrange(3, 9), rng.randrange(2, 7)
        xs = list(range(a))
        code = [
            (f"sum(range({a}, {a + 2 * b}, 2))", b * (a + b - 1)),
            (f"len(list(range({a}))[1::{b}])", len(xs[1::b])),
            (f"sum(x % {b} == 0 for x in range({a}))", (a - 1) // b + 1),
            (f"({a} >> 1) + ({b} << 2)", a // 2 + b * 4),
            (f"len(set(range({a})) & set(range({b}, {a + 1})))", a - b),
            (
                f"sum(map(int, str({a * b * 100 + a})))",
                sum(map(int, str(a * b * 100 + a))),
            ),
            (f"list(range({a}))[-{b}]", a - b),
            (f"sum(divmod({a}, {b}))", a // b + a % b),
        ]
        items = [
            ("Python", "What is the value of this Python expression?\n" + s, v)
            for s, v in code
        ]
        items.extend(
            ("Math", q, v)
            for q, v in [
                (f"Solve {b}(x - {c}) = {a * b}.", a + c),
                (
                    f"What is the area of a triangle with base {2 * a} and height {b}?",
                    a * b,
                ),
                (f"Find the remainder of {a} squared divided by {b}.", a * a % b),
                (f"Evaluate the integral of 2x from {b} to {a}.", a * a - b * b),
                (f"How many pairs can be formed from {a} distinct people?", comb(a, 2)),
                (f"Find the volume of a box with edges {a}, {b}, {c}.", a * b * c),
            ]
        )
        items.extend(
            ("Reasoning", q, v)
            for q, v in [
                (
                    f"Alex is {a} years old. Ben is {b} years younger. How old will Ben be in {c} years?",
                    a - b + c,
                ),
                (
                    f"A queue has {a} people. J is number {b} from the front. What number is J from the back?",
                    a - b + 1,
                ),
                (
                    f"A clock shows {a % 24}:00. After {a + 24} hours what is the hour on a 24-hour clock?",
                    2 * a % 24,
                ),
                (
                    f"Each crate holds {b} bottles. What is the fewest crates needed for {a} bottles?",
                    (a + b - 1) // b,
                ),
                (
                    f"An elevator starts on floor {a}, goes down {b} floors twice and up {c}. Include floor zero. Where does it stop?",
                    a - 2 * b + c,
                ),
                (
                    f"A bus departs every {b} minutes starting at minute zero. How many departures occur through minute {a}, inclusive?",
                    a // b + 1,
                ),
            ]
        )
        for j, (category, q, n) in enumerate(items):
            text, answer = choice(rng, q, n, (i + j) % 4)
            cases.append({"category": category, "question": text, "answer": answer})
    rng.shuffle(cases)
    require(len({r["question"] for r in cases}) == 500, "duplicate_cases")
    require(
        not {q for _, q, _ in lessons()}.intersection(r["question"] for r in cases),
        "overlap",
    )
    return cases


def run_suite(tok, model, out, old, new):
    import torch

    cases = suite()
    report = {
        "suite": digest(json.dumps(cases, sort_keys=True)),
        "cases": cases,
        "runs": [],
        "adapters": [m["adapterSHA256"] for m in (old, new)],
    }
    letters = [tok.encode(x, add_special_tokens=False) for x in LETTERS]
    require(all(len(x) == 1 for x in letters), "letter_tokens")
    for name in ["base", "default", "round2"]:
        if name != "base":
            model.set_adapter(name)
        model.eval()
        answers = []
        torch.cuda.synchronize()
        start = time.monotonic()
        with (
            torch.inference_mode(),
            model.disable_adapter() if name == "base" else nullcontext(),
        ):
            for batch in batches(cases, 12):
                inputs = tok(
                    [prompt(tok, SYSTEM, r["question"]) for r in batch],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to("cuda")
                scores = model(**inputs, use_cache=False, logits_to_keep=1).logits[
                    :, -1, [x[0] for x in letters]
                ]
                require(torch.isfinite(scores).all().item(), "invalid_scores")
                answers.extend(LETTERS[i] for i in scores.argmax(-1).tolist())
        report["runs"].append(
            {
                "model": name,
                "seconds": round(time.monotonic() - start, 3),
                "answers": answers,
            }
        )
        print(
            name,
            sum(a == r["answer"] for r, a in zip(cases, answers, strict=True)),
            flush=True,
        )
    path = out / "benchmark.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report), encoding="utf8")
    temp.replace(path)
