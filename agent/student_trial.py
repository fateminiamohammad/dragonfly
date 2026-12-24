"""Reproducible local CPU LoRA trial on original toy arithmetic repairs. No deployment."""

import argparse
import contextlib
import gc
import hashlib
import json
import time
from pathlib import Path

from holdout import PATH
from learning import train
from runtime import require, sandbox
from worker import digest, patch

REV = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
FIXTURES = [
    ("subtract", "Subtract b from a.", "a+b", "a-b", [(7, 2, 5), (0, -3, 3)]),
    (
        "divide",
        "Return the floor quotient of a and b.",
        "a*b",
        "a//b",
        [(9, 2, 4), (-1, 2, -1)],
    ),
    (
        "multiply",
        "Return the product of a and b.",
        "a-b",
        "a*b",
        [(2, 5, 10), (-1, 4, -4)],
    ),
    ("power", "Raise a to the power b.", "a*b", "a**b", [(3, 2, 9), (5, 0, 1)]),
]


def prepare(root, base, image):
    items = []
    for name, task, old, new, tests in FIXTURES:
        source = f"def {name}(a,b): return {old}\n"
        answer = {"plan": task, "old": old, "new": new}
        updated, diff = patch("solution.py", source, answer)
        cases = [
            {"function": name, "args": [a, b], "expected": expected}
            for a, b, expected in tests
        ]
        baseline = sandbox(image, source, cases)
        checks = [sandbox(image, updated, cases) for _ in range(2)]
        require(not baseline and all(checks), "fixture_failed")
        row = {
            "scope": "synthetic",
            "repository": "trial-arithmetic",
            "file": "solution.py",
            "source": source,
            "instruction": task,
            "answer": answer,
            "consent": True,
            "digest": digest(diff),
            "checks": checks,
            "baseline": baseline,
        }
        path = root / (name + ".json")
        path.write_text(json.dumps(row))
        items.append(
            {
                "path": str(path.resolve()),
                "sha256": digest(path.read_text()),
                "reviewed": True,
                "family": "arithmetic",
            }
        )
    manifest = {
        "checkpoint": str(base.resolve()),
        "baseConfigSHA256": digest((base / "config.json").read_text(encoding="utf8")),
        "revision": REV,
        "device": "cpu",
        "minFreeBytes": 6000000000,
        "seed": 42,
        "minimum": 4,
        "licenseApproved": True,
        "accumulation": 2,
        "heldOutScopes": ["reserved"],
        "heldOutFamilies": ["duration", "text", "collections"],
        "revoked": [],
        "approved": items,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def evaluate(base, adapter, image):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, use_safetensors=True, dtype=torch.float32
    )
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True).eval()
    suite = json.loads(PATH.read_text())
    rows = []
    for mode in ("base", "adapter"):
        with (
            torch.inference_mode(),
            model.disable_adapter() if mode == "base" else contextlib.nullcontext(),
        ):
            for case in suite["cases"]:
                task = json.dumps(
                    {
                        "instruction": case["instruction"],
                        "source": case["source"],
                        "preferences": [],
                    }
                )
                messages = [
                    {
                        "role": "system",
                        "content": 'Fix the given Python function. Output exactly one JSON object {"plan":"short explanation","old":"exact substring from source","new":"replacement"} and nothing else.',
                    },
                    {"role": "user", "content": task},
                ]
                text = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tok(text, return_tensors="pt", add_special_tokens=False)
                start = time.monotonic()
                ids = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
                raw = tok.decode(
                    ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
                ).strip()
                row = {"mode": mode, "case": case["id"], "passed": False}
                try:
                    updated, _ = patch("solution.py", case["source"], json.loads(raw))
                except (ValueError, TypeError, KeyError):
                    row["error"] = "invalid_edit"
                else:
                    row["passed"] = sandbox(image, updated, case["tests"])
                row["seconds"] = round(time.monotonic() - start, 3)
                print(json.dumps(row), flush=True)
                rows.append(row)
    return {
        "revision": REV,
        "image": image,
        "suite": digest(json.dumps(suite, sort_keys=True)),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image")
    parser.add_argument("out", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    with (args.checkpoint / "model.safetensors").open("rb") as weights:
        require(
            hashlib.file_digest(weights, "sha256").hexdigest()
            == "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44",
            "unexpected_checkpoint",
        )
    root = args.out
    adapter = root / "candidate"
    if not args.evaluate_only:
        root.mkdir(exist_ok=False)
        manifest = prepare(root, args.checkpoint, args.image)
        train(manifest, adapter)
        gc.collect()
    result = evaluate(args.checkpoint, adapter, args.image)
    with (root / "report.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
