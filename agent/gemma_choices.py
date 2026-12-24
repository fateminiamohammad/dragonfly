"""Compare answer preferences without requiring free-form output."""

import argparse
import json
from pathlib import Path

from gemma_trial import check_adapter, check_base, load_base, prompt
from learning import training_lock
from runtime import require
from worker import digest

LETTERS = "ABCD"
SYSTEM = "Select the correct answer. Respond with just its letter A, B, C, or D."


def rotations(case):
    _name, _task, question, options = case
    require(len(set(options)) == 4, "distinct_choices_required")
    # Each option appears in every position exactly once. First option is the reference.
    for i in range(4):
        ordered = options[i:] + options[:i]
        yield (
            question
            + "\n"
            + "\n".join(
                f"{letter}. {value}"
                for letter, value in zip(LETTERS, ordered, strict=True)
            )
        )


def compare(tok, model, cases):
    import torch

    letters = [tok.encode(letter, add_special_tokens=False) for letter in LETTERS]
    require(all(len(ids) == 1 for ids in letters), "single_token_choices_required")
    results = []
    with torch.inference_mode():
        for case in cases:
            name, task, _, _ = case
            inputs = tok(
                [prompt(tok, SYSTEM, q) for q in rotations(case)],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to("cuda")
            logits = (
                model(**inputs, use_cache=False, logits_to_keep=1)
                .logits[:, -1, [ids[0] for ids in letters]]
                .float()
            )
            require(torch.isfinite(logits).all().item(), "invalid_logits")
            scores = torch.stack([row.roll(i) for i, row in enumerate(logits)]).mean(0)
            correct = bool((scores[0] > scores[1:].max()).item())
            results.append({"case": name, "task": task, "passed": correct})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    adapter = args.out / "adapter"
    meta = check_adapter(adapter)
    report = args.out / "choice-report.json"
    require(not report.exists(), "report_exists")
    print("Checking checkpoint", flush=True)
    check_base(args.base)
    with training_lock():
        from gemma_questions import questions
        from peft import PeftModel

        cases = questions()
        tok, base = load_base(args.base)
        model = PeftModel.from_pretrained(base, adapter, local_files_only=True).eval()
        with model.disable_adapter():
            baseline = compare(tok, model, cases)
        print("Base", sum(x["passed"] for x in baseline), flush=True)
        candidate = compare(tok, model, cases)
        print("Adapter", sum(x["passed"] for x in candidate), flush=True)
        with report.open("x") as f:
            json.dump(
                {
                    "suite": digest(json.dumps(cases)),
                    "adapterSHA256": meta["adapterSHA256"],
                    "base": baseline,
                    "adapter": candidate,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
