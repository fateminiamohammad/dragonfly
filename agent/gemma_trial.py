"""Offline, synthetic-only Gemma QLoRA experiment. Never updates a service."""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
import time
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path

from fetch_gemma import REVISION, SHA, WEIGHTS
from gemma_tasks import CODE, EDIT, MATH, evaluation, training, verify
from learning import training_lock
from runtime import require, sandbox
from worker import digest, patch

SEED = 42
CONFIG = {
    "rank": 16,
    "alpha": 32,
    "targets": ["q_proj", "v_proj"],
    "dropout": 0.05,
    "batchSize": 2,
    "accumulation": 2,
    "learningRate": 0.00008,
    "format": "nf4",
    "epochs": 1,
}
ADAPTER = "adapter_model.safetensors"
META = "candidate.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_base(base):
    require(sha(base / WEIGHTS) == SHA, "unexpected_checkpoint")
    for name, checksum in {
        "config.json": "478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9",
        "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
        "tokenizer_config.json": "a62f4e85a47c0c136edaaa3a4f591fd6783717299a9def47e5ad03a49f6a5eb9",
        "chat_template.jinja": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
        "generation_config.json": "a8349d9bd64cc5841297fcb5002f0fdc4749c473c8f1b10ea337f9ce4ee7014e",
    }.items():
        require(sha(base / name) == checksum.lower(), "unexpected_" + name)


def prompt(tok, system, question):
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode(tok, row):
    system, question, answer = row
    prefix = tok.encode(prompt(tok, system, question), add_special_tokens=False)
    target = tok.encode(answer, add_special_tokens=False) + [
        tok.convert_tokens_to_ids("<turn|>")
    ]
    require(len(prefix) + len(target) <= 512, "example_too_long")
    return prefix + target, [-100] * len(prefix) + target


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def padded(rows, pad):
    width = max(len(ids) for ids, _ in rows)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for ids, labels in rows:
        n = width - len(ids)
        batch["input_ids"].append(ids + [pad] * n)
        batch["attention_mask"].append([1] * len(ids) + [0] * n)
        batch["labels"].append(labels + [-100] * n)
    return batch


def load_base(base):
    import psutil
    import torch
    from transformers import (
        AutoTokenizer,
        BitsAndBytesConfig,
        Gemma4UnifiedForConditionalGeneration,
    )

    free = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            timeout=10,
        )
    )
    require(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported() and free >= 16500,
        "gpu_budget",
    )
    require(psutil.virtual_memory().available >= 8 * 1024**3, "ram_budget")
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(
        base, local_files_only=True, padding_side="left"
    )
    require(tok.convert_tokens_to_ids("<turn|>") == 106, "unexpected_template")
    print("Loading frozen NF4 checkpoint", flush=True)
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        device_map={"": 0},
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )
    model.requires_grad_(False)
    return tok, model


def fit(tok, base, rows):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    model = get_peft_model(
        base,
        LoraConfig(
            r=CONFIG["rank"],
            lora_alpha=CONFIG["alpha"],
            lora_dropout=CONFIG["dropout"],
            target_modules=CONFIG["targets"],
            task_type="CAUSAL_LM",
        ),
    )
    model.train()
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    require(trainable and all(".lora_" in n for n in trainable), "base_unfrozen")
    count = sum(p.numel() for p in trainable.values())
    print("Training", count, "parameters", flush=True)
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=CONFIG["learningRate"])
    samples = sorted((encode(tok, r) for r in rows), key=lambda r: len(r[0]))
    micro = list(batches(samples, CONFIG["batchSize"]))
    random.Random(SEED).shuffle(micro)
    groups = list(batches(micro, CONFIG["accumulation"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, min(3, len(groups) // 4), len(groups)
    )
    losses = []
    start = time.monotonic()
    for i, group in enumerate(groups, 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for batch in group:
            inputs = {
                k: torch.tensor(v, device="cuda")
                for k, v in padded(batch, tok.pad_token_id).items()
            }
            loss = model(**inputs, use_cache=False).loss / len(group)
            require(torch.isfinite(loss).item(), "invalid_loss")
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(
            list(trainable.values()), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        losses.append(total)
        print(
            f"Step {i}/{len(groups)} loss {total:.4f} elapsed {time.monotonic() - start:.1f}s",
            flush=True,
        )
    optimizer.zero_grad(set_to_none=True)
    # LoRA B matrices are zero at initialization. Verify a genuine parameter update.
    norms = torch.stack(
        [p.detach().float().norm() for n, p in trainable.items() if ".lora_B." in n]
    )
    require(torch.isfinite(norms).all().item() and norms.min().item() > 0, "no_update")
    return model, {
        "trainableParameters": count,
        "losses": losses,
        "updatedMatrices": len(norms),
        "peakBytes": torch.cuda.max_memory_allocated(),
        "trainingSeconds": round(time.monotonic() - start, 2),
    }


def save(model, adapter, info):
    with tempfile.TemporaryDirectory(dir=adapter.parent) as tmp:
        stage = Path(tmp) / "adapter"
        model.save_pretrained(
            stage, safe_serialization=True, save_embedding_layers=False
        )
        info.update(
            adapterSHA256=sha(stage / ADAPTER),
            adapterConfigSHA256=sha(stage / "adapter_config.json"),
            revision=REVISION,
            baseSHA256=SHA,
            seed=SEED,
            configuration=CONFIG,
            state="candidate",
        )
        (stage / META).write_text(json.dumps(info, indent=2))
        stage.rename(adapter)


def check_adapter(adapter):
    meta = json.loads((adapter / META).read_text())
    require(
        meta["revision"] == REVISION
        and meta["baseSHA256"] == SHA
        and meta["adapterSHA256"] == sha(adapter / ADAPTER)
        and meta["adapterConfigSHA256"] == sha(adapter / "adapter_config.json"),
        "adapter_mismatch",
    )
    return meta


def generate(tok, model, system, questions, limit):
    import torch

    contexts = [prompt(tok, system, q) for q in questions]
    inputs = tok(
        contexts, padding=True, return_tensors="pt", add_special_tokens=False
    ).to("cuda")
    width = inputs.input_ids.shape[1]
    require(width <= 2048, "prompt_too_long")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=limit,
            do_sample=False,
            top_p=1.0,
            top_k=None,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=[1, 106, 50],
        )
    return [
        tok.decode(tokens[width:], skip_special_tokens=True).strip()
        for tokens in output
    ]


def score(image, system, raw, expected):
    if system == MATH:
        finals = re.findall(r"(?im)^Final[ \t]*=[ \t]*(.*)$", raw)
        if finals:
            if len(finals) != 1 or not raw.endswith(finals[0]):
                return "invalid_format"
            raw = finals[0].strip()
        if not re.fullmatch(r"-?\d{1,32}(?:/[1-9]\d{0,31}|\.\d{1,32})?", raw):
            return "invalid_format"
        return "pass" if Fraction(raw) == Fraction(expected) else "wrong_number"
    if system == EDIT:
        try:
            answer = json.loads(raw)
            require(
                isinstance(answer, dict)
                and set(answer) == {"plan", "old", "new"}
                and all(isinstance(v, str) and v.strip() for v in answer.values()),
                "bad_edit",
            )
            source, _ = patch("solution.py", expected["source"], answer)
        except (ValueError, KeyError, TypeError, RecursionError):
            return "invalid_edit"
    else:
        fenced = re.fullmatch(
            r"\x60{3}(?:python|py)?\s*\n(.*?)\n\x60{3}", raw, re.DOTALL
        )
        source = fenced.group(1) if fenced else raw
    if not source:
        return "empty"
    return "pass" if sandbox(image, source, expected["tests"]) else "failed_tests"


def evaluate(tok, model, image, mode, cases):
    rows = []
    model.eval()
    for system, task, limit in [
        (EDIT, "repair", 160),
        (CODE, "code", 160),
        (MATH, "math", 160),
    ]:
        group = [case for case in cases if case[1] == system]
        for batch in batches(group, 5):
            started = time.monotonic()
            answers = generate(tok, model, system, [q for _, _, q, _ in batch], limit)
            for (name, _, _, expected), raw in zip(batch, answers, strict=True):
                outcome = score(image, system, raw, expected)
                rows.append(
                    {
                        "case": name,
                        "task": task,
                        "passed": outcome == "pass",
                        "outcome": outcome,
                    }
                )
            print(
                mode,
                task,
                sum(r["passed"] for r in rows[-len(batch) :]),
                "/",
                len(batch),
                "in",
                round(time.monotonic() - started, 1),
                "s",
                flush=True,
            )
    return rows


def interactive(tok, model):
    print("Choose /math or /code and /base or /adapter. Enter /quit to exit.")
    print("Each prompt stands alone. Generated code is displayed only.")
    task = "code"
    active = "adapter"
    while True:
        try:
            line = input(f"{task} [{active}] > ").strip()
        except EOFError:
            return
        if line == "/quit":
            return
        if line in ("/math", "/code"):
            task = line[1:]
        elif line in ("/base", "/adapter"):
            active = line[1:]
        elif line:
            if len(line) > 8192:
                print("Please shorten your prompt.")
                continue
            with model.disable_adapter() if active == "base" else nullcontext():
                system = CODE if task == "code" else MATH
                try:
                    print(generate(tok, model, system, [line], 512)[0])
                except ValueError as error:
                    if str(error) != "prompt_too_long":
                        raise
                    print("Please shorten your prompt.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--image", default=os.environ.get("DF_IMAGE"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-only", action="store_true")
    mode.add_argument(
        "--interactive",
        action="store_true",
        help="Try both models on independent prompts",
    )
    mode.add_argument(
        "--ask", choices=["code", "math"], help="Read one prompt from stdin"
    )
    args = p.parse_args()
    base = args.base.resolve(strict=True)
    root = args.out.resolve()
    require(
        not root.is_relative_to(Path(__file__).resolve().parents[1])
        and not root.is_relative_to(base),
        "external_output_required",
    )
    adapter = root / "adapter"
    infer = args.interactive or args.ask
    train = not (args.evaluate_only or infer)
    if train:
        require(not root.exists(), "output_exists")
    else:
        meta = check_adapter(adapter)
    if not infer:
        require(args.image, "missing_pinned_image")
        cases = evaluation()
        dataset_sha = verify(args.image)
    print("Checking pinned checkpoint", flush=True)
    check_base(base)
    with training_lock():
        tok, base_model = load_base(base)
        if train:
            rows = training()
            model, info = fit(tok, base_model, rows)
            info.update(
                base=str(base),
                datasetSHA256=dataset_sha,
                examples=[digest(json.dumps(r)) for r in rows],
                image=args.image,
            )
            root.mkdir(exist_ok=False)
            save(model, adapter, info)
            meta = check_adapter(adapter)
            print("Saved", adapter, flush=True)
            # Score the serialized artifact.
            base_model = model.unload()
            del model
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            base_model, adapter, local_files_only=True
        ).eval()
        if args.interactive:
            return interactive(tok, model)
        if args.ask:
            import sys

            question = sys.stdin.read(8193).strip()
            require(0 < len(question) <= 8192, "invalid_prompt")
            print(
                generate(
                    tok, model, CODE if args.ask == "code" else MATH, [question], 512
                )[0]
            )
            return
        if meta["datasetSHA256"] != dataset_sha:
            from gemma_benchmark import lessons

            require(
                args.evaluate_only
                and meta["datasetSHA256"]
                == digest(json.dumps(lessons(), sort_keys=True)),
                "dataset_mismatch",
            )
        with model.disable_adapter():
            baseline = evaluate(tok, model, args.image, "base", cases)
        result = evaluate(tok, model, args.image, "adapter", cases)
        report = {
            "revision": REVISION,
            "baseSHA256": SHA,
            "datasetSHA256": meta["datasetSHA256"],
            "decoding": {"sampling": False, "maxNewTokens": 160, "thinking": False},
            "image": args.image,
            "adapterSHA256": meta["adapterSHA256"],
            "suite": digest(json.dumps(cases, sort_keys=True)),
            "base": baseline,
            "adapter": result,
        }
        name = (
            "report.json"
            if not args.evaluate_only
            else f"recheck-{time.time_ns()}.json"
        )
        with (root / name).open("x") as f:
            json.dump(report, f, indent=2)
        print("Report", root / name)


if __name__ == "__main__":
    main()
