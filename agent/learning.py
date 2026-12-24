"""Offline candidate training. Never changes a serving alias during training."""

import argparse
import hashlib
import json
import os
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path

from holdout import FAMILIES, reserved
from worker import clean, digest, patch, require


def approved_examples(manifest):
    seen = set()
    rows = []
    blocked = set(manifest["revoked"])
    held = set(manifest["heldOutScopes"])
    families = set(manifest["heldOutFamilies"])
    require(held and families, "empty_holdout")
    families.update(FAMILIES)
    require(manifest.get("exportsEnabled", True) is True, "exports_paused")
    for item in manifest["approved"]:
        require(
            item.get("reviewed") is True and item["family"] not in families,
            "unreviewed_or_held_out",
        )
        path = Path(item["path"])
        raw = path.read_text(encoding="utf-8-sig")
        require(
            item["sha256"]
            in (digest(raw), hashlib.sha256(path.read_bytes()).hexdigest()),
            "changed_export",
        )
        row = json.loads(raw)
        require(
            row["consent"] is True
            and row["scope"] not in held
            and row["digest"] not in blocked
            and row.get("repository") not in manifest.get("heldOutRepositories", [])
            and row.get("checks") == [True, True]
            and row.get("baseline") is False,
            "ineligible",
        )
        require(row.get("family", item["family"]) == item["family"], "changed_family")
        clean(row["answer"]["plan"])
        updated, diff = patch(row["file"], clean(row["source"]), row["answer"])
        require(not reserved(row["instruction"], row["source"], updated), "held_out")
        require(digest(diff) == row["digest"], "changed_diff")
        identity = digest(json.dumps([row["source"], updated]))
        if identity in seen:
            continue
        seen.add(identity)
        rows.append((row, item))
    require(len(rows) >= max(1, manifest["minimum"]), "insufficient_examples")
    return rows


def dataset(manifest):
    rows = []
    for row, _ in approved_examples(manifest):
        prompt = json.dumps(
            {
                "instruction": clean(row["instruction"]),
                "source": row["source"],
                "preferences": [],
            }
        )
        rows.append((prompt, json.dumps(row["answer"]), row["digest"]))
    return rows


def write_version(records, out):
    raw = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    with out.open("x", encoding="utf8", newline="\n") as f:
        f.write(raw)
    return digest(raw)


def export_coding(manifest, out):
    return write_version(
        [
            {"input": json.loads(prompt), "answer": json.loads(answer), "digest": key}
            for prompt, answer, key in dataset(manifest)
        ],
        out,
    )


def export_core(manifest, out):
    records = []
    for row, item in approved_examples(manifest):
        label = item.get("intent")
        if item.get("intentReviewed") is not True:
            continue
        criteria = dict.fromkeys(["edit", "debug", "explain", "unclear"])
        require(label in criteria, "invalid_label")
        records.append(
            {
                "state": row["instruction"],
                "questions": {
                    "intent": {
                        "type": "choice",
                        "instructions": "Classify the programming request",
                        "criteria": criteria,
                        "label": label,
                    }
                },
                "_meta": {"source": "agent-human-review", "id": row["digest"]},
            }
        )
    require(records, "no_reviewed_labels")
    return write_version(records, out)


def affected(manifest, root):
    blocked = set(manifest["revoked"])
    return [
        str(path.parent)
        for path in root.rglob("candidate.json")
        if blocked.intersection(json.loads(path.read_text())["examples"])
    ]


@contextmanager
def training_lock():
    lock = Path(tempfile.gettempdir()) / "dragonfly-agent-gpu.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()


def train(manifest, out):
    with training_lock():
        require(not out.exists(), "output_exists")
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            staged = Path(tmp) / "adapter"
            _train(manifest, staged)
            staged.rename(out)


def _train(manifest, out):
    rows = dataset(manifest)
    require(manifest.get("licenseApproved") is True, "license_review_required")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    device = manifest.get("device", "cuda")
    require(device in ("cpu", "cuda"), "unsupported_device")
    if device == "cuda":
        require(
            torch.cuda.is_available()
            and torch.cuda.mem_get_info()[0] >= manifest["minFreeBytes"],
            "gpu_budget",
        )
        torch.cuda.reset_peak_memory_stats()
    else:
        import psutil

        require(
            psutil.virtual_memory().available >= manifest["minFreeBytes"], "ram_budget"
        )
        torch.set_num_threads(min(6, torch.get_num_threads()))

    base = Path(manifest["checkpoint"]).resolve(strict=True)
    require(base.is_dir(), "missing_checkpoint")
    require(
        digest((base / "config.json").read_text(encoding="utf8"))
        == manifest["baseConfigSHA256"],
        "incompatible_base",
    )
    seed = manifest["seed"]
    torch.manual_seed(seed)
    random.Random(seed).shuffle(rows)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        device_map={"": 0 if device == "cuda" else "cpu"},
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if device == "cuda"
        else None,
    )
    model = get_peft_model(
        prepare_model_for_kbit_training(model) if device == "cuda" else model,
        LoraConfig(
            r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
    )
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4
    )
    losses = []
    accumulation = manifest.get("accumulation", 1)
    require(
        isinstance(accumulation, int) and 1 <= accumulation <= 64,
        "invalid_accumulation",
    )
    for i, (prompt, answer, _) in enumerate(rows):
        context = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix = tok.encode(context, add_special_tokens=False)
        target = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
        require(len(prefix + target) <= 2048, "example_too_long")
        if i % accumulation == 0:
            group_size = min(accumulation, len(rows) - i)
            optimizer.zero_grad()
        loss = model(
            input_ids=torch.tensor([prefix + target], device=device),
            labels=torch.tensor([[-100] * len(prefix) + target], device=device),
        ).loss
        require(torch.isfinite(loss).item(), "invalid_loss")
        (loss / group_size).backward()
        if (i + 1) % accumulation == 0 or i + 1 == len(rows):
            optimizer.step()
        losses.append(loss.item())
    out.mkdir(exist_ok=False)
    model.save_pretrained(out, safe_serialization=True)
    with (out / "adapter_model.safetensors").open("rb") as artifact:
        checksum = hashlib.file_digest(artifact, "sha256").hexdigest()
    info = {
        "adapterSHA256": checksum,
        "manifestSHA256": digest(json.dumps(manifest, sort_keys=True)),
        "configuration": {
            "rank": 16,
            "batchSize": 1,
            "accumulation": accumulation,
            "alpha": 32,
            "format": "nf4" if device == "cuda" else "fp32",
            "learningRate": 1e-4,
            "maxLength": 2048,
        },
        "base": str(base),
        "baseConfigSHA256": manifest["baseConfigSHA256"],
        "revision": manifest["revision"],
        "seed": seed,
        "examples": [r[2] for r in rows],
        "losses": losses,
        "peakBytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "state": "candidate",
    }
    (out / "candidate.json").write_text(json.dumps(info, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", type=Path)
    mode.add_argument("--audit", type=Path)
    mode.add_argument("--core-labels", type=Path)
    mode.add_argument("--coding", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if args.audit:
        require(args.audit.is_dir(), "invalid_registry")
        print(json.dumps({"withdraw": affected(manifest, args.audit)}))
        return
    if args.core_labels:
        print(export_core(manifest, args.core_labels))
        return
    if args.coding:
        print(export_coding(manifest, args.coding))
        return
    if not args.train:
        print(json.dumps({"eligible": len(dataset(manifest))}))
        return
    train(manifest, args.train)


if __name__ == "__main__":
    main()
