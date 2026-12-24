"""Local multimodal training worker. Only the dashboard selects the checkpoint."""

import argparse
import hashlib
import io
import json
import os
import random
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from gemma_trial import (
    ADAPTER,
    META,
    REVISION,
    SHA,
    batches,
    check_adapter,
    check_base,
    load_base,
    sha,
)
from learning import training_lock
from runtime import require


def read_rows(root):
    with closing(sqlite3.connect(root / "examples.db")) as db, db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute("SELECT * FROM examples ORDER BY id")]


def identity(row):
    return hashlib.sha256(
        json.dumps([row["hash"], row["question"], row["answer"], row["split"]]).encode()
    ).hexdigest()


def encode(processor, row, training):
    from PIL import Image

    tok = processor.tokenizer
    image = Image.open(io.BytesIO(row["image"])).convert("RGB")
    msg = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": row["question"]}],
        }
    ]
    text = processor.apply_chat_template(
        msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if training:
        text += row["answer"] + "<turn|>"
    inputs = processor(
        text=text,
        images=[image],
        add_special_tokens=False,
        return_tensors="pt",
        images_kwargs={"max_soft_tokens": 140},
    )
    ids = inputs["input_ids"]
    require(
        ids.shape[1] <= 768,
        "Example exceeds 768 tokens. Shorten its question or response.",
    )
    require((ids == tok.image_token_id).any().item(), "No image tokens")
    if training:
        # Mask up to and including the model turn's closing channel marker.
        stop = tok.convert_tokens_to_ids("<channel|>")
        positions = (ids[0] == stop).nonzero()
        require(len(positions) == 1, "Unexpected chat template")
        labels = ids.clone()
        labels[:, : int(positions[0].item()) + 1] = -100
        require((labels != -100).sum().item() >= 2, "Missing training response")
        inputs["labels"] = labels
    return inputs


def run(base, root, job):
    config = json.loads((job / "job.json").read_text())
    rows = read_rows(root)
    require([identity(r) for r in rows] == config["examples"], "Dataset changed")
    train = [r for r in rows if r["split"] == "train"]
    tests = [r for r in rows if r["split"] == "test"]
    parent = config.get("parent")
    if parent:
        source = root / "runs" / parent / "adapter"
        require(
            source.resolve().parent.parent == (root / "runs").resolve()
            and source.parent.name == parent,
            "Unknown adapter",
        )
        prior = check_adapter(source)
        require(
            tests
            and not set(prior["trainingImages"]).intersection(r["hash"] for r in tests),
            "Test images must be unseen",
        )
    else:
        require(
            train
            and not {r["hash"] for r in train}.intersection(r["hash"] for r in tests),
            "Invalid training split",
        )
    epochs = config["epochs"]
    require(1 <= epochs <= 5, "Invalid epochs")
    status = {}

    def update(**changes):
        if (job / "cancel").exists():
            raise InterruptedError
        status.update(changes)
        path = job / "progress.tmp"
        path.write_text(json.dumps(status), encoding="utf8")
        path.replace(job / "progress.json")

    with training_lock():
        update(
            phase="Verifying checkpoint", step=0, total=((len(train) + 1) // 2) * epochs
        )
        check_base(base)
        require(
            sha(base / "processor_config.json")
            == "6b938e76555b3e9946890770e1abcd442a4718f34041a58e8139dc8ad34545c9",
            "Unexpected processor",
        )
        update(phase="Checking images")
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        for r in tests if parent else rows:
            encode(processor, r, r["split"] == "train")
        update(phase="Loading Gemma 4 12B")
        _, net = load_base(base)
        model = (
            PeftModel.from_pretrained(net, source, local_files_only=True)
            if parent
            else get_peft_model(
                net,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    target_modules=["q_proj", "v_proj"],
                    task_type="CAUSAL_LM",
                ),
            )
        )

        def inputs(r, training=False):
            return {
                k: v.to(
                    device="cuda",
                    dtype=torch.bfloat16 if v.is_floating_point() else v.dtype,
                )
                for k, v in encode(processor, r, training).items()
            }

        def predict():
            model.eval()
            answers = []
            with torch.inference_mode():
                for r in tests:
                    update(reviewed=len(answers), testCount=len(tests))
                    x = inputs(r)
                    ids = model.generate(
                        **x,
                        max_new_tokens=80,
                        do_sample=False,
                        top_p=1.0,
                        top_k=None,
                        use_cache=True,
                        pad_token_id=0,
                        eos_token_id=[1, 106, 50],
                    )
                    answers.append(
                        processor.tokenizer.decode(
                            ids[0, x["input_ids"].shape[1] :], skip_special_tokens=True
                        ).strip()
                    )
            return answers

        update(phase="Testing original model")
        with model.disable_adapter():
            before = predict()

        def compare():
            update(phase="Testing saved adapter", reviewed=0)
            after = predict()
            comparisons = [
                {
                    "id": r["id"],
                    "expected": r["answer"],
                    "question": r["question"],
                    "before": a,
                    "after": b,
                }
                for r, a, b in zip(tests, before, after, strict=True)
            ]
            update(phase="Saving", comparisons=comparisons)

        if parent:
            compare()
            return
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        require(
            params and all(".lora_" in n for n in params),
            "Unexpected trainable parameters",
        )
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        optimizer = torch.optim.AdamW(list(params.values()), lr=0.00008)
        model.train()
        losses = []
        start = time.monotonic()
        rng = random.Random(42)
        for epoch in range(epochs):
            rng.shuffle(train)
            for group in batches(train, 2):
                update(phase="Training", epoch=epoch + 1)
                optimizer.zero_grad(set_to_none=True)
                value = 0
                for r in group:
                    loss = model(**inputs(r, True), use_cache=False).loss / len(group)
                    require(torch.isfinite(loss).item(), "Nonfinite loss")
                    loss.backward()
                    value += loss.item()
                torch.nn.utils.clip_grad_norm_(
                    list(params.values()), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                losses.append(value)
                update(
                    step=len(losses),
                    loss=round(value, 5),
                    peakMiB=round(torch.cuda.max_memory_allocated() / 1024**2),
                )
        norms = torch.stack(
            [p.detach().norm() for n, p in params.items() if ".lora_B." in n]
        )
        require(
            torch.isfinite(norms).all().item() and norms.min().item() > 0,
            "Missing parameter update",
        )
        info = {
            "state": "candidate",
            "trainingImages": [r["hash"] for r in train],
            "revision": REVISION,
            "baseSHA256": SHA,
            "examples": [identity(r) for r in train],
            "epochs": epochs,
            "losses": losses,
            "seconds": round(time.monotonic() - start, 2),
            "trainableParameters": sum(p.numel() for p in params.values()),
            "updatedMatrices": len(norms),
            "imageTokens": 140,
            "learningRate": 0.00008,
        }
        update(phase="Checking saved weights")
        optimizer.zero_grad(set_to_none=True)
        del optimizer, params
        model.gradient_checkpointing_disable()
        with tempfile.TemporaryDirectory(dir=job) as tmp:
            stage = Path(tmp) / "adapter"
            model.save_pretrained(
                stage, safe_serialization=True, save_embedding_layers=False
            )
            info.update(
                adapterSHA256=sha(stage / ADAPTER),
                adapterConfigSHA256=sha(stage / "adapter_config.json"),
            )
            (stage / META).write_text(json.dumps(info, indent=2))
            check_adapter(stage)
            net = model.unload()
            model = PeftModel.from_pretrained(net, stage, local_files_only=True).eval()
            compare()
            stage.rename(job / "adapter")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("base", "root", "job"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        run(args.base, args.root, args.job)
    except InterruptedError:
        raise SystemExit(2) from None
