"""Single local Gemma runtime for chat, training and candidate comparisons."""

import argparse
import base64
import contextlib
import io
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

from adapter_routes import identity
from gemma_trial import (
    ADAPTER,
    META,
    REVISION,
    SHA,
    check_adapter,
    check_base,
    load_base,
    sha,
)
from learning import training_lock
from resident_adapters import ResidentAdapters
from runtime import require
from worker import digest


def emit(**event):
    print(json.dumps(event, ensure_ascii=True), file=sys.__stdout__, flush=True)


def picture(text):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (480, 144), "white")
    ImageDraw.Draw(im).multiline_text(
        (18, 28), text, font=ImageFont.load_default(size=28), fill="black"
    )
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def fixtures():
    from gemma_tasks import CODE, MATH, training

    rows = [
        {"question": q, "answer": a}
        for kind in (CODE, MATH)
        for s, q, a in [r for r in training() if r[0] == kind][:6]
    ]
    for a, b in [(9, 8), (12, 3), (6, 5), (14, 2)]:
        rows.append(
            {
                "question": "Read the image and give only the numerical answer.",
                "image": picture(f"{a} x {b} = ?"),
                "answer": str(a * b),
            }
        )
        rows.append(
            {
                "question": "What does the Python code print? Give only the output.",
                "image": picture(f"x = {a}\nprint(x + {b})"),
                "answer": str(a + b),
            }
        )
    for q, a in [
        ("Hello!", "Hi! What would you like to work on?"),
        (
            "Can you check my function?",
            "Yes. Send the function, what you expected, and what happened instead.",
        ),
        (
            "How do I test a bug fix?",
            "Write a test that fails on the original code. Apply the fix, run the test again, then run the rest of the suite.",
        ),
        (
            "Summarize in one sentence. The build failed. A dependency was missing.",
            "The build failed because a dependency was missing.",
        ),
    ]:
        rows.append({"question": q, "answer": a})
    return rows


def prepare(processor, turns, answer=None, *, detail=False):
    import torch
    from PIL import Image

    images = []
    messages = []
    for turn in turns:
        content = []
        for encoded in (turn.get("image"), turn.get("image2")):
            if not encoded:
                continue
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as im:
                images.append(im.convert("RGB"))
            content.append({"type": "image"})
        question = turn["question"]
        if detail and turn.get("evidence"):
            question += "\n\n" + turn["evidence"]
        content.append({"type": "text", "text": question})
        messages.append({"role": "user", "content": content})
        if "answer" in turn:
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": turn["answer"]}],
                }
            )
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    options = {"return_tensors": "pt", "add_special_tokens": False}
    if images:
        # Dense screenshots need more patch detail. Preserve room for history,
        # including two images, without changing any training or legacy input.
        budgets = (1120, 560, 280) if detail and answer is None else (280,)
        for budget in budgets:
            x = processor(
                text=text,
                images=images,
                images_kwargs={"max_soft_tokens": budget},
                **options,
            )
            if x["input_ids"].shape[1] <= 4096:
                break
    else:
        x = processor.tokenizer(text, **options)
    if answer is not None:
        ids = x["input_ids"]
        target = processor.tokenizer.encode(answer, add_special_tokens=False) + [106]
        require(len(target) > 1, "Empty target")
        extra = torch.tensor([target], dtype=ids.dtype)
        x["input_ids"] = torch.cat([ids, extra], dim=1)
        x["labels"] = torch.cat([torch.full_like(ids, -100), extra], dim=1)
        for key, value in [
            ("attention_mask", 1),
            ("mm_token_type_ids", 0),
            ("token_type_ids", 0),
        ]:
            if key in x:
                x[key] = torch.cat(
                    [x[key], torch.full_like(extra, value, dtype=x[key].dtype)], dim=1
                )
    if (
        detail
        and answer is None
        and x["input_ids"].shape[1] > 4096
        and any(t.get("evidence") for t in turns)
    ):
        # Optional OCR must never displace a request that fit with the raw images.
        return prepare(processor, [{**t, "evidence": ""} for t in turns], detail=True)
    require(
        x["input_ids"].shape[1] <= (768 if answer is not None else 4096),
        "Context too long. Shorten the example or start a new conversation.",
    )
    return {
        k: v.to(
            device="cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype
        )
        for k, v in x.items()
    }


def respond(
    processor,
    model,
    turns,
    limit=512,
    *,
    detail=False,
    stream=False,
    stats=None,
    temperature=0,
    top_p=1.0,
):
    import torch

    model.eval()
    with torch.inference_mode():
        x = prepare(processor, turns, detail=detail)
        options = {}
        if stream:
            from transformers import TextStreamer

            class DeltaStreamer(TextStreamer):
                def on_finalized_text(self, text, stream_end=False):
                    if text:
                        emit(delta=text)

            options["streamer"] = DeltaStreamer(
                processor.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
        if temperature > 0:
            options["temperature"] = temperature
        ids = model.generate(
            **x,
            **options,
            max_new_tokens=limit,
            do_sample=temperature > 0,
            top_p=top_p if temperature else 1.0,
            top_k=None,
            use_cache=True,
            pad_token_id=0,
            eos_token_id=[1, 106, 50],
        )
        prompt = x["input_ids"].shape[1]
        generated = ids[0, prompt:]
        if stats is not None:
            stats.update(
                prompt=prompt,
                completion=len(generated),
                finish="length"
                if len(generated) >= limit and int(generated[-1]) not in (1, 106, 50)
                else "stop",
            )
        decoded = processor.tokenizer.decode(generated, skip_special_tokens=True)
        return decoded if stats is not None else decoded.strip()


def probes(processor, model, image):
    from PIL import Image
    from runtime import sandbox

    buf = io.BytesIO()
    Image.new("RGB", (144, 144), "blue").save(buf, "PNG")
    checks = {}
    for key, q, pic, expected in [
        ("math", "What is 18 + 27? Reply only with the number.", None, "45"),
        (
            "vision",
            "Name the color of this image in one word.",
            base64.b64encode(buf.getvalue()).decode(),
            "blue",
        ),
        ("chat", "Repeat only the word ocean.", None, "ocean"),
        (
            "screenshot",
            "Read the Python screenshot. Return only the output.",
            picture("n = 7\nprint(n * 3)"),
            "21",
        ),
    ]:
        emit(phase="Checking " + key)
        turns = [{"question": q, "image": pic}]
        raw = respond(processor, model, turns, 24)
        checks[key] = raw.lower().strip(" .\n`*") == expected
        if key == "screenshot":
            turns[0]["answer"] = raw
            value = respond(
                processor,
                model,
                turns
                + [
                    {
                        "question": "What number was assigned to n in the screenshot? Return only that number."
                    }
                ],
                20,
            )
            checks["followup"] = value.strip(" .\n`*") == "7"
    emit(phase="Checking screenshot repair in Docker")
    raw = respond(
        processor,
        model,
        [
            {
                "question": "Fix the bug in this Python function so it returns the cube of x. Reply with only the complete Python function.",
                "image": picture("def cube(x):\n    return x * x"),
            }
        ],
        110,
    )
    if "\x60\x60\x60" in raw:
        raw = raw.split("\x60\x60\x60")[1].removeprefix("python").strip()
    checks["repair"] = sandbox(
        image,
        raw,
        [{"function": "cube", "args": [n], "expected": n**3} for n in (-3, 0, 4)],
    )
    return checks


def train(processor, net, parent, out, request, image, recovery):
    import torch
    from peft import PeftModel

    previous = check_adapter(parent)
    protected = check_adapter(recovery)
    require(
        previous["adapterSHA256"] == request["parentHash"]
        and protected["adapterSHA256"] == request["recoveryHash"],
        "Training source changed",
    )
    additional = request["rows"]
    require(0 < len(additional) <= 100, "Select training examples")
    require(
        not out.exists() and out.resolve().parent != recovery.resolve(),
        "Choose a new version",
    )
    rows = fixtures() + additional
    random.Random(42).shuffle(rows)
    torch.manual_seed(42)
    if parent != recovery:
        emit(phase="Evaluating recovery baseline")
        original = PeftModel.from_pretrained(net, recovery, local_files_only=True)
        baseline = probes(processor, original, image)
        net = original.unload()
        del original
    model = PeftModel.from_pretrained(
        net, parent, is_trainable=True, local_files_only=True
    )
    emit(phase="Evaluating active parent")
    parent_checks = probes(processor, model, image)
    if parent == recovery:
        baseline = parent_checks
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    require(params and all(".lora_" in n for n in params), "Base must stay frozen")
    initial = {n: p.detach().cpu().clone() for n, p in params.items()}
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    opt = torch.optim.AdamW(list(params.values()), lr=0.00002, weight_decay=0)
    losses = []
    start = time.monotonic()
    for i, row in enumerate(rows):
        emit(phase=f"Training example {i + 1} of {len(rows)}")
        x = prepare(
            processor,
            [{"question": row["question"], "image": row.get("image")}],
            row["answer"],
        )
        loss = model(**x, use_cache=False).loss
        require(torch.isfinite(loss).item(), "Invalid loss")
        losses.append(loss.item())
        (loss / (1 if i == len(rows) - 1 and i % 2 == 0 else 2)).backward()
        if i % 2 == 1 or i == len(rows) - 1:
            torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            )
            opt.step()
            opt.zero_grad(set_to_none=True)
    seconds = time.monotonic() - start
    changed = sum(
        not torch.equal(p.detach().cpu(), initial[n]) for n, p in params.items()
    )
    require(changed > 0, "No weights changed")
    model.gradient_checkpointing_disable()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "adapter"
        model.save_pretrained(
            stage, safe_serialization=True, save_embedding_layers=False
        )
        meta = {
            "revision": REVISION,
            "baseSHA256": SHA,
            "adapterSHA256": sha(stage / ADAPTER),
            "adapterConfigSHA256": sha(stage / "adapter_config.json"),
            "parent": previous["adapterSHA256"],
            "parentName": request["parentName"],
            "parentChecks": parent_checks,
            "recovery": protected["adapterSHA256"],
            "trainingSeconds": round(seconds, 2),
            "optimizerSteps": (len(rows) + 1) // 2,
            "replay": request["replay"],
            "approvedExamples": request["approvedExamples"],
            "synthetic": len(rows) - len(additional),
            "image": image,
            "examples": [digest(json.dumps(r, sort_keys=True)) for r in rows],
            "changed": changed,
            "losses": losses,
            "state": "candidate",
            "baseline": baseline,
            "created": time.time(),
            "added": len(additional) - request["replay"],
        }
        (stage / META).write_text(json.dumps(meta))
        check_adapter(stage)
        net = model.unload()
        candidate = PeftModel.from_pretrained(net, stage, local_files_only=True)
        meta["checks"] = probes(processor, candidate, image)
        (stage / META).write_text(json.dumps(meta, indent=2))
        stage.rename(out)
    emit(done=True, checks=meta["checks"], baseline=baseline)
    return candidate.unload()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("--train", type=Path)
    p.add_argument("--recovery", type=Path)
    p.add_argument("--image")
    args = p.parse_args()
    if args.train:
        require(
            args.recovery is not None and args.image,
            "Missing recovery model or verification image",
        )
        request = json.loads(sys.stdin.readline())
    os.environ["HF_HUB_OFFLINE"] = "1"
    with training_lock():
        emit(phase="Verifying weights")
        initial = identity(check_adapter(args.adapter))
        check_base(args.base)
        require(
            sha(args.base / "processor_config.json")
            == "6b938e76555b3e9946890770e1abcd442a4718f34041a58e8139dc8ad34545c9",
            "Processor mismatch",
        )
        emit(phase="Loading Gemma 4 12B")
        from peft import PeftModel
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
        _, net = load_base(args.base)
        if args.train:
            train(
                processor,
                net,
                args.adapter,
                args.train,
                request,
                args.image,
                args.recovery,
            )
            return
        model = PeftModel.from_pretrained(net, args.adapter, local_files_only=True)
        require(
            identity(check_adapter(args.adapter)) == initial,
            "Adapter changed while loading",
        )
        cache = ResidentAdapters(model, args.base.parent / "unified", initial)
        emit(ready=True, count=cache.count, identity=initial)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if isinstance(request, list):
                    request = {"turns": request}
                if "activate" in request:
                    cache.activate(request["activate"])
                    emit(
                        ready=True,
                        count=cache.count,
                        identity=request["activate"]["identity"],
                    )
                    continue
                stats = {} if request.get("api") else None
                with cache.use(request.get("refs"), request.get("firstPercent")):
                    answer = respond(
                        processor,
                        model,
                        request["turns"],
                        limit=8
                        if request.get("classify")
                        else min(1024, request.get("limit", 512)),
                        detail=request.get("detail", False),
                        stats=stats,
                        stream=request.get("stream", False),
                        temperature=request.get("temperature", 0),
                        top_p=request.get("top_p", 1.0),
                    )
                emit(answer=answer, count=cache.count, usage=stats)
            except (
                ValueError,
                TypeError,
                RuntimeError,
                OSError,
                KeyError,
                AttributeError,
            ) as exc:
                emit(error=str(exc)[:300])


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        main()
