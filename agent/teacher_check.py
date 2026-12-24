"""Bounded, one-shot check of a completed transfer. Does not stop or replace any model."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from threading import Event, Timer

from download_teacher import LOAD_BUDGET, MODEL, REV, model_dir, transfer_path
from runtime import complete, request, require, resource_check, sandbox
from worker import patch


def ready(root):
    manifest = json.loads(transfer_path(root).read_text())
    require(
        manifest["revision"] == REV and len(manifest["items"]) == 6,
        "unexpected_manifest",
    )
    for n, item in enumerate(sorted(manifest["items"], key=lambda x: x["path"]), 1):
        name = f"DeepSeek-V4.1-Flash-1214-IQ2_XXS-{n:05d}-of-00006.gguf"
        require(item["path"] == "IQ2_XXS/" + name, "unexpected_shard")
        path = root / name
        if not path.is_file() or path.stat().st_size != item["size"]:
            return False
        with path.open("rb") as f:
            require(f.read(4) == b"GGUF", "invalid_gguf")
    return True


def identify(models, cli=None):
    matches = []
    for model in models:
        id = model["id"]
        normalized = "".join(ch for ch in id.lower() if ch.isalnum())
        if (
            "deepseekv41flash1214" in normalized
            and "iq2xxs" in normalized
            and id.startswith("local:")
        ):
            matches.append(id)
    # Some GGUFs expose a generic hf-ckpt ID. Cross-check it against both
    # the exact repository variant and the live inference endpoint.
    if not matches and cli:
        entries = json.loads(
            subprocess.check_output([str(cli), "models", "list", "--json"], timeout=30)
        )["models"]
        variant = (
            f"hf:{MODEL}/IQ2_XXS/DeepSeek-V4.1-Flash-1214-IQ2_XXS-00001-of-00006.gguf"
        )
        live = {m["id"] for m in models if m["id"].startswith("local:")}
        matches = [
            item["modelId"]
            for item in entries
            if item.get("modelId") in live
            and item.get("presentation", {}).get("variantOf") == variant
            and item.get("storageBytes") == 248780427264
        ]
    require(len(matches) == 1, "model_not_indexed")
    return matches[0]


def context_limits(cli, name):
    data = json.loads(
        subprocess.check_output(
            [str(cli), "models", "context", name, "--json"], timeout=45
        )
    )
    native = data["nativeLimit"]
    require(type(native) is int and native > 0, "invalid_context")
    fitting = [
        row["tokens"]
        for row in data["rungs"]
        if row.get("fits") is True
        and type(row.get("tokens")) is int
        and 0 < row["tokens"] <= native
    ]
    require(fitting and max(fitting) >= 4096, "context_budget")
    return {"nativeContext": native, "largestFittingContext": max(fitting)}


def tool_probe(name):
    """Ask for one synthetic function call. No proposed function is ever run."""
    spec = {
        "name": "record_number",
        "parameters": {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"],
            "additionalProperties": False,
        },
    }
    body = {
        "model": name,
        "temperature": 0,
        "max_tokens": 256,
        "stream": False,
        "messages": [
            {"role": "user", "content": "Call record_number once with n equal to 7."}
        ],
        "tools": [{"type": "function", "function": spec}],
        "tool_choice": {"type": "function", "function": {"name": spec["name"]}},
    }
    try:
        reply = request(10100, "/inference/v1/chat/completions", body, timeout=80)
        calls = reply["choices"][0]["message"]["tool_calls"]
        if len(calls) != 1 or calls[0]["type"] != "function":
            return False
        call = calls[0]["function"]
        return call["name"] == spec["name"] and json.loads(call["arguments"]) == {
            "n": 7
        }
    except (ValueError, KeyError, IndexError, TypeError):
        return False


def cancel_probe(name):
    """Measure client disconnect only. The server may keep generating."""
    event = Event()
    timer = Timer(0.5, event.set)
    timer.start()
    start = time.monotonic()
    state = "completed"
    try:
        request(
            10100,
            "/inference/v1/chat/completions",
            {
                "model": name,
                "max_tokens": 512,
                "stream": False,
                "messages": [
                    {"role": "user", "content": "List integers 1 through 300."}
                ],
            },
            timeout=8,
            cancel=event,
        )
    except ValueError as exc:
        state = "cancelled" if str(exc) == "cancelled" else "unavailable"
    finally:
        timer.cancel()
    return {
        "clientRequest": state,
        "elapsedSeconds": round(time.monotonic() - start, 3),
    }


def run(args):
    root = model_dir(args.directory)
    deadline = time.monotonic() + args.wait_hours * 3600
    while not ready(root) or (root / "transfer.lock").exists():
        require((root / "transfer.lock").exists(), "transfer_interrupted")
        require(time.monotonic() < deadline, "transfer_pending")
        time.sleep(60)
    print(json.dumps({"shards": 6, "revision": REV, "format": "GGUF"}), flush=True)
    for attempt in range(6):
        try:
            name = identify(
                request(10100, "/inference/v1/models", timeout=8)["data"], args.cli
            )
            break
        except ValueError as error:
            if str(error) != "model_not_indexed" or attempt == 5:
                raise
            time.sleep(10)
    print(json.dumps({"indexed": name}), flush=True)
    resource_check(LOAD_BUDGET)
    status = subprocess.check_output([str(args.cli), "status"], timeout=15, text=True)
    require(
        any(
            line.split() == ["Active", "model", "None"] for line in status.splitlines()
        ),
        "runtime_busy",
    )
    print(json.dumps(context_limits(args.cli, name)), flush=True)
    checks = [
        {"function": "square", "args": [3], "expected": 9},
        {"function": "square", "args": [-4], "expected": 16},
    ]
    source = "def square(n): return n + n\n"
    require(not sandbox(args.image, source, checks), "invalid_fixture")
    for step in ("first", "warm"):
        result, metrics = complete(
            {"port": 10100, "model": name, "timeout": 300},
            json.dumps(
                {
                    "instruction": "Fix square to return n multiplied by itself.",
                    "source": source,
                }
            ),
        )
        require(
            set(result) == {"plan", "old", "new"}
            and all(isinstance(v, str) for v in result.values()),
            "invalid_structured_output",
        )
        updated, _ = patch("solution.py", source, result)
        passed = sandbox(args.image, updated, checks)
        print(
            json.dumps({"request": step, "metrics": metrics, "passed": passed}),
            flush=True,
        )
        require(passed, "candidate_failed")
    print(json.dumps({"toolCallVerified": tool_probe(name)}), flush=True)
    print(json.dumps(cancel_probe(name)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("cli", type=Path)
    parser.add_argument("image")
    parser.add_argument("--wait-hours", type=float, default=0)
    try:
        run(parser.parse_args())
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OSError,
        subprocess.SubprocessError,
    ) as error:
        reason = (
            str(error)
            if type(error) == ValueError and str(error).isidentifier()
            else type(error).__name__
        )
        print(json.dumps({"stopped": reason}), flush=True)
        raise SystemExit(1) from None
