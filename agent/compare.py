"""Compare fixed, S2-routed and preference-conditioned generation on the same cases."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch as override

from runtime import complete, require, route, sandbox
from worker import digest, patch

SUITE = Path(__file__).with_name("heldout.json")


def sample(stop, values):
    while not stop.is_set():
        try:
            reading = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                timeout=4,
            )
            values.append(int(reading.splitlines()[0]))
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        stop.wait(0.8)


def measure(provider, case, image, mode, core):
    start = time.monotonic()
    result = {"case": case["id"], "mode": mode, "passed": False}
    try:
        if mode == "routed":
            with override("runtime.request", core):
                selected = route(
                    {"local": provider, "core": 1, "threshold": 0.65},
                    case["instruction"],
                )
            result["intent"] = selected["intent"]
            require(selected["intent"] in ("edit", "debug"), "not_an_edit")
        prefs = (
            [
                "Prefer explicit Python expressions and the standard library. Preserve public names."
            ]
            if mode == "preference"
            else []
        )
        prompt = json.dumps(
            {
                "instruction": case["instruction"],
                "source": case["source"],
                "preferences": prefs,
            }
        )
        answer, metrics = complete(provider, prompt)
        result.update(inference=metrics["seconds"], tokens=metrics["tokens"])
        if "completionTokens" in metrics:
            result["completionTokens"] = metrics["completionTokens"]
        updated, _ = patch("solution.py", case["source"], answer)
        result["passed"] = sandbox(image, updated, case["tests"])
    except (ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        result["failure"] = (
            str(error)
            if type(error) == ValueError and str(error).isidentifier()
            else "invalid_result"
        )
    result["seconds"] = round(time.monotonic() - start, 3)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("model")
    parser.add_argument("image")
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=1234)
    args = parser.parse_args()
    from dragonfly.api import create_app
    from dragonfly.batching import Worker
    from dragonfly.engine import Engine
    from fastapi.testclient import TestClient

    suite = json.loads(SUITE.read_text())
    model = Engine.load(args.checkpoint, "cpu")
    provider = {"model": args.model, "port": args.port, "preflight": True}
    stop = Event()
    values = []
    rows = []
    with TestClient(create_app(Worker(model))) as client:

        def post(port, path, body, key, timeout=10):
            response = client.post(path, json=body)
            response.raise_for_status()
            return response.json()

        monitor = Thread(target=sample, args=(stop, values), daemon=True)
        monitor.start()
        try:
            for case in suite["cases"]:
                require(
                    not sandbox(args.image, case["source"], case["tests"]),
                    "already_solved",
                )
            for mode in ("fixed", "routed", "preference"):
                for case in suite["cases"]:
                    row = measure(provider, case, args.image, mode, post)
                    print(json.dumps(row), flush=True)
                    rows.append(row)
        finally:
            stop.set()
            monitor.join()
    report = {
        "model": args.model,
        "core": Path(args.checkpoint).name,
        "image": args.image,
        "suite": digest(json.dumps(suite, sort_keys=True)),
        "gpuPeakMiB": max(values, default=None),
        "temperature": 0,
        "maxTokens": 2048,
        "results": rows,
    }
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
