"""Profile a single loopback model on the fixed suite with Core resident on CPU."""

import argparse
import json
import subprocess
from pathlib import Path
from threading import Event, Thread

from compare import SUITE, measure, sample
from download_teacher import LOAD_BUDGET
from runtime import request, require, resource_check, sandbox
from teacher_check import REV, identify
from worker import digest


def initial_state(provider, cli):
    port, name = provider["port"], provider["model"]
    if cli:
        require(port == 10100, "invalid_magnitude_port")
        require(
            identify(request(port, "/inference/v1/models", timeout=5)["data"], cli)
            == name,
            "unexpected_teacher",
        )
        status = subprocess.check_output([str(cli), "status"], text=True, timeout=15)
        require(
            any(
                line.split() == ["Active", "model", "None"]
                for line in status.splitlines()
            ),
            "runtime_busy",
        )
        resource_check(LOAD_BUDGET)
        return "unloaded"
    models = request(port, "/api/v1/models", timeout=5)["models"]
    llms = [m for m in models if m["type"] == "llm"]
    require(sum(m["key"] == name for m in llms) == 1, "unknown_model")
    loaded = [(m["key"], i["id"]) for m in llms for i in m["loaded_instances"]]
    require(not loaded or loaded == [(name, name)], "runtime_busy")
    return "resident" if loaded else "unloaded"


def rate(rows):
    if not rows or any(
        type(row.get("completionTokens")) is not int
        or row["completionTokens"] < 0
        or not row.get("inference")
        for row in rows
    ):
        return None
    return round(
        sum(r["completionTokens"] for r in rows) / sum(r["inference"] for r in rows), 3
    )


def profile(provider, image, cases, psutil):
    values, free, rows = [], [], []
    stop = Event()

    def memory():
        while not stop.is_set():
            free.append(psutil.virtual_memory().available)
            stop.wait(0.5)

    monitors = [Thread(target=sample, args=(stop, values)), Thread(target=memory)]
    for monitor in monitors:
        monitor.start()
    try:
        for case in cases:
            before = psutil.disk_io_counters()
            row = measure(provider, case, image, "fixed", None)
            after = psutil.disk_io_counters()
            if before and after:
                row.update(
                    hostReadBytes=after.read_bytes - before.read_bytes,
                    hostWriteBytes=after.write_bytes - before.write_bytes,
                )
            rows.append(row)
            print(json.dumps(row), flush=True)
            if "inference" not in row:
                break
    finally:
        stop.set()
        for monitor in monitors:
            monitor.join()
    return {
        "results": rows,
        "gpuPeakMiB": max(values, default=None),
        "minAvailableRAMBytes": min(free, default=None),
        "subsequentOutputTokensPerSecond": rate(rows[1:]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("image")
    parser.add_argument("output", type=Path)
    parser.add_argument("--magnitude-cli", type=Path)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--max-tokens", type=int, choices=[2048, 4096], default=2048)
    args = parser.parse_args()
    import psutil
    from dragonfly.engine import Engine

    require(not args.output.exists(), "report_exists")
    if args.magnitude_cli:
        require(args.revision == REV, "unknown_revision")
    provider = {
        "port": 10100 if args.magnitude_cli else 1234,
        "model": args.model,
        "profile": True,
        "timeout": 300,
        "maxTokens": args.max_tokens,
    }
    suite = json.loads(SUITE.read_text())
    core = Engine.load(args.checkpoint, "cpu")
    for case in suite["cases"]:
        require(
            not sandbox(args.image, case["source"], case["tests"]), "already_solved"
        )
    state = initial_state(provider, args.magnitude_cli)
    require((state == "unloaded") == args.cold, "unexpected_initial_state")
    report = {
        "model": args.model,
        "revision": args.revision,
        "initialState": state,
        "core": Path(args.checkpoint).name,
        "suite": digest(json.dumps(suite, sort_keys=True)),
        "image": args.image,
        "temperature": 0,
        "maxTokens": args.max_tokens,
        **profile(provider, args.image, suite["cases"], psutil),
    }
    del core
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    require(
        len(report["results"]) == len(suite["cases"])
        and all("inference" in row for row in report["results"]),
        "incomplete_profile",
    )


if __name__ == "__main__":
    main()
