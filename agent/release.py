"""Compare two locally served models on a locked suite. Operator-only alias switch."""

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

from runtime import api_path, complete, request, require, sandbox
from worker import digest, patch


def run_case(provider, case, image):
    start = time.monotonic()
    try:
        prompt = json.dumps(
            {
                "instruction": case["instruction"],
                "source": case["source"],
                "preferences": [],
            }
        )
        response, _ = complete(provider, prompt)
        updated, _ = patch("solution.py", case["source"], response)
        passed = sandbox(image, updated, case["tests"])
        return {"passed": passed, "seconds": round(time.monotonic() - start, 3)}
    except ValueError as exc:
        if str(exc) not in (
            "invalid_reply",
            "incomplete_reply",
            "ambiguous_edit",
            "invalid_newline",
            "invalid_text",
            "sensitive_text",
        ):
            raise
        return {"passed": False, "seconds": round(time.monotonic() - start, 3)}
    except (KeyError, TypeError):
        return {"passed": False, "seconds": round(time.monotonic() - start, 3)}


def footprint(cfg):
    return digest(
        json.dumps(
            [
                {
                    key: p.get(key)
                    for key in (
                        "model",
                        "revision",
                        "port",
                        "engine",
                        "context",
                        "timeout",
                    )
                }
                for p in (cfg["local"], cfg["candidate"])
            ],
            sort_keys=True,
        )
    )


def validate_suite(suite):
    ids = [case["id"] for case in suite["cases"]]
    require(
        ids
        and len(set(ids)) == len(ids)
        and all(type(case["critical"]) is bool for case in suite["cases"])
        and 0 < suite["maxSeconds"] < float("inf"),
        "invalid_suite",
    )


def evaluate(cfg, suite):
    validate_suite(suite)
    candidate = cfg["candidate"]
    require(
        candidate["model"] != cfg["local"]["model"] and suite["cases"],
        "invalid_evaluation",
    )
    require(
        candidate.get("approved") is True and suite["maxSeconds"] > 0,
        "preflight_required",
    )
    rows = []
    for name in ("local", "candidate"):
        provider = cfg[name]
        for case in suite["cases"]:
            row = run_case(provider, case, suite["image"])
            rows.append({"provider": name, "id": case["id"], **row})
    return {
        "providers": footprint(cfg),
        "baseline": cfg["local"]["model"],
        "candidate": candidate["model"],
        "suite": digest(json.dumps(suite, sort_keys=True)),
        "rows": rows,
    }


def gate(cfg, suite, report):
    validate_suite(suite)
    require(
        cfg["candidate"].get("approved") is True
        and report.get("providers") == footprint(cfg),
        "stale_evidence",
    )
    require(
        report["baseline"] == cfg["local"]["model"]
        and report["candidate"] == cfg["candidate"]["model"]
        and report["suite"] == digest(json.dumps(suite, sort_keys=True)),
        "stale_evidence",
    )
    cases = suite["cases"]
    require(cases and len(report["rows"]) == 2 * len(cases), "incomplete_evaluation")
    scores = []
    for i, name in enumerate(("local", "candidate")):
        rows = report["rows"][i * len(cases) : (i + 1) * len(cases)]
        for row, case in zip(rows, cases, strict=True):
            require(
                row["id"] == case["id"] and row["provider"] == name, "mismatched_case"
            )
            require(
                type(row["passed"]) is bool
                and type(row["seconds"]) in (int, float)
                and math.isfinite(row["seconds"])
                and row["seconds"] >= 0,
                "invalid_measurement",
            )
            if i:
                require(
                    row["seconds"] <= suite["maxSeconds"]
                    and (not case["critical"] or row["passed"] is True),
                    "regression",
                )
        scores.append(sum(r["passed"] is True for r in rows))
    require(scores[1] > scores[0], "no_improvement")


def switch(path, cfg, target, approved):
    provider = cfg[target]
    require(
        approved == provider["model"] and provider.get("approved") is True,
        "approval_required",
    )
    models = request(
        provider["port"], api_path(provider, "models"), key=provider.get("key", "")
    )
    require(approved in [m["id"] for m in models["data"]], "model_unavailable")
    updated = {**cfg, "previous": {**cfg["local"], "approved": True}, "local": provider}
    updated.pop("candidate", None)
    require(json.loads(path.read_text(encoding="utf-8-sig")) == cfg, "config_changed")
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf8"
    ) as f:
        json.dump(updated, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("action", choices=["evaluate", "promote", "rollback"])
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--approve-model")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.action == "rollback":
        switch(args.config, cfg, "previous", args.approve_model)
        return
    suite = json.loads(args.suite.read_text(encoding="utf-8-sig"))
    if args.action == "evaluate":
        report = evaluate(cfg, suite)
        with args.report.open("x") as f:
            json.dump(report, f, indent=2)
        return
    gate(cfg, suite, json.loads(args.report.read_text()))
    switch(args.config, cfg, "candidate", args.approve_model)


if __name__ == "__main__":
    main()
