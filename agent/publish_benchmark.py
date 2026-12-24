"""Publish only fixed synthetic prompts, answer letters and timings to the local demo."""

import argparse
import json
import math
import re
from pathlib import Path

from fetch_gemma import SHA
from gemma_benchmark import suite
from gemma_tasks import CODE, EDIT, MATH, evaluation
from runtime import require
from worker import digest


def snapshot(report):
    cases = suite()
    version = digest(json.dumps(cases, sort_keys=True))
    require(report["suite"] == version and report["cases"] == cases, "suite_mismatch")
    runs = []
    for name, run in zip(("base", "default", "round2"), report["runs"], strict=True):
        answers = run["answers"]
        sec = run["seconds"]
        require(
            run["model"] == name
            and isinstance(answers, list)
            and len(answers) == len(cases)
            and all(a in ("A", "B", "C", "D") for a in answers)
            and type(sec) in (int, float)
            and math.isfinite(sec)
            and sec > 0,
            "invalid_run",
        )
        runs.append({"model": name, "seconds": sec, "answers": answers})
    return {"suite": version, "runs": runs, "cases": cases}


def generated(report, first, second):
    cases = evaluation()
    version = digest(json.dumps(cases, sort_keys=True))
    require(
        first["image"] == second["image"] and first["decoding"] == second["decoding"],
        "different_settings",
    )
    for trial, checksum in zip((first, second), report["adapters"], strict=True):
        require(
            trial["adapterSHA256"] == checksum
            and trial["baseSHA256"] == SHA
            and trial["suite"] == version,
            "different_models_or_tasks",
        )
    result = []
    for rows in [second["base"], first["adapter"], second["adapter"]]:
        counts = {"code": 0, "repair": 0, "math": 0, "formatErrors": 0}
        for row, (name, system, _, _) in zip(rows, cases, strict=True):
            task = {CODE: "code", EDIT: "repair", MATH: "math"}[system]
            require(
                row["case"] == name
                and row["task"] == task
                and type(row["passed"]) is bool,
                "invalid_result",
            )
            counts[task] += row["passed"]
            counts["formatErrors"] += (
                task == "math" and row["outcome"] == "invalid_format"
            )
        result.append(counts)
    return result


def standalone(build, payload):
    html = (build / "demo.html").read_text(encoding="utf8")

    def asset(m):
        content = (build / m[1]).read_text(encoding="utf8")
        if m[1].endswith(".js"):
            require(
                "benchmark-data" in content and "</script" not in content.lower(),
                "rebuild_demo",
            )
            return '<script type="module">' + content + "\n</script>"
        return "<style>" + content + "</style>"

    html, n = re.subn(
        r'<script type="module" crossorigin src="/(assets/demo-[\w-]+\.js)"></script>',
        asset,
        html,
    )
    html, k = re.subn(
        r'<link rel="stylesheet" crossorigin href="/(assets/demo-[\w-]+\.css)">',
        asset,
        html,
    )
    require(n == k == 1 and "<body>" in html, "rebuild_demo")
    data = (
        '<script id="benchmark-data" type="application/json">'
        + payload.replace("<", r"\u003c")
        + "</script>"
    )
    return html.replace("<body>", "<body>" + data).replace(
        "<title>Local model test", "<title>Gemma benchmarks"
    )


def publish(report, trials=None, html=None):
    data = snapshot(report)
    if trials:
        data["generated"] = generated(report, *trials)
    payload = json.dumps(data)
    ui = Path(__file__).resolve().parents[1] / "ui"
    if html:
        output = standalone(ui / "build" / "agent-demo", payload)
        with html.open("x", encoding="utf8") as f:
            f.write(output)
    for folder in [ui / "benchmark-public", ui / "build" / "agent-demo"]:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "benchmark.tmp"
        tmp.write_text(payload, encoding="utf8")
        tmp.replace(folder / "benchmark.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--generation", type=Path, nargs=2)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    publish(
        json.loads(args.report.read_text(encoding="utf8")),
        [json.loads(p.read_text(encoding="utf8")) for p in args.generation or []],
        args.html,
    )
