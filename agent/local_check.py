"""Try a registered model on a synthetic edit without accounts or repository access."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from runtime import complete, eligible, model_options, require, sandbox, select_model
from worker import patch


def check(cfg, project, alias, image):
    source = "def add(a, b): return a - b\n"
    tests = [
        {"function": "add", "args": [8, 5], "expected": 13},
        {"function": "add", "args": [1, -3], "expected": -2},
    ]
    prompt = json.dumps(
        {"instruction": "Fix addition. Replace a - b with a + b.", "source": source}
    )
    selected = select_model(cfg, project, alias)
    provider = eligible(selected, project, prompt, False, None)["local"]
    require(not sandbox(image, source, tests), "invalid_baseline")
    result, metrics = complete(provider, prompt)
    updated, diff = patch("solution.py", source, result)
    require(sandbox(image, updated, tests), "candidate_failed")
    return {"choice": alias, **metrics, "diff": diff, "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--list", action="store_true")
    choices.add_argument(
        "--pick", action="store_true", help="Choose a local model interactively"
    )
    choices.add_argument("--model", default="default")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("example.json")
    )
    parser.add_argument("--project", default="demo")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    project = cfg["projects"][args.project]
    require(project.get("enabled", True) is True, "project_disabled")
    if args.list or args.pick:
        options = model_options(cfg, project)
        for option in options:
            print(
                option["id"],
                "-",
                option["label"],
                "-",
                option.get("reason", "available"),
            )
        if args.list:
            return
        available = [option["id"] for option in options if option["available"]]
        require(available, "no_eligible_provider")
        args.model = input("Choose a model (" + " / ".join(available) + ") > ").strip()
        require(args.model in available, "unavailable_model")
    image = (
        os.getenv("DF_IMAGE")
        or subprocess.check_output(
            ["docker", "image", "inspect", "python:3-alpine", "--format", "{{.Id}}"],
            text=True,
            timeout=10,
        ).strip()
    )
    report = check(cfg, project, args.model, image)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, subprocess.SubprocessError, OSError, EOFError) as exc:
        raise SystemExit(str(exc)) from None
