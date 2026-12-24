"""Generate review candidates from explicitly eligible tasks. No automatic training."""

import argparse
import json
from pathlib import Path

from holdout import FAMILIES, reserved
from runtime import complete, require, sandbox
from worker import clean, digest, patch


def generate(policy, task):
    teacher = policy["teacher"]
    require(
        policy.get("allowTeacher") is True
        and teacher.get("approved") is True
        and teacher.get("trainingAllowed") is True,
        "teacher_disabled",
    )
    require(
        task.get("reuseAllowed") is True
        and task["repository"] in policy["trainingRepositories"]
        and task["repository"] not in policy["heldOutRepositories"]
        and task.get("family") not in FAMILIES.union(policy["heldOutFamilies"])
        and task["scope"] not in policy["heldOutScopes"],
        "ineligible",
    )
    instruction, source = clean(task["instruction"]), clean(task["source"])
    require(not reserved(instruction, source), "held_out")
    tests = task["tests"]
    image = policy["image"]
    require(not sandbox(image, source, tests), "already_solved")
    prompt = json.dumps(
        {"instruction": instruction, "source": source, "preferences": []}
    )
    answer, usage = complete({**teacher, "preflight": True}, prompt)
    answer = {k: answer[k] for k in ("old", "new", "plan")}
    clean(answer["plan"])
    updated, diff = patch("solution.py", source, answer)
    require(not reserved(updated), "held_out")
    checks = [sandbox(image, updated, tests) for _ in range(2)]
    require(all(checks), "verification_failed")
    return {
        "id": digest(prompt),
        "scope": task["scope"],
        "repository": task["repository"],
        "family": task["family"],
        "consent": True,
        "file": "solution.py",
        "source": source,
        "instruction": instruction,
        "answer": answer,
        "digest": digest(diff),
        "provider": "teacher",
        "model": teacher["model"],
        "revision": teacher["revision"],
        "usage": usage,
        "profile": digest(image + json.dumps(tests, sort_keys=True)),
        "checks": checks,
        "baseline": False,
        "actions": ["baseline", "generate", "verify", "verify", "queue-review"],
    }


def enqueue(policy, tasks, folder):
    require(0 < len(tasks) <= policy.get("maxTasks", 8) <= 32, "batch_limit")
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for index, task in enumerate(tasks):
        try:
            row = generate(policy, task)
            require(row["digest"] not in policy["revoked"], "revoked")
            path = folder / (row["digest"] + ".json")
            content = json.dumps(row, sort_keys=True)
            with path.open("x", encoding="utf8") as f:
                f.write(content)
            results.append(
                {
                    "path": str(path.resolve()),
                    "family": row["family"],
                    "sha256": digest(content),
                    "reviewed": False,
                }
            )
        except FileExistsError:
            results.append({"index": index, "skipped": "duplicate"})
        except ValueError as error:
            results.append(
                {
                    "index": index,
                    "skipped": str(error)
                    if str(error).isidentifier()
                    else "invalid_reply",
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser()
    for key in ("policy", "tasks", "queue"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text(encoding="utf-8-sig"))
    tasks = json.loads(args.tasks.read_text(encoding="utf-8-sig"))
    print(json.dumps(enqueue(policy, tasks, args.queue), indent=2))


if __name__ == "__main__":
    main()
