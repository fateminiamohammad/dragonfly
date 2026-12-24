"""Small offline integration check against a real Core checkpoint."""

import argparse
import json
import statistics
import time
from unittest.mock import patch

from dragonfly.api import create_app
from dragonfly.batching import Worker
from dragonfly.engine import Engine
from fastapi.testclient import TestClient
from runtime import route

CASES = [
    ("Please explain how this parser handles nested delimiters", "explain"),
    ("Change the default timeout to five seconds", "edit"),
    ("Find and fix the null pointer exception in our loader", "debug"),
    ("do that thing again", "unclear"),
    ("Why does this function use a lock?", "explain"),
    ("add a validation rule to this form", "edit"),
    ("fix the crash on an empty list", "debug"),
    ("make it better somehow", "unclear"),
]


RESERVED = [
    ("what does this regex match?", "explain"),
    ("walk me through the existing payment handler", "explain"),
    ("can you add a search field to the list", "edit"),
    ("rename this parameter to account_id", "edit"),
    ("the parser crashes with malformed XML, fix it", "debug"),
    ("repair the broken pagination test", "debug"),
    ("continue", "unclear"),
    ("update it somehow", "unclear"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    model = Engine.load(args.checkpoint, "cpu")
    with TestClient(create_app(Worker(model))) as client:

        def post(port, path, body, key, timeout=10):
            response = client.post(path, json=body)
            response.raise_for_status()
            return response.json()

        def evaluate(cases, threshold):
            rows = []
            for task, expected in cases:
                start = time.monotonic()
                try:
                    prediction = route(
                        {
                            "core": 1,
                            "threshold": threshold,
                            "local": {"model": "fixture"},
                        },
                        task,
                    )["intent"]
                except ValueError as exc:
                    if str(exc) != "clarification_required":
                        raise
                    prediction = "unclear"
                rows.append(
                    (expected, prediction, round((time.monotonic() - start) * 1000, 2))
                )
            return rows

        with patch("runtime.request", post):
            scores = {
                threshold: sum(a == b for a, b, _ in evaluate(CASES, threshold))
                for threshold in (0.4, 0.55, 0.65, 0.75, 0.85)
            }
            threshold = max(scores, key=lambda t: (scores[t], t))
            rows = evaluate(RESERVED, threshold)
        print(
            json.dumps(
                {
                    "rows": rows,
                    "dev": scores,
                    "threshold": threshold,
                    "abstentions": sum(b == "unclear" for _, b, _ in rows),
                    "correct": sum(a == b for a, b, _ in rows),
                    "fixed": sum(a == "edit" for a, _, _ in rows),
                    "median_ms": statistics.median(x[2] for x in rows),
                }
            )
        )


if __name__ == "__main__":
    main()
