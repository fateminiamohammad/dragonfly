"""Exclude benchmark content from retrieval and learning, including renamed cases."""

import hashlib
import json
from pathlib import Path

PATH = Path(__file__).with_name("heldout.json")
CASES = json.loads(PATH.read_text(encoding="utf8"))["cases"]


def key(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


BLOCKED = {key(case[field]) for case in CASES for field in ("instruction", "source")}
FAMILIES = {case["family"] for case in CASES}


def reserved(*values):
    return any(key(value) in BLOCKED for value in values)
