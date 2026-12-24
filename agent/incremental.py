"""Lineage, regression checks and recovery for the local unified model."""

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from gemma_trial import ADAPTER, META, check_adapter
from runtime import require

DEFAULT = "Adapter 2"
KEYS = {"math", "vision", "chat", "repair", "screenshot", "followup"}


def recovery_copy(root, source):
    # Never refresh a known-good snapshot from a subsequently modified source.
    dest = root / "recovery" / "adapter-2"
    if not dest.exists():
        original = check_adapter(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / "adapter"
            staged.mkdir()
            for name in (ADAPTER, META, "adapter_config.json"):
                shutil.copyfile(source / name, staged / name)
            require(check_adapter(staged) == original, "Recovery snapshot changed")
            staged.rename(dest)
    check_adapter(dest)
    return dest


def valid_name(name):
    return isinstance(name, str) and bool(re.fullmatch(r"joint-[0-9]+", name))


ENGINEERING = ("petroleum", "chemical", "electrical", "software")


PETROLEUM = ("drilling", "production", "reservoir")


def engineering_passes(results, topics=ENGINEERING):
    """Require complete counts and no aggregate decline against either reference."""
    if not isinstance(results, dict) or set(results) != set(topics):
        return False
    sums = [0, 0, 0]
    for row in results.values():
        if not isinstance(row, dict):
            return False
        total = row.get("total")
        if type(total) is not int or total <= 0:
            return False
        for i, key in enumerate(("recovery", "before", "after")):
            n = row.get(key)
            if type(n) is not int or not 0 <= n <= total:
                return False
            sums[i] += n
    return sums[2] >= max(sums[:2])


def screen_passes(results):
    subjects = ("text", "component")
    return engineering_passes(results, subjects) and all(
        row["after"] >= max(row["recovery"], row["before"]) for row in results.values()
    )


def approved(meta, recovery_hash, parent_hash=None):
    return assessment_passes(meta, recovery_hash, parent_hash, promotion=True)


def assessment_passes(meta, recovery_hash, parent_hash, *, promotion):
    parent = meta.get("parentName", DEFAULT)
    expected = recovery_hash if parent == DEFAULT else parent_hash
    if not expected or meta.get("parent") != expected:
        return False
    if "parentName" in meta and (
        meta.get("recovery") != recovery_hash or "parentChecks" not in meta
    ):
        return False
    base = meta.get("baseline")
    current = meta.get("parentChecks", base)
    candidate = meta.get("checks")
    for scores in (base, current, candidate):
        if (
            not isinstance(scores, dict)
            or set(scores) != KEYS
            or not all(type(v) is bool for v in scores.values())
        ):
            return False
    if "screenEvaluation" in meta and (
        "petroleumEvaluation" not in meta or not screen_passes(meta["screenEvaluation"])
    ):
        return False
    if "engineeringEvaluation" in meta and not engineering_passes(
        meta["engineeringEvaluation"]
    ):
        return False
    if "petroleumEvaluation" in meta and (
        "engineeringEvaluation" not in meta
        or "softwareEvaluation" not in meta
        or not engineering_passes(meta["petroleumEvaluation"], PETROLEUM)
    ):
        return False
    if "softwareEvaluation" in meta:
        results = meta["softwareEvaluation"]
        if not isinstance(results, dict) or set(results) != {
            "questions",
            "programs",
            "traces",
        }:
            return False
        for result in results.values():
            if not isinstance(result, dict):
                return False
            values = [result.get(k) for k in ("before", "after", "total")]
            if not all(type(n) is int for n in values):
                return False
            before, after, total = values
            if total <= 0 or not 0 <= before <= total or not 0 <= after <= total:
                return False
            if promotion and after < before:
                return False
    return all(
        candidate[k]
        for k in KEYS
        if base[k] or current[k] or k in {"repair", "screenshot", "followup"}
    )


def lineage(name, versions, root_hash, accepted):
    # Only allow descendants of versions explicitly activated in this workspace.
    seen = set()
    chain = []
    while name != DEFAULT:
        require(valid_name(name) and name not in seen, "Invalid version lineage")
        seen.add(name)
        meta = versions.get(name)
        require(isinstance(meta, dict), "Missing parent version")
        parent = meta.get("parentName", DEFAULT)
        require(parent == DEFAULT or valid_name(parent), "Unknown parent")
        if parent != DEFAULT:
            require(
                accepted.get(parent)
                and accepted[parent] == versions.get(parent, {}).get("adapterSHA256"),
                "Parent was not approved",
            )
        require(
            approved(meta, root_hash, accepted.get(parent)),
            "Regression or invalid parent",
        )
        chain.append(meta)
        name = parent
    return chain


def fingerprint(kind, item):
    values = [kind, item["id"], item["question"], item["answer"], item.get("hash")]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def suggest(rows, chain):
    previous = {d for m in chain for d in m.get("approvedExamples", [])}
    ranked = []
    for kind in ("images", "corrections"):
        for r in rows[kind]:
            key = fingerprint(kind, r)
            if key in previous:
                rank = hashlib.sha256(f"{len(chain)}-{key}".encode()).hexdigest()
                ranked.append((rank, r))
    for _, r in sorted(ranked, key=lambda pair: pair[0])[:16]:
        r["replay"] = True
    return previous
