"""Resumable transfer of the pinned Magnitude text weights with LFS SHA-256 checks."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import re
import shutil
import time
import urllib.request
from pathlib import Path

from runtime import resource_check

MODEL = "magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF"
REV = "4af51a45a574c17eff8f0565aa6d512eb5e05334"
INDEX_SHA256 = "06c2fa3bb9be4cbc14037135578bff531498e4019e4e74d577d2de0d3542e732"
LOAD_BUDGET = {"minFreeVRAMMiB": 18000, "minFreeRAMMiB": 40000}
TRANSFER_FILE = "dragonfly-transfer.json"


def transfer_path(root):
    # LM Studio reserves manifest.json for its own model metadata.
    legacy = root / "manifest.json"
    return legacy if legacy.exists() else root / TRANSFER_FILE


def budget(root, items):
    remaining = 0
    for item in items:
        file = root / Path(item["path"]).name
        part = file.with_suffix(".gguf.part")
        if file.exists() and part.exists():
            raise ValueError("ambiguous_transfer")
        current = file if file.exists() else part
        size = current.stat().st_size if current.exists() else 0
        if size > item["size"] or (file.exists() and size != item["size"]):
            raise ValueError("invalid_shard_size")
        remaining += item["size"] - size
    free = shutil.disk_usage(root).free
    reserve = 10**10
    blocked = []
    for name, value in LOAD_BUDGET.items():
        try:
            resource_check({name: value})
        except ValueError as reason:
            blocked.append(str(reason))
    return {
        "diskFreeBytes": free,
        "remainingBytes": remaining,
        "reserveBytes": reserve,
        "diskReady": free >= remaining + reserve,
        **LOAD_BUDGET,
        "loadBlockers": blocked,
        "startupTimeoutSeconds": 300,
        "requestTimeoutSeconds": 80,
    }


def verify_index(items):
    rows = sorted((i["path"], i["size"], i["lfs"]["oid"]) for i in items)
    if hashlib.sha256(json.dumps(rows).encode()).hexdigest() != INDEX_SHA256:
        raise ValueError("unexpected_index")


def model_dir(directory):
    directory = directory.resolve()
    source = directory / "IQ2_XXS"
    marker = directory / "installed.json"
    if not marker.exists() or source.exists():
        return source
    target = Path(json.loads(marker.read_text())["path"])
    if not target.is_absolute() or target.parts[-2:] != tuple(MODEL.split("/")):
        raise ValueError("invalid_install_path")
    return target


def download(root, item):
    name = item["path"]
    path = root / Path(name).name
    partial = path.with_suffix(".gguf.part")
    size = item["size"]
    if path.exists() and path.stat().st_size != size:
        raise ValueError("Existing file has unexpected size")
    file = path if path.exists() else partial
    sha = hashlib.sha256()
    if file.exists():
        with file.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256")
    url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"
    print("Starting", name, size, flush=True)
    for attempt in range(20):
        offset = file.stat().st_size if file.exists() else 0
        if offset == size:
            break
        if offset > size:
            raise ValueError("Part too large")
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={offset}-{size - 1}"}
            )
            with (
                urllib.request.urlopen(req, timeout=90) as response,
                partial.open("ab") as output,
            ):
                if (
                    response.status != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {offset}-{size - 1}/{size}"
                ):
                    raise ValueError("Bad range")
                while block := response.read(1024 * 1024):
                    if offset + len(block) > size:
                        raise ValueError("Oversize response")
                    output.write(block)
                    sha.update(block)
                    offset += len(block)
                if offset == size:
                    break
                raise OSError("Short response")
        except (OSError, ValueError, http.client.HTTPException) as exc:
            print(
                name, type(exc).__name__, getattr(exc, "code", ""), attempt, flush=True
            )
            time.sleep(min(60, 2**attempt))
    if (
        not file.exists()
        or file.stat().st_size != size
        or sha.hexdigest() != item["lfs"]["oid"]
    ):
        raise ValueError("Incomplete or invalid shard " + name)
    if file == partial:
        partial.rename(path)
    print("Verified", name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    root = model_dir(args.destination)
    if args.status:
        manifest = json.loads(transfer_path(root).read_text())
        files = list(root.glob("*.gguf*"))
        total = sum(i["size"] for i in manifest["items"])
        received = sum(f.stat().st_size for f in files)
        print(
            json.dumps(
                {
                    "directory": str(root),
                    "revision": manifest["revision"],
                    "bytes": received,
                    "total": total,
                    "percent": round(received * 100 / total, 2),
                    "finishedShards": len(list(root.glob("*.gguf"))),
                    "lockPresent": (root / "transfer.lock").exists(),
                }
            )
        )
        return
    if root.name != "IQ2_XXS":
        raise ValueError("already_installed")
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{MODEL}/tree/{REV}/IQ2_XXS", timeout=30
    ) as response:
        items = json.load(response)
    verify_index(items)
    names = {
        f"IQ2_XXS/DeepSeek-V4.1-Flash-1214-IQ2_XXS-{i:05d}-of-00006.gguf"
        for i in range(1, 7)
    }
    if (
        len(items) != 6
        or {x["path"] for x in items} != names
        or not all(re.fullmatch("[0-9a-f]{64}", x["lfs"]["oid"]) for x in items)
    ):
        raise ValueError("Unexpected manifest")
    report = budget(root, items)
    print(json.dumps(report), flush=True)
    if not report["diskReady"]:
        raise ValueError("Insufficient space")
    if args.preflight:
        return
    lock = root / "transfer.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        transfer_path(root).write_text(
            json.dumps({"model": MODEL, "revision": REV, "items": items}, indent=2)
        )
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda item: download(root, item), items))
        print("All six shards verified", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
