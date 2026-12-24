"""Publish the verified DeepSeek split GGUF in LM Studio's publisher/repo layout."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from download_teacher import (
    MODEL,
    REV,
    TRANSFER_FILE,
    model_dir,
    transfer_path,
    verify_index,
)
from runtime import require
from teacher_check import ready


def check_folder(root, *, rehash):
    require(root.is_dir() and root.resolve() == root, "unexpected_source")
    require(not (root / "transfer.lock").exists(), "transfer_pending")
    files = list(root.iterdir())
    require(all(f.is_file() and f.resolve() == f for f in files), "unexpected_entry")
    metadata = transfer_path(root)
    manifest = json.loads(metadata.read_text())
    require(
        manifest["model"] == MODEL and manifest["revision"] == REV, "unexpected_model"
    )
    items = manifest["items"]
    verify_index(items)
    expected = {Path(i["path"]).name for i in items} | {metadata.name}
    require({f.name for f in files} == expected, "unexpected_files")
    require(ready(root), "incomplete_shards")
    if rehash:
        for item in items:
            with (root / Path(item["path"]).name).open("rb") as f:
                require(
                    hashlib.file_digest(f, "sha256").hexdigest() == item["lfs"]["oid"],
                    "checksum_failed",
                )


def migrate_metadata(root):
    legacy = root / "manifest.json"
    if legacy.exists():
        require(not os.path.lexists(root / TRANSFER_FILE), "unexpected_files")
        legacy.rename(root / TRANSFER_FILE)


def publish(directory, library):
    directory = directory.resolve(strict=True)
    library = library.resolve(strict=True)
    source = directory / "IQ2_XXS"
    target = library / MODEL
    require(
        library.is_dir() and library.stat().st_dev == directory.stat().st_dev,
        "wrong_volume",
    )
    require(target.parent.resolve() == target.parent, "unexpected_publisher")
    marker = directory / "installed.json"
    if not source.exists() and marker.is_file():
        require(model_dir(directory) == target, "different_install")
        check_folder(target, rehash=False)
        migrate_metadata(target)
        return target
    require(not os.path.lexists(target), "destination_exists")
    # A successful downloader writes this line only after validating every SHA-256
    # and renaming each .part. On manual recovery without the log, hash again.
    log = directory / "transfer.log"
    logged = log.is_file() and log.read_bytes().rstrip().endswith(
        b"All six shards verified"
    )
    check_folder(source, rehash=not logged)
    if logged and any(
        f.stat().st_mtime_ns > log.stat().st_mtime_ns for f in source.iterdir()
    ):
        check_folder(source, rehash=True)
    target.parent.mkdir(exist_ok=True)
    require(
        target.parent.resolve() == target.parent and target.parent.is_dir(),
        "unexpected_publisher",
    )
    require(
        source.resolve() == source and source.parent == directory, "unexpected_source"
    )
    require(
        target.resolve() == target and target.parent.parent == library,
        "unexpected_target",
    )
    record = {"path": str(target), "revision": REV}
    if marker.exists():
        require(json.loads(marker.read_text()) == record, "different_install")
    else:
        with marker.open("x") as f:
            json.dump(record, f)
    require(not os.path.lexists(target), "destination_exists")
    require(not (source / "transfer.lock").exists(), "transfer_pending")
    migrate_metadata(source)
    # Same-volume rename publishes all shards at once. Windows refuses overwrites.
    source.rename(target)
    check_folder(target, rehash=False)
    return target


def inventory(lms):
    data = json.loads(subprocess.check_output([str(lms), "ls", "--json"], timeout=30))
    return sorted(
        {
            m["modelKey"]
            for m in data
            if Path(m.get("path", "")).parent.as_posix().lower() == MODEL.lower()
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--lms", default="lms")
    parser.add_argument("--check-with", nargs=2, metavar=("MAGNITUDE_CLI", "IMAGE"))
    parser.add_argument("--wait-hours", type=float, default=0)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_hours * 3600
    source = args.directory / "IQ2_XXS"
    if (source / "transfer.lock").exists():
        print(
            json.dumps({"waiting": str(source), "target": str(args.library / MODEL)}),
            flush=True,
        )
    while (source / "transfer.lock").exists():
        require(time.monotonic() < deadline, "transfer_pending")
        time.sleep(15)
    for attempt in range(10):
        try:
            target = publish(args.directory, args.library)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(10)
    print(json.dumps({"installed": str(target)}), flush=True)
    for attempt in range(12):
        try:
            keys = inventory(args.lms)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            keys = []
        if keys:
            break
        if attempt < 11:
            time.sleep(10)
    print(json.dumps({"lmStudioModels": keys, "indexed": bool(keys)}), flush=True)
    if args.check_with:
        checker = Path(__file__).with_name("teacher_check.py")
        with (args.directory / "verification.log").open("ab") as log:
            result = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(checker),
                    str(args.directory),
                    *args.check_with,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        print(json.dumps({"magnitudeCheckExit": result.returncode}), flush=True)


if __name__ == "__main__":
    main()
