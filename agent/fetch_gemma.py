"""Fetch only the trainable Gemma checkpoint matching the 12B GGUF in the demo."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import shutil
import time
import urllib.request
from pathlib import Path

REPO = "abacusai/Gemma-4-12B-Uncensored"
REVISION = "dc434e274d608a8bf0e6904a2c8bf155b4afec70"
WEIGHTS = "model.safetensors"
SIZE = 23919549408
SHA = "c5d01a8e9e94f39dc522458850e67fb2720979c9953cb8783eeac3c8af1926c2"
FILES = (
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer_config.json",
    "tokenizer.json",
    "processor_config.json",
    "LICENSE",
    WEIGHTS,
)


def fetch(root, item):
    name = item["rfilename"]
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    dest = root / name
    size = item["size"]
    partial = root / (name + ".part")
    if not dest.exists():
        if name == WEIGHTS:
            chunk = 128 * 1024**2
            resume = partial.exists() and partial.stat().st_size == size
            with partial.open("ab") as f:
                if f.tell() > size:
                    raise ValueError("oversized partial")
                f.truncate(size)

            def part(start):
                end = min(size, start + chunk) - 1
                done = root / f"part-{start}.done"
                if (
                    resume
                    and done.exists()
                    and done.read_text() == str(end - start + 1)
                ):
                    return
                for attempt in range(8):
                    try:
                        spec = f"bytes={start}-{end}"
                        req = urllib.request.Request(url, headers={"Range": spec})
                        with (
                            urllib.request.urlopen(req, timeout=70) as res,
                            partial.open("r+b") as stream,
                        ):
                            if (
                                res.status != 206
                                or res.headers.get("Content-Range")
                                != f"bytes {start}-{end}/{size}"
                            ):
                                raise ValueError("unexpected_range")
                            stream.seek(start)
                            while data := res.read(1024**2):
                                if stream.tell() + len(data) > end + 1:
                                    raise ValueError("oversize")
                                stream.write(data)
                            if stream.tell() != end + 1:
                                raise OSError("short_read")
                        done.write_text(str(end - start + 1))
                        print("completed", start, end + 1, flush=True)
                        return
                    except (OSError, http.client.HTTPException, ValueError) as err:
                        print(
                            "retry",
                            start,
                            type(err).__name__,
                            getattr(err, "code", ""),
                            flush=True,
                        )
                        time.sleep(min(2**attempt, 30))
                raise RuntimeError("transfer_failed")

            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                list(pool.map(part, range(0, size, chunk)))
        else:
            with (
                urllib.request.urlopen(url, timeout=60) as res,
                partial.open("wb") as f,
            ):
                shutil.copyfileobj(res, f)
    path = dest if dest.exists() else partial
    if path.stat().st_size != size:
        raise ValueError("invalid_file")
    with path.open("rb") as f:
        if "lfs" in item:
            valid = (
                hashlib.file_digest(f, "sha256").hexdigest() == item["lfs"]["sha256"]
            )
        else:
            valid = (
                hashlib.sha1(f"blob {size}\0".encode() + f.read()).hexdigest()
                == item["blobId"]
            )
    if not valid:
        if name == WEIGHTS and path == partial:
            # Discard only our own range markers so a retry repairs corrupt bytes.
            for start in range(0, size, chunk):
                (root / f"part-{start}.done").unlink(missing_ok=True)
        raise ValueError("checksum_failed " + name)
    if path == partial:
        partial.rename(dest)
    print("Verified", name, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    root = p.parse_args().folder.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("external_output_required")
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true",
        timeout=30,
    ) as r:
        info = json.load(r)
    items = {f["rfilename"]: f for f in info["siblings"]}
    if (
        info["sha"] != REVISION
        or items[WEIGHTS]["size"] != SIZE
        or items[WEIGHTS]["lfs"]["sha256"] != SHA
    ):
        raise ValueError("unexpected_weights")
    if (
        shutil.disk_usage(root).free
        < (0 if (root / WEIGHTS).exists() else SIZE) + 8 * 10**9
    ):
        raise ValueError("disk_budget")
    lock = root / "gemma-transfer.lock"
    lock.touch(exist_ok=False)
    try:
        for name in FILES:
            fetch(root, items[name])
        (root / "verified.json").write_text(
            json.dumps({"repo": REPO, "revision": REVISION, "sha256": SHA})
        )
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
