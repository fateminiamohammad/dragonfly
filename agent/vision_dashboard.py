"""Loopback-only vision dataset editor and training controller."""

import argparse
import base64
import hashlib
import io
import json
import re
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

from runtime import require
from vision_train import identity, read_rows

HERE = Path(__file__).resolve().parent
LIMIT = 12 * 1024**2


def normalize(encoded, *, edge=1536):
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        raw = base64.b64decode(encoded, validate=True)
        require(0 < len(raw) <= 8 * 1024**2, "Image exceeds 8 MB")
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as img:
            require(
                img.width * img.height <= 16000000
                and not getattr(img, "is_animated", False),
                "Use a still image up to 16 megapixels",
            )
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((edge, edge))
            img.info.clear()
            out = io.BytesIO()
            img.save(out, format="PNG")
            return out.getvalue()
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Use a valid PNG, JPEG or WebP image") from exc


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj), encoding="utf8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def gpu():
    try:
        vals = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=4,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return list(map(int, vals.strip().split(",")))
    except (OSError, ValueError, subprocess.SubprocessError):
        return [0, 0]


class Studio:
    def __init__(self, root, base):
        self.root = root
        self.base = base
        self.db = root / "examples.db"
        root.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.token = secrets.token_urlsafe(32)
        self.process = None
        self.job = None
        self.jobs = root / "runs"
        self.jobs.mkdir(exist_ok=True)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS examples(id INTEGER PRIMARY KEY AUTOINCREMENT,hash TEXT UNIQUE,image BLOB,question TEXT,answer TEXT,split TEXT)"
            )
            db.execute("PRAGMA secure_delete=ON")

    def watch(self, proc):
        proc.wait()
        with self.lock:
            if proc is self.process:
                self.refresh()

    def refresh(self):
        if self.process is None or self.process.poll() is None:
            return
        code = self.process.returncode
        state = {0: "Completed", 2: "Cancelled"}.get(code, "Failed")
        error = ""
        if state == "Failed":
            lines = (
                (self.job / "worker.log")
                .read_text(errors="replace")
                .strip()
                .splitlines()
            )
            error = lines[-1][:350] if lines else "Worker stopped. Check worker.log."
        write(self.job / "end.json", {"state": state, "error": error})
        self.process = None

    def state(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.row_factory = sqlite3.Row
            examples = [
                dict(r)
                for r in db.execute(
                    "SELECT id,question,answer,split FROM examples ORDER BY id DESC"
                )
            ]
        runs = []
        for folder in sorted(self.jobs.glob("run-*"), reverse=True)[:30]:
            info = read(folder / "job.json")
            if not info:
                continue
            progress = read(folder / "progress.json")
            end = read(folder / "end.json")
            state = "Running" if self.process and folder == self.job else "Interrupted"
            runs.append(
                {
                    "id": folder.name,
                    "state": state,
                    "started": info["started"],
                    "count": len(info["examples"]),
                    "epochs": info["epochs"],
                    "parent": info.get("parent"),
                    "path": str(
                        self.jobs / (info.get("parent") or folder.name) / "adapter"
                    ),
                    **progress,
                    **end,
                }
            )
        return {
            "examples": examples,
            "runs": runs,
            "busy": self.process is not None,
            "gpu": gpu(),
            "root": str(self.root),
            "locked": (
                Path(tempfile.gettempdir()) / "dragonfly-agent-gpu.lock"
            ).exists(),
        }

    def handle(self, action, data):
        with self.lock:
            self.refresh()
            if action == "state":
                return self.state()
            if action == "cancel":
                require(
                    self.process is not None and data.get("id") == self.job.name,
                    "No matching job",
                )
                (self.job / "cancel").touch()
                return {}
            require(self.process is None, "Wait for training to finish")
            if action in ("train", "compare"):
                parent = None
                if action == "train":
                    require(data.get("approved") is True, "Confirm permission to train")
                else:
                    parent = data.get("parent")
                    require(
                        isinstance(parent, str) and re.fullmatch(r"run-[0-9]+", parent),
                        "Invalid adapter",
                    )
                    require(
                        read(self.jobs / parent / "end.json").get("state")
                        == "Completed"
                        and (self.jobs / parent / "adapter").is_dir(),
                        "Unknown adapter",
                    )
                epochs = 1 if parent else data.get("epochs")
                require(
                    type(epochs) is int and 1 <= epochs <= 5, "Choose 1 to 5 epochs"
                )
                rows = read_rows(self.root)
                if parent:
                    tests = [r for r in rows if r["split"] == "test"]
                    require(tests, "Add a test image first")
                    old = read(self.jobs / parent / "adapter" / "candidate.json")
                    require(
                        "trainingImages" in old
                        and not set(old["trainingImages"]).intersection(
                            r["hash"] for r in tests
                        ),
                        "A test image was used to train this adapter",
                    )
                else:
                    require(
                        any(r["split"] == "train" for r in rows), "Add a training image"
                    )
                require(
                    not (
                        Path(tempfile.gettempdir()) / "dragonfly-agent-gpu.lock"
                    ).exists(),
                    "GPU busy. Close the other training or interactive session.",
                )
                require(gpu()[0] >= 16500, "Free at least 16,500 MiB on GPU 0")
                job = self.jobs / ("run-" + str(time.time_ns()))
                job.mkdir()
                write(
                    job / "job.json",
                    {
                        "examples": [identity(r) for r in rows],
                        "epochs": epochs,
                        "parent": parent,
                        "started": time.time(),
                    },
                )
                with (job / "worker.log").open("w") as log:
                    self.process = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(HERE / "vision_train.py"),
                            str(self.base),
                            str(self.root),
                            str(job),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                self.job = job
                Thread(target=self.watch, args=(self.process,), daemon=True).start()
                return {"id": job.name}
            with closing(sqlite3.connect(self.db)) as db, db:
                key = data.get("id")
                if key is not None:
                    require(
                        type(key) is int
                        and db.execute(
                            "SELECT 1 FROM examples WHERE id=?", (key,)
                        ).fetchone(),
                        "Unknown example",
                    )
                if action == "delete":
                    require(key is not None, "Missing example")
                    db.execute("DELETE FROM examples WHERE id=?", (key,))
                    return {}
                require(action == "save", "Invalid action")
                fields = []
                for name in ("question", "answer"):
                    value = data.get(name)
                    require(
                        isinstance(value, str)
                        and 0 < len(value.strip()) <= 2000
                        and "<|" not in value
                        and "|>" not in value
                        and "\0" not in value,
                        "Use plain text, 1 to 2000 characters per field",
                    )
                    fields.append(value.strip())
                split = data.get("split")
                require(split in ("train", "test"), "Invalid split")
                if key is not None:
                    db.execute(
                        "UPDATE examples SET question=?,answer=?,split=? WHERE id=?",
                        (*fields, split, key),
                    )
                else:
                    require(isinstance(data.get("image"), str), "Choose an image")
                    image = normalize(data["image"])
                    require(
                        db.execute("SELECT count(*) FROM examples").fetchone()[0] < 500,
                        "Dataset limit is 500 images",
                    )
                    require(
                        db.execute(
                            "SELECT coalesce(sum(length(image)),0) FROM examples"
                        ).fetchone()[0]
                        + len(image)
                        <= 512 * 1024**2,
                        "Dataset limit is 512 MB",
                    )
                    try:
                        db.execute(
                            "INSERT INTO examples(hash,image,question,answer,split) VALUES(?,?,?,?,?)",
                            (hashlib.sha256(image).hexdigest(), image, *fields, split),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(
                            "That image is already in the dataset. Edit it instead."
                        ) from exc
            return {}


class Handler(BaseHTTPRequestHandler):
    assets = HERE / "vision_ui"

    def log_message(self, *args):
        pass

    def reply(self, code, obj, mime="application/json"):
        blob = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        for k, v in {
            "Content-Type": mime,
            "Content-Length": str(len(blob)),
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        }.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(blob)

    def allowed(self):
        host = "127.0.0.1:" + str(self.server.server_port)
        return self.headers.get("Host") == host and (
            self.command == "GET" or self.headers.get("Origin") == "http://" + host
        )

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {})
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/style.css": ("style.css", "text/css"),
            "/app.js": ("app.js", "text/javascript"),
        }
        files.update(getattr(self, "extra_assets", {}))
        if self.path not in files:
            return self.reply(404, {})
        name, mime = files[self.path]
        self.reply(200, (self.assets / name).read_bytes(), mime)

    def do_POST(self):
        studio = self.server.studio
        if not self.allowed() or self.headers.get("Content-Type") != "application/json":
            return self.reply(403, {})
        if self.path == "/session":
            return self.reply(200, {"token": studio.token})
        if not secrets.compare_digest(
            self.headers.get("Authorization", ""), "Bearer " + studio.token
        ):
            return self.reply(403, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            limit = (
                getattr(self, "send_limit", LIMIT) if self.path == "/send" else LIMIT
            )
            require(0 < size <= limit, "Invalid upload size")
            data = json.loads(self.rfile.read(size))
            require(isinstance(data, dict), "Invalid request")
            if self.path == "/image":
                require(type(data.get("id")) is int, "Missing image")
                slot = data.get("index", 0)
                require(
                    type(slot) is int and 0 <= slot < getattr(self, "image_slots", 1),
                    "Invalid image index",
                )
                column = "image2" if slot else "image"
                with closing(sqlite3.connect(studio.db)) as db, db:
                    row = db.execute(
                        f"SELECT {column} FROM examples WHERE id=?", (data["id"],)
                    ).fetchone()
                require(row and row[0], "Image removed")
                return self.reply(200, row[0], "image/png")
            result = studio.handle(self.path[1:], data)
        except (ValueError, TypeError, RecursionError) as exc:
            return self.reply(400, {"error": str(exc)[:200]})
        except (OSError, sqlite3.Error):
            return self.reply(500, {"error": "Local storage or worker error"})
        self.reply(200, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--port", type=int, default=3211)
    args = p.parse_args()
    base = args.base.resolve(strict=True)
    root = args.root.resolve()
    require(
        not root.is_relative_to(HERE.parent) and not root.is_relative_to(base),
        "Choose an external dataset directory",
    )
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.studio = Studio(root, base)
        print(
            "Vision Training Dashboard at http://127.0.0.1:" + str(args.port),
            flush=True,
        )
        server.serve_forever()
