"""Single-user dashboard tools. Requests are explicit, bounded and scoped to a tab."""

import http.client
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from agent_mode import project, project_request
from runtime import require
from tool_web import search, webpage

NAMES = ("search", "browse", "files", "git", "terminal", "python", "mcp")
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def isolate(kind, code):
    image = subprocess.check_output(
        ["docker", "image", "inspect", "python:3-alpine", "--format", "{{.Id}}"],
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=10,
        creationflags=HIDDEN,
    ).strip()
    require(
        re.fullmatch("sha256:[a-f0-9]{64}", image), "Install python:3-alpine in Docker"
    )
    name = "df-tool-" + uuid.uuid4().hex
    # Collect output in a size-limited file on the container's ephemeral filesystem.
    harness = """import resource,subprocess,sys
resource.setrlimit(resource.RLIMIT_FSIZE,(65536,65536))
with open('output','w+b') as f:
    p=subprocess.run(sys.argv[1:],stdout=f,stderr=subprocess.STDOUT)
    f.seek(0)
    sys.stdout.buffer.write(f.read(65536))
sys.exit(p.returncode)
"""
    args = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "--name",
        name,
        "-i",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=24",
        "--memory=192m",
        "--cpus=1",
        "--log-driver=none",
        "--user=65534:65534",
        "--tmpfs=/work:rw,noexec,nosuid,size=8m,mode=1777",
        "-w",
        "/work",
        "--entrypoint=python",
        image,
        "-I",
        "-c",
        harness,
    ]
    args += ["python", "-I", "-"] if kind == "python" else ["/bin/sh", "-s"]
    try:
        result = subprocess.run(
            args,
            check=False,
            input=code.encode(),
            capture_output=True,
            timeout=18,
            creationflags=HIDDEN,
        )
        require(result.returncode != 125, "Docker could not start the sandbox")
        return f"Exit code {result.returncode}\n" + result.stdout.decode(
            "utf8", "replace"
        )
    finally:
        subprocess.run(
            ["docker", "rm", "-f", name],
            check=False,
            capture_output=True,
            timeout=10,
            creationflags=HIDDEN,
        )


def servers(root):
    config = root / "mcp.json"
    items = (
        json.loads(config.read_text(encoding="utf-8-sig")) if config.exists() else {}
    )
    require(isinstance(items, dict), "Invalid mcp.json")
    items["local"] = {
        "command": [
            sys.executable,
            "-I",
            str(Path(__file__).with_name("local_mcp.py").resolve()),
        ],
        "tools": ["time"],
    }
    return items


def mcp(root, text):
    parts = text.split(None, 1)
    server, _, tool = parts[0].partition("/")
    cfg = servers(root).get(server)
    require(
        cfg and tool and tool in cfg["tools"],
        "Use a registered server/tool, for example local/time {}",
    )
    args = json.loads(parts[1]) if len(parts) == 2 else {}
    require(isinstance(args, dict), "MCP arguments must be a JSON object")
    command = cfg["command"]
    require(
        isinstance(command, list)
        and command
        and Path(command[0]).is_absolute()
        and Path(command[0]).suffix.lower() not in (".bat", ".cmd"),
        "Use an absolute executable in mcp.json",
    )
    env = {
        key: os.environ[key]
        for key in ("PATH", "SystemRoot", "TEMP", "TMP", "LANG")
        if key in os.environ
    }
    env.update(cfg.get("env", {}))
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        cwd=root,
        env=env,
        creationflags=HIDDEN,
    ) as proc:
        timer = threading.Timer(20, proc.kill)
        timer.start()

        def rpc(method, params, number=None):
            msg = {"jsonrpc": "2.0", "method": method, "params": params}
            if number:
                msg["id"] = number
            proc.stdin.write(json.dumps(msg).encode() + b"\n")
            proc.stdin.flush()
            if not number:
                return None
            for _ in range(64):
                line = proc.stdout.readline(262145)
                require(
                    line and len(line) <= 262144, "MCP timeout or oversized response"
                )
                reply = json.loads(line)
                if reply.get("id") == number:
                    require("result" in reply, "MCP rejected the request")
                    return reply["result"]
            raise ValueError("MCP server did not respond")

        try:
            init = rpc(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "dragonfly", "version": "1.0"},
                },
                1,
            )
            require(
                init.get("protocolVersion")
                in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"),
                "Unsupported MCP version",
            )
            rpc("notifications/initialized", {})
            result = rpc("tools/call", {"name": tool, "arguments": args}, 2)
            require(not result.get("isError"), "MCP tool returned an error")
            content = "\n".join(
                c["text"] for c in result.get("content", []) if c.get("type") == "text"
            )
            return content or json.dumps(
                result.get("structuredContent", {}), ensure_ascii=False
            )
        finally:
            timer.cancel()
            proc.kill()


def execute(root, kind, text):
    try:
        if kind == "search":
            value = search(text)
        elif kind == "browse":
            value = webpage(text)
        elif kind in ("terminal", "python"):
            value = isolate(kind, text)
        elif kind == "mcp":
            value = mcp(root, text)
        else:
            require(
                kind in ("files", "git") and project(),
                "Configure DF_AGENT_REPO and DF_TOKEN first",
            )
            data = project_request("/inspect", {"kind": kind})
            value = (
                data["base"]
                + "\n"
                + (
                    data["history"]
                    if kind == "git"
                    else "\n\n".join(
                        name + "\n" + src for name, src in data["files"].items()
                    )
                )
            )
    except (
        OSError,
        subprocess.SubprocessError,
        http.client.HTTPException,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        raise ValueError(
            f"{kind} failed. Check the tool configuration or service availability."
        ) from exc
    return value[:32000] + ("\n[Output truncated]" if len(value) > 32000 else "")


class ToolBox:
    def __init__(self, root):
        self.root = root
        self.sessions = {}
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(2)

    def handle(self, action, data):
        with self.lock:
            now = time.monotonic()
            self.sessions = {
                k: v for k, v in self.sessions.items() if v["expires"] > now
            }
            key = data.get("session", "")
            require(isinstance(key, str), "Invalid tool session")
            if action == "tool-settings":
                modes = data.get("modes")
                require(
                    isinstance(modes, dict)
                    and all(
                        k in NAMES and v in ("manual", "auto") for k, v in modes.items()
                    ),
                    "Invalid permissions",
                )
                self.sessions.pop(key, None)
                if not modes:
                    return {"session": ""}
                require(len(self.sessions) < 32, "Too many active tool sessions")
                key = secrets.token_hex(24)
                self.sessions[key] = {
                    "modes": modes,
                    "expires": now + 3600,
                    "pending": None,
                }
                return {"session": key}
            session = self.sessions.get(key)
            require(session, "Enable tools again. Permissions expire after one hour.")
            if action == "tool-cancel":
                if session["pending"] and session["pending"][0] == data.get("ticket"):
                    session["pending"] = None
                return {}
            if action == "tool-approve":
                pending = session["pending"]
                require(
                    pending and pending[0] == data.get("ticket") and pending[1] > now,
                    "Approval expired. Preview the request again.",
                )
                session["pending"] = None
                kind, text = pending[2:]
            else:
                require(action == "tool-run", "Unknown tool action")
                kind = data.get("kind")
                require(
                    isinstance(kind, str) and kind in session["modes"],
                    "Enable this tool first",
                )
                text = data.get("input", "")
                require(
                    isinstance(text, str) and len(text) <= 6000 and "\0" not in text,
                    "Use up to 6000 characters",
                )
                if kind in ("files", "git"):
                    require(
                        project(), "Project access needs DF_AGENT_REPO and DF_TOKEN"
                    )
                    text = project()
                else:
                    require(text.strip(), "Enter a tool input")
                if session["modes"][kind] == "manual" or data.get("suggested") is True:
                    ticket = secrets.token_hex(20)
                    session["pending"] = (ticket, now + 120, kind, text)
                    return {"ticket": ticket, "kind": kind, "input": text}
        require(self.slots.acquire(False), "Two tools are already running")
        try:
            return {"kind": kind, "output": execute(self.root, kind, text)}
        finally:
            self.slots.release()
