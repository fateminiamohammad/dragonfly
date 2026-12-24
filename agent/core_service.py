"""Private loopback bridge to the Core worker, document reader and NA models."""

import json
import secrets
import time

import service_inputs
from runtime import require


def parse(data, text_field):
    require(
        isinstance(data, dict)
        and set(data) - {"workflow", "system"}
        == {"model", "turns", "stream", "limit", "temperature", "top_p"},
        "Invalid generation request",
    )
    require(
        data["model"] in ("dragonfly-core", "dragonfly-core-steps"), "Unknown model"
    )
    require(
        type(data["stream"]) is bool
        and type(data["limit"]) is int
        and 1 <= data["limit"] <= 1024,
        "Invalid limit",
    )
    require(
        type(data["temperature"]) in (float, int) and 0 <= data["temperature"] <= 2,
        "Invalid temperature",
    )
    require(
        type(data["top_p"]) in (float, int) and 0 < data["top_p"] <= 1, "Invalid top_p"
    )
    require(
        data.get("workflow", "auto") in ("auto", "steps", "direct"), "Invalid workflow."
    )
    turns = data["turns"]
    require(isinstance(turns, list) and 1 <= len(turns) <= 8, "Invalid history")
    if data.get("system"):
        data["system"] = text_field(data["system"], 6000)
    require(isinstance(data.get("system", ""), str), "Invalid system message.")
    length = len(data.get("system", ""))
    for i, t in enumerate(turns):
        keys = {"question", "answer"} if i < len(turns) - 1 else {"question"}
        require(
            isinstance(t, dict)
            and set(t) - {"files"} == keys
            and isinstance(t.get("files", []), list),
            "Invalid turn",
        )
        for k in keys:
            t[k] = text_field(t[k], 6000)
            t[k].encode("utf8")
            length += len(t[k])
    require(length <= 8500, "History too long")
    return turns


def complete(chat, data, turns, report, goal):
    selection = {"mode": "auto"}
    options = {k: data[k] for k in ("limit", "temperature", "top_p", "stream")}
    options.update(api=True, report=report)
    mode = (
        "steps"
        if data["model"] == "dragonfly-core-steps"
        else data.get("workflow", "auto")
    )
    flow = chat.start_flow(
        {"workflow": {"mode": mode}},
        goal,
        selection,
        has_image=bool(turns[-1].get("image")),
    )
    chat.ensure_model()
    if flow:
        report({"steps": [s["routing"]["model"] for s in flow.snapshot()["steps"]]})
        answer, route = chat.run_steps(None, turns, flow, None, final_options=options)
    else:
        answer, route = chat.routed_answer(turns, selection, goal, **options)
    report(
        {
            "done": True,
            "adapter": route["model"],
            "answer": answer if not data["stream"] else "",
        }
    )


def handle(handler, text_field):
    chat = handler.server.studio
    host = "127.0.0.1:" + str(handler.server.server_port)
    try:
        key = (chat.root / "core-service.key").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return handler.reply(404, {})
    if not (
        len(key) >= 32
        and handler.headers.get("Host") == host
        and "Origin" not in handler.headers
        and handler.headers.get("Authorization", "").isascii()
        and secrets.compare_digest(
            handler.headers.get("Authorization", ""), "Bearer " + key
        )
    ):
        return handler.reply(403, {})
    try:
        length = int(handler.headers.get("Content-Length", "0"))
        require(
            0 < length <= 68 * 1024**2
            and handler.headers.get_content_type() == "application/json",
            "Invalid payload",
        )
        data = json.loads(handler.rfile.read(length))
        if handler.path == "/internal/decisions":
            try:
                result = service_inputs.decide(chat, data)
            except ValueError as exc:
                if any(
                    msg in str(exc)
                    for msg in (
                        "checkpoint",
                        "not configured",
                        "Dragonfly stopped",
                        "No NA ",
                    )
                ):
                    return handler.reply(
                        503, {"error": "Selected NA checkpoint unavailable."}
                    )
                raise
            return handler.reply(200, result)
        if handler.path == "/internal/preview":
            service_inputs.uploads([data])
            return handler.reply(200, chat.handle("extract", data))
        turns = parse(data, text_field)
        goal = turns[-1]["question"]
        if data.get("system"):
            turns[0]["question"] = data["system"] + "\n\n" + turns[0]["question"]
        if any(t.get("files") for t in turns):
            with chat.lock:
                if chat.busy or chat.external_gpu():
                    return handler.reply(429, {"error": "Core is busy"})
            service_inputs.attach(chat, turns)
    except (TypeError, RecursionError, UnicodeError, json.JSONDecodeError):
        return handler.reply(400, {"error": "Invalid model input"})
    except ValueError as exc:
        return handler.reply(
            429 if "Another attachment" in str(exc) else 400, {"error": str(exc)[:190]}
        )
    except (RuntimeError, OSError):
        return handler.reply(503, {"error": "Local reader or model unavailable."})

    with chat.lock:
        busy = chat.busy or chat.external_gpu()
        if not busy:
            chat.busy = True
            chat.phase = "Serving local API"
    if busy:
        return handler.reply(429, {"error": "Core is busy"})

    connected = True

    def report(event):
        nonlocal connected
        if connected:
            try:
                handler.wfile.write(json.dumps(event).encode() + b"\n")
                handler.wfile.flush()
            except OSError:
                # Drain the worker to its terminal event even after HTTP disconnect.
                connected = False

    try:
        handler.connection.settimeout(20)
        handler.send_response(200)
        handler.send_header("Content-Type", "application/x-ndjson")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        try:
            complete(chat, data, turns, report, goal)
        except (RuntimeError, ValueError, TypeError, KeyError, OSError) as error:
            report(
                {
                    "error": "context_length_exceeded"
                    if "Context too long" in str(error)
                    else "generation_failed"
                }
            )
    finally:
        with chat.lock:
            chat.last = time.monotonic()
            chat.phase = "Ready" if chat.proc and chat.proc.poll() is None else "Idle"
            chat.busy = False
