"""Exercise MVC with synthetic inputs. Live mode needs idle Core and all checkpoints."""

import argparse
import json
import time
from http.client import HTTPConnection
from pathlib import Path


def check(home, live):
    key = (home / "api.key").read_text().strip()
    request = {
        "model": "dragonfly-core",
        "messages": [
            {
                "role": "user",
                "content": "What is reservoir porosity? Use two short sentences.",
            }
        ],
        "max_tokens": 80,
    }

    def send(data=None, expected=200, token=key, path=None):
        conn = HTTPConnection("127.0.0.1", 3214, timeout=600)
        payload = json.dumps(data) if data is not None else None
        conn.request(
            "POST" if payload else "GET",
            path or ("/v1/chat/completions" if payload else "/v1/models"),
            payload,
            {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        assert response.status == expected, (expected, response.status)
        return response

    def read(*args, **kw):
        with send(*args, **kw) as response:
            return json.load(response)

    assert read(expected=401, token="bad")["error"]["code"] == "invalid_api_key"
    catalog = read()["data"]
    assert [m["id"] for m in catalog] == [
        "dragonfly-" + name for name in ("atlas", "forge", "swift", "prism", "circuit")
    ]
    for m in catalog:
        for id_ in [m["id"], *m["aliases"]]:
            assert read(path="/v1/models/" + id_)["id"] == m["id"]
    assert (
        read(dict(request, model="../wrong"), 404)["error"]["code"] == "model_not_found"
    )
    for change in (
        {"tools": []},
        {"max_tokens": 99999},
        {"messages": []},
        {"n": 2},
        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
    ):
        assert "error" in read({**request, **change}, 400)
    for part in [
        {"type": "image_url", "image_url": {"url": "https://example.org/image.png"}},
        {"type": "file", "file": {"filename": "../private.txt", "file_data": "YQ=="}},
        {"type": "file", "file": {"file_id": "unknown"}},
    ]:
        assert "error" in read(
            dict(request, messages=[{"role": "user", "content": [part]}]), 400
        )
    assert "error" in read(dict(request, model="dragonfly-swift"), 400)
    assert "error" in read({"model": "dragonfly-atlas"}, 400, path="/v1/decisions")
    print("Authentication, model discovery and invalid requests passed.")
    if not live:
        return
    import base64

    file = {
        "filename": "flag.csv",
        "file_data": base64.b64encode(b"marker,color\nflag,blue").decode(),
    }
    assert "blue" in read(file, path="/v1/files/preview")["parts"][0]["text"]
    for model, kind, options in [
        ("dragonfly-swift", "noul", []),
        ("dragonfly-prism", "choice", ["blue", "red", "yellow"]),
        ("dragonfly-circuit", "score", ["low", "normal", "high"]),
    ]:
        fields = {
            "document": "The flag is blue.",
            "kind": kind,
            "instruction": "Is the flag blue?"
            if kind == "noul"
            else "Choose the most appropriate label.",
            "options": options,
        }
        native = read(dict(fields, model=model), path="/v1/decisions")
        assert len(native["distribution"]) == (len(options) or 2)
        assert abs(sum(native["distribution"]) - 1) < 0.002
        chat = read(
            {
                "model": model,
                "messages": [{"role": "user", "content": json.dumps(fields)}],
            }
        )
        assert (
            native["distribution"]
            == chat["decision"]["distribution"]
            == json.loads(chat["choices"][0]["message"]["content"])["distribution"]
        )
        assert chat["usage"]["completion_tokens"] == 0
    print("File preview and all NA checkpoints passed.")
    with send(
        dict(request, stream=True, stream_options={"include_usage": True})
    ) as stream:
        assert stream.getheader("Content-Type").startswith("text/event-stream")
        assert stream.getheader("X-Dragonfly-Adapter")
        chunks = []
        for raw in stream:
            if not raw.strip():
                continue
            assert raw.startswith(b"data: ")
            if raw.strip() == b"data: [DONE]":
                break
            chunks.append(json.loads(raw[6:]))
        else:
            raise AssertionError("Missing completion marker")
    assert len({chunk["id"] for chunk in chunks}) == 1
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert any(c["choices"][0]["delta"].get("content") for c in chunks[:-1])
    assert chunks[-2]["choices"][0]["finish_reason"] in ("stop", "length")
    assert not chunks[-1]["choices"] and chunks[-1]["usage"]["total_tokens"] > 0
    print("Stream and usage passed.")
    with send(dict(request, stream=True)) as stream:
        assert stream.readline().startswith(b"data: ")
        assert read(request, 429)["error"]["code"] == "model_busy"
    # Disconnect mid-generation and confirm a later reply starts cleanly.
    for _ in range(90):
        time.sleep(1)
        try:
            result = read(dict(request, max_tokens=6))
        except AssertionError as exc:
            if exc.args != ((200, 429),):
                raise
            continue
        assert result["object"] == "chat.completion"
        assert result["usage"]["completion_tokens"] <= 6
        assert result["choices"][0]["message"]["role"] == "assistant"
        print("Busy response, disconnection and normal reply passed.")
        return
    raise AssertionError("Worker did not recover")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    check(args.home, args.live)
