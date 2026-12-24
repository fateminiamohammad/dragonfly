"""Bounded inline inputs shared by stateless Core and NA API requests."""

import base64
from pathlib import Path

from decision_path import decision
from file_reader import FORMATS, LIMIT, PICTURES, TEXT
from runtime import require
from screen_context import inspect_images, visual_evidence

NA_MODELS = {
    "dragonfly-na": "default",
    "dragonfly-na-candidate": "candidate",
    "dragonfly-na-software": "software",
}


def uploads(files):
    require(isinstance(files, list) and len(files) <= 6, "Attach up to six files.")
    for item in files:
        require(
            isinstance(item, dict) and set(item) == {"name", "content"},
            "Invalid attachment.",
        )
        name = item["name"]
        require(
            isinstance(name, str)
            and 0 < len(name) <= 160
            and not any(
                c in name for c in ("\n", "\r", "\0", ":", "/", "\\", "<|", "|>")
            )
            and Path(name).suffix.lower() in FORMATS | TEXT,
            "Unsupported file type or name.",
        )
        encoded = item["content"]
        require(
            isinstance(encoded, str) and 0 < len(encoded) <= 4 * ((LIMIT + 2) // 3),
            "Use a nonempty file up to 8 MiB.",
        )
        try:
            size = len(base64.b64decode(encoded, validate=True))
        except ValueError:
            raise ValueError("Use inline base64 file data.") from None
        require(0 < size <= LIMIT, "Use a nonempty file up to 8 MiB.")


def excerpt(chat, item):
    result = chat.handle("extract", item)
    require(
        not any("250,000" in w for w in result["warnings"]),
        "File too long. Preview and send selected text.",
    )
    return "\n\n".join(part["title"] + "\n" + part["text"] for part in result["parts"])


def attach(chat, turns):
    files = [item for turn in turns for item in turn.get("files", [])]
    uploads(files)
    require(
        sum(Path(f["name"]).suffix.lower() in PICTURES for f in files) <= 2,
        "Use up to two images per Core conversation.",
    )
    remaining = 8000
    for turn in turns:
        items = []
        for item in turn.pop("files", []):
            if Path(item["name"]).suffix.lower() in PICTURES:
                items.append({"image": item["content"]})
            else:
                body = excerpt(chat, item)
                remaining -= len(body)
                require(
                    remaining >= 0,
                    "File text exceeds 8000 characters. Preview and send selected text.",
                )
                items.append({"filename": item["name"], "attachment": body})
        if not items:
            continue
        first, second, name, text = chat.attachments({"attachments": items})
        if name:
            turn["question"] += "\n\nAttached file " + name + "\n" + text
        if first:
            turn["image"] = base64.b64encode(first).decode("ascii")
            if second:
                turn["image2"] = base64.b64encode(second).decode("ascii")
            with chat.reader:
                turn["evidence"] = visual_evidence(inspect_images((first, second)))


def decide(chat, data):
    require(
        isinstance(data, dict)
        and set(data)
        == {"model", "document", "instruction", "kind", "options", "files"},
        "Invalid decision request.",
    )
    model = data["model"]
    require(isinstance(model, str) and model in NA_MODELS, "Unknown decision model.")
    require(isinstance(data["document"], str), "Provide a document or attachment.")
    uploads(data["files"])
    parts = [data["document"].strip()]
    for item in data["files"]:
        parts.append(item["name"] + "\n" + excerpt(chat, item))
    payload = {
        "variant": NA_MODELS[model],
        "kind": data["kind"],
        "instruction": data["instruction"],
        "document": "\n\n".join(p for p in parts if p),
        "options": data["options"],
    }
    require(
        len(payload["document"]) <= 6000,
        "NA document exceeds 6000 characters. Preview and send selected text.",
    )
    decision(payload)
    return chat.handle("decide", payload)
