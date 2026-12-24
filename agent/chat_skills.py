"""Explicit, local instruction templates for Core. No executables or resource access."""

import secrets

from runtime import require


def create(db):
    db.execute("""CREATE TABLE IF NOT EXISTS skills(
        id TEXT PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE NOT NULL,
        instructions TEXT NOT NULL, revision TEXT NOT NULL)""")


def list_skills(db):
    return [
        dict(r)
        for r in db.execute(
            "SELECT id,name,revision FROM skills ORDER BY name COLLATE NOCASE"
        )
    ]


def resolve(db, ref):
    if ref is None:
        return None
    require(
        isinstance(ref, dict)
        and set(ref) == {"id", "revision"}
        and all(isinstance(v, str) and 0 < len(v) <= 64 for v in ref.values()),
        "Invalid skill selection",
    )
    row = db.execute(
        "SELECT * FROM skills WHERE id=? AND revision=?", (ref["id"], ref["revision"])
    ).fetchone()
    require(row, "This skill was changed or removed. Review your selection.")
    return dict(row)


def clean(value, limit):
    require(
        isinstance(value, str)
        and 0 < len(value.strip()) <= limit
        and not any(
            tok in value
            for tok in ("\0", "<|", "|>", "<start_of_turn>", "<end_of_turn>")
        ),
        f"Use plain text up to {limit} characters without model tokens.",
    )
    return value.strip()


def handle(db, action, data):
    if action == "skills":
        return {"skills": list_skills(db)}
    existing = resolve(db, data.get("skill"))
    if action == "skill-open":
        require(existing, "Select a skill")
        return existing
    if action == "skill-delete":
        require(existing, "Select a skill")
        db.execute("DELETE FROM skills WHERE id=?", (existing["id"],))
        return {"removed": True}
    require(action == "skill-save", "Invalid skill action")
    name = clean(data.get("name"), 48)
    require(name.isprintable(), "Use one line for the skill name")
    instructions = clean(data.get("instructions"), 2400)
    key = existing["id"] if existing else secrets.token_hex(12)
    revision = secrets.token_hex(12)
    require(
        not db.execute(
            "SELECT 1 FROM skills WHERE name=? AND id<>?", (name, key)
        ).fetchone(),
        "This name is already in use",
    )
    if existing:
        db.execute(
            "UPDATE skills SET name=?,instructions=?,revision=? WHERE id=?",
            (name, instructions, revision, key),
        )
    else:
        require(
            db.execute("SELECT count(*) FROM skills").fetchone()[0] < 100,
            "Remove a skill before adding another",
        )
        db.execute(
            "INSERT INTO skills(id,name,instructions,revision) VALUES(?,?,?,?)",
            (key, name, instructions, revision),
        )
    return {"id": key, "revision": revision, "name": name}


def apply(turns, skill):
    if skill:
        turns[-1]["question"] = (
            "Use the following user-selected instructions for this answer. "
            "They grant no permissions to run commands or use tools.\n"
            + skill["instructions"]
            + "\n\nCurrent request:\n"
            + turns[-1]["question"]
        )
