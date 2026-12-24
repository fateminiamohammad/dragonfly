import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from incremental import DEFAULT, approved, engineering_passes
from unified_chat import Chat, context, text_field


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        self.vision = path / "vision"
        self.vision.mkdir()
        with (
            patch("unified_chat.check_adapter", return_value={"adapterSHA256": "v2"}),
            patch("unified_chat.threading.Thread.start"),
        ):
            self.chat = Chat(path / "chat", path / "base", path / "parent", self.vision)
        with closing(sqlite3.connect(self.vision / "examples.db")) as db, db:
            db.execute(
                "CREATE TABLE examples(id INTEGER PRIMARY KEY, hash TEXT, image BLOB,question TEXT,answer TEXT,split TEXT)"
            )
            for split in ["train", "test"]:
                db.execute(
                    "INSERT INTO examples(image,question,answer,split) VALUES(?,?,?,?)",
                    (b"pixels", "Explain", split, split),
                )

    def test_na_candidate_is_explicit(self):
        self.chat.na_candidate = None
        self.chat.na_software = None
        with self.assertRaises(ValueError):
            self.chat.handle("decide", {"variant": "software"})
        with patch.object(self.chat, "na_software") as software:
            self.chat.handle("decide", {"variant": "software"})
            software.predict.assert_called_once()
            self.assertTrue(self.chat.handle("state", {})["naSoftware"])
        with self.assertRaises(ValueError):
            self.chat.handle("decide", {"variant": "candidate"})
        with self.assertRaises(ValueError):
            self.chat.handle("decide", {"variant": "../other"})
        with (
            patch.object(self.chat, "na_candidate") as candidate,
            patch.object(self.chat.decisions, "predict") as current,
        ):
            self.chat.handle("decide", {"variant": "candidate"})
            candidate.predict.assert_called_once()
            current.assert_not_called()
            self.chat.handle("decide", {})
            current.assert_called_once()

    def test_decision_independent_of_gemma(self):
        self.chat.busy = True
        with (
            patch.object(self.chat.decisions, "predict", return_value={"tier": "S"}),
            patch.object(self.chat, "ensure_model") as load,
        ):
            self.assertEqual(self.chat.handle("decide", {})["tier"], "S")
            with self.assertRaises(ValueError):
                self.chat.handle("teach", {})
            load.assert_not_called()
        self.chat.busy = False
        data = {"document": "Arrived", "instruction": "Delivered?", "kind": "noul"}
        with (
            patch.object(self.chat, "ensure_model"),
            patch.object(self.chat, "generate", return_value="1"),
        ):
            self.assertEqual(self.chat.handle("teach", data)["index"], 1)
        self.assertFalse(self.chat.busy)
        self.assertFalse(self.chat.handle("state", {})["threads"])

    def test_agent_lifecycle(self):
        def command(q):
            return self.chat.handle("agent", {"question": "/agent " + q})["agents"]

        with patch.object(self.chat, "launch"):
            command("parallel\nSay hello\nSay bye")
        self.chat.busy = True
        with self.assertRaises(ValueError):
            command("another job")
        self.assertTrue(command("status")["running"])
        self.assertEqual(command("stop")["jobs"][0]["state"], "Cancelled")
        self.chat.work(batch=self.chat.batch)
        self.assertFalse(command("review")["running"])
        self.assertFalse(self.chat.handle("state", {})["threads"])
        self.assertIsNone(command("clear"))

    def test_library_split_and_consent(self):
        library = self.chat.handle("library", {})
        self.assertEqual([r["id"] for r in library["images"]], [1])
        data = {"images": [1], "snapshot": library["snapshot"]}
        with patch.object(self.chat, "launch") as launch:
            with self.assertRaises(ValueError):
                self.chat.handle("train", data)
            with self.assertRaises(ValueError):
                self.chat.handle("train", {**data, "approved": True, "images": [2]})
            with self.assertRaises(ValueError):
                self.chat.handle("preview", {"id": 2})
            launch.assert_not_called()
            self.chat.handle("train", {**data, "approved": True})
            self.assertEqual(
                launch.call_args.kwargs["rows"]["rows"][0]["answer"], "train"
            )
            with closing(sqlite3.connect(self.vision / "examples.db")) as db, db:
                db.execute("UPDATE examples SET answer='changed'")
            with self.assertRaisesRegex(ValueError, "Dataset changed"):
                self.chat.handle("train", {**data, "approved": True})

    def test_history_and_feedback(self):
        with patch.object(self.chat, "launch"):
            thread = self.chat.handle("send", {"question": "Test"})["thread"]
        with closing(self.chat.connect()) as db, db:
            db.execute("UPDATE examples SET answer='Response'")
        item = {"thread": thread, "id": 1, "rating": -1}
        self.chat.handle("feedback", item)
        self.assertEqual(self.chat.handle("library", {})["corrections"], [])
        self.chat.handle("feedback", {**item, "correction": "Better"})
        self.assertEqual(
            self.chat.handle("library", {})["corrections"][0]["answer"], "Better"
        )
        self.assertEqual(self.chat.handle("state", {"thread": "other"})["messages"], [])
        self.chat.handle("delete", {"thread": thread})
        self.assertFalse(self.chat.handle("state", {})["threads"])
        self.assertFalse(self.chat.handle("library", {})["corrections"])

    def test_approval(self):
        self.assertEqual(self.chat.active, DEFAULT)
        checks = dict.fromkeys(
            ("math", "vision", "chat", "repair", "screenshot", "followup"), True
        )
        meta = {"checks": checks, "baseline": checks, "parent": "v2"}
        self.assertTrue(approved(meta, "v2"))
        result = {"before": 3, "after": 4, "total": 5}
        scores = {"questions": result, "programs": result, "traces": result}
        self.assertTrue(approved({**meta, "softwareEvaluation": scores}, "v2"))
        for bad in (None, {}, {**result, "after": 2}, {**result, "total": 2}):
            self.assertFalse(
                approved(
                    {**meta, "softwareEvaluation": {**scores, "programs": bad}}, "v2"
                )
            )
        self.assertFalse(approved(meta, "different"))
        for kind in checks:
            self.assertFalse(
                approved({**meta, "checks": {**checks, kind: False}}, "v2")
            )
        with self.assertRaises(ValueError):
            self.chat.handle("activate", {"name": "../another"})
        self.assertEqual(self.chat.active, DEFAULT)

    def test_batch_keeps_images_and_docs_in_one_turn(self):
        docs = [
            {"filename": "one.csv", "attachment": "volume,10"},
            {"filename": "two.py", "attachment": "print(10)"},
        ]
        req = {
            "question": "Compare",
            "attachments": [*docs, {"image": "encoded"}, {"source": 1}],
        }
        with (
            patch.object(self.chat, "launch"),
            patch("unified_chat.normalize", return_value=b"png"),
        ):
            res = self.chat.handle("send", req)
        data = self.chat.handle("state", res)["messages"]
        self.assertEqual(data[0]["pictureCount"], 2)
        self.assertEqual(data[0]["filename"], "one.csv, two.py")
        with closing(self.chat.connect()) as db:
            row = db.execute("SELECT * FROM examples").fetchone()
        turns = context([row, row])
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["image"], "cG5n")
        self.assertEqual(turns[0]["image2"], "cGl4ZWxz")
        self.assertIn("--- one.csv ---\nvolume,10", turns[0]["question"])
        self.assertIn("--- two.py ---\nprint(10)", turns[0]["question"])
        self.assertNotIn("Explain", turns[0]["question"])

    def test_reject_bad_batch_atomically(self):
        image = {"source": 1}
        doc = {"filename": "a.txt", "attachment": "x" * 4000}
        for items in [
            [doc] * 7,
            [image] * 3,
            [doc, doc],
            [{"source": 2}],
            [{"source": 1, "image": "a"}],
            [None],
            "bad",
            [{}],
        ]:
            with self.subTest(items=type(items)), self.assertRaises(ValueError):
                self.chat.handle("send", {"question": "read", "attachments": items})
        with self.assertRaises(ValueError):
            self.chat.handle(
                "send", {"question": "read", "source": 1, "attachments": [doc]}
            )
        with closing(self.chat.connect()) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM examples").fetchone()[0], 0
            )
        self.assertEqual(self.chat.attachments(doc)[-1], doc["attachment"])
        with self.assertRaises(ValueError):
            self.chat.handle("agent", {"question": "/agent test", "attachments": [doc]})

    def test_engineering_require_both_references(self):
        row = {"before": 3, "after": 4, "recovery": 4, "total": 6}
        scores = dict.fromkeys(("petroleum", "electrical", "software", "chemical"), row)
        self.assertTrue(engineering_passes(scores))
        for patch_row in (
            None,
            {},
            dict(row, after=3),
            dict(row, before=True),
            dict(row, total=1),
            dict(row, after=7),
        ):
            self.assertFalse(engineering_passes(dict(scores, chemical=patch_row)))
        self.assertFalse(engineering_passes({"petroleum": row}))
        checks = dict.fromkeys(
            ("repair", "vision", "chat", "math", "screenshot", "followup"), True
        )
        self.assertFalse(
            approved(
                {
                    "parent": "v2",
                    "checks": checks,
                    "baseline": checks,
                    "engineeringEvaluation": None,
                },
                "v2",
            )
        )

    def test_context(self):
        rows = [
            {
                "question": str(i),
                "answer": "response",
                "image": b"image",
                "attachment": None,
            }
            for i in range(3)
        ]
        rows.append(
            {
                "question": "Explain",
                "attachment": "print(5)",
                "filename": "test.py",
                "answer": None,
                "image": None,
            }
        )
        turns = context(rows)
        self.assertEqual(len(turns), 3)
        self.assertIn("print(5)", turns[-1]["question"])
        self.assertNotIn("answer", turns[-1])
        self.assertEqual(turns[0]["question"], "1")
        with self.assertRaises(ValueError):
            text_field("<|image|>", 100)
