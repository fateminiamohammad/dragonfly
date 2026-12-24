import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gemma_trial import ADAPTER, META, REVISION, SHA, sha
from incremental import (
    DEFAULT,
    KEYS,
    approved,
    fingerprint,
    lineage,
    recovery_copy,
    suggest,
)
from unified_chat import Chat


def adapter(path, weights, **extra):
    path.mkdir(parents=True)
    (path / ADAPTER).write_bytes(weights)
    config = path / "adapter_config.json"
    config.write_text("{}")
    metadata = {
        "baseSHA256": SHA,
        "revision": REVISION,
        "adapterSHA256": sha(path / ADAPTER),
        "adapterConfigSHA256": sha(config),
        **extra,
    }
    (path / META).write_text(json.dumps(metadata))
    return metadata


class IncrementalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.root = root / "unified"
        self.source = root / "round2"
        self.baseline = adapter(self.source, b"original")["adapterSHA256"]
        self.recovery = recovery_copy(self.root, self.source)
        self.checks = dict.fromkeys(KEYS, True)
        self.first = adapter(
            self.root / "versions" / "joint-001",
            b"first",
            parent=self.baseline,
            baseline=self.checks,
            checks=self.checks,
        )
        self.child = adapter(
            self.root / "versions" / "joint-002",
            b"second",
            parent=self.first["adapterSHA256"],
            parentName="joint-001",
            recovery=self.baseline,
            parentChecks=self.checks,
            baseline=self.checks,
            checks=self.checks,
        )
        self.chat = self.open_chat()

    def open_chat(self):
        with patch("unified_chat.threading.Thread.start"):
            return Chat(
                self.root, self.root / "base", self.recovery, self.root / "vision"
            )

    def test_snapshot_never_overwrites(self):
        (self.source / ADAPTER).write_bytes(b"modified")
        self.assertEqual(recovery_copy(self.root, self.source), self.recovery)
        self.assertEqual((self.recovery / ADAPTER).read_bytes(), b"original")
        (self.recovery / ADAPTER).write_bytes(b"bad")
        with self.assertRaises(ValueError):
            recovery_copy(self.root, self.source)

    def test_parent_approval_and_recovery(self):
        with self.assertRaises(ValueError):
            self.chat.version("joint-002")
        self.chat.persist("joint-001", self.first["adapterSHA256"])
        self.chat.version("joint-002")
        self.chat.persist("joint-002", self.child["adapterSHA256"])
        self.assertEqual(self.open_chat().active, "joint-002")
        (self.root / "versions" / "joint-002" / ADAPTER).write_bytes(b"bad")
        restored = self.open_chat()
        self.assertEqual(restored.active, DEFAULT)
        self.assertEqual(restored.version(DEFAULT), self.recovery)
        self.assertTrue(restored.notice)

    def test_regressions_and_forged_chain(self):
        for key in ("baseline", "parentChecks"):
            m = {**self.child, "checks": {**self.checks, "math": False}}
            m[key] = {**self.checks, "math": False}
            self.assertFalse(approved(m, self.baseline, self.first["adapterSHA256"]))
        tampered = {
            **self.child,
            "parentName": "joint-002",
            "parent": self.child["adapterSHA256"],
        }
        with self.assertRaises(ValueError):
            lineage(
                "joint-002",
                {"joint-002": tampered},
                self.baseline,
                {"joint-002": tampered["parent"]},
            )

    def test_failed_activation_keeps_active(self):
        self.chat.pending_hash = self.first["adapterSHA256"]
        with patch.object(self.chat, "spawn", side_effect=OSError("GPU busy")):
            self.chat.work(activating="joint-001")
        self.assertEqual(self.chat.active, DEFAULT)
        self.assertEqual(self.open_chat().active, DEFAULT)
        self.assertIn("Activation failed", self.chat.notice)

    def test_training_continues_and_unchanged_corrections_replay(self):
        with patch.object(self.chat, "launch") as start:
            t = self.chat.handle("send", {"question": "First"})["thread"]
            with self.chat.connect() as db:
                db.execute("UPDATE examples SET answer='Old answer'")
            db.close()
            self.chat.handle(
                "feedback", {"thread": t, "id": 1, "rating": 1, "correction": "Better"}
            )
            library = self.chat.handle("library", {})
            self.chat.handle(
                "train",
                {"approved": True, "corrections": [1], "snapshot": library["snapshot"]},
            )
            payload = start.call_args.kwargs["rows"]
            self.assertEqual(payload["replay"], 0)
            self.assertEqual(payload["parentHash"], self.baseline)
            self.first["approvedExamples"] = payload["approvedExamples"]
            (self.root / "versions" / "joint-001" / META).write_text(
                json.dumps(self.first)
            )
            self.chat.persist("joint-001", self.first["adapterSHA256"])
            with self.assertRaisesRegex(ValueError, "Dataset changed"):
                self.chat.handle(
                    "train",
                    {
                        "approved": True,
                        "corrections": [1],
                        "snapshot": library["snapshot"],
                    },
                )
            library = self.chat.handle("library", {})
            self.assertTrue(library["corrections"][0]["replay"])
            self.chat.handle(
                "train",
                {"approved": True, "corrections": [1], "snapshot": library["snapshot"]},
            )
            updated = start.call_args.kwargs["rows"]
            self.assertEqual(updated["replay"], 1)
            self.assertEqual(updated["parentHash"], self.first["adapterSHA256"])
            self.chat.handle(
                "feedback", {"thread": t, "id": 1, "rating": 1, "correction": "Revised"}
            )
            self.assertNotIn(
                "replay", self.chat.handle("library", {})["corrections"][0]
            )

    def test_capped_replay(self):
        rows = {
            "images": [
                {"id": i, "question": "q", "answer": "a", "hash": str(i)}
                for i in range(30)
            ],
            "corrections": [],
        }
        hashes = [fingerprint("images", r) for r in rows["images"]]
        suggest(rows, [{"approvedExamples": hashes}])
        self.assertEqual(sum(bool(r.get("replay")) for r in rows["images"]), 16)
