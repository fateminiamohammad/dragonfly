import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from download_teacher import MODEL, REV, model_dir
from install_teacher import inventory, publish


class Install(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name).resolve()
        self.source = self.directory / "IQ2_XXS"
        self.library = self.directory / "models"
        self.target = self.library / MODEL
        self.library.mkdir()
        self.source.mkdir()
        items = []
        for n in range(1, 7):
            name = f"DeepSeek-V4.1-Flash-1214-IQ2_XXS-{n:05d}-of-00006.gguf"
            data = b"GGUF" + bytes([n])
            (self.source / name).write_bytes(data)
            items.append(
                {
                    "path": "IQ2_XXS/" + name,
                    "size": len(data),
                    "lfs": {"oid": hashlib.sha256(data).hexdigest()},
                }
            )
        (self.source / "manifest.json").write_text(
            json.dumps({"model": MODEL, "revision": REV, "items": items})
        )
        digest = hashlib.sha256(
            json.dumps(
                sorted((i["path"], i["size"], i["lfs"]["oid"]) for i in items)
            ).encode()
        ).hexdigest()
        index = patch("download_teacher.INDEX_SHA256", digest)
        index.start()
        self.addCleanup(index.stop)

    def test_publish_and_retry(self):
        before = {p.name: p.stat().st_ino for p in self.source.iterdir()}
        before["dragonfly-transfer.json"] = before.pop("manifest.json")
        for _ in range(2):
            self.assertEqual(publish(self.directory, self.library), self.target)
        self.assertFalse(self.source.exists())
        self.assertFalse((self.target / "manifest.json").exists())
        self.assertEqual(model_dir(self.directory), self.target)
        self.assertEqual(
            {p.name: p.stat().st_ino for p in self.target.iterdir()}, before
        )

    def test_repair_old_install(self):
        publish(self.directory, self.library)
        current = self.target / "dragonfly-transfer.json"
        current.rename(self.target / "manifest.json")
        publish(self.directory, self.library)
        self.assertTrue(current.exists())

    def test_partial_or_foreign_files_stay_put(self):
        for name, error in [
            ("transfer.lock", "transfer_pending"),
            ("one.gguf.part", "unexpected_files"),
            ("notes.txt", "unexpected_files"),
        ]:
            path = self.source / name
            path.touch()
            with self.assertRaisesRegex(ValueError, error):
                publish(self.directory, self.library)
            self.assertFalse(self.target.exists())
            path.unlink()

    def test_no_merge_or_overwrite(self):
        self.target.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "destination_exists"):
            publish(self.directory, self.library)
        self.assertEqual(len(list(self.source.glob("*.gguf"))), 6)

    def test_corrupt_or_untrusted(self):
        next(self.source.glob("*.gguf")).write_bytes(b"GGUFx")
        with self.assertRaisesRegex(ValueError, "checksum_failed"):
            publish(self.directory, self.library)
        with (
            patch("download_teacher.INDEX_SHA256", "incorrect"),
            self.assertRaisesRegex(ValueError, "unexpected_index"),
        ):
            publish(self.directory, self.library)
        self.assertFalse(self.target.exists())

    def test_index_requires_exact_path(self):
        models = [
            {"path": MODEL + "/one.gguf", "modelKey": "in-library"},
            {"path": MODEL + "-extra/one.gguf", "modelKey": "wrong"},
        ]
        with patch(
            "install_teacher.subprocess.check_output", return_value=json.dumps(models)
        ):
            self.assertEqual(inventory("lms"), ["in-library"])
