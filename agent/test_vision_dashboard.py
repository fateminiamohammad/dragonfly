import base64
import importlib.util
import io
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from vision_dashboard import Handler, Studio, ThreadingHTTPServer, normalize, write
from vision_train import read_rows


class VisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.studio = Studio(Path(temp.name), Path("fake-model"))
        self.data = {
            "question": "Color?",
            "answer": "Green",
            "split": "train",
            "image": "encoded",
        }

    def test_dataset(self):
        with patch("vision_dashboard.normalize", return_value=b"green"):
            self.studio.handle("save", self.data)
            with self.assertRaisesRegex(ValueError, "already"):
                self.studio.handle("save", {**self.data, "split": "test"})
        self.studio.handle(
            "save", {**self.data, "id": 1, "answer": "Blue", "split": "test"}
        )
        row = read_rows(self.studio.root)[0]
        self.assertEqual(
            (row["image"], row["answer"], row["split"]), (b"green", "Blue", "test")
        )
        with self.assertRaisesRegex(ValueError, "training image"):
            self.studio.handle("train", {"epochs": 1, "approved": True})
        self.studio.handle("delete", {"id": 1})
        self.assertEqual(read_rows(self.studio.root), [])

    def test_validation(self):
        for fields in [
            {"split": "other"},
            {"answer": "<turn|>"},
            {"question": " "},
            {"answer": "a" * 2001},
        ]:
            with self.assertRaises(ValueError):
                self.studio.handle("save", {**self.data, **fields})
        for args in [
            {"epochs": 1},
            {"epochs": False, "approved": True},
            {"epochs": 6, "approved": True},
        ]:
            with self.assertRaises(ValueError):
                self.studio.handle("train", args)
        with self.assertRaises(ValueError):
            self.studio.handle("compare", {"parent": "../../other"})

    def test_retest_leakage(self):
        with patch("vision_dashboard.normalize", return_value=b"sample"):
            self.studio.handle("save", {**self.data, "split": "test"})
        folder = self.studio.jobs / "run-100"
        (folder / "adapter").mkdir(parents=True)
        write(folder / "end.json", {"state": "Completed"})
        write(
            folder / "adapter" / "candidate.json",
            {"trainingImages": [read_rows(self.studio.root)[0]["hash"]]},
        )
        with self.assertRaisesRegex(ValueError, "used to train"):
            self.studio.handle("compare", {"parent": folder.name})

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "requires Pillow")
    def test_normalization(self):
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        with self.assertRaises(ValueError):
            normalize(base64.b64encode(b"oops"))
        buf = io.BytesIO()
        meta = PngInfo()
        meta.add_text("private", "remove this")
        Image.new("RGB", (2000, 400), "red").save(buf, "PNG", pnginfo=meta)
        result = Image.open(io.BytesIO(normalize(base64.b64encode(buf.getvalue()))))
        self.assertNotIn("private", result.info)
        self.assertEqual(result.width, 1536)

    @patch("vision_dashboard.gpu", return_value=[19000, 24000])
    def test_http_boundary(self, _gpu):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.studio = self.studio
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:

                def post(path, **extra):
                    c = HTTPConnection(*server.server_address, timeout=3)
                    c.request(
                        "POST",
                        path,
                        "{}",
                        {
                            "Content-Type": "application/json",
                            "Origin": f"http://127.0.0.1:{server.server_port}",
                            **extra,
                        },
                    )
                    res = c.getresponse()
                    payload = json.loads(res.read())
                    c.close()
                    return res.status, payload

                self.assertEqual(post("/session", Host="other.invalid")[0], 403)
                self.assertEqual(
                    post("/session", Origin="https://other.invalid")[0], 403
                )
                self.assertEqual(post("/state")[0], 403)
                token = post("/session")[1]["token"]
                code, state = post("/state", Authorization="Bearer " + token)
                self.assertEqual(code, 200)
                self.assertEqual(state["examples"], [])
            finally:
                server.shutdown()
                thread.join()
