"""Local skills, layout hints and recovery from a busy GPU."""

import unittest
from itertools import pairwise
from unittest.mock import patch

from file_reader import same_line, tile_offsets
from incremental import screen_passes
from screen_context import inspect_images, visual_evidence
from test_adapter_routes import Fixture


class GuidanceTests(Fixture):
    def setUp(self):
        super().setUp()
        self.studio = self.chat()
        self.api = self.studio.handle

    def save(self, text="Transcribe first.", ref=None):
        saved = self.api(
            "skill-save", {"skill": ref, "name": "Reader", "instructions": text}
        )
        return {k: saved[k] for k in ("id", "revision")}

    def test_skill_only_on_selected_request(self):
        ref = self.save()
        self.assertEqual(
            self.api("skill-open", {"skill": ref})["instructions"], "Transcribe first."
        )
        self.assertNotIn("instructions", self.api("state", {})["skills"][0])
        with (
            patch.object(self.studio, "launch") as launch,
            patch.object(self.studio, "ensure_model"),
            patch.object(self.studio, "generate", return_value="A") as gen,
        ):
            thread = self.api("send", {"question": "Read", "skill": ref})
            self.studio.work(**launch.call_args.kwargs)
            self.assertIn("Transcribe first.", gen.call_args.args[0][-1]["question"])
            self.api("send", {**thread, "question": "Next"})
            self.studio.work(**launch.call_args.kwargs)
            self.assertNotIn("Transcribe first.", str(gen.call_args))
        first, second = self.api("state", thread)["messages"]
        self.assertEqual(first["skill"], "Reader")
        self.assertEqual(first["question"], "Read")
        self.assertIsNone(second["skill"])
        self.assertFalse(self.api("library", {})["corrections"])

    def test_explicit_changes_and_no_stale_selection(self):
        for value in ("", "<|image|>", "x" * 2401):
            with self.assertRaises(ValueError):
                self.save(value)
        original = self.save()
        with self.assertRaises(ValueError):
            self.save()
        edited = self.save("Be concise.", original)
        with self.assertRaises(ValueError):
            self.api("send", {"question": "Read", "skill": original})
        self.api("skill-delete", {"skill": edited})
        self.assertEqual(self.api("skills", {})["skills"], [])
        with self.assertRaises(ValueError):
            self.api("send", {"question": "Read", "skill": edited})
        self.assertFalse(self.api("state", {})["threads"])

    def test_skill_applies_to_local_agent_prompt_only(self):
        ref = self.save()
        with (
            patch.object(self.studio, "launch"),
            patch.object(self.studio, "ensure_model"),
            patch.object(self.studio, "generate", return_value="Done") as gen,
        ):
            self.api("agent", {"question": "/agent docs: Explain sums", "skill": ref})
            self.studio.work(batch=self.studio.batch)
        self.assertIn("Transcribe first.", gen.call_args.args[0][0]["question"])
        self.assertNotIn("Transcribe first.", str(self.studio.batch.snapshot()))

    def test_detailed_image_and_opt_out(self):
        item = {
            "lines": [{"text": "Meter 77", "confidence": 77, "box": [10, 20, 60, 40]}]
        }
        with (
            patch.object(self.studio, "launch") as launch,
            patch.object(self.studio, "ensure_model"),
            patch("unified_chat.normalize", return_value=b"img"),
            patch("screen_context.read_layout", return_value=item) as reader,
            patch.object(self.studio, "generate", return_value="77") as gen,
        ):
            request = {"question": "Read the meter", "image": "encoded"}
            thread = self.api("send", request)
            self.studio.work(**launch.call_args.kwargs)
            self.assertTrue(gen.call_args.kwargs["detail"])
            self.assertIn(
                '35,30 "Meter 77" (uncertain)', gen.call_args.args[0][0]["evidence"]
            )
            self.assertEqual(self.api("state", thread)["messages"][0]["layout"], [item])
            self.api("send", {**request, "detail": False})
            self.studio.work(**launch.call_args.kwargs)
            self.assertFalse(gen.call_args.kwargs["detail"])
            reader.assert_called_once_with(b"img")
        with patch("screen_context.read_layout", side_effect=ValueError):
            self.assertTrue(inspect_images([b"p", None])[0]["unavailable"])

    def test_busy_guard_and_retry(self):
        with (
            patch.object(self.studio, "external_gpu", return_value=True),
            self.assertRaises(ValueError),
        ):
            self.api("send", {"question": "Keep my draft"})
        self.assertFalse(self.api("state", {})["threads"])
        with patch.object(self.studio, "launch") as launch:
            thread = self.api("send", {"question": "Go"})
            with patch.object(
                self.studio, "ensure_model", side_effect=ValueError("busy")
            ):
                self.studio.work(**launch.call_args.kwargs)
            key = self.api("state", thread)["messages"][0]["id"]
            self.api("retry", {**thread, "id": key})
            with self.assertRaises(ValueError):
                self.api("retry", {**thread, "id": key})
            self.assertEqual(len(self.api("state", thread)["messages"]), 1)


class LayoutTests(unittest.TestCase):
    def test_overlap_coverage_and_budget(self):
        for dim in (128, 960, 961, 1500, 2304):
            offsets = tile_offsets(dim)
            self.assertEqual(offsets[0], 0)
            self.assertGreaterEqual(offsets[-1] + 960, dim)
            self.assertTrue(all(b - a <= 832 for a, b in pairwise(offsets)))
        self.assertTrue(same_line([0, 2, 10, 4], [1, 2, 9, 4]))
        self.assertFalse(same_line([0, 2, 10, 4], [1, 6, 9, 8]))
        data = {
            "lines": [{"text": "text", "confidence": 90, "box": [1, 2, 3, 4]}] * 200
        }
        hint = visual_evidence([data, data], 120)
        self.assertIn("Image 2", hint)
        self.assertLess(len(hint), 380)

    def test_screen_gate_per_subject(self):
        checks = {
            k: {"recovery": 6, "before": 7, "after": 8, "total": 12}
            for k in ("text", "component")
        }
        self.assertTrue(screen_passes(checks))
        checks["text"]["after"] = 6
        self.assertFalse(screen_passes(checks))
        self.assertFalse(screen_passes({}))
