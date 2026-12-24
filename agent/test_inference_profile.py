import unittest
from unittest.mock import Mock, patch

from inference_profile import initial_state, profile, rate


class Profiles(unittest.TestCase):
    def test_distinguish_resident_and_unloaded(self):
        target = {"type": "llm", "key": "test", "loaded_instances": []}
        provider = {"model": "test", "port": 1234}
        with patch("inference_profile.request", return_value={"models": [target]}):
            self.assertEqual(initial_state(provider, None), "unloaded")
            target["loaded_instances"].append({"id": "test"})
            self.assertEqual(initial_state(provider, None), "resident")
            target["loaded_instances"].append({"id": "second"})
            with self.assertRaisesRegex(ValueError, "runtime_busy"):
                initial_state(provider, None)

    def test_magnitude_budget(self):
        model = "local:deepseek-v4.1-flash-1214-iq2_xxs:1"
        provider = {"model": model, "port": 10100}
        with (
            patch("inference_profile.request", return_value={"data": [{"id": model}]}),
            patch(
                "inference_profile.subprocess.check_output",
                return_value="Active model None",
            ),
            patch(
                "inference_profile.resource_check", side_effect=ValueError("gpu_budget")
            ),
            self.assertRaisesRegex(ValueError, "gpu_budget"),
        ):
            initial_state(provider, "cli")

    def test_output_rate_excludes_prompt_tokens(self):
        rows = [
            {"completionTokens": 3, "tokens": 80, "inference": 1},
            {"completionTokens": 7, "tokens": 140, "inference": 4},
        ]
        self.assertEqual(rate(rows), 2)
        self.assertIsNone(rate(rows + [{"tokens": 140, "inference": 4}]))
        self.assertIsNone(rate([]))

    def test_incomplete_request_stops_run(self):
        stats = Mock()
        stats.disk_io_counters.side_effect = [
            Mock(read_bytes=1, write_bytes=15),
            Mock(read_bytes=21, write_bytes=18),
        ]
        with (
            patch(
                "inference_profile.measure",
                return_value={"failure": "provider_timeout"},
            ) as send,
            patch("inference_profile.sample"),
            patch("builtins.print"),
        ):
            result = profile({}, "image", [{}, {}], stats)
        send.assert_called_once()
        self.assertEqual(result["results"][0]["hostReadBytes"], 20)
        self.assertEqual(result["results"][0]["hostWriteBytes"], 3)
        self.assertIsNone(result["subsequentOutputTokensPerSecond"])
