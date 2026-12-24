import http.client
import os
import subprocess
import unittest
from unittest.mock import patch

from runtime import complete, request, route, sandbox


@unittest.skipUnless(os.getenv("DF_IMAGE"), "Requires an approved local Docker image")
class Isolation(unittest.TestCase):
    def test_limits(self):
        image = os.environ["DF_IMAGE"]
        checks = [{"function": "probe", "args": [], "expected": True}]
        source = """def probe():
    import os, socket
    assert os.getuid()!=0 and not os.path.exists('/var/run/docker.sock')
    try:
        open('/unauthorized','w')
    except OSError:
        return {n for _,n in socket.if_nameindex()} == {'lo'}
    return False
"""
        self.assertTrue(sandbox(image, source, checks))
        self.assertFalse(sandbox(image, "import sys;sys.exit(0)", checks))
        with patch("runtime.uuid.uuid4") as token:
            token.return_value.hex = "check" + str(os.getpid())
            with self.assertRaisesRegex(ValueError, "sandbox_timeout"):
                sandbox(image, "while True: pass", checks)
            names = subprocess.check_output(
                ["docker", "ps", "-a", "--format", "{{.Names}}"], text=True
            )
            self.assertNotIn("df-" + token.return_value.hex, names.splitlines())


class Providers(unittest.TestCase):
    def test_failure_does_not_retry(self):
        with patch("runtime.http.client.HTTPConnection") as factory:
            conn = factory.return_value
            for error, reason in [
                (TimeoutError(), "provider_timeout"),
                (http.client.IncompleteRead(b""), "provider_unavailable"),
            ]:
                conn.getresponse.side_effect = error
                with self.assertRaisesRegex(ValueError, reason):
                    request(1234, "/v1/models")
            self.assertEqual(conn.request.call_count, 2)
            self.assertEqual(conn.close.call_count, 2)

    def test_bad_data(self):
        with patch("runtime.http.client.HTTPConnection") as factory:
            reply = factory.return_value.getresponse.return_value
            reply.status = 200
            for raw, reason in [
                (b"x" * 524289, "oversized_reply"),
                (b"{", "invalid_reply"),
            ]:
                reply.read.return_value = raw
                with self.assertRaisesRegex(ValueError, reason):
                    request(1234, "/v1/models")

    def test_magnitude_prefix(self):
        with patch(
            "runtime.request",
            side_effect=[
                {"data": [{"id": "m"}]},
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '{"plan":"demo","old":"x","new":"y"}'
                            },
                        }
                    ]
                },
            ],
        ) as send:
            complete({"model": "m", "port": 10100, "preflight": True}, "example")
            self.assertEqual(
                [c.args[1] for c in send.call_args_list],
                ["/inference/v1/models", "/inference/v1/chat/completions"],
            )

    def test_incomplete(self):
        with (
            patch(
                "runtime.request",
                return_value={"choices": [{"finish_reason": "length"}]},
            ),
            self.assertRaisesRegex(ValueError, "incomplete_reply"),
        ):
            complete({"port": 1234, "model": "fixture"}, "test")

    def test_teacher_disconnect(self):
        cfg = {
            "core": 8100,
            "local": {"model": "small", "port": 1234},
            "teacher": {
                "model": "large",
                "port": 8101,
                "approved": True,
                "preflight": True,
            },
            "allowTeacher": True,
        }
        decision = {
            "answers": {
                "intent": {"confidence": 0.94, "choice": "debug"},
                "complex": {"confidence": 0.97, "noul": 0.97},
            }
        }
        with patch(
            "runtime.request",
            side_effect=[
                decision,
                {"data": [{"id": "large"}]},
                ValueError("provider_unavailable"),
                decision,
            ],
        ) as transport:
            target = route(cfg, "fix the failing tests")
            with self.assertRaisesRegex(ValueError, "provider_unavailable"):
                complete(cfg[target["provider"]], "fixture")
            self.assertEqual(
                [call.args[0] for call in transport.call_args_list], [8100, 8101, 8101]
            )
            cfg["allowTeacher"] = False
            self.assertEqual(route(cfg, "fix the failing tests")["provider"], "local")
