import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chat_tools import ToolBox, execute, mcp
from tool_web import public_address, search, webpage


class ChatToolsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.box = ToolBox(self.root)
        self.session = self.box.handle(
            "tool-settings", {"modes": {"python": "manual", "search": "auto"}}
        )

    @patch("chat_tools.execute", return_value="42")
    def test_review_bound_once(self, run):
        preview = self.box.handle(
            "tool-run", {**self.session, "kind": "python", "input": "print(42)"}
        )
        run.assert_not_called()
        approve = {**self.session, "ticket": preview["ticket"], "input": "changed"}
        self.assertEqual(self.box.handle("tool-approve", approve)["output"], "42")
        run.assert_called_once_with(self.root, "python", "print(42)")
        with self.assertRaises(ValueError):
            self.box.handle("tool-approve", approve)

    @patch("chat_tools.execute", return_value="result")
    def test_auto_suggestion_cancel_and_disable(self, run):
        data = {**self.session, "kind": "search", "input": "weather"}
        self.assertEqual(self.box.handle("tool-run", data)["output"], "result")
        preview = self.box.handle("tool-run", {**data, "suggested": True})
        approval = {**self.session, "ticket": preview["ticket"]}
        self.box.handle("tool-cancel", approval)
        with self.assertRaises(ValueError):
            self.box.handle("tool-approve", approval)
        with self.assertRaises(ValueError):
            self.box.handle("tool-run", {**data, "kind": "terminal"})
        self.box.handle("tool-settings", {**self.session, "modes": {}})
        with self.assertRaises(ValueError):
            self.box.handle("tool-run", data)
        run.assert_called_once()

    def test_no_private_or_non_https(self):
        for url in [
            "http://example.com",
            "https://localhost:5000",
            "https://127.0.0.1/",
            "https://[::1]/",
            "https://user@site.com",
        ]:
            with self.assertRaises(ValueError):
                webpage(url)
        with (
            patch(
                "tool_web.socket.getaddrinfo",
                return_value=[(None, None, None, None, ("10.0.0.3", 443))],
            ),
            self.assertRaises(ValueError),
        ):
            public_address("example.com")

    def test_extract_text(self):
        with patch(
            "tool_web.fetch",
            return_value=(
                "<script>ignored</script><p>Hello</p>",
                "https://example.org",
                "text/html",
            ),
        ):
            self.assertEqual(webpage("x"), "https://example.org\n\nHello")
        with patch(
            "tool_web.fetch",
            return_value=(
                "<rss><channel><item><title>T</title><link>https://example.org</link><description>Text</description></item></channel></rss>",
                "",
                "",
            ),
        ):
            self.assertEqual(search("abc"), "T\nhttps://example.org\nText")

    def test_stdio(self):
        self.assertIn("+00:00", mcp(self.root, "local/time {}"))
        with self.assertRaises(ValueError):
            mcp(self.root, "local/unknown {}")

    def test_project_registration(self):
        with (
            patch("chat_tools.project", return_value=""),
            self.assertRaises(ValueError),
        ):
            execute(self.root, "git", "")
        with (
            patch("chat_tools.project", return_value="demo"),
            patch(
                "chat_tools.project_request",
                return_value={"base": "abc", "files": {"solution.py": "pass"}},
            ) as api,
        ):
            self.assertIn("solution.py", execute(self.root, "files", "client-path"))
            api.assert_called_once_with("/inspect", {"kind": "files"})
