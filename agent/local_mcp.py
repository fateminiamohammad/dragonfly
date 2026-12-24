"""Bundled, read-only MCP stdio server for offline use and connection checks."""

import datetime
import json
import sys


def respond(request):
    method = request["method"]
    if method == "initialize":
        return {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "dragonfly-local", "version": "1.0"},
        }
    if method == "tools/list":
        return {
            "tools": [
                {
                    "name": "time",
                    "description": "UTC date and time",
                    "inputSchema": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                }
            ]
        }
    if (
        method == "tools/call"
        and request["params"]["name"] == "time"
        and not request["params"].get("arguments")
    ):
        return {
            "content": [
                {
                    "type": "text",
                    "text": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
            ]
        }
    raise ValueError("Unknown call")


if __name__ == "__main__":
    for line in sys.stdin:
        req = json.loads(line)
        if "id" not in req:
            continue
        message = {"jsonrpc": "2.0", "id": req["id"]}
        try:
            message["result"] = respond(req)
        except (ValueError, KeyError):
            message["error"] = {
                "code": -32602,
                "message": "Unknown tool or invalid arguments",
            }
        print(json.dumps(message), flush=True)
