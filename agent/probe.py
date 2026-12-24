"""Inspect a local provider without sharing repository data."""

import argparse
import json

from runtime import api_path, complete, request, require

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=1234)
    p.add_argument("--model")
    p.add_argument("--engine", choices=["magnitude", "openai"])
    args = p.parse_args()
    provider = {"port": args.port, "model": args.model}
    if args.engine:
        provider["engine"] = args.engine
    names = [x["id"] for x in request(args.port, api_path(provider, "models"))["data"]]
    if args.model:
        require(args.model in names, "missing_model")
        reply, metrics = complete(
            provider,
            "Fix addition. Source: def add(a,b): return a-b",
        )
        require(
            reply["old"] in "def add(a,b): return a-b" and bool(reply["new"]),
            "invalid_reply",
        )
        print(json.dumps(metrics))
    else:
        print(json.dumps(names))
