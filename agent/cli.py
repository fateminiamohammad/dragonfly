"""Authenticated loopback client."""

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument(
        "action",
        choices=[
            "plan",
            "models",
            "get",
            "list",
            "verify",
            "repair",
            "cancel",
            "approve",
            "export",
            "memory",
            "remember",
            "preview",
            "forget",
        ],
    )
    parser.add_argument("value", nargs="?")
    parser.add_argument("--base")
    parser.add_argument("--model", help="Local alias returned by the models command")
    parser.add_argument(
        "--review",
        action="store_true",
        help="Show a readable diff and verification command instead of JSON",
    )
    parser.add_argument("--digest")
    parser.add_argument("--instruction")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--consent", action="store_true")
    parser.add_argument(
        "--kind",
        choices=["correction", "preference", "project-fact"],
        default="preference",
    )
    parser.add_argument("--source", default="user")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    path = "/runs"
    data = {"repo": args.repo}
    if args.model is not None:
        if args.action not in ("plan", "repair"):
            parser.error("--model is only valid for plan and repair")
        data["model"] = args.model
    if args.action == "models":
        path = "/models?" + urllib.parse.urlencode(data)
        data = None
    elif args.action == "plan":
        data.update(
            id=uuid.uuid4().hex,
            instruction=args.value,
            memory=args.memory,
            trainingConsent=args.consent,
        )
        if args.base:
            data["base"] = args.base
    elif args.action in ("memory", "preview", "remember", "forget"):
        path = "/memory/" + args.action
        data.update(
            text=args.value,
            id=args.value,
            approved=args.consent,
            kind=args.kind,
            source=args.source,
        )
    else:
        if args.action != "list":
            if (
                not args.value
                or not args.value.replace("-", "").replace("_", "").isalnum()
            ):
                parser.error("run ID required")
            path += "/" + args.value
        if args.action in ("list", "get"):
            path += "?" + urllib.parse.urlencode(data)
            data = None
        else:
            path += "/" + args.action
            data.update(
                base=args.base,
                digest=args.digest,
                trainingConsent=args.consent,
                instruction=args.instruction,
            )
    req = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/api/agent" + path,
        json.dumps(data).encode() if data else None,
        {
            "Authorization": "Bearer " + os.environ["DF_TOKEN"],
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        ).open(req, timeout=120) as res:
            result = json.load(res)
            if args.review:
                import shlex
                import subprocess

                if not isinstance(result, dict) or not result.get("diff"):
                    parser.error("Review needs a run with a proposed diff")
                for line in result["diff"].splitlines():
                    print(
                        "".join(
                            char if char.isprintable() else repr(char)[1:-1]
                            for char in line
                        )
                    )
                args_to_text = (
                    subprocess.list2cmdline if os.name == "nt" else shlex.join
                )
                if result.get("state") == "proposed":
                    print(args_to_text(result["verifyCommand"]))
            else:
                print(json.dumps(result, indent=2))
    except urllib.error.HTTPError as e:
        raise SystemExit(e.read().decode()) from None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


if __name__ == "__main__":
    main()
