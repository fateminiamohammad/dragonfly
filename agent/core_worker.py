"""Isolated CPU inference using the installed Dragonfly model-service environment."""

import json
import os
import sys
import time
from pathlib import Path


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from dragonfly.engine import Engine
    from dragonfly.schema import DecideRequest, to_answers, to_record

    torch.set_num_threads(min(6, torch.get_num_threads()))
    checkpoint = Path(sys.argv[1])
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf8"))
    if config["tier"] != "S" or not config["trained"]:
        raise ValueError("A trained Tier S encoder is required")
    engine = Engine.load(str(checkpoint), device="cpu")
    for line in sys.stdin:
        try:
            record, meta = to_record(DecideRequest.model_validate(json.loads(line)))
            start = time.perf_counter()
            probs, tokens, tiers = engine.probs([record])
            answer = to_answers(probs[0], meta)["decision"]
            result = {
                "answer": answer,
                "distribution": probs[0][0],
                "tokens": tokens[0],
                "tier": tiers[0][0],
                "model": checkpoint.name,
                "ms": round(1000 * (time.perf_counter() - start), 1),
            }
        except (ValueError, RuntimeError, IndexError, OverflowError):
            result = {
                "error": "NA Dragonfly could not process this question. Try shorter text or fewer options."
            }
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
