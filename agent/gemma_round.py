"""Run an offline adapter experiment and publish a local evaluation snapshot."""

import argparse
import json
import os
from pathlib import Path

import gemma_trial as trial
from learning import training_lock
from runtime import require
from worker import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument(
        "--publish", action="store_true", help="Update the local demo after scoring"
    )
    args = p.parse_args()
    base = args.base.resolve()
    out = args.out.resolve()
    prev = args.previous.resolve() / "adapter"
    require(
        not out.is_relative_to(Path(__file__).resolve().parents[1])
        and not out.is_relative_to(base),
        "external_output_required",
    )
    old = trial.check_adapter(prev)
    adapter = out / "adapter"
    if args.benchmark_only:
        trial.check_adapter(adapter)
    else:
        require(not out.exists(), "output_exists")
        image = os.environ["DF_IMAGE"]
        trial.verify(image)
    print("Checking checkpoint", flush=True)
    trial.check_base(base)
    with training_lock():
        tok, net = trial.load_base(base)
        from gemma_benchmark import lessons, run_suite

        if not args.benchmark_only:
            rows = lessons()
            model, info = trial.fit(tok, net, rows)
            info.update(
                base=str(base),
                datasetSHA256=digest(json.dumps(rows, sort_keys=True)),
                examples=[digest(json.dumps(r)) for r in rows],
                image=image,
            )
            out.mkdir(exist_ok=False)
            trial.save(model, adapter, info)
            net = model.unload()
            del model
        new = trial.check_adapter(adapter)
        from peft import PeftModel

        model = PeftModel.from_pretrained(net, prev, local_files_only=True).eval()
        model.load_adapter(str(adapter), adapter_name="round2", local_files_only=True)
        run_suite(tok, model, out, old, new)
        if args.publish:
            from publish_benchmark import publish

            publish(json.loads((out / "benchmark.json").read_text(encoding="utf8")))


if __name__ == "__main__":
    main()
