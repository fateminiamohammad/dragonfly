"""Exercise real adapter training using a temporary random model and synthetic data."""

import json
import tempfile
from pathlib import Path

from learning import train
from worker import digest, patch


def main():
    import torch
    from safetensors.torch import load_file

    torch.manual_seed(42)
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = root / "tiny"
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64,
                hidden_size=64,
                intermediate_size=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
            )
        )
        model.save_pretrained(base)
        raw = Tokenizer(
            models.WordLevel(
                {"<unk>": 0, "<eos>": 1, "add": 2, "fix": 3, "+": 4, "-": 5},
                unk_token="<unk>",
            )
        )
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>"
        )
        tok.chat_template = (
            "{% for message in messages %}{{message['content']}}{% endfor %}"
        )
        tok.save_pretrained(base)
        source = "def add(a,b): return a-b\n"
        answer = {"old": "a-b", "new": "a+b", "plan": "fix add"}
        _, diff = patch("solution.py", source, answer)
        row = {
            "file": "solution.py",
            "instruction": "fix add",
            "answer": answer,
            "source": source,
            "scope": "synthetic",
            "checks": [True, True],
            "baseline": False,
            "consent": True,
            "digest": digest(diff),
        }
        export = root / "export.json"
        export.write_text(json.dumps(row))
        manifest = {
            "seed": 42,
            "checkpoint": str(base),
            "baseConfigSHA256": digest(
                (base / "config.json").read_text(encoding="utf8")
            ),
            "accumulation": 2,
            "revision": "synthetic",
            "minimum": 1,
            "licenseApproved": True,
            "minFreeBytes": 300000000,
            "heldOutScopes": ["other"],
            "heldOutFamilies": ["strings"],
            "revoked": [],
            "approved": [
                {
                    "path": str(export),
                    "sha256": digest(export.read_text()),
                    "reviewed": True,
                    "family": "add",
                }
            ],
        }
        out = root / "candidate"
        try:
            train({**manifest, "baseConfigSHA256": "wrong"}, out)
        except ValueError as error:
            if str(error) != "incompatible_base" or out.exists():
                raise
        else:
            raise RuntimeError("Expected incompatible checkpoint rejection")
        second = {
            **row,
            "instruction": "fix subtraction",
            "source": source.replace("a-b", "a+b"),
            "answer": {"old": "a+b", "new": "a-b", "plan": "fix subtraction"},
        }
        second["digest"] = digest(
            patch(second["file"], second["source"], second["answer"])[1]
        )
        second_path = root / "second.json"
        second_path.write_text(json.dumps(second))
        manifest["approved"].append(
            {
                "path": str(second_path),
                "sha256": digest(second_path.read_text()),
                "reviewed": True,
                "family": "subtract",
            }
        )
        train({**manifest, "accumulation": 1}, root / "baseline")
        print(
            "accumulation 1 peak",
            json.loads((root / "baseline" / "candidate.json").read_text())["peakBytes"],
        )
        train(manifest, out)
        weights = load_file(out / "adapter_model.safetensors")
        if not any(
            "lora_B" in k and v.abs().max().item() > 0 for k, v in weights.items()
        ):
            raise RuntimeError("No adapter update")
        print((out / "candidate.json").read_text())


if __name__ == "__main__":
    main()
