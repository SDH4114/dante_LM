"""
eval.py — evaluate Dante on the SAME documents as v0/eval.py (data/val_texts.json).

The main number is bits_per_byte: it does not depend on the tokenizer, so v0
(3.02 bpb) and the new model can be compared directly.
  loss          — average error per token (cross-entropy, in nats)
  perplexity    — e^loss: "how many options the model is choosing between, on average"
  bits_per_byte — how many bits the model spends per byte of text (lower is better)

Run (from the project root):
     uv run python scripts/eval.py checkpoints/v1/r0
     uv run python scripts/eval.py checkpoints/v1/r0 checkpoints/v1/r1    # several at once
     uv run python scripts/eval.py checkpoints/v1/r0 --lang ru             # Russian val set
     uv run python scripts/eval.py checkpoints/v1/r2s --loops 1 2 4 7      # loop models: quality vs T

--lang en uses data/val_texts.json (the same set as v0, so the 3.02 baseline is comparable).
Other languages use data/val/<lang>.json, which prepare_data.py creates.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dante.checkpoint import load
from dante.data import load_val_texts
from dante.tokenizer import load_fast_tokenizer
from dante.utils import get_device


@torch.no_grad()
def evaluate(model, tok, texts, device, n_loops=None):
    context = model.cfg.context_size
    total_nll, total_tokens, total_bytes = 0.0, 0, 0
    for ids, text in zip(tok.encode_batch(texts), texts):  # with <BOS> and <EOS>, as in v0
        total_bytes += len(text.encode("utf-8"))
        # As in v0/eval.py: cut the document into pieces of the model's window
        for start in range(0, len(ids) - 1, context):
            chunk = ids[start:start + context + 1]
            if len(chunk) < 2:
                continue
            x = torch.tensor([chunk[:-1]], device=device)
            y = torch.tensor([chunk[1:]], device=device)
            logits = model(x, n_loops=n_loops)
            # reduction="sum": add up errors instead of averaging, so a short last piece
            # does not weigh as much as a long one. We average ourselves at the end.
            total_nll += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
            total_tokens += y.numel()
    loss = total_nll / total_tokens
    return {
        "loss": round(loss, 4),
        "perplexity": round(math.exp(loss), 2),
        "bits_per_byte": round(total_nll / math.log(2) / total_bytes, 4),  # nats -> bits, then per byte
        "tokens": total_tokens,
        "bytes": total_bytes,
        "bytes_per_token": round(total_bytes / total_tokens, 2),
    }


def load_texts(lang):
    if lang == "en":
        return load_val_texts()
    path = Path("data/val") / f"{lang}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run prepare_data.py with '{lang}' in --mix first.")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="*", default=["checkpoints/v1/r0"])
    parser.add_argument("--lang", default="en", help="en, ru, code, math")
    parser.add_argument("--loops", type=int, nargs="*", default=None, help="loop models: one or more T values to test")
    args = parser.parse_args()

    device = get_device()
    tok = load_fast_tokenizer("tokenizer/tokenizer.json")
    texts = load_texts(args.lang)

    for run_dir in args.run_dirs:
        model, config = load(run_dir, device)
        model.eval()
        loop_values = (args.loops or [model.cfg.default_loops]) if model.cfg.has_loops else [None]
        for n_loops in loop_values:
            start = time.time()
            result = evaluate(model, tok, texts, device, n_loops)
            result.update({"checkpoint": run_dir, "lang": args.lang, "loops": n_loops, "step": config.get("step"), "val_docs": len(texts), "device": str(device), "seconds": round(time.time() - start, 1), "date": time.strftime("%Y-%m-%d %H:%M")})
            loops_note = f", T={n_loops}" if n_loops else ""
            print(f"\n== {run_dir} [{args.lang}{loops_note}]")
            for key, value in result.items():
                print(f"  {key:15} {value}")
            # The result goes next to the weights: everything about a run lives in its own folder
            suffix = f"_T{n_loops}" if n_loops else ""
            out = Path(run_dir) / f"eval_{args.lang}{suffix}.json"
            out.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print("  saved:", out)


if __name__ == "__main__":
    main()
