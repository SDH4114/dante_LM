"""
generate.py — generate text with Dante using the KV cache.

Run (from the project root):
  uv run python scripts/generate.py checkpoints/v1/r0
  uv run python scripts/generate.py checkpoints/v1/r2s --loops 2     # loop models: choose T
An empty line or Ctrl+C exits.
"""
import argparse

import torch

from dante.checkpoint import load
from dante.tokenizer import load_fast_tokenizer
from dante.utils import get_device


def sample(logits, temperature, top_k):
    # temperature < 1 — more confident and boring, > 1 — bolder and more random
    # top_k — pick only from the k most likely tokens
    if temperature <= 0:
        return int(logits.argmax())
    values, indices = torch.topk(logits.float() / temperature, top_k)
    probs = torch.softmax(values, dim=-1)
    return int(indices[torch.multinomial(probs, 1)])


@torch.no_grad()
def generate(model, ids, max_new_tokens=100, temperature=0.8, top_k=40, eos_id=None, n_loops=None):
    device = next(model.parameters()).device
    limit = model.rope_cos.size(0)  # RoPE is not computed past this position
    # prefill: read the whole prompt in one pass and remember K/V
    logits, cache = model(torch.tensor([ids], device=device), use_cache=True, n_loops=n_loops)
    out = list(ids)
    for _ in range(max_new_tokens):
        next_id = sample(logits[0, -1], temperature, top_k)
        out.append(next_id)
        if next_id == eos_id or len(out) >= limit:
            break
        # decode: only one new token, everything else comes from the cache
        logits, cache = model(torch.tensor([[next_id]], device=device), past_kvs=cache, use_cache=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", default="checkpoints/v1/r0")
    parser.add_argument("--loops", type=int, default=None, help="loop models: T (default: the model's default_loops)")
    args = parser.parse_args()
    run_dir = args.run_dir
    device = get_device()
    model, config = load(run_dir, device)
    model.eval()
    tok = load_fast_tokenizer("tokenizer/tokenizer.json")
    sp = tok.special_tokens
    print(f"{run_dir}, step {config.get('step')}. Empty line to exit.")

    while True:
        try:
            prompt = input("> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            break
        ids = [sp["<BOS>"]] + tok.encode(prompt, add_special=False)
        out = generate(model, ids, max_new_tokens=120, eos_id=sp["<EOS>"], n_loops=args.loops)
        print(tok.decode(out[1:]))  # decode skips special tokens by itself: they have no bytes


if __name__ == "__main__":
    main()
