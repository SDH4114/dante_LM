"""
train_tokenizer.py — train the Dante tokenizer (v1).

What it does:
  1. downloads a sample of text: English, Russian, code (Python), math;
  2. trains byte-level BPE in Rust (dante_tokenizer) — 61,184 regular tokens;
  3. leaves 4,096 empty ids for future languages and adds 256 special tokens,
     so the vocabulary is 65,536 = 2^16;
  4. saves tokenizer/tokenizer.json (refuses to overwrite an existing file);
  5. checks quality: round-trip, and how many bytes of text fit in one token
     for each language, compared with the v0 tokenizer.

The old v0 script lives in v0/train_tokenizer.py.

Needs the Rust tokenizer: uv pip install ./dante_tokenizer
Run (from the project root):
     uv run python scripts/train_tokenizer.py --out tokenizer/new.json             (~600 MB of text)
     uv run python scripts/train_tokenizer.py --mb 50 --out tokenizer/test.json    (quick trial)
"""
import argparse
import json
import time
from pathlib import Path

import dante_tokenizer
from datasets import load_dataset

from dante.tokenizer import PATTERN_V1

VOCAB_SIZE = 65_536   # 2^16: a token id fits in uint16 (2 bytes)
N_SPECIAL = 256       # the last 256 ids are special tokens
N_RESERVED = 4_096    # room for future languages: these ids are empty for now
# Id layout:
#   0 ..... 255     — raw bytes
#   256 ... 61183   — BPE merges (trained now)
#   61184 . 65279   — reserve: merges for a new language go here later,
#                     staying inside 2^16 and without changing old ids
#   65280 . 65535   — special tokens
N_MERGE_IDS = VOCAB_SIZE - N_SPECIAL - N_RESERVED  # 61,184: regular tokens go up to this id

# Data mix: where the text comes from and what share of the total it gets.
# The share only shapes the "alphabet": which languages get more whole-word tokens.
# What the model itself learns, and in what order, is decided later, in training.
# Azerbaijani is not included yet (we decided to add it later). To add it,
# uncomment the "az" line and lower the other shares. This must be done BEFORE
# the first model is trained on this tokenizer — after that the vocabulary is fixed
# (or new merges go into the reserved ids).
MIX = {
    "en":   {"share": 0.50, "path": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "field": "text"},
    "ru":   {"share": 0.25, "path": "HuggingFaceFW/fineweb-2", "name": "rus_Cyrl", "field": "text"},
    "code": {"share": 0.20, "path": "codeparrot/codeparrot-clean", "name": None, "field": "content"},
    "math": {"share": 0.05, "path": "HuggingFaceTB/finemath", "name": "finemath-4plus", "field": "text"},
    # "az": {"share": 0.10, "path": "HuggingFaceFW/fineweb-2", "name": "azj_Latn", "field": "text"},
}

# Special tokens: service "words" that never appear in normal text.
# The model sees them as separate ids. Only <BOS>/<EOS> are used now; the rest are
# reserved for later stages: chat, tools, thinking, images, voice.
# Important: the string "<|user|>" inside normal text is NOT turned into a special token —
# it is cut into normal bytes. Only our code inserts special tokens.
# So a user cannot "fake" service markup inside their message.
NAMED_SPECIALS = [
    "<BOS>", "<EOS>", "<PAD>", "<UNK>",
    "<|system|>", "<|user|>", "<|assistant|>", "<|end_turn|>",
    "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>",
    "<|think|>", "<|/think|>",
    "<|image|>", "<|image_start|>", "<|image_end|>",
    "<|audio|>", "<|audio_start|>", "<|audio_end|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",  # fill in code in the middle of a file
    "<|file|>", "<|repo|>",
]


def collect(source, target_bytes, skip_docs=0):
    # Read the dataset as a stream: nothing is downloaded in full,
    # documents come one by one until we have enough bytes.
    cfg = MIX[source]
    ds = load_dataset(cfg["path"], name=cfg["name"], split="train", streaming=True)
    texts, size = [], 0
    for sample in ds.skip(skip_docs):
        text = sample[cfg["field"]]
        if not text:
            continue
        texts.append(text)
        size += len(text.encode("utf-8"))
        if size >= target_bytes:
            break
    return texts, size


def build_special_tokens():
    first_id = VOCAB_SIZE - N_SPECIAL  # 65,280
    names = NAMED_SPECIALS + [f"<|reserved_{i}|>" for i in range(N_SPECIAL - len(NAMED_SPECIALS))]
    assert len(names) == N_SPECIAL
    return {name: first_id + i for i, name in enumerate(names)}


def bytes_per_token(tok, texts):
    # Compression: how many bytes of text one token covers on average.
    # Higher is better: the same text takes fewer tokens, the model sees more
    # meaning in the same context window and learns faster.
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    n_tokens = sum(len(ids) for ids in tok.encode_batch(texts, add_special=False))
    return n_bytes / max(1, n_tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mb", type=float, default=600, help="total megabytes of text")
    parser.add_argument("--out", default="tokenizer/tokenizer.json")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. To retrain, rename the old file yourself first.")

    total_bytes = args.mb * 1e6
    texts, report = [], {}

    # 1. Collect data according to the mix
    for source, cfg in MIX.items():
        start = time.time()
        part, size = collect(source, total_bytes * cfg["share"])
        texts.extend(part)
        report[source] = {"docs": len(part), "mb": round(size / 1e6, 1)}
        print(f"{source:5} {len(part):7d} docs, {size / 1e6:7.1f} MB, {time.time() - start:.0f}s")

    # 2. Train BPE in Rust. 0..255 are bytes, 256..61183 are merges
    start = time.time()
    merges = dante_tokenizer.train_bpe(texts, N_MERGE_IDS, PATTERN_V1)
    train_seconds = round(time.time() - start, 1)
    print(f"BPE: {len(merges)} merges in {train_seconds}s")
    if len(merges) < N_MERGE_IDS - 256:
        print("Warning: fewer merges than planned — not enough data, raise --mb")

    # 3. Save in the same format as v0, plus the pattern and a "passport"
    special_tokens = build_special_tokens()
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": "v1",
        "vocab_size": VOCAB_SIZE,
        "pattern": PATTERN_V1,
        "reserved_ids": [N_MERGE_IDS, VOCAB_SIZE - N_SPECIAL - 1],  # empty reserve, inclusive
        "merges": [{"pair": list(pair), "id": token_id} for pair, token_id in merges],
        "special_tokens": special_tokens,
        "trained_on": report,
        "train_seconds": train_seconds,
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out)

    # 4. Check on NEW documents (not the ones we trained on)
    tok = dante_tokenizer.Tokenizer.from_file(str(out), PATTERN_V1)
    old = dante_tokenizer.Tokenizer.from_file("v0/tokenizer/tokenizer.json")
    assert tok.vocab_size == VOCAB_SIZE, tok.vocab_size

    print("\nlang  | bytes per token: v0 -> new | round-trip")
    for source in MIX:
        held_out, _ = collect(source, 300_000, skip_docs=report[source]["docs"])
        ok = all(tok.decode(tok.encode(t, add_special=False)) == t for t in held_out)
        print(f"{source:5} | {bytes_per_token(old, held_out):5.2f} -> {bytes_per_token(tok, held_out):5.2f} | {'ok' if ok else 'ERROR'}")

    sample = "Привет! Dante 2026 считает: 12 + 30 = 42.\n    def f(x): return x ** 2"
    ids = tok.encode(sample, add_special=False)
    # A "�" is half of a letter: a Cyrillic letter takes 2 bytes, and a rare
    # combination can be split in the middle. Together the tokens give normal text.
    print("\nExample:", [tok.decode([i]) for i in ids])


if __name__ == "__main__":
    main()
