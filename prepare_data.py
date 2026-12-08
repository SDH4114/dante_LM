"""
prepare_data.py — tokenize the dataset ONCE and save it to disk.

Why: tokenizing millions of documents on every training run would take hours.
Instead we do what big projects (nanoGPT and others) do:
  1) turn all text into one long tape of token ids, once;
  2) save it as raw uint16 numbers (2 bytes per token) in a .bin file;
  3) during training, read the needed pieces straight from disk with np.memmap,
     without loading the whole file into memory.

uint16 holds numbers from 0 to 65,535 — exactly the 65,536-token vocabulary.
With uint32 the file would be twice as big.

Needs the Rust tokenizer: uv pip install ./dante_tokenizer
Run: uv run python prepare_data.py --docs 200000
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from dante.data import VAL_DOCS, VAL_SKIP, load_fineweb
from tokenizer.io import load_fast_tokenizer

BATCH = 256  # how many documents to tokenize at a time


def write_split(out_dir, name, texts, tok):
    path = out_dir / f"{name}.bin"
    n_tokens = 0
    # Write in chunks so we never hold the whole tokenized dataset in memory
    with open(path, "wb") as f:
        for i in range(0, len(texts), BATCH):
            for ids in tok.encode_batch(texts[i:i + BATCH]):  # Rust, on all CPU cores
                arr = np.array(ids, dtype=np.uint16)
                arr.tofile(f)
                n_tokens += len(arr)
    return n_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=200_000, help="how many documents to take")
    parser.add_argument("--val-docs", type=int, default=50)
    # Skip past the documents eval.py uses (VAL_SKIP .. VAL_SKIP + VAL_DOCS), so we never train on them
    parser.add_argument("--skip", type=int, default=VAL_SKIP + VAL_DOCS + 50)
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--out", default="data/bin_v1", help="folder for train.bin, val.bin, meta.json")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if (out_dir / "train.bin").exists():
        raise SystemExit(f"{out_dir}/train.bin already exists — pick another --out folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_fast_tokenizer(args.tokenizer)

    start = time.time()
    texts = [s["text"] for s in load_fineweb().skip(args.skip).take(args.docs + args.val_docs)]
    print(f"Downloaded {len(texts)} documents in {time.time() - start:.0f}s")

    start = time.time()
    val_texts, train_texts = texts[:args.val_docs], texts[args.val_docs:]
    n_val = write_split(out_dir, "val", val_texts, tok)
    n_train = write_split(out_dir, "train", train_texts, tok)
    print(f"Tokenized in {time.time() - start:.1f}s: train {n_train} tokens, val {n_val}")

    # Bytes of text are needed to turn loss per token into bits-per-byte
    val_bytes = sum(len(t.encode("utf-8")) for t in val_texts)
    train_bytes = sum(len(t.encode("utf-8")) for t in train_texts)

    # meta.json — the dataset's "passport": what it was made from and how
    meta = {"tokenizer": args.tokenizer, "dtype": "uint16", "train_tokens": n_train, "val_tokens": n_val, "train_bytes": train_bytes, "val_bytes": val_bytes, "docs": args.docs, "val_docs": args.val_docs, "skip": args.skip, "source": "HuggingFaceFW/fineweb-edu sample-10BT", "created": time.strftime("%Y-%m-%d %H:%M")}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Done:", out_dir)


if __name__ == "__main__":
    main()
