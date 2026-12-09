"""
prepare_data.py — tokenize a MIX of datasets ONCE and save it to disk.

Why: tokenizing millions of documents on every training run would take hours.
Instead we do what big projects (nanoGPT and others) do:
  1) turn all text into one long tape of token ids, once;
  2) save it as raw uint16 numbers (2 bytes per token) in a .bin file;
  3) during training, read random pieces straight from disk with np.memmap,
     without loading the whole file into memory.

uint16 holds numbers from 0 to 65,535 — exactly the 65,536-token vocabulary.

The mix: each source gets a share of the total megabytes of text.
Training takes RANDOM windows from train.bin, so the order of sources inside
the file does not matter — every batch is already mixed.

For each source we also save a fixed validation set:
  data/val/<source>.json  — raw texts, for eval.py --lang <source> (not for English:
                            eval.py uses data/val_texts.json there, the v0 comparison set)
  <out>/val.bin           — all val texts together, for the val loss during training

Needs the Rust tokenizer: uv pip install ./dante_tokenizer
Run (from the project root):
  uv run python scripts/prepare_data.py --out data/bin_mix --mb 2000 --mix en=0.6,ru=0.2,code=0.15,math=0.05
  uv run python scripts/prepare_data.py --out data/bin_en --mb 950 --mix en=1          # English only
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from dante.data import VAL_DOCS, VAL_SKIP
from dante.tokenizer import load_fast_tokenizer

BATCH = 256  # how many documents to tokenize at a time
VAL_DIR = Path("data/val")

# Where every source comes from. "skip": how many documents to skip at the start.
# For English we skip past the docs used by data/val_texts.json (the v0 comparison set).
# Code is Python only for now (codeparrot-clean is a Python dataset).
SOURCES = {
    "en":   {"path": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "field": "text", "skip": VAL_SKIP + VAL_DOCS + 50},
    "ru":   {"path": "HuggingFaceFW/fineweb-2", "name": "rus_Cyrl", "field": "text", "skip": 0},
    "code": {"path": "codeparrot/codeparrot-clean", "name": None, "field": "content", "skip": 0},
    "math": {"path": "HuggingFaceTB/finemath", "name": "finemath-4plus", "field": "text", "skip": 0},
}


def parse_mix(text):
    # "en=0.6,ru=0.2" -> {"en": 0.6, "ru": 0.2}, shares are normalized to sum to 1
    mix = {}
    for part in text.split(","):
        name, share = part.split("=")
        if name not in SOURCES:
            raise SystemExit(f"Unknown source '{name}'. Known: {', '.join(SOURCES)}")
        mix[name] = float(share)
    total = sum(mix.values())
    return {name: share / total for name, share in mix.items()}


def stream_texts(source):
    # streaming=True: documents come one by one, nothing is downloaded in full
    from datasets import load_dataset
    cfg = SOURCES[source]
    ds = load_dataset(cfg["path"], name=cfg["name"], split="train", streaming=True)
    for sample in ds.skip(cfg["skip"]):
        text = sample[cfg["field"]]
        if text:
            yield text


def write_tokens(f, texts, tok):
    # Tokenize a batch in Rust (all CPU cores) and append the ids to an open .bin file
    n = 0
    for ids in tok.encode_batch(texts):  # with <BOS> and <EOS> around every document
        arr = np.array(ids, dtype=np.uint16)
        arr.tofile(f)
        n += len(arr)
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="folder for train.bin, val.bin, meta.json")
    parser.add_argument("--mb", type=float, default=2000, help="total megabytes of TRAIN text")
    parser.add_argument("--mix", default="en=0.6,ru=0.2,code=0.15,math=0.05")
    parser.add_argument("--val-docs", type=int, default=50, help="validation documents per source")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if (out_dir / "train.bin").exists():
        raise SystemExit(f"{out_dir}/train.bin already exists — pick another --out folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    tok = load_fast_tokenizer(args.tokenizer)
    mix = parse_mix(args.mix)
    report = {}
    start_all = time.time()

    with open(out_dir / "train.bin", "wb") as train_f, open(out_dir / "val.bin", "wb") as val_f:
        for source, share in mix.items():
            start = time.time()
            texts = stream_texts(source)

            # 1. Validation: the first val_docs documents. Saved as raw text too,
            #    so eval.py --lang <source> can measure bits-per-byte on them.
            val_texts = [next(texts) for _ in range(args.val_docs)]
            # English is evaluated on data/val_texts.json (the v0 comparison set), so no file for it.
            val_path = VAL_DIR / f"{source}.json"
            if source != "en" and not val_path.exists():  # never overwrite: old results must stay comparable
                val_path.write_text(json.dumps(val_texts, ensure_ascii=False), encoding="utf-8")
            val_tokens = write_tokens(val_f, val_texts, tok)
            val_bytes = sum(len(t.encode("utf-8")) for t in val_texts)

            # 2. Training: the next documents, until this source has its share of bytes
            target = args.mb * 1e6 * share
            train_tokens, train_bytes, docs, batch = 0, 0, 0, []
            for text in texts:
                batch.append(text)
                train_bytes += len(text.encode("utf-8"))
                docs += 1
                if len(batch) == BATCH:
                    train_tokens += write_tokens(train_f, batch, tok)
                    batch = []
                if train_bytes >= target:
                    break
            if batch:
                train_tokens += write_tokens(train_f, batch, tok)

            report[source] = {"share": round(share, 3), "docs": docs, "train_mb": round(train_bytes / 1e6, 1), "train_tokens": train_tokens, "val_tokens": val_tokens, "val_bytes": val_bytes}
            print(f"{source:5} {docs:8d} docs, {train_bytes / 1e6:7.1f} MB, {train_tokens / 1e6:6.1f}M tokens, {time.time() - start:.0f}s")

    total = lambda key: sum(r[key] for r in report.values())
    # meta.json — the dataset's "passport". train.py reads val_bytes / val_tokens from it
    # to turn loss into bits-per-byte.
    meta = {
        "tokenizer": args.tokenizer,
        "dtype": "uint16",
        "mix": args.mix,
        "train_tokens": total("train_tokens"),
        "val_tokens": total("val_tokens"),
        "val_bytes": total("val_bytes"),
        "sources": report,
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done in {time.time() - start_all:.0f}s: {meta['train_tokens'] / 1e6:.1f}M train tokens -> {out_dir}")


if __name__ == "__main__":
    main()
