"""Data: dataset loading, the fixed validation set for eval, and training batches."""
import json
from pathlib import Path

import numpy as np
import torch

VAL_PATH = Path("data/val_texts.json")  # shared by v0 and the new model, so bits-per-byte is comparable
VAL_DOCS = 50
VAL_SKIP = 200  # skip the first fineweb-edu documents: v0 was trained on the first 110


def load_fineweb():
    # streaming=True: documents are read one by one from the internet, nothing is downloaded in full
    from datasets import load_dataset
    return load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True, cache_dir="datasets/cache")


def load_val_texts():
    # The first run downloads the documents and saves them to a file; after that we always read the file.
    # This way the validation set NEVER changes. Do not delete or edit this file —
    # otherwise new results stop being comparable with old ones.
    if VAL_PATH.exists():
        return json.loads(VAL_PATH.read_text(encoding="utf-8"))
    texts = [sample["text"] for sample in load_fineweb().skip(VAL_SKIP).take(VAL_DOCS)]
    VAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_PATH.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(texts)} documents to {VAL_PATH}")
    return texts


def get_batch(tokens, batch_size, context_size, device, rng):
    # Random windows from one long tape of tokens (np.memmap over a .bin file).
    # Each piece is context_size+1 tokens: x = the first context_size,
    # y = the same shifted by 1 (at every position we guess the next token).
    starts = rng.integers(0, len(tokens) - context_size - 1, size=batch_size)
    chunk = np.stack([tokens[s:s + context_size + 1] for s in starts]).astype(np.int64)
    chunk = torch.from_numpy(chunk).to(device)
    return chunk[:, :-1], chunk[:, 1:]
