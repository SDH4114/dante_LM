# dante_tokenizer

Byte-level BPE for Dante-LM, written in Rust: training, encode, decode.
It gives **the same tokens and the same merges** as the Python version in
`v0/tokenizer/bpe.py` (tested on Python source code, Russian, Azerbaijani, emoji).

## Install (once)

1. Rust: `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`
2. From the project root: `uv pip install ./dante_tokenizer`

`uv` builds the module with maturin (a build tool for Rust modules in Python).
Check: `uv run python -c "import dante_tokenizer; print('ok')"`

After changing the Rust code, rebuild with
`uv pip install --reinstall --no-cache ./dante_tokenizer`.

## Use

```python
from tokenizer.io import load_fast_tokenizer

tok = load_fast_tokenizer("tokenizer/tokenizer.json")  # reads the pattern from the file
ids = tok.encode("Hello, Dante!")          # with <BOS> and <EOS>
ids = tok.encode("Hello", add_special=False)
text = tok.decode(ids)
batches = tok.encode_batch(texts)          # in parallel on all cores

import dante_tokenizer
merges = dante_tokenizer.train_bpe(texts, 61184, pattern)   # [((a, b), id), ...]
```

## How it works (src/lib.rs)

- **pretokenize** — cuts text into pieces with a regex. Merges never cross a piece boundary.
- **train** — each unique piece is stored once, together with its count.
  Pair counts live in a heap (BinaryHeap), so the best pair is found without
  scanning all pairs. After a merge, only the pieces that contained the pair are updated.
  For equal counts the pair that appears earlier in the text wins:
  exactly how Python `Counter.most_common` picks.
- **encode** — inside a piece, the pair that was learned earliest is merged first.
  Repeated words inside one text are cached.

## Tests

`cargo test --release`
