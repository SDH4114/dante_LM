# Dante v0 (legacy)

The first working model: 268,918 parameters, 502-token tokenizer, 64-token context.
This code is frozen. The current model lives in the project root (`dante/`).

Run everything from inside this folder:

```
cd v0
uv run python eval.py        # bits-per-byte of v0 on ../data/val_texts.json (3.02)
uv run python bench.py
uv run python generate.py
```

Weights: `../checkpoints/v0/`. Tokenizer: `tokenizer/tokenizer.json` (502 tokens).
