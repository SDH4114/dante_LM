# Dante-LM

A small language model written from scratch: own tokenizer (Rust), own architecture, own training.

## Layout

```
dante/              the model package (config, model, checkpoints, data, utils)
tokenizer/          tokenizer.json (65,536 tokens) + loading helpers
dante_tokenizer/    the Rust tokenizer (BPE training, encode, decode)
train.py            train a model
eval.py             bits-per-byte on the fixed validation set
generate.py         chat with a trained model
prepare_data.py     tokenize the dataset once into data/bin_v1/*.bin
train_tokenizer.py  train a new tokenizer
v0/                 the first model (legacy, frozen)
checkpoints/        weights: v0/ and v1/<run>/
data/               val_texts.json (fixed English eval set), val/<lang>.json, tokenized datasets
results/            eval, bench and training logs
```

## Quick start

```
uv pip install ./dante_tokenizer          # once, needs Rust
uv run python prepare_data.py --out data/bin_mix --mb 2000 --mix en=0.6,ru=0.2,code=0.15,math=0.05
uv run python train.py --run r0 --steps 6000 --data data/bin_mix
uv run python eval.py checkpoints/v1/r0              # English, comparable with v0
uv run python eval.py checkpoints/v1/r0 --lang ru    # also: code, math
uv run python generate.py checkpoints/v1/r0
```

## Model

Llama-style transformer: RMSNorm, RoPE, SwiGLU, GQA, QK-norm, hybrid local/global
attention, tied embeddings, KV cache. Sizes are in `dante/config.py`.

Baseline to beat: v0 = **3.02 bits per byte** on `data/val_texts.json`.

See PLAN.md for the status, next steps and known risks.
