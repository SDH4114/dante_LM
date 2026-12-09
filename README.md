# Dante-LM

A small language model written from scratch: own tokenizer (Rust), own architecture, own training.

## Layout

```
dante/              the library — everything the scripts import
  config.py           model settings and presets (r0 ... r4)
  layers.py           RMSNorm, RoPE, attention, SwiGLU, block
  memory.py           n-gram memory (stage 1)
  model.py            the model: plain stack or prelude -> core x T -> coda
  tokenizer.py        text-cutting rules + loading the Rust tokenizer
  data.py             datasets, fixed eval set, training batches
  checkpoint.py       save / load (safetensors + config.json)
  utils.py            device, GPU sync, learning rate schedule
scripts/            what you run
  train.py  eval.py  generate.py  prepare_data.py  train_tokenizer.py
dante_tokenizer/    the Rust tokenizer (BPE training, encode, decode)
tokenizer/          tokenizer.json (65,536 tokens)
docs/               PLAN.md (roadmap, risks) and EXPERIMENTS.md (stage 1)
v0/                 the first model (legacy, frozen, run from inside v0/)
checkpoints/        one folder per run: weights + config + eval results
                    (v0/ and v1/<run>/; big weight files are not in git, the json files are)
data/               eval texts and tokenized datasets   (bin files not in git)
```

Code (library) lives in `dante/`, things you run live in `scripts/`,
data and weights live in their own folders. Always run scripts from the project root.

## Setup (once)

```
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh    # Rust, for the tokenizer
uv sync                                                            # installs dante + the Rust tokenizer
```

## Quick start

```
uv run python scripts/prepare_data.py --out data/bin_mix --mb 2000
uv run python scripts/train.py --run r0 --steps 6000 --data data/bin_mix
uv run python scripts/eval.py checkpoints/v1/r0              # English, comparable with v0
uv run python scripts/eval.py checkpoints/v1/r0 --lang ru    # also: code, math
uv run python scripts/generate.py checkpoints/v1/r0
```

## Results

| Model | Params (blocks) | Bits per byte (en) |
|---|---|---|
| v0 | 0.27M | 3.02 |
| R0 | 9.4M (+25M token table) | **1.30** |

See `docs/PLAN.md` for the roadmap and risks, and `docs/EXPERIMENTS.md` for stage 1.
