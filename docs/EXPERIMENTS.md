# Stage 1 — Experiments

Question: does "knowledge in memory, thinking in loops" beat a plain transformer
at the same parameters or the same compute?

## Hypotheses

1. **H1 (quality):** loops + memory (R4) gives lower bits per byte than plain models.
2. **H2 (speed knob):** a loop model trained with random T still works well with fewer loops.
3. **H3 (cheap knowledge):** the memory table improves quality without slowing tokens/s much.

## Models

| Run | Preset | What | Blocks params | Depth (layers run) |
|---|---|---|---|---|
| R0s | `r0` | plain, 6 blocks | 9.4M | 6 |
| R1s | `r1` | plain, 12 blocks | 18.9M | 12 |
| R2s | `r2` | loops: 2 + 2×T + 2, T random 1..7 in training | 9.4M | 12 at T=4 |
| R3s | `r3` | R0 + n-gram memory (2^18 rows × 2 orders) | 9.6M + 67M table | 6 |
| R4s | `r4` | loops + memory | 9.6M + 67M table | 12 at T=4 |

Fair comparisons:
- R2 vs R0 — same parameters, R2 thinks longer.
- R2 vs R1 — same compute at T=4, R2 has half the parameters.
- R3 vs R0 — same compute, R3 adds a cheap memory table.
- R4 vs all — the full idea.

## Protocol

Same for every run: data `data/bin_v1` (English), **2000 steps** (~65M tokens),
seed 42, the default recipe in `scripts/train.py`. R0 (6000 steps) is not used here —
it saw 3× more data. R0s is the fair baseline.

Main metric: bits per byte from `scripts/eval.py` (the fixed v0 set).
Also: tokens/s from the training log, and for loop models a curve "bpb vs T".

## Commands

One run per night or one after another (each ~2.5–5 hours on the M3 Pro):

```
caffeinate -i uv run python scripts/train.py --run r0s --preset r0 --steps 2000
caffeinate -i uv run python scripts/train.py --run r2s --preset r2 --steps 2000
caffeinate -i uv run python scripts/train.py --run r3s --preset r3 --steps 2000
caffeinate -i uv run python scripts/train.py --run r1s --preset r1 --steps 2000
caffeinate -i uv run python scripts/train.py --run r4s --preset r4 --steps 2000
```

Evaluate:

```
uv run python scripts/eval.py checkpoints/v1/r0s checkpoints/v1/r1s checkpoints/v1/r3s
uv run python scripts/eval.py checkpoints/v1/r2s checkpoints/v1/r4s --loops 1 2 4 7
```

## Results

| Run | bpb (en) | tokens/s (train) | Notes |
|---|---|---|---|
| R0s | | | |
| R1s | | | |
| R2s, T=1 / 2 / 4 / 7 | | | |
| R3s | | | |
| R4s, T=1 / 2 / 4 / 7 | | | |

## Known limits

- One seed per run: differences under ~0.01 bpb may be noise.
- Small models and few tokens: results may not hold at larger scale.
- In loop models every loop keeps its own KV cache during generation, so memory for
  the cache grows with T. Fine at this size; must be solved before scaling.
- The memory table (67M params) is counted separately: it costs RAM, not compute.
