# Dante — Plan

Last update: 2026-12-08. Long-term goal: a 27–35B model with a 1M-token context,
images and voice, for my own work (IT, code, math). We grow step by step:
every step first proves an idea on a small model, then scales.

## Status

| Part | State | Where |
|---|---|---|
| v0 | trained, baseline **3.02 bits per byte** (bpb) | `checkpoints/v0/`, HF `v0/` |
| Tokenizer v1 | 65,536 ids: 60,928 merges + 4,096 reserve + 256 special. Trained on 600 MB: en 300, ru 150, code 120, math 30 | `tokenizer/tokenizer.json`, HF `v1/` |
| Rust tokenizer | works on Mac, same output as Python | `dante_tokenizer/` |
| Model code | Llama-style + hybrid attention + KV cache, tested on a tiny model | `dante/` |
| English data | 213M tokens (fineweb-edu) | `data/bin_v1/` (local only) |
| Mixed data | script ready: en / ru / code (Python only) / math | `prepare_data.py` |
| Probe on Mac | 6,600 tokens/s in fp32, memory OK | — |

## Next steps

- [ ] Probe bf16 (2 min): `uv run python train.py --run probe-bf16 --steps 30 --eval-every 10 --dtype bf16`
- [ ] Train **R0** overnight: `caffeinate -i uv run python train.py --run r0 --steps 6000` (add `--dtype bf16` if the probe was faster)
- [ ] Evaluate R0: `uv run python eval.py checkpoints/v1/r0` — goal: below 3.02 bpb
- [ ] Upload R0 to HF with a model card; move the old root `tokenizer.json` on HF into `v0/`
- [ ] Back up `data/bin_v1/` as a private HF dataset (it is only on the Mac)
- [ ] Build mixed data: `uv run python prepare_data.py --out data/bin_mix --mb 2000`
- [ ] Collect 50–100 real tasks from my own work, with correct answers (my own eval set)

## Stage 1 — experiments (small models, Mac)

Idea: "knowledge in memory, thinking in loops". All runs use the same data, the same
number of tokens and the same seed. Main metric: bpb; also tokens/s and memory.

| Run | What | Compare with |
|---|---|---|
| R0 | plain transformer, 6 layers | baseline by parameters |
| R1 | plain transformer, 12 layers | baseline by compute (like R2 with T=4) |
| R2 | loops: 2 + 2×T + 2 layers | R0 and R1 |
| R3 | R0 + n-gram memory (Engram-style hashed table) | R0 |
| R4 | loops + memory | all |

- [ ] Write the loop core (LoopFormer-style: step number fed to every loop, random T in training)
- [ ] Write the n-gram memory module (hashed 2/3-grams, 4 hash functions, sigmoid gate)
- [ ] Decide how loops and the KV cache work together (one cache for all loops?)
- [ ] Literature check before calling the idea new
- [ ] Short report with tables and plots

Research ideas for later: thinking depth chosen by memory "surprise"; self-speculative
decoding (T=1 drafts, T=8 checks); training sparsity to be cache-friendly.

## Stage 2 — knowledge

- [ ] Continue training on the mixed data (ru, code, math). Mix in old data so the model does not forget.
- [ ] Measure every language: `eval.py --lang ru / code / math`
- [ ] Later: Azerbaijani (use the 4,096 reserved ids; the extension script is not written yet)
- [ ] Later: more programming languages, not only Python

## Road to the final model

| Stage | Size | Hardware | Done when |
|---|---|---|---|
| 1. Experiments | 10–50M | Mac | architecture decided |
| 2. Scale ladder | 50M → 300M | Mac or 1 rented GPU | gains hold as the model grows |
| 3. First real base | ~1B | rented GPUs | writes coherent text and simple code |
| 4. Post-training | ~1B | rented GPUs | chat, tools, solves part of my own tasks |
| 5. Middle model | 3–8B | cluster | context up to 128k |
| 6. Multimodal | on stage 5 | cluster | images, then voice |
| 7. Final | 27–35B | big cluster | context up to 1M |

Post-training order: SFT (instructions) → DPO (preferences) → RL on checkable tasks
(math answers, code tests) → tools → agent loop.

## Known risks

**Model and training**
- The vocabulary eats a small model: of 34.6M parameters only 9.4M are "thinking", 25M are the token table.
- R0 is under-trained: ~6 tokens per parameter; the usual guide (Chinchilla) is about 20.
  R0 is a reference point, not a verdict on the architecture.
- The val set is small (50 docs): differences of ~0.01 bpb can be noise. Trust bigger gaps or repeat with other seeds.
- Generation stops at 4,096 tokens (the RoPE table is 4 × context).

**Mac**
- Long runs: use `caffeinate -i`, keep it charging; heat can slow it down. Resume with `--resume` (saves every 500 steps).
- Disk: one run ≈ 415 MB (weights + optimizer).

**Data and tokenizer**
- `data/bin_*` live only on the Mac (git ignores them). Streaming order on rebuild is not verified.
- The tokenizer is frozen: changing it means retraining every model.
- Special tokens are never parsed from text (safety). Chat code must insert them by id.
- Licenses: fineweb-edu / FineWeb-2 / FineMath are ODC-By; codeparrot files have mixed licenses. Check before a public release.

**Architecture**
- Loops × KV cache: if every loop keeps its own cache, memory grows T times.
- 1M context needs a bigger `rope_theta` and step-by-step context training.

## Open decisions

- GPU budget — needed from stage 3 (~1B). The Mac is fine up to ~30–50M parameters.
- When to add Azerbaijani.
- Order: experiments first (stage 1) or knowledge first (stage 2). Suggested: experiments first, while runs are cheap.
