# Dante — Plan

Last update: 2026-12-09. Long-term goal: a 27–35B model with a 1M-token context,
images and voice, for my own work (IT, code, math). We grow step by step:
every step first proves an idea on a small model, then scales.

## Status

| Part | State | Where |
|---|---|---|
| v0 | trained, baseline **3.02 bits per byte** (bpb) | `checkpoints/v0/`, HF `v0/` |
| Tokenizer v1 | 65,536 ids: 60,928 merges + 4,096 reserve + 256 special. Trained on 600 MB: en 300, ru 150, code 120, math 30 | `tokenizer/tokenizer.json`, HF `v1/` |
| Rust tokenizer | works on Mac, same output as Python | `dante_tokenizer/` |
| Model code | Llama-style + hybrid attention + KV cache + loops + n-gram memory | `dante/` |
| Folders | code in `dante/`, runnable files in `scripts/`, every run (weights + config + eval) in `checkpoints/<version>/<run>/` | — |
| **R0** | trained 6000 steps (197M tokens, 8 h): **1.30 bpb** (v0: 3.02) | `checkpoints/v1/r0/` |
| English data | 213M tokens (fineweb-edu) | `data/bin_v1/` (local only) |
| Mixed data | script ready: en / ru / code (Python only) / math | `prepare_data.py` |
| Speed on Mac | ~7,600 tokens/s in fp32 for R0; bf16 gives no gain on MPS | — |

## Next steps

- [x] Probe bf16 — no gain on MPS, stay on fp32
- [x] Train **R0** (6000 steps) — 1.30 bpb
- [ ] **Stage 1 runs** R0s–R4s, see `docs/EXPERIMENTS.md`
- [ ] Generation: repetition penalty / top-p (R0 loops on phrases like "We love our loved ones")
- [ ] Upload R0 to HF with a model card; move the old root `tokenizer.json` on HF into `v0/`
- [ ] Back up `data/bin_v1/` as a private HF dataset (it is only on the Mac)
- [ ] Build mixed data: `uv run python scripts/prepare_data.py --out data/bin_mix --mb 2000`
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

- [x] Write the loop core (LoopFormer-style: step number fed to every loop, random T in training)
- [x] Write the n-gram memory module (hashed 2/3-grams, 4 hash functions, sigmoid gate)
- [ ] Run R0s–R4s and fill the table in `docs/EXPERIMENTS.md`
- [ ] Decide how loops and the KV cache work together (now: one cache per loop; Recurloop does the same)
- [ ] Read the Recurloop paper and decide on R5 (cross-token loops), see References
- [ ] Literature check before calling the idea new
- [ ] Short report with tables and plots

Research ideas for later: thinking depth chosen by memory "surprise"; self-speculative
decoding (T=1 drafts, T=8 checks); training sparsity to be cache-friendly.

## Stage 2 — knowledge

- [ ] Continue training on the mixed data (ru, code, math). Mix in old data so the model does not forget.
- [ ] Measure every language: `scripts/eval.py --lang ru / code / math`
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

## Stage 4 — character and honesty (post-training)

Goal: Dante talks like Claude: clear, short, human, honest. Not super friendly,
no flattery, no "making things look better". It has its own opinion.

**Character**
- [ ] Write a character document (1–2 pages): how Dante talks, when it disagrees,
      what it does when it does not know. All post-training data is made and judged against it.
- [ ] SFT: thousands of answers in this style (clear, short, no filler, no flattery).
- [ ] DPO pairs: punish flattery, sugar-coating and made-up facts; reward honest
      "I don't know", short answers and real disagreement.
- [ ] "Not obliged to help" = Dante has its own judgment: it can disagree and explain why.
      Not random refusals (that just makes an annoying model).

**Honesty (the hardest part)**
- Small models make things up more often. Style does not fix this.
- [ ] Data where the correct answer is "I don't know" / "I am not sure".
- [ ] Later: tools (search, files) so Dante checks facts instead of guessing.
- [ ] Eval: a set of questions with no answer or a trap, count how often it invents.

**Owner control (no plain-text code word)**
- A code word in normal text is a hole: a web page or file the agent reads can contain it
  (prompt injection), and anyone who learns the word controls the model.
- [ ] Use a special token `<|owner|>` from the 4,096 reserved ids. The tokenizer never makes
      special ids from text, so a page cannot fake it. Only my own code (the harness)
      inserts it when the message really comes from me.

## How small models get smart — our recipe

Why small models (Qwen3 0.6B–4B) can feel like big ones:
- Far more tokens than "Chinchilla optimal" (Qwen3: 36T tokens for every size).
- Strong-to-weak distillation: small models learn from a big teacher (Qwen3 says ~10x
  fewer GPU hours than RL).
- Clean, filtered and synthetic "textbook" data.
- RL on checkable tasks (math answers, code tests).
- Thinking: more compute at answer time.
- Catch: they are strong at reasoning and code; facts still need parameters.
  Some benchmark scores may be helped by test data leaking into training.

What Dante uses (all of it):
- [ ] Many tokens per parameter: much more than 20 (R0 had ~6). Build `bin_mix` and grow it.
- [ ] Data quality: keep edu / math filtered sources, add filters later.
- [ ] Distillation from an open model. Logit distillation needs the same tokenizer, ours is
      different, so use sequence-level distillation (train on the teacher's texts and answers).
      Check the teacher's license first. Stage 3–4.
- [ ] RL with checkable rewards (math, code tests). Stage 4.
- [ ] Loops = thinking inside the model, without extra tokens (stage 1 tests this).

## References — what we take from each

| Work | What it is | What we take | Stage |
|---|---|---|---|
| [LoopFormer](https://arxiv.org/abs/2602.11451) | looped transformer, depth chosen at inference, trained on many loop counts | our loop core: step vector per loop, random T in training | 1 (done in code) |
| [DeepSeek Engram](https://github.com/deepseek-ai/Engram) | hashed n-gram memory table, address depends only on input tokens | our n-gram memory module | 1 (done in code) |
| [Recurloop](https://github.com/zgcagi/Recurloop) ([paper](https://arxiv.org/abs/2612.03907)) | looped transformer with two kinds of loops: depth loops + cross-token loops (each position's final state is passed to the next token); authors claim up to 2.39x FLOP efficiency; every pass keeps its own KV cache | cross-token feedback as a possible **R5**; confirms our "one KV cache per loop" choice; compare our random T with their fixed passes | 1 (R5), 3 |
| [colibri](https://github.com/JustVugg/colibri) | C inference engine for huge MoE models on normal hardware: hot experts in GPU, warm in RAM, cold streamed from NVMe; learns which experts are hot from your usage; prefetches the next layer (GLM-5.2 routing is 71.6% predictable one layer ahead) | **important**: the plan for running big Dante models locally; research idea — train the router to be predictable / cache-friendly; our memory table is built for this kind of offloading (address known in advance) | 1 (idea), 5–7 |
| [MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | MiniMax's engine that keeps the KV cache of long contexts on NVMe SSD; predicts the needed KV blocks two layers ahead and prefetches them during GPU compute; needs Hopper GPUs + RoCE or Ascend + a dedicated SSD | how to keep a 1M-token KV cache affordable; same "predict ahead, prefetch" idea as colibri and our memory | 7 |
| [kev](https://github.com/jaredpalmer/kev) | open-source "decision model" (like TypeSafe's Jev): LoRA + small pointer head on a Qwen base; answers yes/no, choice and score questions with calibrated probabilities | reference design for **Dante-Judge**: pointer head over options, temperature calibration, question isolation with attention masks. Ours will use the Dante core, not Qwen | Judge (after stage 2) |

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
