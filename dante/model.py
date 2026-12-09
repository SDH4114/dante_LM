"""
Dante — a Llama-style transformer with optional loops and n-gram memory.

What changed from v0 and why:
  RMSNorm instead of LayerNorm  — simpler (no mean subtraction) and faster, same quality
  RoPE instead of learned positions — the context can be extended by fine-tuning
  SwiGLU instead of GELU FFN    — an FFN with a "gate", the Llama standard
  GQA                           — fewer K/V heads, so the KV cache is several times smaller
  QK-norm                       — attention does not "blow up" in training
  Hybrid attention              — most layers are local (window), some are global
  No bias, tied embeddings      — fewer parameters, same quality

Stage 1 additions (both off by default, so R0 loads unchanged):
  Loops   — prelude -> core x T -> coda. The core blocks are reused T times.
            Before each loop the hidden state gets a learned "step" vector:
            "this is loop t out of T". So one model works for any T.
  Memory  — a hashed n-gram table that adds "known facts" to the hidden state (memory.py).

How the forward pass is organized: a "schedule" lists which block runs at each depth.
  plain (R0):  [b0, b1, b2, b3, b4, b5]
  loops, T=3:  [b0, b1,  b2, b3,  b2, b3,  b2, b3,  b4, b5]
Every entry of the schedule has its own KV cache during generation.
"""
import math
import random

import torch
import torch.nn as nn

from .config import ModelConfig
from .layers import Block, RMSNorm, rope_cache
from .memory import NGramMemory


class DanteV1(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight  # literally the same tensor

        if cfg.has_loops:
            # "Step" vectors: loop_step[t] says "this is loop number t",
            # loop_total[T] says "there are T loops in total". Both start at zero,
            # so at the start a loop is just a reused block.
            self.loop_step = nn.Embedding(cfg.max_loops, cfg.d_model)
            self.loop_total = nn.Embedding(cfg.max_loops + 1, cfg.d_model)

        self.memory = NGramMemory(cfg) if cfg.has_memory else None

        # cos/sin for RoPE are computed once, not saved (they can always be recomputed).
        # 4x the context leaves room for longer generation.
        cos, sin = rope_cache(cfg.head_dim, cfg.context_size * 4, cfg.rope_theta, device=None)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # GPT-2 trick: initialize the output projections of each block smaller. Every block
        # ADDS its output to x, and without this the sum grows with depth.
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
        if cfg.has_loops:
            nn.init.zeros_(self.loop_step.weight)
            nn.init.zeros_(self.loop_total.weight)
        if self.memory is not None:
            self.memory.reset_parameters()

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, exclude_embeddings=False, exclude_memory=False):
        n = sum(p.numel() for p in self.parameters())  # a shared tensor is counted once
        if exclude_embeddings:
            n -= self.embed.weight.numel()
        if exclude_memory and self.memory is not None:
            n -= sum(t.weight.numel() for t in self.memory.tables)
        return n

    def sample_loops(self, rng=random):
        # Training: a random T from 1 to max_loops, so the model works with any T later
        return rng.randint(1, self.cfg.max_loops) if self.cfg.has_loops else 1

    def schedule(self, n_loops):
        # Which block runs at each depth; for loops also (t, T) of the core pass
        cfg = self.cfg
        if not cfg.has_loops:
            return [(i, None) for i in range(cfg.n_layers)]
        pre = [(i, None) for i in range(cfg.n_prelude)]
        core = [(cfg.n_prelude + j, t) for t in range(n_loops) for j in range(cfg.n_core)]
        coda = [(cfg.n_prelude + cfg.n_core + j, None) for j in range(cfg.n_coda)]
        return pre + core + coda

    def forward(self, idx, past_kvs=None, use_cache=False, n_loops=None):
        # idx: [B, T] token ids.
        # Normal mode: model(idx) -> logits [B, T, vocab]
        # Generation:  model(idx, past_kvs, use_cache=True) -> (logits, cache)
        # n_loops: how many core loops (ignored without loops). Default: cfg.default_loops.
        cfg = self.cfg
        B, T = idx.shape

        if past_kvs is None:
            start_pos, layer_kvs, prev_tokens = 0, None, None
        else:
            layer_kvs, start_pos, prev_tokens, cached_loops = past_kvs
            # The cache has one slot per schedule entry, so T loops must not change mid-generation
            n_loops = cached_loops
        n_loops = n_loops or cfg.default_loops
        if cfg.has_loops and not 1 <= n_loops <= cfg.max_loops:
            raise ValueError(f"n_loops must be from 1 to {cfg.max_loops}")

        if start_pos + T > self.rope_cos.size(0):
            raise ValueError(f"Position {start_pos + T} is beyond the RoPE table ({self.rope_cos.size(0)})")

        x = self.embed(idx)
        new_kvs = []
        new_prev = None
        for depth, (block_index, loop_t) in enumerate(self.schedule(n_loops)):
            if self.memory is not None and depth == cfg.memory_after:
                x, new_prev = self.memory(x, idx, prev_tokens)
            if loop_t is not None and block_index == cfg.n_prelude:
                # Start of a core pass: add "loop t of T"
                x = x + self.loop_step.weight[loop_t] + self.loop_total.weight[n_loops]
            past_kv = None if layer_kvs is None else layer_kvs[depth]
            x, kv = self.blocks[block_index](x, self.rope_cos, self.rope_sin, start_pos, past_kv, use_cache)
            new_kvs.append(kv)

        logits = self.lm_head(self.final_norm(x))

        if use_cache:
            # Cache = (KV of every schedule entry, tokens read so far, last tokens for memory, T)
            return logits, (new_kvs, start_pos + T, new_prev, n_loops)
        return logits
