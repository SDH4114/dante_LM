"""
N-gram memory (stage 1), in the spirit of DeepSeek Engram.

Idea: "knowledge in memory, thinking in loops". Common word pieces and phrases
("New" + "York", "in" + "order" + "to") are facts, not reasoning. A cheap lookup
table can hold them, so the transformer blocks can spend their work on thinking.

How it works, for every position i:
  1. Take the last n tokens (a 2-gram and a 3-gram ending at i).
  2. Hash each n-gram into a row number of a big table, with several different
     hash functions ("heads") so two n-grams rarely share all their rows.
  3. Average the rows of the heads -> one vector per n-gram order, then join the orders.
  4. Turn that vector into a key k and a value v.
  5. Gate: compare the hidden state h with k (both normalized, like QK-norm).
     sigmoid(similarity) says how much of v to add: h = h + gate * v.
     Sigmoid, not softmax: there is only one retrieved vector to accept or reject.

The row address depends ONLY on the input tokens, never on the hidden state.
So for a big model the table could live in normal RAM (or SSD) and the needed rows
could be fetched before the GPU even needs them.
"""
import math

import torch
import torch.nn as nn

from .config import ModelConfig
from .layers import RMSNorm


class NGramMemory(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.orders = list(cfg.memory_ngrams)
        self.heads = cfg.memory_heads
        self.rows = cfg.memory_rows
        self.pad_id = cfg.vocab_size  # a "token" that never appears: fills positions before the text
        self.context = max(self.orders) - 1  # how many previous tokens we need

        # One table per n-gram order. The heads share it (they are just different hashes).
        self.tables = nn.ModuleList([nn.Embedding(cfg.memory_rows, cfg.memory_dim) for _ in self.orders])
        in_dim = len(self.orders) * cfg.memory_dim
        self.k_proj = nn.Linear(in_dim, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(in_dim, cfg.d_model, bias=False)
        self.h_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.scale = 1.0 / math.sqrt(cfg.d_model)

        # Hash multipliers: fixed random odd numbers, always the same (fixed seed),
        # so they do not need to be saved with the weights.
        gen = torch.Generator().manual_seed(1234)
        mult = torch.randint(1, 2 ** 31 - 1, (len(self.orders), self.heads, max(self.orders) + 1), generator=gen) | 1
        self.register_buffer("mult", mult, persistent=False)

    def reset_parameters(self):
        # Called after the model's own init. v_proj starts at zero, so at the start the
        # memory adds nothing and cannot disturb training; it switches on as it learns.
        for table in self.tables:
            nn.init.normal_(table.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.v_proj.weight)

    def hash_ids(self, ext, T):
        # ext: [B, context + T] token ids (previous tokens + current ones), int64.
        # Returns, for every order: [B, T, heads] row numbers.
        out = []
        for o, n in enumerate(self.orders):
            # The n tokens ending at each current position
            start = self.context - (n - 1)
            grams = torch.stack([ext[:, start + j: start + j + T] for j in range(n)], dim=-1)  # [B, T, n]
            m = self.mult[o]                                                                   # [heads, n+1]
            # sum_j token_j * mult_j + bias, then modulo the table size.
            # Tokens < 2^17 and multipliers < 2^31, so everything fits in int64.
            h = (grams[:, :, None, :] * m[None, None, :, :n]).sum(-1) + m[None, None, :, n]
            out.append(h % self.rows)
        return out

    def forward(self, h, idx, prev_tokens=None):
        # h: [B, T, C] hidden states; idx: [B, T] token ids of the same positions.
        # prev_tokens: [B, context] tokens just before idx (during generation), else padding.
        B, T = idx.shape
        if prev_tokens is None:
            prev_tokens = torch.full((B, self.context), self.pad_id, dtype=idx.dtype, device=idx.device)
        ext = torch.cat([prev_tokens, idx], dim=1).long()

        parts = []
        for table, rows in zip(self.tables, self.hash_ids(ext, T)):
            parts.append(table(rows).mean(dim=2))  # [B, T, heads, dim] -> average heads -> [B, T, dim]
        mem = torch.cat(parts, dim=-1)              # [B, T, orders * dim]

        k = self.k_proj(mem)
        v = self.v_proj(mem)
        score = (self.h_norm(h) * self.k_norm(k)).sum(-1, keepdim=True) * self.scale
        gate = torch.sigmoid(score)                 # [B, T, 1]: how much of v to accept

        new_prev = ext[:, -self.context:]           # remember the last tokens for the next step
        return h + gate * v, new_prev
