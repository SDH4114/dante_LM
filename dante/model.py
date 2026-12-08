"""
Dante — a Llama-style transformer.

What changed from v0 and why:
  RMSNorm instead of LayerNorm  — simpler (no mean subtraction) and faster, same quality
  RoPE instead of learned positions — position is encoded by rotating Q and K; the context
                                  can be extended by fine-tuning instead of learning new positions
  SwiGLU instead of GELU FFN    — an FFN with a "gate", the Llama standard, usually a bit better
  GQA                           — fewer K/V heads, so the KV cache is several times smaller
  QK-norm                       — normalizes Q and K so attention does not "blow up" in training
  Hybrid attention              — most layers are local (window), some are global
  No bias                       — as in Llama: fewer parameters, same quality
  Tied embeddings               — one matrix for input and output: with a 65,536 vocab
                                  this saves 65,536 * d_model parameters

Tensor shapes in comments:
  B = batch, T = number of tokens, C = d_model, H = Q heads, Hkv = K/V heads, D = head_dim
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    # Divides the vector by its "average size" (root of the mean square),
    # then multiplies by a learned scale. LayerNorm also subtracts the mean
    # and adds a bias — it turned out that is almost never needed.
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Compute in float32 for accuracy, return the input type (matters for bf16)
        x_float = x.float()
        rms = torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + self.eps)  # 1 / sqrt(mean(x^2))
        return (x_float * rms).type_as(x) * self.weight


def rope_cache(head_dim, max_pos, theta, device):
    # RoPE (Rotary Position Embedding).
    # Split each head vector into pairs of numbers and rotate every pair by the
    # angle pos * freq. Different pairs spin at different speeds (freq), like clock hands.
    # After rotation, the dot product Q·K depends only on the DISTANCE between positions,
    # so the model sees "how far away a token is", not its absolute index.
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))  # [D/2]
    positions = torch.arange(max_pos, device=device).float()                                  # [P]
    angles = torch.outer(positions, freqs)                                                    # [P, D/2]
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    # x: [B, heads, T, D]; cos, sin: [T, D/2]
    # A pair (x1, x2) is rotated: (x1*cos - x2*sin, x1*sin + x2*cos)
    x1, x2 = x.float().chunk(2, dim=-1)  # the first and second halves form the pairs
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, is_global: bool):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.is_global = is_global
        self.window = None if is_global else cfg.sliding_window

        assert cfg.n_heads % cfg.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        # Q gets H heads, K and V get only Hkv heads (this is GQA)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else nn.Identity()

    def forward(self, x, cos, sin, start_pos=0, past_kv=None, use_cache=False):
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)     # [B, H, T, D]
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [B, Hkv, T, D]
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.q_norm(q), self.k_norm(k)
        # Only Q and K are rotated: position affects WHO looks at whom,
        # while V (what gets passed along) stays unrotated
        q = apply_rope(q, cos[start_pos:start_pos + T], sin[start_pos:start_pos + T])
        k = apply_rope(k, cos[start_pos:start_pos + T], sin[start_pos:start_pos + T])

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        # Key positions: the cache holds the last k.size(2) tokens, the newest is the current one
        kv_len = k.size(2)
        k_start = start_pos + T - kv_len

        new_kv = None
        if use_cache:
            # A local layer never needs tokens outside its window — trim the cache.
            # That is why its memory does not grow, however long generation runs.
            if self.window is not None and kv_len > self.window:
                new_kv = (k[:, :, -self.window:], v[:, :, -self.window:])
            else:
                new_kv = (k, v)

        # GQA: copy each K/V head to its group of Q heads (the cache keeps them without copies)
        repeat = self.n_heads // self.n_kv_heads
        if repeat > 1:
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        if past_kv is None and self.window is None:
            # Plain causal attention without a cache: the fastest path
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # General case: an explicit "who can see whom" mask
            q_pos = torch.arange(start_pos, start_pos + T, device=x.device)[:, None]  # [T, 1]
            k_pos = torch.arange(k_start, k_start + kv_len, device=x.device)[None, :]  # [1, kv_len]
            mask = k_pos <= q_pos                            # never look into the future
            if self.window is not None:
                mask = mask & (q_pos - k_pos < self.window)  # and not past the window
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out), new_kv


class SwiGLU(nn.Module):
    # FFN with a gate: silu(x W_gate) * (x W_up), then W_down.
    # One branch (gate) decides "how much to let through", the other (up) decides "what".
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    # Pre-norm block: x = x + attention(norm(x)); x = x + ffn(norm(x))
    def __init__(self, cfg: ModelConfig, layer_index: int):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg, is_global=cfg.is_global(layer_index))
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, start_pos=0, past_kv=None, use_cache=False):
        attn_out, new_kv = self.attn(self.attn_norm(x), cos, sin, start_pos, past_kv, use_cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv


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

        # cos/sin for RoPE are computed once. persistent=False means they are not saved
        # in the checkpoint — they can always be recomputed. 4x the context leaves room
        # for longer generation.
        cos, sin = rope_cache(cfg.head_dim, cfg.context_size * 4, cfg.rope_theta, device=None)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # GPT-2 trick: initialize the output projections of each block smaller. Every block
        # ADDS its output to x, and without this the sum grows with depth.
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, exclude_embeddings=False):
        n = sum(p.numel() for p in self.parameters())  # a shared tensor is counted once
        if exclude_embeddings:
            n -= self.embed.weight.numel()
        return n

    def forward(self, idx, past_kvs=None, use_cache=False):
        # idx: [B, T] token ids.
        # Normal mode: model(idx) -> logits [B, T, vocab]
        # Generation:  model(idx, past_kvs, use_cache=True) -> (logits, new_kvs)
        B, T = idx.shape
        start_pos = 0 if past_kvs is None else past_kvs[1]  # how many tokens were already read
        layer_kvs = None if past_kvs is None else past_kvs[0]

        if start_pos + T > self.rope_cos.size(0):
            raise ValueError(f"Position {start_pos + T} is beyond the RoPE table ({self.rope_cos.size(0)})")

        x = self.embed(idx)
        new_kvs = []
        for i, block in enumerate(self.blocks):
            past_kv = None if layer_kvs is None else layer_kvs[i]
            x, kv = block(x, self.rope_cos, self.rope_sin, start_pos, past_kv, use_cache)
            new_kvs.append(kv)

        logits = self.lm_head(self.final_norm(x))

        if use_cache:
            # Cache = (cache of every layer, how many tokens were read in total)
            return logits, (new_kvs, start_pos + T)
        return logits
