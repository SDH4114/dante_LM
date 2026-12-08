import torch.nn as nn
from .attention import CausalSelfAttention

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads)

        self.ln2 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model))

    def forward(self, x, past_kv=None, use_cache=False):
        if use_cache:
            attn_out, new_kv = self.attention(self.ln1(x), past_kv=past_kv, use_cache=True)
        else:
            attn_out, new_kv = self.attention(self.ln1(x)), None

        x = x + attn_out
        x = x + self.ff(self.ln2(x))

        if use_cache:
            return x, new_kv
        return x
