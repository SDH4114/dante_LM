import torch, torch.nn as nn, torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()

        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        # Имена qkv и out не меняем: по ним загружаются веса v0
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, past_kv=None, use_cache=False):
        # x: [batch, seq_len, d_model] — НОВЫЕ токены.
        # past_kv: (k, v) уже прочитанных токенов из KV-кэша или None.
        batch_size, seq_len, d_model = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # [batch, seq, d_model] -> [batch, heads, seq, head_dim]
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # KV-кэш: K и V старых токенов не пересчитываем, а приклеиваем к новым
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # scaled_dot_product_attention делает то же, что старый код:
        # scores = q @ k^T / sqrt(head_dim) -> маска будущего -> softmax -> @ v,
        # но одним оптимизированным ядром и не строя маску каждый раз вручную.
        if past_kv is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif seq_len == 1:
            # Один новый токен видит все старые — маска не нужна
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            # Несколько новых токенов поверх кэша: i-й новый видит все старые
            # и новые до себя включительно
            past_len = k.size(2) - seq_len
            mask = torch.ones(seq_len, k.size(2), dtype=torch.bool, device=x.device).tril(diagonal=past_len)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        out = self.out(out)

        if use_cache:
            return out, (k, v)
        return out
