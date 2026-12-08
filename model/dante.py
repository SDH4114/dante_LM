import torch
import torch.nn as nn
from .block import TransformerBlock

class DanteLM(nn.Module):
    def __init__(self, vocab_size, context_size, d_model=64, n_heads=4, n_layers = 4):
        super().__init__()

        self.context_size = context_size

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_size, d_model)

        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])

        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x, past_kvs=None, use_cache=False):
        # Обычный режим (обучение, eval): model(x) -> logits.
        # Режим генерации с KV-кэшем: model(x, past_kvs, use_cache=True) -> (logits, new_kvs).
        _, seq_len = x.shape

        # Если в кэше уже есть N токенов, новые стоят на позициях N, N+1, ...
        start_pos = 0 if past_kvs is None else past_kvs[0][0].size(2)
        if start_pos + seq_len > self.context_size:
            raise ValueError(f"Позиция {start_pos + seq_len} больше context_size={self.context_size}")

        token_vectors = self.token_embedding(x)
        positions = torch.arange(start_pos, start_pos + seq_len, device=x.device)
        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        new_kvs = []
        for i, block in enumerate(self.blocks):
            if use_cache:
                past_kv = None if past_kvs is None else past_kvs[i]
                x, kv = block(x, past_kv=past_kv, use_cache=True)
                new_kvs.append(kv)
            else:
                x = block(x)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        if use_cache:
            return logits, new_kvs
        return logits
