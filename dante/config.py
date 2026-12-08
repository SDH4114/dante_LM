"""
Model settings for Dante.

All model parameters live in one dataclass. It is saved next to the weights
(config.json), so any checkpoint can be loaded without remembering how it was trained.
"""
from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    # --- Vocabulary and window ---
    vocab_size: int = 65_536      # v1 tokenizer: 2^16 ids
    context_size: int = 1024      # how many tokens the model sees during training

    # --- Size ---
    d_model: int = 384            # length of each token's vector inside the model
    n_layers: int = 6             # number of blocks in a row
    n_heads: int = 6              # heads for Q (queries); head_dim = 384 / 6 = 64
    n_kv_heads: int = 2           # GQA: heads for K and V. 6 Q heads share 2 K/V pairs,
                                  # 3 per pair. The KV cache is 3x smaller than with 6
    ffn_hidden: int = 1024        # SwiGLU width; about 8/3 * d_model, a multiple of 64

    # --- Positions ---
    rope_theta: float = 10_000.0  # RoPE "base". People raise it later for long context

    # --- Hybrid attention ---
    # Every global_every-th layer is global (sees the whole context),
    # the others are local: they only see the last sliding_window tokens.
    # With 6 layers and global_every=3: local, local, GLOBAL, local, local, GLOBAL.
    # Why: the KV cache of a local layer never grows past the window — a step toward 1M context.
    sliding_window: int = 256
    global_every: int = 3

    # --- Other ---
    qk_norm: bool = True          # RMSNorm on Q and K before attention: more stable training
    tie_embeddings: bool = True   # input and output share one 65536 x d_model matrix
    norm_eps: float = 1e-6

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    def is_global(self, layer_index):
        # The last layer of every group of global_every layers is global
        return (layer_index + 1) % self.global_every == 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


# Ready-made sizes. Names give the rough parameter count WITHOUT embeddings.
# The 65,536-token embedding adds another 65,536 * d_model (about 25M at d_model=384).
PRESETS = {
    "tiny": dict(d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, ffn_hidden=192, context_size=128, sliding_window=32),
    "r0-10m": dict(d_model=384, n_layers=6, n_heads=6, n_kv_heads=2, ffn_hidden=1024),
    "r0-25m": dict(d_model=512, n_layers=8, n_heads=8, n_kv_heads=2, ffn_hidden=1408),
}


def make_config(preset="r0-10m", **overrides):
    return ModelConfig(**{**PRESETS[preset], **overrides})
