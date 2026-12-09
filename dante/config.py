"""
Model settings for Dante.

All model parameters live in one dataclass. It is saved next to the weights
(config.json), so any checkpoint can be loaded without remembering how it was trained.
Old checkpoints (like R0) simply miss the newer fields and get their defaults,
which switch loops and memory off.
"""
from dataclasses import asdict, dataclass, field


@dataclass
class ModelConfig:
    # --- Vocabulary and window ---
    vocab_size: int = 65_536      # v1 tokenizer: 2^16 ids
    context_size: int = 1024      # how many tokens the model sees during training

    # --- Size ---
    d_model: int = 384            # length of each token's vector inside the model
    n_layers: int = 6             # number of UNIQUE blocks (with loops: prelude + core + coda)
    n_heads: int = 6              # heads for Q (queries); head_dim = 384 / 6 = 64
    n_kv_heads: int = 2           # GQA: heads for K and V. 6 Q heads share 2 K/V pairs,
                                  # 3 per pair. The KV cache is 3x smaller than with 6
    ffn_hidden: int = 1024        # SwiGLU width; about 8/3 * d_model, a multiple of 64

    # --- Positions ---
    rope_theta: float = 10_000.0  # RoPE "base". People raise it later for long context

    # --- Hybrid attention ---
    # Every global_every-th block is global (sees the whole context),
    # the others are local: they only see the last sliding_window tokens.
    # Why: the KV cache of a local layer never grows past the window — a step toward 1M context.
    sliding_window: int = 256
    global_every: int = 3

    # --- Loops (stage 1) ---
    # The blocks are split into three groups:
    #   prelude (n_prelude blocks) -> core (n_core blocks, run T times) -> coda (n_coda blocks)
    # n_core = 0 means no loops: a plain stack of n_layers blocks (like R0).
    # T is the number of loops. In training it is random from 1 to max_loops,
    # so the model learns to work with any T. At inference you choose T yourself:
    # fewer loops = faster, more loops = more "thinking".
    n_prelude: int = 0
    n_core: int = 0
    n_coda: int = 0
    max_loops: int = 1
    default_loops: int = 1        # T used by eval and generation when not given

    # --- N-gram memory (stage 1) ---
    # A big hashed table of 2-grams and 3-grams (pairs and triples of tokens).
    # The row address depends ONLY on the input tokens, so the table could live in
    # normal RAM and be prefetched. memory_rows = 0 switches the memory off.
    memory_rows: int = 0          # rows per n-gram order, e.g. 2^18 = 262,144
    memory_dim: int = 128         # length of one table row
    memory_heads: int = 4         # number of hash functions: fewer collisions
    memory_ngrams: list = field(default_factory=lambda: [2, 3])
    memory_after: int = 1         # insert the memory after this many blocks

    # --- Other ---
    qk_norm: bool = True          # RMSNorm on Q and K before attention: more stable training
    tie_embeddings: bool = True   # input and output share one 65536 x d_model matrix
    norm_eps: float = 1e-6

    def __post_init__(self):
        if self.n_core > 0:
            assert self.n_prelude + self.n_core + self.n_coda == self.n_layers, "n_prelude + n_core + n_coda must equal n_layers"
            assert 1 <= self.default_loops <= self.max_loops

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    @property
    def has_loops(self):
        return self.n_core > 0

    @property
    def has_memory(self):
        return self.memory_rows > 0

    def is_global(self, layer_index):
        # The last block of every group of global_every blocks is global
        return (layer_index + 1) % self.global_every == 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


# Ready-made models. "Unique params" = parameters without the token table.
#
# Stage 1 experiments (all use the same data and the same number of steps):
#   r0       plain, 6 blocks                     — baseline by parameters
#   r1       plain, 12 blocks                    — baseline by compute (= r2 at T=4)
#   r2       loops: 2 + 2xT + 2 blocks, T=1..7   — same params as r0, compute of r1 at T=4
#   r3       r0 + n-gram memory                  — same compute as r0, more (cheap) params
#   r4       loops + memory                      — the full "knowledge in memory, thinking in loops" idea
BASE = dict(d_model=384, n_heads=6, n_kv_heads=2, ffn_hidden=1024)
LOOPS = dict(n_layers=6, n_prelude=2, n_core=2, n_coda=2, max_loops=7, default_loops=4)
MEMORY = dict(memory_rows=2 ** 18, memory_dim=128, memory_heads=4, memory_ngrams=[2, 3], memory_after=1)

PRESETS = {
    "r0-10m": dict(**BASE, n_layers=6),                     # the trained R0 (kept for old runs)
    "r0": dict(**BASE, n_layers=6),
    "r1": dict(**BASE, n_layers=12),
    "r2": dict(**BASE, **LOOPS),
    "r3": dict(**BASE, n_layers=6, **MEMORY),
    "r4": dict(**BASE, **LOOPS, **MEMORY),
    "r0-25m": dict(d_model=512, n_layers=8, n_heads=8, n_kv_heads=2, ffn_hidden=1408),
    # Tiny versions for quick code tests (seconds, not hours)
    "tiny": dict(d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, ffn_hidden=192, context_size=128, sliding_window=32),
    "tiny-loop": dict(d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, ffn_hidden=192, context_size=128, sliding_window=32, n_prelude=1, n_core=1, n_coda=1, max_loops=4, default_loops=2),
    "tiny-mem": dict(d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, ffn_hidden=192, context_size=128, sliding_window=32, memory_rows=4096, memory_dim=32),
    "tiny-loopmem": dict(d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, ffn_hidden=192, context_size=128, sliding_window=32, n_prelude=1, n_core=1, n_coda=1, max_loops=4, default_loops=2, memory_rows=4096, memory_dim=32),
}


def make_config(preset="r0", **overrides):
    return ModelConfig(**{**PRESETS[preset], **overrides})
