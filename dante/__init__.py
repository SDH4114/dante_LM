"""Dante — the current model: Llama-style, 65,536-token tokenizer, optional loops and n-gram memory.
The old code (v0) lives in the v0/ folder and is not changed."""
from .config import ModelConfig, PRESETS, make_config
from .model import DanteV1
