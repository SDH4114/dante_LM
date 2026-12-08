"""Dante — the current model (formerly v1): Llama-style, 65,536-token tokenizer.
The old code (v0) lives in the v0/ folder and is not changed."""
from .config import ModelConfig, make_config, PRESETS
from .model import DanteV1
