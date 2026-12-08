"""
Saving and loading Dante.

Format — one folder per run:
  checkpoints/v1/<run_name>/
    model.safetensors   — weights (safetensors: a safe format understood by HF, MLX, llama.cpp)
    config.json         — architecture + training settings + step number
    optimizer.pt        — AdamW state, to continue training from the same point

Why safetensors and not torch.save: torch.save uses pickle, and loading a pickle
can run someone else's code. safetensors stores only numbers.
"""
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model

from .config import ModelConfig
from .model import DanteV1


def save(run_dir, model, train_info, optimizer=None):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # save_model (not save_file) handles shared tensors: our embed and lm_head are one matrix
    save_model(model, str(run_dir / "model.safetensors"))
    config = {"model": model.cfg.to_dict(), **train_info, "saved_at": time.strftime("%Y-%m-%d %H:%M")}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    if optimizer is not None:
        torch.save(optimizer.state_dict(), run_dir / "optimizer.pt")


def load(run_dir, device="cpu"):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    model = DanteV1(ModelConfig.from_dict(config["model"]))
    load_model(model, str(run_dir / "model.safetensors"), device=str(device))
    return model.to(device), config
