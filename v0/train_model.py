"""
Обучение модели архитектуры v0 с улучшенным рецептом.
Запуск: uv run python train_model.py

Важно: результат сохраняется в НОВЫЙ файл ../checkpoints/v0/runs/dante_<дата>.pt.
Старые веса этот скрипт никогда не трогает. Запускать из папки v0/.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.ds import load_data
from data.lm_dataset import LMDataset
from data.training_data import build_token_stream
from model.checkpoint import get_device, save_checkpoint
from model.dante import DanteLM
from tokenizer.bpe import encode
from tokenizer.io import load_tokenizer
from train.train import train_model

# Все настройки в одном месте. Меняешь эксперимент — меняешь только этот словарь,
# и он целиком сохраняется в чекпоинт: всегда видно, с чем модель обучалась.
CONFIG = {
    "seed": 42,
    "n_train_docs": 100,
    "n_val_docs": 10,
    "context_size": 64,
    "d_model": 64,
    "n_heads": 4,
    "n_layers": 4,
    "batch_size": 8,
    "total_steps": 1000,
    "max_lr": 1e-3,
    "warmup_steps": 50,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
}


def set_seed(seed):
    # Seed фиксирует все генераторы случайных чисел: начальные веса, перемешивание
    # данных. Тот же seed = тот же результат, и эксперименты можно честно сравнивать.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(model, lr, weight_decay):
    # Weight decay понемногу тянет веса к нулю, чтобы они не разрастались.
    # Применяем его только к матрицам (Linear, Embedding — у них 2 измерения).
    # Bias и веса LayerNorm (1 измерение) не трогаем: это сдвиги и масштабы,
    # их «сжимать» к нулю вредно. Так делают в GPT-2, Llama и nanoGPT.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def main():
    cfg = CONFIG
    set_seed(cfg["seed"])
    device = get_device()

    merges, special_tokens = load_tokenizer("tokenizer/tokenizer.json")
    # vocab_size = самый большой id токена + 1 (у v0 это 502: 256 байтов + 244 слияния + BOS + EOS)
    vocab_size = max(max(merges.values()), max(special_tokens.values())) + 1

    ds = load_data()
    samples = list(ds.take(cfg["n_train_docs"] + cfg["n_val_docs"]))
    train_samples = samples[:cfg["n_train_docs"]]
    val_samples = samples[cfg["n_train_docs"]:]
    train_tokens = build_token_stream(train_samples, merges, special_tokens, encode)
    val_tokens = build_token_stream(val_samples, merges, special_tokens, encode)

    train_dataset = LMDataset(train_tokens, context_size=cfg["context_size"])
    val_dataset = LMDataset(val_tokens, context_size=cfg["context_size"])
    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False)

    arch = {"vocab_size": vocab_size, "context_size": cfg["context_size"], "d_model": cfg["d_model"], "n_heads": cfg["n_heads"], "n_layers": cfg["n_layers"]}
    model = DanteLM(**arch).to(device)
    optimizer = make_optimizer(model, cfg["max_lr"], cfg["weight_decay"])

    print("Device:", device)
    print("Train tokens:", len(train_tokens), "| Val tokens:", len(val_tokens))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    # Сколько раз модель увидит каждый токен: больше ~5 — велик риск переобучения
    print("Epochs (примерно):", round(cfg["total_steps"] * cfg["batch_size"] / len(train_dataset), 1))

    history = train_model(model, train_loader, val_loader, optimizer, vocab_size, device, total_steps=cfg["total_steps"], max_lr=cfg["max_lr"], warmup_steps=cfg["warmup_steps"], grad_clip=cfg["grad_clip"])

    run_name = "dante_" + time.strftime("%Y%m%d_%H%M%S")
    path = save_checkpoint(f"../checkpoints/v0/runs/{run_name}.pt", model, arch, optimizer=optimizer, step=cfg["total_steps"], extra={"train_config": cfg})
    print("Model saved:", path)

    # История loss — для графиков и сравнения запусков
    Path("../results").mkdir(exist_ok=True)
    log_path = Path("../results") / f"train_{run_name}.json"
    log_path.write_text(json.dumps({"config": cfg, "history": history}, indent=1), encoding="utf-8")
    print("Log saved:", log_path)


if __name__ == "__main__":
    main()
