"""Загрузка и сохранение чекпоинтов + выбор устройства. Общее для всех скриптов."""
import time
from pathlib import Path

import torch

from .dante import DanteLM

ARCH_KEYS = ["vocab_size", "context_size", "d_model", "n_heads", "n_layers"]


def get_device():
    # MPS = GPU в Apple Silicon, cuda = NVIDIA. Если ничего нет — CPU.
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device):
    # GPU работает асинхронно: перед замером времени ждём, пока он досчитает.
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu")
    config = {key: checkpoint[key] for key in ARCH_KEYS}
    model = DanteLM(**config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, checkpoint


def save_checkpoint(path, model, config, optimizer=None, step=None, extra=None):
    # Чекпоинт v0 хранил только веса. Здесь ещё состояние оптимизатора и номер шага,
    # чтобы прерванное обучение можно было продолжить с того же места.
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} уже существует — старые чекпоинты не перезаписываем")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"model_state_dict": model.state_dict(), **config, "saved_at": time.strftime("%Y-%m-%d %H:%M")}
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if step is not None:
        checkpoint["step"] = step
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, path)
    return path
