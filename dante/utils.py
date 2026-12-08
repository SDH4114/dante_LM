"""Small shared helpers: device choice, GPU sync, learning rate schedule."""
import math

import torch


def get_device():
    # MPS = Apple Silicon GPU, cuda = NVIDIA. Otherwise CPU.
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device):
    # The GPU runs asynchronously: before reading a timer, wait until it has finished.
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def get_lr(step, max_lr, warmup_steps, total_steps, min_lr_ratio=0.1):
    # 1) Warmup: for the first warmup_steps steps the LR grows from 0 to max_lr.
    #    At the start the weights are random and gradients are noisy — a big step right away
    #    can "blow up" training.
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps

    # 2) Cosine decay: after that the LR falls smoothly along a cosine down to min_lr.
    #    Small steps at the end help the model "settle" in a good spot.
    min_lr = max_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)  # from 0 to 1
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))            # from 1 to 0
    return min_lr + (max_lr - min_lr) * cosine
