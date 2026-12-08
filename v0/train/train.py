"""
Цикл обучения Dante.

Один шаг обучения — всегда 4 действия:
  1. forward  — модель смотрит на x и выдаёт logits (оценки для каждого токена словаря)
  2. loss     — cross-entropy: насколько низкую вероятность модель дала правильному токену
  3. backward — loss.backward() считает градиент: куда сдвинуть каждый вес, чтобы loss упал
  4. step     — оптимизатор (AdamW) реально сдвигает веса

Что добавлено по сравнению с v0:
  - learning rate меняется по расписанию: warmup + cosine (см. get_lr)
  - gradient clipping: защита от слишком больших шагов
  - обучение считается в шагах, а не в эпохах, и loss печатается регулярно
  - история loss возвращается, чтобы сохранить её и построить график
"""
import math
import time

import torch
import torch.nn.functional as F


def get_lr(step, max_lr, warmup_steps, total_steps, min_lr_ratio=0.1):
    # Расписание learning rate (LR, «размер шага» оптимизатора).
    #
    # 1) Warmup: первые warmup_steps шагов LR растёт от 0 до max_lr.
    #    В начале веса случайные, градиенты большие и шумные — большой шаг
    #    сразу может «взорвать» обучение.
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps

    # 2) Cosine decay: дальше LR плавно падает по косинусу до min_lr.
    #    К концу маленькие шаги помогают модели «осесть» в хорошей точке.
    min_lr = max_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)  # от 0 до 1
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))            # от 1 до 0
    return min_lr + (max_lr - min_lr) * cosine


def train_step(model, x, y, optimizer, vocab_size, grad_clip=1.0):
    # set_to_none=True — вместо заполнения нулями градиенты просто удаляются, чуть быстрее
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)

    # logits: [batch, seq, vocab] -> [batch*seq, vocab]; y: [batch, seq] -> [batch*seq]
    # Так cross_entropy видит каждую позицию как отдельный пример «угадай следующий токен».
    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
    loss.backward()

    # Gradient clipping: если общая длина вектора градиентов больше grad_clip,
    # уменьшаем его до grad_clip. Направление то же, шаг короче.
    # Возвращает длину ДО обрезки — полезно смотреть: резкие скачки = проблема.
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    optimizer.step()

    return loss.item(), grad_norm.item()


@torch.no_grad()  # на проверке градиенты не нужны — быстрее и меньше памяти
def evaluate(model, loader, vocab_size, device):
    model.eval()  # режим проверки (важно, если в модели есть dropout)
    total_loss = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        total_loss += loss.item()

    model.train()  # возвращаем режим обучения
    return total_loss / len(loader)


def train_model(model, train_loader, val_loader, optimizer, vocab_size, device, total_steps, max_lr=1e-3, warmup_steps=50, grad_clip=1.0, log_every=20, eval_every=100):
    model.train()
    history = []  # сюда пишем loss по шагам, чтобы потом построить график
    step = 0
    start = time.time()

    # Крутим эпохи, пока не сделаем total_steps шагов.
    # Эпоха = один полный проход по train_loader.
    while step < total_steps:
        for x, y in train_loader:
            if step >= total_steps:
                break

            # Ставим LR для этого шага во все группы параметров оптимизатора
            lr = get_lr(step, max_lr, warmup_steps, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            x = x.to(device)
            y = y.to(device)
            loss, grad_norm = train_step(model, x, y, optimizer, vocab_size, grad_clip)

            record = {"step": step, "train_loss": loss, "lr": lr, "grad_norm": grad_norm}

            if step % eval_every == 0 or step == total_steps - 1:
                record["val_loss"] = evaluate(model, val_loader, vocab_size, device)

            if step % log_every == 0 or "val_loss" in record:
                val = f" | val {record['val_loss']:.4f}" if "val_loss" in record else ""
                print(f"step {step:5d} | train {loss:.4f}{val} | lr {lr:.2e} | grad {grad_norm:.2f} | {time.time() - start:.0f}s")

            history.append(record)
            step += 1

    return history
