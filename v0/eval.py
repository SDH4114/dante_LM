"""
eval.py — честная оценка качества чекпоинта.

Считает на ФИКСИРОВАННОМ наборе документов:
  loss          — средняя ошибка на токен (cross-entropy, в натах)
  perplexity    — e^loss: «из скольких вариантов в среднем выбирает модель»
  bits_per_byte — сколько бит модель тратит на один байт текста

Почему главная метрика — bits-per-byte:
  loss считается на ТОКЕН, а токены у разных токенизаторов разной длины.
  У v0 словарь 502 (токены короткие), у v1 будет 65 536 (токены длинные),
  поэтому их loss напрямую сравнивать нельзя. Байты текста одни и те же
  у любого токенизатора, поэтому bits-per-byte сравним всегда.
  Связь со сжатием: если модель тратит 1.5 бита на байт, она могла бы сжать
  текст до 1.5 / 8 ≈ 19% от исходного размера. Лучше предсказывает = лучше сжимает.

Запуск:
  uv run python eval.py checkpoints/v0/dante_v0.pt
  uv run python eval.py checkpoints/v0/dante_v0.pt checkpoints/v0/dante_v0_val.pt   # несколько сразу
"""
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model.checkpoint import get_device, load_model
from tokenizer.bpe import encode
from tokenizer.io import load_tokenizer

VAL_PATH = Path("../data/val_texts.json")  # тексты для проверки, сохраняются один раз
RESULTS_DIR = Path("../checkpoints/v0")  # results live next to the v0 weights
N_DOCS = 50      # сколько документов в val-наборе
SKIP_DOCS = 200  # первые документы fineweb-edu пропускаем: v0 учился на первых 110


def load_val_texts():
    # Первый запуск скачивает документы и сохраняет в файл. Дальше всегда читаем файл.
    # Так val-набор не меняется НИКОГДА, и цифры разных версий честно сравнимы.
    # Этот файл не удаляй и не меняй — иначе старые результаты станут несравнимы.
    if VAL_PATH.exists():
        return json.loads(VAL_PATH.read_text(encoding="utf-8"))

    from data.ds import load_data
    ds = load_data()
    texts = [sample["text"] for sample in ds.skip(SKIP_DOCS).take(N_DOCS)]
    VAL_PATH.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    print(f"Сохранил {len(texts)} документов в {VAL_PATH}")
    return texts


@torch.no_grad()  # только меряем, градиенты не нужны
def evaluate(model, texts, merges, special_tokens, context_size, device):
    total_nll = 0.0   # сумма -log p(правильный токен) по всем позициям, в натах
    total_tokens = 0  # сколько токенов модель предсказала
    total_bytes = 0   # сколько байт текста покрыли

    for text in texts:
        tokens = encode(text, merges, special_tokens)  # [<BOS>, ...текст..., <EOS>]
        total_bytes += len(text.encode("utf-8"))

        # Документ длиннее окна модели — режем на куски по context_size.
        # x — кусок, y — тот же кусок со сдвигом на 1 вправо: на каждой позиции
        # модель должна угадать следующий токен.
        # Упрощение: первые токены каждого куска предсказываются почти без контекста,
        # поэтому оценка немного пессимистичная. Для сравнения версий это неважно —
        # условия у всех одинаковые.
        for start in range(0, len(tokens) - 1, context_size):
            chunk = tokens[start:start + context_size + 1]
            if len(chunk) < 2:
                continue
            x = torch.tensor([chunk[:-1]], device=device)
            y = torch.tensor([chunk[1:]], device=device)

            logits = model(x)  # [1, длина, vocab]
            vocab = logits.size(-1)
            # reduction="sum": не усредняем внутри куска, а складываем.
            # Иначе короткий последний кусок весил бы столько же, сколько длинный.
            nll = F.cross_entropy(logits.view(-1, vocab), y.view(-1), reduction="sum")

            total_nll += nll.item()
            total_tokens += y.numel()

    loss = total_nll / total_tokens
    return {
        "loss": round(loss, 4),
        "perplexity": round(math.exp(loss), 2),
        # наты -> биты: делим на ln(2). Потом делим на число байт.
        "bits_per_byte": round(total_nll / math.log(2) / total_bytes, 4),
        "tokens": total_tokens,
        "bytes": total_bytes,
        # сколько байт текста в среднем приходится на один токен (сжатие токенизатора)
        "bytes_per_token": round(total_bytes / total_tokens, 2),
    }


def main():
    paths = sys.argv[1:] or ["../checkpoints/v0/dante_v0.pt"]
    device = get_device()
    merges, special_tokens = load_tokenizer("tokenizer/tokenizer.json")
    texts = load_val_texts()
    RESULTS_DIR.mkdir(exist_ok=True)

    for path in paths:
        model, checkpoint = load_model(path, device)
        start = time.time()
        result = evaluate(model, texts, merges, special_tokens, checkpoint["context_size"], device)
        result.update({"checkpoint": path, "val_docs": len(texts), "device": str(device), "seconds": round(time.time() - start, 1), "date": time.strftime("%Y-%m-%d %H:%M")})

        print(f"\n== {path}")
        for key, value in result.items():
            print(f"  {key:15} {value}")

        out = RESULTS_DIR / f"eval_{Path(path).stem}.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("  saved:", out)


if __name__ == "__main__":
    main()
