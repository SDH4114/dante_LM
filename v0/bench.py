"""
bench.py — скорость и память модели.

Меряет:
  prefill  — сколько токенов в секунду модель «прочитывает» за один проход.
             Так она читает промпт: все токены сразу, параллельно.
  decode   — сколько токенов в секунду генерирует по одному. Генерация всегда
             идёт по одному токену: следующий зависит от предыдущего.
             Меряем два режима:
               без кэша — как в старом generate.py: на каждом шаге весь контекст заново
               с KV-кэшем — K и V старых токенов хранятся, считаем только новый токен
  размер   — параметры и мегабайты весов

Запуск: uv run python bench.py checkpoints/v0/dante_v0.pt
"""
import json
import sys
import time
from pathlib import Path

import torch

from generate import generate
from model.checkpoint import get_device, load_model, sync


@torch.no_grad()
def bench_prefill(model, vocab_size, device, batch_size=8, runs=20):
    seq_len = model.context_size
    # Случайные токены: для скорости смысл текста неважен, важна только форма тензора
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    # Прогрев: первые запуски медленнее (GPU компилирует ядра, выделяет память).
    # Если их мерить, цифра будет занижена.
    for _ in range(3):
        model(x)
    sync(device)  # ждём, пока GPU реально досчитает, и только потом включаем таймер

    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    sync(device)
    seconds = time.perf_counter() - start

    return batch_size * seq_len * runs / seconds


def bench_decode(model, device, use_cache, new_tokens=48, repeats=5):
    # Промпт из 8 токенов + 48 новых = 56 < 64: всё помещается в окно v0,
    # поэтому кэш работает всё время, и сравнение честное.
    prompt = [0] * 8
    generate(model, prompt, max_new_tokens=4, use_cache=use_cache)  # прогрев

    best = float("inf")
    for _ in range(repeats):
        # Берём лучший из нескольких замеров: так меньше влияют фоновые процессы
        sync(device)
        start = time.perf_counter()
        generate(model, prompt, max_new_tokens=new_tokens, use_cache=use_cache)
        sync(device)
        best = min(best, time.perf_counter() - start)

    return new_tokens / best, best / new_tokens * 1000  # ток/с и мс на токен


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "../checkpoints/v0/dante_v0.pt"
    device = get_device()
    model, _ = load_model(path, device)
    vocab_size = model.lm_head.out_features

    # Размер: параметры × байт на параметр (float32 = 4 байта, bf16 = 2)
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

    torch.manual_seed(0)
    prefill = bench_prefill(model, vocab_size, device)
    decode_plain, ms_plain = bench_decode(model, device, use_cache=False)
    decode_cache, ms_cache = bench_decode(model, device, use_cache=True)

    result = {
        "checkpoint": path,
        "device": str(device),
        "params": n_params,
        "size_mb": round(size_mb, 2),
        "prefill_tok_s": round(prefill),
        "decode_tok_s_no_cache": round(decode_plain, 1),
        "decode_tok_s_kv_cache": round(decode_cache, 1),
        "ms_per_token_no_cache": round(ms_plain, 2),
        "ms_per_token_kv_cache": round(ms_cache, 2),
        "kv_cache_speedup": round(decode_cache / decode_plain, 2),
        "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    if device.type == "mps":
        result["mps_memory_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 1)

    for key, value in result.items():
        print(f"{key:24} {value}")

    Path("../results").mkdir(exist_ok=True)
    out = Path("../results") / f"bench_{Path(path).stem}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved:", out)


if __name__ == "__main__":
    main()
