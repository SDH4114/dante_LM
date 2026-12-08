"""
prepare_data.py — токенизирует датасет ОДИН раз и сохраняет на диск.

Зачем: сейчас train_model.py при каждом запуске заново качает документы и
заново их токенизирует. На 100 документах это терпимо, на миллионах — часы.
Правильно делать как в больших проектах (nanoGPT и др.):
  1) один раз превратить весь текст в длинную ленту номеров токенов;
  2) сохранить её как сырые числа uint16 (2 байта на токен) в .bin-файл;
  3) при обучении читать нужные куски прямо с диска через np.memmap,
     не загружая весь файл в память (см. data/bin_dataset.py).

uint16 вмещает числа от 0 до 65 535 — ровно словарь 65 536 у v1.
С uint32 файл был бы вдвое больше.

Если установлен Rust-токенизатор (dante_tokenizer), берём его: он режет текст
на всех ядрах процессора. Если нет — берём Python-версию (результат тот же).

Запуск: uv run python prepare_data.py --docs 2000
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from data.ds import load_data
from tokenizer.io import load_fast_tokenizer, load_tokenizer

OUT_DIR = Path("data/bin")
BATCH = 256  # сколько документов токенизируем за раз


def make_encoder(tokenizer_path):
    # Возвращает функцию: список текстов -> список списков токенов (с <BOS>/<EOS>)
    with open(tokenizer_path, encoding="utf-8") as f:
        is_v1 = "pattern" in json.load(f)  # у v1 своё правило нарезки, оно записано в файле

    try:
        tok = load_fast_tokenizer(tokenizer_path)  # Rust, правило нарезки берётся из файла
        print("Токенизатор: Rust (dante_tokenizer)")
        return lambda texts: tok.encode_batch(texts)
    except ImportError:
        if is_v1:
            # Python-encode знает только правило v0 — с v1 он дал бы неверные токены
            raise SystemExit("Для токенизатора v1 нужен Rust: uv pip install ./dante_tokenizer")
        from tokenizer.bpe import encode
        merges, special_tokens = load_tokenizer(tokenizer_path)
        print("Токенизатор: Python (Rust-версия не установлена)")
        return lambda texts: [encode(t, merges, special_tokens) for t in texts]


def write_split(name, texts, encode_batch):
    path = OUT_DIR / f"{name}.bin"
    n_tokens = 0
    # Пишем кусками, чтобы не держать весь датасет в памяти
    with open(path, "wb") as f:
        for i in range(0, len(texts), BATCH):
            for ids in encode_batch(texts[i:i + BATCH]):
                arr = np.array(ids, dtype=np.uint16)
                arr.tofile(f)
                n_tokens += len(arr)
    return path, n_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=2000, help="сколько документов взять")
    parser.add_argument("--val-docs", type=int, default=50)
    parser.add_argument("--skip", type=int, default=300, help="пропустить первые N (eval.py берёт 200–250)")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    encode_batch = make_encoder(args.tokenizer)

    start = time.time()
    ds = load_data()
    samples = ds.skip(args.skip).take(args.docs + args.val_docs)
    texts = [s["text"] for s in samples]
    print(f"Скачано {len(texts)} документов за {time.time() - start:.0f}s")

    start = time.time()
    _, n_val = write_split("val", texts[:args.val_docs], encode_batch)
    _, n_train = write_split("train", texts[args.val_docs:], encode_batch)
    print(f"Токенизировано за {time.time() - start:.1f}s: train {n_train} токенов, val {n_val}")

    # meta.json — паспорт датасета: чем и из чего он сделан
    meta = {"tokenizer": args.tokenizer, "dtype": "uint16", "train_tokens": n_train, "val_tokens": n_val, "docs": args.docs, "val_docs": args.val_docs, "skip": args.skip, "source": "HuggingFaceFW/fineweb-edu sample-10BT", "created": time.strftime("%Y-%m-%d %H:%M")}
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Готово:", OUT_DIR)


if __name__ == "__main__":
    main()
