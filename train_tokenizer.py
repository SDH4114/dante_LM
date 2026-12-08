"""
train_tokenizer.py — обучение токенизатора Dante v1.

Что делает:
  1. скачивает выборку текстов: английский, русский, код (Python), математика;
  2. обучает byte-level BPE на Rust (dante_tokenizer) — 61 184 обычных токена;
  3. оставляет 4 096 пустых номеров под будущие языки и добавляет 256 спецтокенов,
     всего словарь = 65 536 = 2^16;
  4. сохраняет tokenizer/v1/tokenizer.json (старый tokenizer/tokenizer.json не трогает);
  5. проверяет качество: round-trip и сколько байт текста влезает в один токен
     для каждого языка, в сравнении с токенизатором v0.

Старый скрипт для v0 лежит в train_tokenizer_v0.py.

Нужен Rust-токенизатор: uv pip install ./dante_tokenizer
Запуск: uv run python train_tokenizer.py            (по умолчанию ~600 МБ текста)
        uv run python train_tokenizer.py --mb 100   (быстрый пробный запуск)
"""
import argparse
import json
import time
from pathlib import Path

import dante_tokenizer
from datasets import load_dataset

from tokenizer.pretokenizer import PATTERN_V1

VOCAB_SIZE = 65_536   # 2^16: номер токена влезает в uint16 (2 байта)
N_SPECIAL = 256       # последние 256 номеров — спецтокены
N_RESERVED = 4_096    # запас под будущие языки: эти номера пока пустые
# Раскладка номеров:
#   0 ..... 255     — байты
#   256 ... 61183   — слияния BPE (обучаем сейчас)
#   61184 . 65279   — запас: сюда потом допишем слияния нового языка,
#                     не выходя за 2^16 и не меняя старые номера
#   65280 . 65535   — спецтокены
N_MERGE_IDS = VOCAB_SIZE - N_SPECIAL - N_RESERVED  # 61 184: до этого номера идут обычные токены
OUT_PATH = Path("tokenizer/v1/tokenizer.json")

# Смесь данных: откуда берём текст и какую долю от общего объёма.
# Доля влияет только на «алфавит»: каким языкам достанется больше слов-токенов.
# Чему и в каком порядке учится сама модель — решается позже, на обучении.
# Азербайджанский пока не добавляем (решили учить позже). Чтобы добавить,
# раскомментируй строку "az" и уменьши другие доли. Делать это надо ДО того,
# как на токенизаторе обучится первая модель v1, — потом словарь не меняем.
MIX = {
    "en":   {"share": 0.50, "path": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "field": "text"},
    "ru":   {"share": 0.25, "path": "HuggingFaceFW/fineweb-2", "name": "rus_Cyrl", "field": "text"},
    "code": {"share": 0.20, "path": "codeparrot/codeparrot-clean", "name": None, "field": "content"},
    "math": {"share": 0.05, "path": "HuggingFaceTB/finemath", "name": "finemath-4plus", "field": "text"},
    # "az": {"share": 0.10, "path": "HuggingFaceFW/fineweb-2", "name": "azj_Latn", "field": "text"},
}

# Спецтокены: служебные «слова», которых нет в обычном тексте.
# Модель видит их как отдельные номера. Сейчас используем только <BOS>/<EOS>,
# остальные зарезервированы под будущие этапы: чат, тулы, мысли, картинки, голос.
# Важно: строка "<|user|>" внутри обычного текста НЕ превращается в спецтокен —
# она режется на обычные байты. Спецтокены вставляет только наш код.
# Так пользователь не может «подделать» служебную разметку в своём сообщении.
NAMED_SPECIALS = [
    "<BOS>", "<EOS>", "<PAD>", "<UNK>",
    "<|system|>", "<|user|>", "<|assistant|>", "<|end_turn|>",
    "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>",
    "<|think|>", "<|/think|>",
    "<|image|>", "<|image_start|>", "<|image_end|>",
    "<|audio|>", "<|audio_start|>", "<|audio_end|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",  # дописать код в середину файла
    "<|file|>", "<|repo|>",
]


def collect(source, target_bytes, skip_docs=0):
    # Читаем датасет потоком (streaming): ничего не скачиваем целиком,
    # берём документы по одному, пока не наберём нужный объём.
    cfg = MIX[source]
    ds = load_dataset(cfg["path"], name=cfg["name"], split="train", streaming=True)
    texts, size = [], 0
    for sample in ds.skip(skip_docs):
        text = sample[cfg["field"]]
        if not text:
            continue
        texts.append(text)
        size += len(text.encode("utf-8"))
        if size >= target_bytes:
            break
    return texts, size


def build_special_tokens():
    first_id = VOCAB_SIZE - N_SPECIAL  # 65 280
    names = NAMED_SPECIALS + [f"<|reserved_{i}|>" for i in range(N_SPECIAL - len(NAMED_SPECIALS))]
    assert len(names) == N_SPECIAL
    return {name: first_id + i for i, name in enumerate(names)}


def bytes_per_token(tok, texts):
    # Сжатие: сколько байт текста в среднем приходится на один токен.
    # Больше = лучше: тот же текст занимает меньше токенов, модель видит больше
    # смысла в том же окне контекста и учится быстрее.
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    n_tokens = sum(len(ids) for ids in tok.encode_batch(texts, add_special=False))
    return n_bytes / max(1, n_tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mb", type=float, default=600, help="сколько мегабайт текста всего")
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} уже есть. Чтобы обучить заново, сначала сам переименуй старый файл.")

    total_bytes = args.mb * 1e6
    texts, report = [], {}

    # 1. Собираем данные по смеси
    for source, cfg in MIX.items():
        start = time.time()
        part, size = collect(source, total_bytes * cfg["share"])
        texts.extend(part)
        report[source] = {"docs": len(part), "mb": round(size / 1e6, 1)}
        print(f"{source:5} {len(part):7d} документов, {size / 1e6:7.1f} МБ, {time.time() - start:.0f}s")

    # 2. Обучаем BPE на Rust. 0..255 — байты, 256..61183 — слияния
    start = time.time()
    merges = dante_tokenizer.train_bpe(texts, N_MERGE_IDS, PATTERN_V1)
    train_seconds = round(time.time() - start, 1)
    print(f"BPE: {len(merges)} слияний за {train_seconds}s")
    if len(merges) < N_MERGE_IDS - 256:
        print("Внимание: слияний меньше плана — данных мало, увеличь --mb")

    # 3. Сохраняем в том же формате, что и v0, плюс pattern и паспорт
    special_tokens = build_special_tokens()
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": "v1",
        "vocab_size": VOCAB_SIZE,
        "pattern": PATTERN_V1,
        "reserved_ids": [N_MERGE_IDS, VOCAB_SIZE - N_SPECIAL - 1],  # пустой запас, включительно
        "merges": [{"pair": list(pair), "id": token_id} for pair, token_id in merges],
        "special_tokens": special_tokens,
        "trained_on": report,
        "train_seconds": train_seconds,
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("Сохранено:", out)

    # 4. Проверка на НОВЫХ документах (не тех, на которых учились)
    tok = dante_tokenizer.Tokenizer.from_file(str(out), PATTERN_V1)
    old = dante_tokenizer.Tokenizer.from_file("tokenizer/tokenizer.json")
    assert tok.vocab_size == VOCAB_SIZE, tok.vocab_size

    print("\nЯзык  | байт на токен: v0 -> v1 | round-trip")
    for source in MIX:
        held_out, _ = collect(source, 300_000, skip_docs=report[source]["docs"])
        ok = all(tok.decode(tok.encode(t, add_special=False)) == t for t in held_out)
        print(f"{source:5} | {bytes_per_token(old, held_out):5.2f} -> {bytes_per_token(tok, held_out):5.2f} | {'ok' if ok else 'ОШИБКА'}")

    sample = "Привет! Dante 2026 считает: 12 + 30 = 42.\n    def f(x): return x ** 2"
    ids = tok.encode(sample, add_special=False)
    # Знак � — это половина буквы: кириллическая буква занимает 2 байта,
    # и редкое сочетание может разрезаться посередине. Вместе токены дают нормальный текст.
    print("\nПример:", [tok.decode([i]) for i in ids])


if __name__ == "__main__":
    main()
