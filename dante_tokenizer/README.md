# dante_tokenizer

Byte-level BPE для Dante-LM на Rust: обучение, encode, decode.
Даёт **те же токены и те же слияния**, что и Python-версия в `tokenizer/bpe.py`
(проверено на коде стандартной библиотеки Python, русском, азербайджанском, эмодзи).

## Установка (один раз)

1. Rust: `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`
2. Из корня проекта: `uv pip install ./dante_tokenizer`

`uv` сам соберёт модуль через maturin (это сборщик Rust-модулей для Python).
Проверка: `uv run python -c "import dante_tokenizer; print('ok')"`

## Использование

```python
import dante_tokenizer

tok = dante_tokenizer.Tokenizer.from_file("tokenizer/tokenizer.json")
ids = tok.encode("Hello, Dante!")          # с <BOS> и <EOS>
ids = tok.encode("Hello", add_special=False)
text = tok.decode(ids)
batches = tok.encode_batch(texts)          # параллельно на всех ядрах

merges = dante_tokenizer.train_bpe(texts, 65536)   # [((a, b), id), ...]
```

## Как устроено (src/lib.rs)

- **pretokenize** — режет текст на куски тем же регулярным выражением, что `pretokenizer.py`.
  Слияния никогда не пересекают границу куска.
- **train** — каждый уникальный кусок хранится один раз вместе с частотой.
  Частоты пар лежат в куче (BinaryHeap), поэтому лучшую пару не нужно искать
  перебором всех пар. После слияния пересчитываются только куски, где пара была.
  При равной частоте выигрывает пара, которая раньше встречается в тексте:
  ровно так выбирает Python `Counter.most_common`.
- **encode** — в куске каждый раз сливается пара с наименьшим порядком обучения.
  Внутри одного текста повторяющиеся слова кэшируются.

## Тесты

`cargo test --release`
