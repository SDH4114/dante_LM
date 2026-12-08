from collections import Counter
from tokenizer.pretokenizer import pre_tokenize


def text_to_bytes(text):
    return list(text.encode("utf-8"))

def get_pairs(tokens):
    return Counter(zip(tokens, tokens[1:]))

def get_pairs_edu(tokens):
    pairs = {}
    for a, b in zip(tokens, tokens[1:]):
        # zip() создает пары соседних токенов
        pair = (a, b)

        if pair not in pairs:
            pairs[pair] = 0

        pairs[pair]+=1

    return pairs

def merge(tokens, pair, new_id):
    # Ищет определённую пару токенов и заменяет эту пару одним новым токеном
    new_tokens = []
    i = 0

    while i < len(tokens):
        if i < len(tokens)- 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
            new_tokens.append(new_id)
            i +=2
        else:
            new_tokens.append(tokens[i])
            i +=1

    return new_tokens

def count_pairs(corpus):
    pairs_count = Counter()

    for tokens in corpus:
        pairs_count.update(get_pairs(tokens))

    return pairs_count


def train_bpe(texts, vocab_size=300):
    # Ускорение: одинаковые куски текста ("the", " and") встречаются тысячи раз.
    # Раньше каждый такой кусок хранился и сливался отдельно.
    # Теперь храним каждый уникальный кусок ОДИН раз + сколько раз он встретился (freq).
    # Результат (список слияний) получается тот же самый, просто намного быстрее.
    piece_counts = Counter()
    for text in texts:
        piece_counts.update(pre_tokenize(text))

    # words[i] — байты i-го уникального куска, freqs[i] — сколько раз он встретился
    words = [text_to_bytes(piece) for piece in piece_counts]
    freqs = list(piece_counts.values())

    merges = {}
    next_id = 256

    while next_id < vocab_size:
        # Считаем пары с учётом частоты: пара в куске, встреченном 100 раз, даёт +100
        pair_count = Counter()
        for tokens, freq in zip(words, freqs):
            for pair in zip(tokens, tokens[1:]):
                pair_count[pair] += freq

        if not pair_count:
            break

        best_pair = pair_count.most_common(1)[0][0]
        merges[best_pair] = next_id

        # Сливаем пару во всех уникальных кусках (их в разы меньше, чем всех кусков)
        for i, tokens in enumerate(words):
            if len(tokens) > 1:
                words[i] = merge(tokens, best_pair, next_id)

        next_id += 1

    return merges

def build_vocab(merges):
    vocab = {}
    for i in range(256):
        vocab[i] = bytes([i])

    for pair, token_id in merges.items():
        a, b = pair
        vocab[token_id] = vocab[a]+ vocab[b]

    return vocab

def print_vocab(merges):
    vocab = build_vocab(merges)

    for pair, token_id in merges.items():
        token = vocab[token_id]
        print(token_id, token.decode("utf-8", "replace"))



def build_special_tokens(vocab):
    next_id = max(vocab)+1
    # <BOS> = Beginning Of Sequence
    # <EOS> = End Of Sequence
    special_tokens = {"<BOS>": next_id, "<EOS>": next_id + 1}

    return special_tokens


# Кэш для encode: для каждого набора слияний храним
#   ranks  — {пара: её порядковый номер}, чем меньше номер, тем раньше слияние выучено
#   pieces — {кусок текста: готовые токены}, чтобы не считать одно и то же слово дважды
_ENCODE_CACHE = {}


def _get_cache(merges):
    key = id(merges)
    if key not in _ENCODE_CACHE:
        ranks = {pair: rank for rank, pair in enumerate(merges)}
        _ENCODE_CACHE[key] = (ranks, {})
    return _ENCODE_CACHE[key]


def encode_piece(piece, merges, ranks):
    # Старый способ: пройти по ВСЕМ слияниям для каждого куска (244 прохода, а при
    # словаре 65k — 65 000 проходов). Новый способ делает то же самое, но умнее:
    # 1) смотрим только на пары, которые реально есть в куске;
    # 2) берём пару, которую BPE выучил раньше всех (наименьший rank);
    # 3) сливаем её и повторяем, пока сливать нечего.
    # Результат совпадает со старым до токена: новая пара всегда содержит
    # только что созданный токен, а его слияния выучены позже.
    tokens = text_to_bytes(piece)

    while len(tokens) > 1:
        best_pair = None
        best_rank = None

        for pair in zip(tokens, tokens[1:]):
            rank = ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_pair = pair
                best_rank = rank

        if best_pair is None:
            break

        tokens = merge(tokens, best_pair, merges[best_pair])

    return tokens


def encode(text, merges, special_tokens=None):
    ranks, piece_cache = _get_cache(merges)
    result = []

    if special_tokens:
        result.append(special_tokens["<BOS>"])

    for piece in pre_tokenize(text):
        tokens = piece_cache.get(piece)
        if tokens is None:
            tokens = encode_piece(piece, merges, ranks)
            piece_cache[piece] = tokens
        result.extend(tokens)

    if special_tokens:
        result.append(special_tokens["<EOS>"])

    return result

def decode(tokens, vocab, special_tokens=None):
    special_ids = set()

    if special_tokens:
        special_ids = set(special_tokens.values())

    # b"".join склеивает всё за один раз. Старое `data += ...` в цикле
    # каждый раз копировало всю строку заново — это квадратичная сложность.
    data = b"".join(vocab[token_id] for token_id in tokens if token_id not in special_ids)

    return data.decode("utf-8", errors="replace")

def show_tokens(text, merges, vocab, special_tokens=None):
    tokens = encode(text, merges, special_tokens)

    special_by_id = {}
    if special_tokens:
        for name, token_id in special_tokens.items():
            special_by_id[token_id] = name

    for token_id in tokens:
        if token_id in special_by_id:
            print(token_id, " - ", special_by_id[token_id])
        else:
            token_bytes = vocab[token_id]
            token_text = token_bytes.decode("utf-8", errors="replace")
            print(token_id, " - ", repr(token_text))
