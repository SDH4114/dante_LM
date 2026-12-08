import json

from tokenizer.pretokenizer import PATTERN_V0


def load_fast_tokenizer(path="tokenizer/tokenizer.json"):
    # The Rust tokenizer (dante_tokenizer). The cutting rule (pattern) is read from
    # the file itself: v1 stores its own; a v0 file has none, so the old rule is used.
    import dante_tokenizer

    with open(path, "r", encoding="utf-8") as file:
        pattern = json.load(file).get("pattern", PATTERN_V0)

    return dante_tokenizer.Tokenizer.from_file(path, pattern)


def load_tokenizer(path="tokenizer/tokenizer.json"):
    # Plain Python view of the file: {(a, b): new_id} merges and the special tokens
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    merges = {tuple(item["pair"]): item["id"] for item in data["merges"]}
    return merges, data["special_tokens"]
