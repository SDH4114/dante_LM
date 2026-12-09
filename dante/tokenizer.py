"""Tokenizer helpers: the text-cutting rules and loading of the Rust tokenizer.

Pre-tokenizer rules: how text is cut into pieces BEFORE BPE.

BPE merges never cross a piece boundary: a space and the word after it may merge
into " hello", but a word and the comma after it never will.

The regex, part by part (| means "or", the first match wins):
  '(?:s|t|re|ve|m|ll|d)  — English endings: 's 't 're 've 'm 'll 'd
   ?\\p{L}+              — optional space + letters of any language (\\p{L} = letter)
   ?\\p{N}+  /  \\p{N}   — digits (\\p{N} = number), see the v0/v1 difference below
   ?[^\\s\\p{L}\\p{N}]+  — optional space + punctuation and symbols
  \\s+                   — spaces, tabs, newlines

The Rust tokenizer (dante_tokenizer) does the actual cutting; the rule is stored
inside tokenizer.json under "pattern".
"""
import json

# v0: digits stick together, so "2026" can become one token
PATTERN_V0 = r"""'(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+"""

# v1: the only change is \p{N} without "+", so EVERY digit is its own piece.
# "2026" is always 2, 0, 2, 6. This makes arithmetic easier for the model:
# the same digit is always the same token, never a random chunk like "202" + "6".
PATTERN_V1 = r"""'(?:s|t|re|ve|m|ll|d)| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+"""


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
