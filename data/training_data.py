def build_token_stream(samples, merges, special_tokens, encode):
    tokens = []

    for sample in samples:
        document_tokens = encode(sample["text"], merges, special_tokens)
        tokens.extend(document_tokens)

    return tokens
