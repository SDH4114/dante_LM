import sys

import torch

from model.checkpoint import get_device, load_model
from tokenizer.bpe import build_vocab, encode, decode
from tokenizer.io import load_tokenizer

CHECKPOINT = "../checkpoints/v0/dante_v0.pt"


def sample_token(logits, temperature=0.8, top_k=40):
    logits = logits/temperature
    values, indices = torch.topk(logits, min(top_k, logits.size(-1)))
    probabilities = torch.softmax(values, dim=-1)
    choice = torch.multinomial(probabilities, 1)

    return indices[choice].item()


@torch.no_grad()
def generate(model, tokens, max_new_tokens=50, temperature=0.8, top_k=20, eos_id=None, use_cache=True):
    # Возвращает список: исходные токены + новые.
    tokens = list(tokens)
    context_size = model.context_size
    device = next(model.parameters()).device

    past_kvs = None
    if use_cache:
        # prefill: один раз читаем весь промпт и запоминаем K и V каждого токена
        x = torch.tensor([tokens[-context_size:]], device=device)
        logits, past_kvs = model(x, use_cache=True)

    for _ in range(max_new_tokens):
        if not use_cache or past_kvs is None:
            # Без кэша (или когда окно заполнено): весь контекст заново, как в v0
            x = torch.tensor([tokens[-context_size:]], device=device)
            logits = model(x)

        next_token = sample_token(logits[0, -1], temperature=temperature, top_k=top_k)
        tokens.append(next_token)

        if next_token == eos_id:
            break

        if past_kvs is not None:
            cached = past_kvs[0][0].size(2)
            if cached < context_size:
                # decode: считаем только ОДИН новый токен, старые K и V берём из кэша
                x = torch.tensor([[next_token]], device=device)
                logits, past_kvs = model(x, past_kvs=past_kvs, use_cache=True)
            else:
                # Окно в context_size токенов заполнено. У v0 позиции обучаемые
                # (position_embedding), поэтому сдвинуть кэш нельзя — дальше
                # считаем без кэша. В v1 с RoPE это ограничение уходит.
                past_kvs = None

    return tokens


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else CHECKPOINT
    merges, special_tokens = load_tokenizer("tokenizer/tokenizer.json")
    vocab = build_vocab(merges)
    device = get_device()
    model, _ = load_model(path, device)

    prompt = input("> ")
    tokens = [special_tokens["<BOS>"]]
    tokens.extend(encode(prompt, merges))

    tokens = generate(model, tokens, max_new_tokens=50, temperature=0.8, top_k=20, eos_id=special_tokens["<EOS>"])
    text = decode(tokens, vocab, special_tokens)

    print("Prompt - ", prompt)
    print("Generated - ", text)



if __name__ == "__main__":
    main()
