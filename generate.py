import torch
from model.dante import DanteLM
from tokenizer.bpe import build_vocab, encode, decode
from tokenizer.io import load_tokenizer


def sample_token(logits, temperature=0.8, top_k=40):
    logits = logits/temperature
    values, indices = torch.topk(logits, min(top_k, logits.size(-1)))
    probabilities = torch.softmax(values, dim=-1)
    choice = torch.multinomial(probabilities, 1)

    return indices[choice].item()


def main():
    merges, special_tokens = load_tokenizer("tokenizer/tokenizer.json")
    vocab = build_vocab(merges)
    checkpoint = torch.load("checkpoints/dante_v0.pt", map_location="cpu")

    model = DanteLM(
        vocab_size=checkpoint["vocab_size"],
        context_size=checkpoint["context_size"],
        d_model=checkpoint["d_model"],
        n_heads=checkpoint["n_heads"],
        n_layers=checkpoint["n_layers"])

    model.load_state_dict(checkpoint["model_state_dict"])

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model = model.to(device)
    model.eval()

    prompt = "The"
    tokens = [special_tokens["<BOS>"]]
    tokens.extend(encode(prompt, merges))

    max_new_tokens = 50

    for i in range(max_new_tokens):
        context = tokens[-checkpoint["context_size"]:]
        x = torch.tensor([context], dtype=torch.long, device=device)

        with torch.no_grad():
            logits = model(x)

        next_logits = logits[0, -1]
        next_token = sample_token(next_logits, temperature=0.8, top_k=20)
        tokens.append(next_token)

        if next_token == special_tokens["<EOS>"]:
            break

    text = decode(tokens, vocab, special_tokens)

    print("Prompt - ", prompt)
    print("Generated - ", text)



if __name__ == "__main__":
    main()
