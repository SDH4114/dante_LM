import torch
import torch.nn.functional as F


def train_step(model, x, y, optimizer, vocab_size):
    optimizer.zero_grad()
    logits = model(x)

    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
    loss.backward()
    optimizer.step()

    return loss.item()


def evaluate(model, loader, vocab_size, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            total_loss += loss.item()

    model.train()
    return total_loss / len(loader)


def train_model(model, train_loader, val_loader, optimizer, vocab_size, device, epochs=1):
    model.train()

    for epoch in range(epochs):
        total_loss = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            loss = train_step(model, x, y, optimizer, vocab_size)
            total_loss += loss

        train_loss = total_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, vocab_size, device)

        print(f"Epoch {epoch + 1} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")
