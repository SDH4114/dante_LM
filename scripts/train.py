"""
train.py — train Dante (run R0 and beyond).

Prepare the data first (see prepare_data.py):
  uv run python scripts/prepare_data.py --out data/bin_mix --mb 2000

Run (from the project root):
  uv run python scripts/train.py --run r0 --steps 6000                       # English data (data/bin_v1)
  uv run python scripts/train.py --run r2s --preset r2 --steps 2000          # stage 1: loops
  uv run python scripts/train.py --run r0 --steps 6000 --resume              # continue an interrupted run

Loops: with a loop preset (r2, r4) every step picks a random T from 1 to max_loops,
so the model learns to work with any number of loops. Val loss uses default_loops.

What happens in one step:
  1. take micro_batch random pieces of context_size tokens from train.bin;
  2. forward + loss + backward; repeat grad_accum times, the gradients ADD UP;
  3. clip the gradient, set the learning rate from the schedule, take an AdamW step.
  In total the model sees micro_batch * grad_accum * context_size tokens per step.

Why grad_accum: a batch of 32 pieces of 1024 tokens does not fit in Mac memory at once
(the model output alone, over 65,536 vocab tokens, takes gigabytes).
So we compute 4 pieces 8 times in a row and add up the gradients — for the
optimizer this is the same as one big batch.
"""
import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dante import DanteV1, make_config
from dante.checkpoint import load as load_checkpoint
from dante.checkpoint import save as save_checkpoint
from dante.data import get_batch
from dante.utils import get_device, get_lr, sync


def make_optimizer(model, lr, weight_decay):
    # Weight decay slowly pulls weights toward zero so they do not grow too big.
    # Apply it only to matrices (2+ dimensions), not to RMSNorm scales:
    # shrinking scales toward zero hurts. GPT-2, Llama and nanoGPT do the same.
    # Memory tables are excluded too: a rare n-gram's row is used rarely, and decay
    # would wipe it out between uses.
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.dim() >= 2 and "memory.tables" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


@torch.no_grad()
def evaluate(model, val_tokens, args, device, autocast):
    # Val loss on FIXED windows (the same ones at every check). Otherwise the
    # loss would jump around just because of which windows were sampled.
    model.eval()
    rng = np.random.default_rng(1234)
    total = 0.0
    for _ in range(args.eval_batches):
        x, y = get_batch(val_tokens, args.micro_batch, model.cfg.context_size, device, rng)
        with autocast():
            logits = model(x, n_loops=args.eval_loops)  # None = the model's default_loops
        total += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1)).item()
    model.train()
    return total / args.eval_batches


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run name: weights go to checkpoints/v1/<run>/")
    p.add_argument("--preset", default="r0", help="model from dante/config.py: r0, r1, r2, r3, r4, tiny, ...")
    p.add_argument("--data", default="data/bin_v1")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"], help="bf16: faster and less memory, if the device supports it")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="continue run --run from its last save")
    p.add_argument("--eval-loops", type=int, default=None, help="loops for the val loss (default: the model's default_loops)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = get_device()
    run_dir = Path("checkpoints/v1") / args.run

    # Data: memmap — the file is not loaded into memory in full
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    train_tokens = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_tokens = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    # Average bytes of text per token — to turn loss into bits-per-byte
    bytes_per_token = meta["val_bytes"] / meta["val_tokens"] if "val_bytes" in meta else None

    # Model: new or continued
    start_step, history = 0, []
    if args.resume:
        model, saved = load_checkpoint(run_dir, device)
        start_step = saved["step"]
        history = saved.get("history", [])
        print(f"Resuming {run_dir} from step {start_step}")
    else:
        if run_dir.exists():
            raise SystemExit(f"{run_dir} already exists. Pick another --run or use --resume.")
        model = DanteV1(make_config(args.preset)).to(device)

    cfg = model.cfg
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    if args.resume and (run_dir / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(run_dir / "optimizer.pt", map_location=device))

    # bf16 via autocast: matrix math runs in 16 bits, the weights stay in 32
    if args.dtype == "bf16":
        autocast = lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    else:
        autocast = contextlib.nullcontext  # fp32: change nothing

    tokens_per_step = args.micro_batch * args.grad_accum * cfg.context_size
    print(f"Device: {device} | dtype: {args.dtype}")
    print(f"Parameters: {model.num_params() / 1e6:.1f}M total, {model.num_params(True, True) / 1e6:.1f}M in blocks")
    if model.memory is not None:
        print(f"Memory tables: {(model.num_params() - model.num_params(False, True)) / 1e6:.1f}M (cheap: only a few rows are read per token)")
    if cfg.has_loops:
        print(f"Loops: {cfg.n_prelude} + {cfg.n_core} x T + {cfg.n_coda} blocks, T random 1..{cfg.max_loops} in training, {cfg.default_loops} for eval")
    print(f"Data: train {len(train_tokens) / 1e6:.1f}M tokens, val {len(val_tokens) / 1e6:.2f}M")
    print(f"Tokens per step: {tokens_per_step}, whole run: {tokens_per_step * args.steps / 1e6:.0f}M "
          f"(~{tokens_per_step * args.steps / len(train_tokens):.1f} passes over the data)")

    train_info = lambda step: {"step": step, "preset": args.preset, "args": vars(args), "data_meta": meta, "history": history}
    rng = np.random.default_rng(args.seed + start_step)  # on --resume: new windows, not the same ones
    loop_rng = random.Random(args.seed + start_step)       # random T for loop models
    model.train()
    t0 = time.time()

    for step in range(start_step, args.steps):
        lr = get_lr(step, args.lr, args.warmup, args.steps, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_loops = model.sample_loops(loop_rng)  # one T for the whole step
        for _ in range(args.grad_accum):
            x, y = get_batch(train_tokens, args.micro_batch, cfg.context_size, device, rng)
            with autocast():
                logits = model(x, n_loops=n_loops)
            # .float(): the loss is always computed in 32 bits — in 16 it is inaccurate
            loss = F.cross_entropy(logits.float().view(-1, cfg.vocab_size), y.reshape(-1))
            # Divide by grad_accum: the sum of gradients = the gradient of the MEAN loss of the big batch
            (loss / args.grad_accum).backward()
            loss_sum += loss.item()

        # Gradient clipping: if the total gradient length is above grad_clip, shrink it
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        optimizer.step()

        train_loss = loss_sum / args.grad_accum
        record = {"step": step, "train_loss": round(train_loss, 4), "lr": lr, "grad_norm": round(grad_norm, 3)}
        if cfg.has_loops:
            record["loops"] = n_loops  # train loss jumps with T: few loops = higher loss

        last = step == args.steps - 1
        if step % args.eval_every == 0 or last:
            val_loss = evaluate(model, val_tokens, args, device, autocast)
            record["val_loss"] = round(val_loss, 4)
            if bytes_per_token:
                record["val_bpb"] = round(val_loss / math.log(2) / bytes_per_token, 4)

        if step % 10 == 0 or "val_loss" in record:
            sync(device)
            elapsed = time.time() - t0
            done = step - start_step + 1
            tok_s = done * tokens_per_step / elapsed
            eta_min = (args.steps - step - 1) * elapsed / done / 60
            val = ""
            if "val_loss" in record:
                val = f" | val {record['val_loss']:.4f}" + (f" ({record['val_bpb']:.3f} bpb)" if "val_bpb" in record else "")
            print(f"step {step:5d} | train {train_loss:.4f}{val} | lr {lr:.1e} | grad {grad_norm:.2f} | {tok_s:,.0f} tok/s | ETA {eta_min:.0f} min")

        history.append(record)

        if (step + 1) % args.save_every == 0 or last:
            # Save into THIS run's folder (only this run's files get overwritten)
            save_checkpoint(run_dir, model, train_info(step + 1), optimizer)
            print(f"  saved: {run_dir} (step {step + 1})")


if __name__ == "__main__":
    main()
