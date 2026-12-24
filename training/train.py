"""Train the lip reader with CTC loss.

    python train.py --preset starter
    python train.py --preset starter --resume      # continue after a stop
    python train.py --preset starter --plain --name plain      # exact model from the brief
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn

import config
from dataset import make_loader, make_splits, normalize, pixel_stats
from evaluate import read_all
from model import LipReader
from text import cer, wer

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:             # pip install tensorboard
    SummaryWriter = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=config.PRESETS, default="starter")
    ap.add_argument("--name", help="folder name inside runs/ (default: the preset name)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--plain", action="store_true", help="no BatchNorm or dropout")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--patience", type=int, default=8, help="stop when val has not improved for this many epochs, 0 = never")
    ap.add_argument("--max-hours", type=float, default=0, help="stop cleanly after this many hours")
    args = ap.parse_args()

    begin = time.time()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = config.RUNS / (args.name or args.preset)
    run.mkdir(parents=True, exist_ok=True)

    splits = make_splits(args.preset)
    print(f"Device: {device} | " + " | ".join(f"{k}: {len(v)} clips" for k, v in splits.items()), flush=True)
    stats = pixel_stats(splits["train"])
    train = make_loader(splits["train"], args.batch, train=True, workers=args.workers)
    checks = {k: make_loader(splits[k], args.batch * 2, workers=args.workers) for k in ("seen_test", "val")}

    model = LipReader(extras=not args.plain).to(device)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total, warm = args.epochs * len(train), 200
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (
        0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))    # warm up, then slow down
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    log, best, first = [], math.inf, 1

    if args.resume and (run / "last.pt").exists():
        c = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        plan.load_state_dict(c["plan"])
        scaler.load_state_dict(c["scaler"])
        log, best, first, stats = c["log"], c["best"], c["epoch"] + 1, c["stats"]
        print(f"Continuing from epoch {first}")

    board = SummaryWriter(str(run / "tensorboard")) if SummaryWriter else None
    for epoch in range(first, args.epochs + 1):
        start, loss_sum = time.time(), 0.0
        model.train()
        for x, x_len, y, y_len in train:
            x, y = normalize(x.to(device, non_blocking=True), stats), y.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                logp = model(x, x_len)
            loss = ctc(logp.float().transpose(0, 1), y, x_len, y_len)       # CTC wants frames first
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            plan.step()
            loss_sum += loss.item()

        row = {"epoch": epoch, "loss": loss_sum / len(train)}
        for name, loader in checks.items():
            truths, preds = read_all(model, loader, stats, device)
            row[f"{name}_cer"], row[f"{name}_wer"] = cer(truths, preds), wer(truths, preds)
        log.append(row)
        better = row["val_cer"] < best              # chosen on the val speakers, never on the test speakers
        best = min(best, row["val_cer"])
        weights = {"model": model.state_dict(), "stats": stats, "extras": not args.plain,
                   "preset": args.preset, "epoch": epoch}
        if better:
            torch.save(weights, run / "best.pt")
        torch.save({**weights, "opt": opt.state_dict(), "plan": plan.state_dict(),
                    "scaler": scaler.state_dict(), "log": log, "best": best}, run / "last.pt")
        (run / "log.json").write_text(json.dumps(log, indent=1))
        if board:
            for key, value in {**row, "learning_rate": plan.get_last_lr()[0]}.items():
                if key != "epoch":
                    board.add_scalar(key, value, epoch)
            board.flush()
        spent = time.time() - start
        print(f"epoch {epoch}/{args.epochs}  loss {row['loss']:.3f}  "
              f"seen speakers: CER {row['seen_test_cer']:.1%} WER {row['seen_test_wer']:.1%}  "
              f"new speaker: CER {row['val_cer']:.1%} WER {row['val_wer']:.1%}  "
              f"{spent:.0f}s{'  *best' if better else ''}", flush=True)
        if epoch in (1, 10, 20, 30):
            print(f"    true: {truths[0]}\n    read: {preds[0]}", flush=True)
        best_epoch = min(log, key=lambda r: r["val_cer"])["epoch"]
        if args.patience and epoch - best_epoch >= args.patience:
            print(f"No improvement since epoch {best_epoch}, so training stops here.")
            break
        if args.max_hours and time.time() - begin + spent > args.max_hours * 3600:
            print("Time limit reached. Run the same command with --resume to continue.")
            break
    print(f"Best epoch saved in {run / 'best.pt'}")


if __name__ == "__main__":
    main()
