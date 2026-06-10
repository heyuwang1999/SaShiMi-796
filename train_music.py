"""
Train MusicMamba on cached codec tokens.

Colab-friendly training loop for the MusicMamba model. It deliberately reuses the
proven *glob-latest checkpoint resume* idiom from ``train.py:52-62`` (sort
``epoch*.pt``, load the newest, restore model+optimizer, parse the epoch from the
filename) so that long Colab runs survive disconnects when ``--model-dir`` points
at Google Drive. NLL is logged in **bits** (NLL / ln 2), matching the SaShiMi
convention so numbers are directly comparable to the paper.

Usage::

    python train_music.py --train-dir ./datasets/mymusic \\
        --model-dir ./models/musicmamba --window-frames 500 \\
        --d-model 256 --n-layers 8 --batch-size 4 --epochs 50

Run ``prepare_dataset.py`` first to create the cache. Pass ``--val-dir`` to track
validation NLL.
"""
import os
import glob
import math
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from music_dataset import CodecMusicDataset
from music_model import MusicMamba

LN2 = math.log(2.0)


def cosine_warmup(optimizer, warmup_steps, total_steps):
    """LR schedule: linear warmup then cosine decay to ~0."""
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(model, loader, optimizer=None, scheduler=None, scaler=None,
              device="cpu", amp_dtype=None):
    """One pass over ``loader``. Training if ``optimizer`` is given, else eval.

    Returns mean NLL (nats) over windows.
    """
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    use_amp = amp_dtype is not None and device.startswith("cuda")
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                loss = model.loss(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total += loss.detach().item() * x.size(0)
            n += x.size(0)
    return total / max(1, n)


def main():
    ap = argparse.ArgumentParser(description="Train MusicMamba on cached codec tokens.")
    ap.add_argument("--train-dir", required=True, help="prepared train cache directory")
    ap.add_argument("--val-dir", default=None, help="prepared validation cache directory")
    ap.add_argument("--model-dir", default="./models/musicmamba", help="checkpoint dir (e.g. on Drive)")
    ap.add_argument("--window-frames", type=int, default=500, help="codec frames per window")
    ap.add_argument("--hop-frames", type=int, default=None, help="window stride (default: window-frames)")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--d-state", type=int, default=16)
    ap.add_argument("--expand", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--amp", choices=["off", "bf16", "fp16"], default="bf16")
    ap.add_argument("--use-pooling", action="store_true", help="EXPERIMENTAL multi-scale wrapper")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    train_ds = CodecMusicDataset(args.train_dir, args.window_frames, args.hop_frames)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    print(f"Train windows: {len(train_ds)}  (n_q={train_ds.n_q}, "
          f"codebook_size={train_ds.codebook_size})")
    val_loader = None
    if args.val_dir:
        val_ds = CodecMusicDataset(args.val_dir, args.window_frames, args.hop_frames)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        print(f"Val windows: {len(val_ds)}")

    model = MusicMamba(
        n_q=train_ds.n_q, codebook_size=train_ds.codebook_size,
        d_model=args.d_model, n_layers=args.n_layers,
        d_state=args.d_state, expand=args.expand, use_pooling=args.use_pooling,
    ).to(device)
    print("Total parameters:", sum(p.nelement() for p in model.parameters()))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    total_steps = args.epochs * max(1, len(train_loader))
    scheduler = cosine_warmup(optimizer, args.warmup_steps, total_steps)

    amp_dtype = {"off": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16" and device == "cuda"))

    os.makedirs(args.model_dir, exist_ok=True)
    model_prefix = os.path.join(args.model_dir, "epoch")

    # Resume from the latest checkpoint if present (idiom from train.py:52-62).
    epoch = 0
    ckpts = sorted(glob.glob(model_prefix + "*.pt"))
    if ckpts:
        ckpt = torch.load(ckpts[-1], map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if ckpt.get("scheduler_state"):
            scheduler.load_state_dict(ckpt["scheduler_state"])
        epoch = int(ckpts[-1][len(model_prefix):-3])
        print(f"Resumed from {ckpts[-1]} at epoch {epoch}")
    else:
        print("Starting training from scratch")

    while epoch < args.epochs:
        train_nll = run_epoch(model, train_loader, optimizer, scheduler, scaler,
                              device=device, amp_dtype=amp_dtype)
        msg = f"EPOCH {epoch + 1:4} | train NLL {train_nll:.4f} nats ({train_nll / LN2:.4f} bits)"
        val_nll = None
        if val_loader is not None:
            val_nll = run_epoch(model, val_loader, device=device, amp_dtype=amp_dtype)
            msg += f" | val NLL {val_nll:.4f} nats ({val_nll / LN2:.4f} bits)"
        epoch += 1
        print(msg)

        with open(os.path.join(args.model_dir, "train_loss.txt"), "a") as f:
            print(train_nll, file=f)
        if val_nll is not None:
            with open(os.path.join(args.model_dir, "validation_loss.txt"), "a") as f:
                print(val_nll, file=f)

        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "train_nll": train_nll,
            "config": {
                "n_q": train_ds.n_q, "codebook_size": train_ds.codebook_size,
                "d_model": args.d_model, "n_layers": args.n_layers,
                "d_state": args.d_state, "expand": args.expand,
                "use_pooling": args.use_pooling, "codec": train_ds.meta["codec"],
            },
        }, model_prefix + f"{epoch:04d}.pt")


if __name__ == "__main__":
    main()
