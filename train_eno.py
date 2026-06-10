"""
Train an 8-layer SaShiMi on the Eno/Laraaji ambient dataset (datasets/eno-ambient),
mirroring the author's YouTube Mix setup. CPU + PyKeOps.

Modes:
  python train_eno.py              # train from scratch (faithful to the author's recipe)
  python train_eno.py --warmstart  # initialize from models/ym-8l/epoch0160.pt (transfer
                                    # learning from the piano model -> reaches usable
                                    # quality far faster on this hardware)

Resumes automatically from the newest checkpoint in models/eno-8l/ on subsequent runs.
Checkpoints every 15 min to checkpoint_latest.pt and per-epoch to epochNNNN.pt.
"""
import os
import sys
import glob
import time

import torch
from torch.utils.data import DataLoader

from sashimi import *
from wav_dataset import *

# ---- config ----
DURATION = 8
DATA_DIR = "./datasets/eno-ambient"
MODEL_DIR = "./models/eno-8l/"
WARMSTART_FROM = "./models/ym-8l/epoch0160.pt"
LATEST = os.path.join(MODEL_DIR, "checkpoint_latest.pt")
EPOCH_PREFIX = os.path.join(MODEL_DIR, "epoch")
CKPT_EVERY_SEC = 15 * 60
LOG_EVERY = 10

warmstart = "--warmstart" in sys.argv
LR = 3e-4 if warmstart else 1e-3  # author used 1e-3 from scratch; gentler for warm-start

device = torch.device("cpu")
torch.manual_seed(42)
log2 = torch.tensor(2.0).log()
os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading datasets...", flush=True)
train_dataset = YoutubeMixDataset(f"{DATA_DIR}/train", duration=DURATION, device=device)
validation_dataset = YoutubeMixDataset(f"{DATA_DIR}/validation", duration=DURATION, device=device)
print(f"Train: {len(train_dataset)} chunks | Validation: {len(validation_dataset)} chunks", flush=True)
train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
validation_dataloader = DataLoader(validation_dataset, batch_size=1, shuffle=False)

model = SaShiMi(
    input_dim=1, hidden_dim=64, output_dim=256, state_dim=64,
    sequence_length=16000 * DURATION, block_count=8,
    encoder=Embedding(256, 64),
).to(device)
for module in model.modules():
    if type(module).__name__ == S4Base.__name__:
        module.B.requires_grad = False
        module.P.requires_grad = False

optimizer = torch.optim.AdamW(model.parameters())
criterion = torch.nn.CrossEntropyLoss()
epoch = 0

# ---- resume from latest eno checkpoint, else optionally warm-start, else scratch ----
candidates = sorted(glob.glob(EPOCH_PREFIX + "*.pt"))
resume_path = candidates[-1] if candidates else None
if os.path.exists(LATEST) and (resume_path is None or os.path.getmtime(LATEST) >= os.path.getmtime(resume_path)):
    resume_path = LATEST

if resume_path:
    ckpt = torch.load(resume_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    epoch = ckpt.get("epoch", 0)
    print(f"Resumed eno training from {resume_path} (epoch {epoch})", flush=True)
elif warmstart and os.path.exists(WARMSTART_FROM):
    ckpt = torch.load(WARMSTART_FROM, map_location=device)
    model.load_state_dict(ckpt["model_state"])  # weights only; fresh optimizer
    print(f"WARM-START: initialized weights from {WARMSTART_FROM}", flush=True)
else:
    print("Training from SCRATCH (random init)", flush=True)

for group in optimizer.param_groups:
    group["lr"] = LR
print(f"Mode: {'warm-start' if warmstart else 'scratch'} | LR: {LR}", flush=True)


def save_latest(ep, step, ema):
    torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "epoch": ep, "step": step, "ema_loss": ema}, LATEST + ".tmp")
    os.replace(LATEST + ".tmp", LATEST)


model.train()
last_ckpt = time.time()
ema = None
print("=== TRAINING START ===", flush=True)
while True:
    train_loss = torch.tensor(0.0)
    t_epoch = time.time()
    for step, (x, y) in enumerate(train_dataloader):
        t0 = time.time()
        y_hat = model(x)
        loss = criterion(y_hat.view(-1, 256), y.view(-1))
        train_loss += loss.detach().cpu() * x.size(0)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

        bits = (loss.detach() / log2).item()
        ema = bits if ema is None else 0.98 * ema + 0.02 * bits
        if step % LOG_EVERY == 0:
            print(f"  epoch {epoch+1} step {step}/{len(train_dataset)} "
                  f"loss_bits={bits:.3f} ema={ema:.3f} ({time.time()-t0:.0f}s/step)", flush=True)
        if time.time() - last_ckpt > CKPT_EVERY_SEC:
            save_latest(epoch, step, ema); last_ckpt = time.time()
            print(f"  CKPT -> {LATEST} (epoch {epoch+1}, step {step}, ema_bits={ema:.3f})", flush=True)

    train_loss /= len(train_dataset)
    with torch.no_grad():
        val_loss = torch.tensor(0.0)
        for x, y in validation_dataloader:
            val_loss += criterion(model(x).view(-1, 256), y.view(-1)).detach().cpu() * x.size(0)
        val_loss /= len(validation_dataset)

    epoch += 1
    print(f"=== EPOCH {epoch} done in {(time.time()-t_epoch)/3600:.1f}h | "
          f"train_bits={(train_loss/log2).item():.4f} val_bits={(val_loss/log2).item():.4f} ===", flush=True)
    with open(os.path.join(MODEL_DIR, "validation_loss.txt"), "a") as f:
        print(val_loss.item(), file=f)
    with open(os.path.join(MODEL_DIR, "train_loss.txt"), "a") as f:
        print(train_loss.item(), file=f)
    torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "epoch": epoch, "train_loss": train_loss}, EPOCH_PREFIX + f"{epoch:04d}.pt")
    save_latest(epoch, 0, ema); last_ckpt = time.time()
    print(f"  CKPT -> {EPOCH_PREFIX}{epoch:04d}.pt", flush=True)
