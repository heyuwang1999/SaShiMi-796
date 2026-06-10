"""
Continue training (fine-tune) the 8-layer SaShiMi on YouTube Mix from the latest
checkpoint, at full 8s sequence length, on CPU (PyKeOps Cauchy kernel required).

Differences from train.py:
- Checkpoints every CKPT_EVERY_SEC seconds (not just at epoch end) to models/ym-8l/
  checkpoint_latest.pt, so a ~22h epoch is never lost to an interruption.
- Logs a running (EMA) loss every LOG_EVERY steps so progress is visible in the log.
- Resumes from checkpoint_latest.pt if it is newer than the last epochNNNN.pt.

Stop anytime with Ctrl-C / kill; rerun this script to resume. Sample intermediate
quality with:  python generate_demo.py 10 --prime   (it loads epoch0160.pt by default;
point it at checkpoint_latest.pt to hear the freshest model).
"""
import os
import glob
import time

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from sashimi import *
from wav_dataset import *

# ---- config ----
DURATION = 8
MODEL_DIR = "./models/ym-8l/"
LATEST = os.path.join(MODEL_DIR, "checkpoint_latest.pt")
EPOCH_PREFIX = os.path.join(MODEL_DIR, "epoch")
LR = 2e-4                 # gentle fine-tuning rate (model is already near-converged at ~1.325 bits)
CKPT_EVERY_SEC = 15 * 60  # periodic checkpoint interval
LOG_EVERY = 10            # steps between running-loss log lines

device = torch.device("cpu")
torch.manual_seed(42)
log2 = torch.tensor(2.0).log()

print("Loading datasets...", flush=True)
train_dataset = YoutubeMixDataset("./datasets/youtube-mix/train", duration=DURATION, device=device)
validation_dataset = YoutubeMixDataset("./datasets/youtube-mix/validation", duration=DURATION, device=device)
print(f"Train: {len(train_dataset)} samples | Validation: {len(validation_dataset)} samples", flush=True)
train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
validation_dataloader = DataLoader(validation_dataset, batch_size=1, shuffle=False)

model = SaShiMi(
    input_dim=1, hidden_dim=64, output_dim=256, state_dim=64,
    sequence_length=16000 * DURATION, block_count=8,
    encoder=Embedding(256, 64),
).to(device)

# Match train.py: B and P are not learned.
for module in model.modules():
    if type(module).__name__ == S4Base.__name__:
        module.B.requires_grad = False
        module.P.requires_grad = False

optimizer = torch.optim.AdamW(model.parameters())
criterion = torch.nn.CrossEntropyLoss()
epoch = 0

# ---- resume: prefer the newest of checkpoint_latest.pt and epochNNNN.pt ----
candidates = sorted(glob.glob(EPOCH_PREFIX + "*.pt"))
resume_path = None
if candidates:
    resume_path = candidates[-1]
if os.path.exists(LATEST):
    if resume_path is None or os.path.getmtime(LATEST) >= os.path.getmtime(resume_path):
        resume_path = LATEST

if resume_path:
    ckpt = torch.load(resume_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    epoch = ckpt.get("epoch")
    if epoch is None:
        # epochNNNN.pt encodes the epoch in its filename
        base = os.path.basename(resume_path)
        epoch = int(base[len("epoch"):-3]) if base.startswith("epoch") else 0
    print(f"Resumed from {resume_path} (epoch {epoch})", flush=True)
else:
    print("No checkpoint found; starting from scratch (unexpected).", flush=True)

for group in optimizer.param_groups:
    group["lr"] = LR
print(f"Learning rate: {LR}", flush=True)

print("Total params:", sum(p.nelement() for p in model.parameters()),
      "| Learned:", sum(p.nelement() for p in model.parameters() if p.requires_grad), flush=True)


def save_latest(ep, step, ema):
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": ep,
        "step": step,
        "ema_loss": ema,
    }, LATEST + ".tmp")
    os.replace(LATEST + ".tmp", LATEST)  # atomic: never leave a half-written checkpoint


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

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bits = (loss.detach() / log2).item()
        ema = bits if ema is None else 0.98 * ema + 0.02 * bits
        if step % LOG_EVERY == 0:
            print(f"  epoch {epoch+1} step {step}/{len(train_dataset)} "
                  f"loss_bits={bits:.3f} ema={ema:.3f} ({time.time()-t0:.0f}s/step)", flush=True)

        if time.time() - last_ckpt > CKPT_EVERY_SEC:
            save_latest(epoch, step, ema)
            last_ckpt = time.time()
            print(f"  CKPT saved -> {LATEST} (epoch {epoch+1}, step {step}, ema_bits={ema:.3f})", flush=True)

    train_loss /= len(train_dataset)

    with torch.no_grad():
        val_loss = torch.tensor(0.0)
        for x, y in validation_dataloader:
            y_hat = model(x)
            val_loss += criterion(y_hat.view(-1, 256), y.view(-1)).detach().cpu() * x.size(0)
        val_loss /= len(validation_dataset)

    epoch += 1
    print(f"=== EPOCH {epoch} done in {(time.time()-t_epoch)/3600:.1f}h | "
          f"train_bits={(train_loss/log2).item():.4f} val_bits={(val_loss/log2).item():.4f} ===", flush=True)

    with open(os.path.join(MODEL_DIR, "validation_loss.txt"), "a") as f:
        print(val_loss.item(), file=f)
    with open(os.path.join(MODEL_DIR, "train_loss.txt"), "a") as f:
        print(train_loss.item(), file=f)

    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "train_loss": train_loss,
    }, EPOCH_PREFIX + f"{epoch:04d}.pt")
    save_latest(epoch, 0, ema)
    last_ckpt = time.time()
    print(f"  CKPT saved -> {EPOCH_PREFIX}{epoch:04d}.pt", flush=True)
