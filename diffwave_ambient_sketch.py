"""
SKETCH: DiffWave on the Eno/Laraaji ambient dataset (raw waveform, NO text).

This is a design skeleton, not a finished script. It shows how DiffWave maps onto
the data you already built (datasets/eno-ambient, 16 kHz mono), what to configure,
and how to do the "prime with a clip, continue it" task that you liked in SaShiMi
(diffusion calls this INPAINTING — it is not native to DiffWave, sketched below).

Run on a GPU (your Colab). DiffWave's win over SaShiMi: it denoises a whole audio
segment IN PARALLEL over ~50 steps, instead of SaShiMi's 16000 sequential steps/sec.

--------------------------------------------------------------------------------
0. INSTALL (Colab)
--------------------------------------------------------------------------------
    pip install diffwave        # lmnt-com/diffwave: model + trainer + unconditional mode
    # NOTE: verify exact flags/param names against that repo's README — the package
    # evolves; the structure below is what matters, not the precise strings.
"""

# --------------------------------------------------------------------------------
# 1. DATA  — reuse datasets/eno-ambient unchanged; just chunk to a FIXED length.
#    Key difference from SaShiMi: DiffWave generates fixed-length segments (it is not
#    arbitrary-length autoregressive). Pick a segment length you can fit on the GPU.
# --------------------------------------------------------------------------------
SAMPLE_RATE = 16000
SEGMENT_LEN = 32768          # ~2.0 s. Paper used ~1 s unconditional; longer = harder.
                             # Powers of two play nicely with the dilated conv stack.

import glob, numpy as np
from scipy.io import wavfile
import torch
from torch.utils.data import Dataset

class AmbientWavSegments(Dataset):
    """Random fixed-length 16 kHz mono float segments from the eno-ambient WAVs."""
    def __init__(self, root="datasets/eno-ambient/train", seg=SEGMENT_LEN):
        self.seg = seg
        self.wavs = []
        for p in sorted(glob.glob(f"{root}/*.wav")):
            sr, a = wavfile.read(p)
            assert sr == SAMPLE_RATE
            if a.ndim > 1: a = a[:, 0]
            if len(a) >= seg:
                self.wavs.append(a.astype(np.float32) / 2**15)   # -> [-1, 1]
    def __len__(self):
        return sum(max(1, len(a) // self.seg) for a in self.wavs)
    def __getitem__(self, idx):
        a = self.wavs[idx % len(self.wavs)]
        start = np.random.randint(0, len(a) - self.seg + 1)      # random crop
        return torch.from_numpy(a[start:start + self.seg])


# --------------------------------------------------------------------------------
# 2. CONFIG  — DiffWave hyperparameters for UNCONDITIONAL raw-audio generation.
#    (In the diffwave package these live in params.py; override these fields.)
# --------------------------------------------------------------------------------
PARAMS = dict(
    unconditional=True,            # <-- the important one: no mel / no text input
    sample_rate=SAMPLE_RATE,
    audio_len=SEGMENT_LEN,
    residual_layers=30,            # dilated-conv residual stack depth
    residual_channels=64,
    dilation_cycle_length=10,
    # Diffusion noise schedule: many steps to TRAIN, few to SAMPLE (that's the speed win)
    noise_schedule=np.linspace(1e-4, 0.05, 50).tolist(),   # 50-step linear beta schedule
    learning_rate=2e-4,
    batch_size=16,
)


# --------------------------------------------------------------------------------
# 3. THE DIFFUSION CORE  — this is the whole mechanism, ~12 lines.
#    `model` is DiffWave (from the package): given (noisy_audio, noise_level) it
#    predicts the noise epsilon that was added. Training = denoising regression.
# --------------------------------------------------------------------------------
def train_step(model, x0, betas, optimizer):
    # x0: clean audio segment (B, T) in [-1, 1]
    alpha = (1.0 - betas).cumprod(0)                       # alpha_bar per step
    t = torch.randint(0, len(betas), (x0.size(0),), device=x0.device)
    a_t = alpha[t].sqrt().unsqueeze(-1)
    sig = (1 - alpha[t]).sqrt().unsqueeze(-1)
    eps = torch.randn_like(x0)
    x_t = a_t * x0 + sig * eps                             # forward: noise the audio
    eps_hat = model(x_t, t)                                # predict the noise
    loss = torch.nn.functional.l1_loss(eps_hat, eps)       # denoising objective
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    return loss.item()


@torch.no_grad()
def sample(model, betas, n=1, length=SEGMENT_LEN, device="cuda"):
    """Unconditional generation: pure noise -> ambient segment, in len(betas) steps."""
    alpha = (1.0 - betas).cumprod(0)
    x = torch.randn(n, length, device=device)
    for t in reversed(range(len(betas))):
        eps_hat = model(x, torch.full((n,), t, device=device))
        c1 = 1 / (1 - betas[t]).sqrt()
        c2 = betas[t] / (1 - alpha[t]).sqrt()
        x = c1 * (x - c2 * eps_hat)
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)
    return x.clamp(-1, 1)


# --------------------------------------------------------------------------------
# 4. PRIME-AND-CONTINUE  (diffusion INPAINTING, RePaint-style).
#    DiffWave has no autoregressive priming like SaShiMi. To "continue" a real clip,
#    you pin the known prefix at every denoising step and let the model fill the rest.
# --------------------------------------------------------------------------------
@torch.no_grad()
def continue_clip(model, betas, prime_wave, total_len, device="cuda"):
    # prime_wave: (P,) real audio in [-1,1]; the model generates total_len-P after it.
    alpha = (1.0 - betas).cumprod(0)
    P = prime_wave.numel()
    prime = prime_wave.to(device).unsqueeze(0)
    x = torch.randn(1, total_len, device=device)
    for t in reversed(range(len(betas))):
        # re-noise the KNOWN prefix to this step's level and overwrite it into x
        a_t, s_t = alpha[t].sqrt(), (1 - alpha[t]).sqrt()
        x[:, :P] = a_t * prime + s_t * torch.randn_like(prime)   # <-- the pin
        eps_hat = model(x, torch.full((1,), t, device=device))
        c1 = 1 / (1 - betas[t]).sqrt()
        c2 = betas[t] / (1 - alpha[t]).sqrt()
        x = c1 * (x - c2 * eps_hat)
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)
    x[:, :P] = prime                                            # keep the real prefix exact
    return x.clamp(-1, 1)


# --------------------------------------------------------------------------------
# 5. WIRING IT UP (pseudo-main; use the package's DiffWave model + its Trainer,
#    or the train_step above if you want it hand-rolled).
# --------------------------------------------------------------------------------
"""
from diffwave.model import DiffWave           # package's model (respects unconditional)
betas = torch.tensor(PARAMS['noise_schedule'])
model = DiffWave(AttrDict(PARAMS)).cuda()
opt   = torch.optim.Adam(model.parameters(), lr=PARAMS['learning_rate'])
loader = DataLoader(AmbientWavSegments(), batch_size=PARAMS['batch_size'], shuffle=True)

for epoch in range(N):
    for x0 in loader:
        loss = train_step(model, x0.cuda(), betas.cuda(), opt)
    # periodically: sample(model, betas) -> write WAV, listen

# Continuation, the SaShiMi-style demo:
sr, a = wavfile.read('datasets/eno-ambient/test/out015.wav')
prime = torch.from_numpy(a[:SAMPLE_RATE*1].astype('float32')/2**15)   # 1 s prime
out = continue_clip(model, betas.cuda(), prime, total_len=SEGMENT_LEN)
wavfile.write('diffwave_continued.wav', SAMPLE_RATE, (out[0].cpu().numpy()*2**15).astype('int16'))
"""
