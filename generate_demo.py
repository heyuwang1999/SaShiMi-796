"""
Quick demo: generate audio from the pretrained 8-layer SaShiMi (YouTube Mix)
and save it next to a real clip for A/B comparison.

Usage:
    python generate_demo.py [seconds] [--prime] [--n N]

    seconds   length of audio to generate (default: 4)
    --prime   prime the model with the first 1s of a real clip, then let it
              continue (best apples-to-apples comparison with the original)
    --n N      number of unconditional samples to generate (default: 1)
"""
import os
import sys
import glob
import shutil

import torch
from scipy.io import wavfile
from torchaudio.functional import mu_law_decoding, mu_law_encoding

from sashimi import SaShiMi, Embedding, generate_audio_sample

SAMPLE_RATE = 16000
DURATION_TRAIN = 8  # the model was trained on 8s sequences
MODEL_PATH = "./models/ym-8l/epoch0160.pt"
OUT_DIR = "./outputs"

# ---- args ----
seconds = 4.0
prime = "--prime" in sys.argv
n = 1
if "--n" in sys.argv:
    n = int(sys.argv[sys.argv.index("--n") + 1])
if "--model" in sys.argv:
    MODEL_PATH = sys.argv[sys.argv.index("--model") + 1]
prime_sec = 1.0
if "--prime-sec" in sys.argv:
    prime_sec = float(sys.argv[sys.argv.index("--prime-sec") + 1])
clips_dir = "datasets/youtube-mix/test"
if "--clips" in sys.argv:
    clips_dir = sys.argv[sys.argv.index("--clips") + 1]
for a in sys.argv[1:]:
    if a.replace(".", "", 1).isdigit():
        seconds = float(a)
        break

device = torch.device("cpu")
torch.manual_seed(42)

print(f"Loading 8-layer SaShiMi from {MODEL_PATH} ...")
model = SaShiMi(
    input_dim=1,
    hidden_dim=64,
    output_dim=256,
    state_dim=64,
    sequence_length=SAMPLE_RATE * DURATION_TRAIN,
    block_count=8,
    encoder=Embedding(256, 64),
).to(device)
checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

os.makedirs(OUT_DIR, exist_ok=True)
sample_count = round(SAMPLE_RATE * seconds)


def save_wav(path, mulaw_tensor):
    """Decode mu-law int tensor -> float waveform -> 16-bit WAV."""
    wav = mu_law_decoding(mulaw_tensor.cpu(), 256).flatten().numpy()
    wav16 = (wav * (2 ** 15 - 1)).astype("int16")
    wavfile.write(path, SAMPLE_RATE, wav16)
    print(f"  wrote {path}  ({len(wav16)/SAMPLE_RATE:.1f}s)")


with torch.no_grad():
    if prime:
        # Grab a real clip, prime the model with its first 1s, let it continue.
        clip_path = sorted(glob.glob(os.path.join(clips_dir, "*.wav")))[0]
        sr, audio = wavfile.read(clip_path)
        assert sr == SAMPLE_RATE
        prime_len = round(SAMPLE_RATE * prime_sec)  # priming length
        prime_raw = audio[:prime_len]
        prime_mulaw = mu_law_encoding(
            torch.from_numpy(prime_raw).float() / 2 ** 15, 256
        ).to(torch.int64)

        print(f"Priming with first {prime_sec}s of {clip_path}, continuing for {seconds}s total...")
        gen = generate_audio_sample(model, sample_count, priming_signal=prime_mulaw)
        save_wav(os.path.join(OUT_DIR, "primed_generated.wav"), gen)

        # original clip (same length) for side-by-side comparison
        orig_mulaw = mu_law_encoding(
            torch.from_numpy(audio[:sample_count]).float() / 2 ** 15, 256
        ).to(torch.int64)
        save_wav(os.path.join(OUT_DIR, "original_clip.wav"), orig_mulaw)
    else:
        print(f"Generating {n} unconditional sample(s) of {seconds}s each...")
        gen = generate_audio_sample(model, sample_count, batch_size=n)
        for i in range(n):
            save_wav(os.path.join(OUT_DIR, f"generated_{i:02d}.wav"), gen[i])

        # also drop in a real clip so you have something to compare against
        clip_path = sorted(glob.glob(os.path.join(clips_dir, "*.wav")))[0]
        shutil.copy(clip_path, os.path.join(OUT_DIR, "original_clip.wav"))
        print(f"  copied real clip -> {OUT_DIR}/original_clip.wav")

print("\nDone. Compare the files in ./outputs/")
