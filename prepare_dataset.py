"""
Encode a folder of audio clips into cached neural-codec tokens (run once).

This is the expensive GPU step of the MusicMamba pipeline, and it is done a
single time — NOT per training epoch. It walks a folder of clips (any format
torchaudio/soundfile can read: wav/mp3/flac/ogg/...), resamples + downmixes each
to the codec's mono rate, runs ``codec.encode``, and saves a raw (un-delayed)
code tensor ``[n_q, T]`` per clip plus a ``meta.json`` describing the codec.
``music_dataset.CodecMusicDataset`` then reads these caches cheaply every epoch.

Usage::

    python prepare_dataset.py --clips ./my_clips --out ./datasets/mymusic
    python prepare_dataset.py --clips ./my_clips --out ./datasets/hifi \\
        --codec dac44 --n-q 9

Long clips can optionally be chunked (``--max-seconds``) so a single huge file
does not produce one enormous code tensor.
"""
import os
import json
import glob
import argparse
import torch
from tqdm.auto import tqdm

from codec import load_codec, load_audio

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".opus")


def find_audio_files(root):
    """Recursively collect audio files under ``root``, sorted for reproducibility."""
    files = []
    for ext in AUDIO_EXTS:
        files += glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True)
        files += glob.glob(os.path.join(root, "**", f"*{ext.upper()}"), recursive=True)
    return sorted(set(files))


def main():
    ap = argparse.ArgumentParser(description="Encode audio clips to cached codec tokens.")
    ap.add_argument("--clips", required=True, help="folder of input audio clips (searched recursively)")
    ap.add_argument("--out", required=True, help="output cache directory")
    ap.add_argument("--codec", default="encodec32", help="codec: encodec32 (default) or dac44")
    ap.add_argument("--n-q", type=int, default=None, help="cap number of codebooks (default: codec max)")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="split clips longer than this into chunks (default: no split)")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    args = ap.parse_args()

    files = find_audio_files(args.clips)
    if not files:
        raise SystemExit(f"no audio files found under {args.clips}")
    print(f"Found {len(files)} clip(s).")

    os.makedirs(args.out, exist_ok=True)
    codec = load_codec(args.codec, device=args.device, n_q=args.n_q)
    print(f"Codec '{codec.name}': sr={codec.sample_rate} n_q={codec.n_q} "
          f"codebook_size={codec.codebook_size} frame_rate~={codec.frame_rate}Hz")

    max_frames = (int(args.max_seconds * codec.frame_rate)
                  if args.max_seconds else None)

    n_saved = 0
    for path in tqdm(files, desc="encoding"):
        try:
            wav, sr = load_audio(path)
            codes = codec.encode(wav, sr)[0]          # [n_q, T]
        except Exception as e:
            print(f"  skip {path}: {e}")
            continue

        stem = os.path.splitext(os.path.basename(path))[0]
        if max_frames and codes.size(-1) > max_frames:
            for ci, s in enumerate(range(0, codes.size(-1), max_frames)):
                chunk = codes[:, s:s + max_frames]
                if chunk.size(-1) < codec.frame_rate:   # drop sub-1s tails
                    continue
                torch.save(chunk.to(torch.int16), os.path.join(args.out, f"{stem}_{ci:03d}.pt"))
                n_saved += 1
        else:
            torch.save(codes.to(torch.int16), os.path.join(args.out, f"{stem}.pt"))
            n_saved += 1

    meta = {
        "codec": codec.name,
        "n_q": codec.n_q,
        "codebook_size": codec.codebook_size,
        "frame_rate": codec.frame_rate,
        "sample_rate": codec.sample_rate,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved {n_saved} code tensor(s) to {args.out}")
    print(f"meta.json: {meta}")


if __name__ == "__main__":
    main()
