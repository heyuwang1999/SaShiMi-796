"""
Continue a music clip with a trained MusicMamba model.

Loads a checkpoint (which stores its own model config + codec name), encodes a
prompt clip with the matching codec, autoregressively continues it by N seconds
in the codec-token domain, decodes back to audio, and writes a ``.wav`` that
contains the original prompt followed by the model's continuation.

Usage::

    python generate_music.py --checkpoint ./models/musicmamba/epoch0050.pt \\
        --prompt my_intro.mp3 --seconds 8 --out continuation.wav \\
        --temperature 1.0 --top-k 250
"""
import argparse
import torch

from codec import load_codec, load_audio
from music_model import MusicMamba


def main():
    ap = argparse.ArgumentParser(description="Continue a clip with MusicMamba.")
    ap.add_argument("--checkpoint", required=True, help="trained epoch*.pt checkpoint")
    ap.add_argument("--prompt", required=True, help="prompt audio clip (any format)")
    ap.add_argument("--out", default="continuation.wav", help="output wav path")
    ap.add_argument("--seconds", type=float, default=8.0, help="seconds of audio to generate")
    ap.add_argument("--prompt-seconds", type=float, default=None,
                    help="trim the prompt to its last N seconds before continuing")
    ap.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=250)
    ap.add_argument("--codec", default=None, help="override codec name (default: from checkpoint)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    print(f"Checkpoint config: {cfg}")

    codec = load_codec(args.codec or cfg["codec"], device=device, n_q=cfg["n_q"])
    model = MusicMamba(
        n_q=cfg["n_q"], codebook_size=cfg["codebook_size"],
        d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        d_state=cfg["d_state"], expand=cfg["expand"], use_pooling=cfg["use_pooling"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    wav, sr = load_audio(args.prompt)
    prompt_codes = codec.encode(wav, sr)[0]                 # [n_q, T_prompt]
    if args.prompt_seconds:
        keep = int(args.prompt_seconds * codec.frame_rate)
        prompt_codes = prompt_codes[:, -keep:]
    n_new = int(args.seconds * codec.frame_rate)
    print(f"Prompt frames: {prompt_codes.size(-1)}  generating {n_new} new frames "
          f"(~{args.seconds}s at {codec.frame_rate}Hz)")

    out_codes = model.continue_from_clip(
        prompt_codes, n_new, temperature=args.temperature, top_k=args.top_k)
    audio = codec.decode(out_codes.unsqueeze(0))[0]         # [samples]

    try:
        import torchaudio
        torchaudio.save(args.out, audio.unsqueeze(0).cpu(), codec.sample_rate)
    except Exception:
        import soundfile as sf
        sf.write(args.out, audio.cpu().numpy(), codec.sample_rate)
    print(f"Wrote {args.out} ({audio.numel() / codec.sample_rate:.1f}s @ {codec.sample_rate}Hz)")


if __name__ == "__main__":
    main()
