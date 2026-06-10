"""
Neural-codec wrapper: the audio <-> discrete-token bridge for MusicMamba.

This is the representation upgrade over SaShiMi's 8-bit mu-law @ 16 kHz mono. A
neural codec compresses full-band audio into a handful of parallel streams of
discrete tokens (codebooks) at a low frame rate, preserving detail (drums,
vocals, multiple instruments) that mu-law throws away, while making sequences
~100-200x shorter so the model can see many seconds of context.

Two codecs sit behind one interface (pick with ``load_codec``):

  - ``"encodec32"`` — EnCodec 32 kHz (MusicGen's codec): 4 codebooks @ ~50 Hz,
    1024 tokens each. The default: fewest tokens to model, fastest to train.
    Loaded via HuggingFace ``transformers.EncodecModel``.
  - ``"dac44"`` — Descript Audio Codec 44.1 kHz: up to 9 codebooks @ ~86 Hz.
    Higher fidelity for complex genres; ``n_q`` is configurable so you can model
    fewer codebooks on a weak GPU (quality/compute knob). Loaded via the
    ``dac`` / ``descript-audio-codec`` package.

Interface (all token tensors are int ``[B, n_q, T]``)::

    codec = load_codec("encodec32")
    wav, sr = load_audio("clip.mp3")          # -> float [C, N], sample rate
    codes = codec.encode(wav, sr)             # -> [1, n_q, T]
    recon = codec.decode(codes)               # -> float [1, samples] at codec.sample_rate

The heavy dependencies (``transformers``, ``dac``, ``torchaudio`` backends) are
imported lazily inside the loaders, so importing this module on a minimal box
never fails — only actually *loading* a codec requires them. That keeps the
core model and its unit tests dependency-free.
"""
import torch


# --------------------------------------------------------------------------
# Audio I/O helpers
# --------------------------------------------------------------------------
def load_audio(path):
    """Load an audio file to float waveform.

    Returns ``(wav, sr)`` where ``wav`` is float32 ``[channels, num_samples]`` in
    [-1, 1] and ``sr`` is the file's sample rate. Tries ``torchaudio`` first
    (handles wav/mp3/flac/ogg via ffmpeg/soundfile backends), then ``soundfile``.
    """
    try:
        import torchaudio
        wav, sr = torchaudio.load(path)
        return wav.float(), sr
    except Exception:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=True)  # [N, C]
        return torch.from_numpy(data).t().contiguous(), sr


def resample(wav, sr, target_sr):
    """Resample ``wav`` ``[C, N]`` from ``sr`` to ``target_sr`` (no-op if equal)."""
    if sr == target_sr:
        return wav
    import torchaudio
    return torchaudio.functional.resample(wav, sr, target_sr)


def downmix_mono(wav):
    """Average channels to mono. ``wav`` ``[C, N]`` -> ``[1, N]``."""
    if wav.dim() == 1:
        return wav.unsqueeze(0)
    if wav.size(0) == 1:
        return wav
    return wav.mean(dim=0, keepdim=True)


# --------------------------------------------------------------------------
# Codec wrapper
# --------------------------------------------------------------------------
class Codec:
    """Common interface over a neural audio codec.

    Subclasses set ``model``, ``sample_rate``, ``n_q``, ``codebook_size``,
    ``frame_rate`` and implement ``_encode``/``_decode`` on mono, codec-rate
    audio. ``encode``/``decode`` here handle resampling, downmixing and device.
    """
    name = "codec"

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sample_rate = None
        self.n_q = None
        self.codebook_size = None
        self.frame_rate = None

    def to(self, device):
        self.device = device
        self.model.to(device)
        return self

    @torch.no_grad()
    def encode(self, wav, sr):
        """Encode waveform ``[C, N]`` (or ``[N]``) at ``sr`` to codes ``[1, n_q, T]``."""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = downmix_mono(resample(wav, sr, self.sample_rate))
        wav = wav.to(self.device)
        return self._encode(wav).cpu()

    @torch.no_grad()
    def decode(self, codes):
        """Decode codes ``[B, n_q, T]`` to waveform ``[B, num_samples]`` at ``sample_rate``."""
        codes = codes.to(self.device)
        if codes.dim() == 2:
            codes = codes.unsqueeze(0)
        return self._decode(codes).cpu()

    # Subclasses implement these on mono, codec-rate audio / codes on device.
    def _encode(self, wav):
        raise NotImplementedError

    def _decode(self, codes):
        raise NotImplementedError


class EncodecCodec(Codec):
    """EnCodec 32 kHz via HuggingFace ``transformers`` (MusicGen's music codec)."""
    name = "encodec32"

    def __init__(self, model_id="facebook/encodec_32khz", device=None, n_q=None):
        super().__init__(device)
        from transformers import EncodecModel
        self.model = EncodecModel.from_pretrained(model_id).to(self.device).eval()
        cfg = self.model.config
        self.sample_rate = cfg.sampling_rate                 # 32000
        self.frame_rate = int(cfg.frame_rate)                # ~50
        self.codebook_size = cfg.codebook_size               # 1024
        # EnCodec exposes bandwidth->n_q via config; default to all codebooks.
        self.n_q = n_q or cfg.num_quantizers if hasattr(cfg, "num_quantizers") else (n_q or 4)
        self.bandwidth = cfg.target_bandwidths[-1] if not n_q else None

    def _encode(self, wav):
        out = self.model.encode(wav.unsqueeze(0), bandwidth=self.bandwidth)
        codes = out.audio_codes[0]                           # [1, n_q, T]
        return codes[:, :self.n_q, :]

    def _decode(self, codes):
        audio = self.model.decode(codes.unsqueeze(0), [None])[0]  # [B, 1, samples]
        return audio.squeeze(1)


class DACCodec(Codec):
    """Descript Audio Codec 44.1 kHz via the ``dac`` package (high fidelity)."""
    name = "dac44"

    def __init__(self, device=None, n_q=None):
        super().__init__(device)
        import dac
        model_path = dac.utils.download(model_type="44khz")
        self.model = dac.DAC.load(model_path).to(self.device).eval()
        self.sample_rate = self.model.sample_rate           # 44100
        self.codebook_size = self.model.codebook_size       # 1024
        self.n_q = n_q or self.model.n_codebooks            # up to 9
        # DAC hop length -> frame rate.
        self.frame_rate = int(round(self.sample_rate / self.model.hop_length))

    def _encode(self, wav):
        x = self.model.preprocess(wav.unsqueeze(0), self.sample_rate)
        _, codes, _, _, _ = self.model.encode(x)            # codes [B, n_codebooks, T]
        return codes[0:1, :self.n_q, :]

    def _decode(self, codes):
        # Pad missing fine codebooks with zeros if a reduced n_q was modeled.
        if codes.size(1) < self.model.n_codebooks:
            pad = codes.new_zeros(
                codes.size(0), self.model.n_codebooks - codes.size(1), codes.size(2))
            codes = torch.cat([codes, pad], dim=1)
        z, _, _ = self.model.quantizer.from_codes(codes)
        return self.model.decode(z).squeeze(1)


def load_codec(name="encodec32", device=None, n_q=None):
    """Load a codec by name: ``"encodec32"`` (default) or ``"dac44"``.

    ``n_q`` optionally caps the number of codebooks modeled (DAC, and EnCodec via
    bandwidth) — fewer codebooks = cheaper to model/decode at some fidelity cost.
    """
    name = name.lower()
    if name in ("encodec32", "encodec", "encodec_32khz"):
        return EncodecCodec(device=device, n_q=n_q)
    if name in ("dac44", "dac", "dac_44khz"):
        return DACCodec(device=device, n_q=n_q)
    raise ValueError(f"unknown codec '{name}'; expected 'encodec32' or 'dac44'")
