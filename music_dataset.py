"""
Dataset over cached neural-codec tokens for MusicMamba training.

``prepare_dataset.py`` encodes a folder of audio clips once and caches each clip
as a raw (un-delayed) code tensor ``[n_q, T]`` plus a ``meta.json`` describing the
codec. This dataset reads those caches, cuts them into fixed-length windows,
applies the MusicGen delay pattern, and returns next-token ``(x, y)`` pairs — the
exact analogue of ``YoutubeMixTransform`` in ``wav_dataset.py:114`` (which does
``x = audio[:-1]; y = audio[1:]`` on mu-law samples), but over delayed codec
frames instead of raw samples.

Each item:
    x: int ``[n_q, W + n_q - 2]``  (delayed window, last frame dropped)
    y: int ``[n_q, W + n_q - 2]``  (delayed window, first frame dropped)
where ``W`` is ``window_frames``. PAD frames from the delay corners carry
``pad_id`` and are ignored by the loss (``MusicMamba.loss``).
"""
import os
import json
import glob
import torch
from torch.utils.data import Dataset

from delay import apply_delay_pattern, pad_id_for


def load_meta(cache_dir):
    """Read the ``meta.json`` written by ``prepare_dataset.py``."""
    with open(os.path.join(cache_dir, "meta.json")) as f:
        return json.load(f)


class CodecMusicDataset(Dataset):
    """Windowed view over cached codec-token tensors.

    Arguments:
    - cache_dir: directory of ``*.pt`` code tensors + ``meta.json`` (from
      ``prepare_dataset.py``).
    - window_frames: number of codec frames per training window (e.g. 500 frames
      ~= 10 s at EnCodec's ~50 Hz).
    - hop_frames: stride between consecutive windows. Defaults to ``window_frames``
      (non-overlapping). Use a smaller hop for more (overlapping) windows.
    - device: optional device to move tensors to.
    """

    def __init__(self, cache_dir, window_frames, hop_frames=None, device=None):
        self.cache_dir = cache_dir
        self.window_frames = window_frames
        self.hop_frames = hop_frames or window_frames
        self.device = device

        self.meta = load_meta(cache_dir)
        self.n_q = self.meta["n_q"]
        self.codebook_size = self.meta["codebook_size"]
        self.pad_id = pad_id_for(self.codebook_size)

        self.paths = sorted(glob.glob(os.path.join(cache_dir, "*.pt")))
        if not self.paths:
            raise ValueError(f"no cached code tensors (*.pt) in {cache_dir}")

        # Precompute (path_index, start_frame) for every window.
        self.index = []
        for pi, path in enumerate(self.paths):
            T = torch.load(path, map_location="cpu").shape[-1]
            start = 0
            while start + window_frames <= T:
                self.index.append((pi, start))
                start += self.hop_frames
        if not self.index:
            raise ValueError(
                f"no clip in {cache_dir} is at least window_frames={window_frames} long"
            )

        self._cache = {}  # lazily hold loaded tensors

    def __len__(self):
        return len(self.index)

    def _get_codes(self, pi):
        if pi not in self._cache:
            self._cache[pi] = torch.load(self.paths[pi], map_location="cpu").long()
        return self._cache[pi]

    def __getitem__(self, idx):
        pi, start = self.index[idx]
        codes = self._get_codes(pi)                       # [n_q, T]
        window = codes[:, start:start + self.window_frames]      # [n_q, W]
        delayed = apply_delay_pattern(window.unsqueeze(0), self.pad_id)[0]  # [n_q, W+n_q-1]
        x = delayed[:, :-1]
        y = delayed[:, 1:]
        if self.device is not None:
            x, y = x.to(self.device), y.to(self.device)
        return x, y
