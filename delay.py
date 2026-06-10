"""
MusicGen-style *delay pattern* for modeling multiple codec codebooks with a
single autoregressive model.

A neural codec encodes audio into ``n_q`` parallel streams of discrete tokens
(codebooks), shape ``[B, n_q, T]``. Codebook 0 is the coarsest (most important
for intelligibility), and each subsequent codebook refines it. We want a single
sequence model to predict all ``n_q`` codebooks per frame.

The naive options are bad:
  - *Flattening* the codebooks into one stream multiplies the sequence length by
    ``n_q`` (4x-9x longer), which is exactly the cost we moved to codec tokens to
    avoid.
  - Predicting all codebooks of frame ``t`` *simultaneously* from frame ``t-1``
    ignores the strong dependency of fine codebooks on coarse ones within the
    same frame.

The delay pattern (Kreuk et al. / MusicGen, 2023) is the cheap middle ground:
shift codebook ``k`` to the right by ``k`` frames. Then a single "column" of the
delayed tensor at time ``t`` contains codebook 0 of frame ``t``, codebook 1 of
frame ``t-1``, ... codebook ``k`` of frame ``t-k``. Predicting that column lets
finer codebooks condition on already-known coarser ones, while the sequence
length only grows by ``n_q - 1`` frames total.

Layout (n_q = 3, T = 4, '.' = PAD_ID), delayed length ``T + n_q - 1 = 6``::

    cb0:  a0 a1 a2 a3 .  .
    cb1:  .  b0 b1 b2 b3 .
    cb2:  .  .  c0 c1 c2 c3

These are pure tensor ops with no learned parameters, and
``revert_delay_pattern(apply_delay_pattern(codes)) == codes`` exactly. See
``test_music.py`` for the round-trip test.
"""
import torch

# Sentinel token id used to pad the triangular corners introduced by the delay.
# The model reserves one extra embedding row / logit per codebook for it, and the
# loss ignores it (``ignore_index=PAD_ID``). Set as ``codebook_size`` by the
# caller; the helper below derives it the same way.
def pad_id_for(codebook_size: int) -> int:
    """The PAD token id for a codec with ``codebook_size`` real tokens.

    Real tokens occupy ``0 .. codebook_size - 1``; PAD is the next id, so each
    head/embedding must be sized ``codebook_size + 1``.
    """
    return codebook_size


def delayed_length(num_frames: int, n_q: int) -> int:
    """Length of the delayed sequence for ``num_frames`` frames and ``n_q`` codebooks."""
    return num_frames + n_q - 1


def apply_delay_pattern(codes: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Apply the MusicGen delay pattern.

    Arguments:
    - codes: int tensor ``[B, n_q, T]`` of codebook tokens.
    - pad_id: token id used to fill the triangular corners.

    Returns:
    - delayed: int tensor ``[B, n_q, T + n_q - 1]`` where codebook ``k`` is
      shifted right by ``k`` frames and the corners are ``pad_id``.
    """
    if codes.dim() != 3:
        raise ValueError(f"expected codes of shape [B, n_q, T], got {tuple(codes.shape)}")
    B, n_q, T = codes.shape
    L = delayed_length(T, n_q)
    delayed = codes.new_full((B, n_q, L), pad_id)
    for k in range(n_q):
        delayed[:, k, k:k + T] = codes[:, k, :]
    return delayed


def revert_delay_pattern(delayed: torch.Tensor, n_q: int = None) -> torch.Tensor:
    """Invert :func:`apply_delay_pattern`.

    Arguments:
    - delayed: int tensor ``[B, n_q, L]`` produced by ``apply_delay_pattern`` (or
      sampled autoregressively in the delayed domain).
    - n_q: number of codebooks; defaults to ``delayed.size(1)``.

    Returns:
    - codes: int tensor ``[B, n_q, T]`` with ``T = L - (n_q - 1)``, undoing the
      per-codebook shift. The padded corners are dropped, so this is the exact
      left inverse of ``apply_delay_pattern``.
    """
    if delayed.dim() != 3:
        raise ValueError(f"expected delayed of shape [B, n_q, L], got {tuple(delayed.shape)}")
    B, nq, L = delayed.shape
    if n_q is None:
        n_q = nq
    T = L - (n_q - 1)
    if T <= 0:
        raise ValueError(f"delayed length {L} too short for n_q={n_q}")
    codes = delayed.new_empty((B, n_q, T))
    for k in range(n_q):
        codes[:, k, :] = delayed[:, k, k:k + T]
    return codes
