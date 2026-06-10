"""
MusicMamba — an autoregressive Mamba model over neural-codec tokens.

This is the SaShiMi successor described in the plan. Where SaShiMi predicts the
next 8-bit mu-law *sample* of 16 kHz mono audio, MusicMamba predicts the next
*frame* of codec tokens, where each frame is ``n_q`` codebook ids from a neural
codec (EnCodec 32 kHz by default, DAC 44.1 kHz optionally). Because codec frames
run at ~50-86 Hz instead of 16 kHz, a 10 s clip is < 1 k frames instead of 160 k
samples — short enough to model many seconds of musical context on one GPU.

Data flow (training)::

    codes [B, n_q, L]  (already delay-patterned and cached by prepare_dataset.py)
        -> per-codebook Embedding, summed                -> [B, L, d_model]
        -> N x ResidualMambaBlock (content-aware mixing)  -> [B, L, d_model]
        -> n_q linear heads                               -> logits [B, n_q, L, V]

Each codebook has its own embedding table and output head; the per-frame
embeddings are *summed* (not concatenated) so the sequence width stays ``d_model``
regardless of ``n_q``. Vocab size ``V = codebook_size + 1`` — the extra row is the
delay-pattern PAD token (``delay.pad_id_for``), which the loss ignores.

Generation continues a prompt clip in the *delayed* token domain (see ``delay.py``)
using the O(1)-per-step recurrence ``ResidualMambaBlock.step``.
"""
import torch
from torch import nn
import torch.nn.functional as F

from mamba_block import ResidualMambaBlock
from delay import apply_delay_pattern, revert_delay_pattern, pad_id_for


def _sample_logits(logits, temperature=1.0, top_k=0):
    """Sample token ids from ``logits`` ``[..., V]``. Returns ids ``[...]``.

    ``temperature == 0`` is greedy (argmax). ``top_k > 0`` restricts sampling to
    the ``top_k`` most likely tokens.
    """
    if temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth = logits.topk(k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    flat = probs.reshape(-1, probs.size(-1))
    ids = torch.multinomial(flat, num_samples=1).reshape(probs.shape[:-1])
    return ids


class MusicMamba(nn.Module):
    """Autoregressive Mamba over multi-codebook codec tokens.

    Arguments:
    - n_q: number of codec codebooks.
    - codebook_size: real tokens per codebook (PAD id is ``codebook_size``).
    - d_model: backbone width.
    - n_layers: number of ``ResidualMambaBlock``s.
    - d_state, d_conv, expand: Mamba mixer hyperparameters.
    - use_pooling: EXPERIMENTAL, off by default. Wraps the stack in SaShiMi's
      ``CausalPooledResidual`` (``sashimi.py:175``) for a multi-scale bias. Only
      supported for the training/forward path; ``continue_from_clip`` requires
      ``use_pooling=False`` (the pooled recurrence is left as future work).
    """

    def __init__(self, n_q, codebook_size, d_model=256, n_layers=8,
                 d_state=16, d_conv=4, expand=2, use_pooling=False):
        super().__init__()
        self.n_q = n_q
        self.codebook_size = codebook_size
        self.pad_id = pad_id_for(codebook_size)
        self.vocab_size = codebook_size + 1
        self.d_model = d_model
        self.use_pooling = use_pooling

        # One embedding table and one output head per codebook.
        self.embeds = nn.ModuleList(
            nn.Embedding(self.vocab_size, d_model) for _ in range(n_q)
        )
        self.heads = nn.ModuleList(
            nn.Linear(d_model, self.vocab_size) for _ in range(n_q)
        )

        self.blocks = nn.ModuleList(
            ResidualMambaBlock(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_layers)
        )

        self._pooled = None
        if use_pooling:
            # Lazy import keeps the core dependency-free unless pooling is used.
            from sashimi import CausalPooledResidual
            self._pooled = CausalPooledResidual(
                layers=list(self.blocks), signal_dim=d_model,
            )

        self.norm_out = nn.LayerNorm(d_model)

    # ---- shared embedding ------------------------------------------------
    def embed(self, codes):
        """Sum per-codebook embeddings. ``codes`` ``[B, n_q, L]`` -> ``[B, L, d_model]``."""
        h = 0
        for k in range(self.n_q):
            h = h + self.embeds[k](codes[:, k, :])
        return h

    # ---- training / parallel forward ------------------------------------
    def forward(self, codes):
        """``codes`` ``[B, n_q, L]`` (delay-patterned) -> logits ``[B, n_q, L, V]``."""
        h = self.embed(codes)                                  # [B, L, d_model]
        if self.use_pooling:
            h = self._pooled(h)
        else:
            for block in self.blocks:
                h = block(h)
        h = self.norm_out(h)
        logits = torch.stack([head(h) for head in self.heads], dim=1)  # [B,n_q,L,V]
        return logits

    def loss(self, logits, target):
        """Mean cross-entropy over codebooks, ignoring PAD. Returns NLL in nats.

        ``logits`` ``[B, n_q, L, V]``; ``target`` ``[B, n_q, L]`` (int).
        """
        B, n_q, L, V = logits.shape
        return F.cross_entropy(
            logits.reshape(-1, V), target.reshape(-1),
            ignore_index=self.pad_id,
        )

    # ---- autoregressive generation --------------------------------------
    def allocate_state(self, batch_size, device, dtype=torch.float32):
        return [b.allocate_state(batch_size, device, dtype) for b in self.blocks]

    def step(self, tokens, states):
        """One delayed-column update.

        ``tokens`` ``[B, n_q]`` (the current column's ids) -> per-codebook logits
        ``[B, n_q, V]`` for the *next* column, plus updated ``states``.
        """
        h = 0
        for k in range(self.n_q):
            h = h + self.embeds[k](tokens[:, k])               # [B, d_model]
        new_states = []
        for block, st in zip(self.blocks, states):
            h, st = block.step(h, st)
            new_states.append(st)
        h = self.norm_out(h)
        logits = torch.stack([head(h) for head in self.heads], dim=1)  # [B,n_q,V]
        return logits, new_states

    @torch.no_grad()
    def continue_from_clip(self, prompt_codes, n_new_frames,
                           temperature=1.0, top_k=250):
        """Continue a prompt clip by ``n_new_frames`` codec frames.

        Arguments:
        - prompt_codes: int tensor ``[n_q, T_prompt]`` of codec ids (no delay,
          no batch dim) — i.e. exactly what ``codec.encode`` returns, squeezed.
        - n_new_frames: number of new frames to generate.
        - temperature, top_k: sampling controls (``temperature=0`` -> greedy).

        Returns int tensor ``[n_q, T_prompt + n_new_frames]`` of codec ids,
        ready for ``codec.decode``. Generation runs in the delayed domain and the
        prompt frames are teacher-forced, so the prompt is reproduced exactly.
        """
        if self.use_pooling:
            raise NotImplementedError(
                "continue_from_clip requires use_pooling=False; the pooled "
                "recurrence is not implemented (see class docstring)."
            )
        device = next(self.parameters()).device
        prompt_codes = prompt_codes.to(device).long()
        n_q, T_prompt = prompt_codes.shape
        assert n_q == self.n_q, f"prompt has {n_q} codebooks, model expects {self.n_q}"
        total = T_prompt + n_new_frames
        L_full = total + self.n_q - 1
        pad = self.pad_id

        # Delayed buffer: column t, codebook k holds real frame (t - k).
        seq = prompt_codes.new_full((1, self.n_q, L_full), pad)
        for k in range(self.n_q):
            seq[0, k, k:k + T_prompt] = prompt_codes[k]

        states = self.allocate_state(1, device)
        self.eval()
        for t in range(L_full - 1):
            logits, states = self.step(seq[:, :, t], states)   # predict column t+1
            sampled = _sample_logits(logits, temperature, top_k)  # [1, n_q]
            for k in range(self.n_q):
                rf = (t + 1) - k                                # real frame index
                if 0 <= rf < T_prompt:
                    continue                                    # known: teacher-forced
                if T_prompt <= rf < total:
                    seq[0, k, t + 1] = sampled[0, k]            # newly generated
                # else: out-of-range corner stays PAD

        codes = revert_delay_pattern(seq, self.n_q)[0]          # [n_q, total]
        return codes
