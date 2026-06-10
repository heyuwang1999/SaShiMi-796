"""
Mamba (selective state-space, "S6") block — the content-aware replacement for
SaShiMi's linear-time-invariant ``S4Block`` (see ``sashimi.py:8``).

The structural intent mirrors ``S4Block``: a residual sub-block that mixes over
time, followed by a residual position-wise MLP. The only change is the time
mixer: instead of S4 (whose dynamics are fixed regardless of input), Mamba makes
its ``B``, ``C`` and step size ``delta`` *functions of the input*, so the model
can choose what to remember and what to ignore based on what it is hearing —
which is what lets it track harmony/rhythm across complex, multi-instrument
audio that S4 cannot.

CPU / CUDA story
----------------
The fast official kernels (``mamba-ssm`` + ``causal-conv1d``) are CUDA-only. This
module is written so the *math and parameters are identical* whether or not those
kernels are present:

  - The selective scan is implemented in pure PyTorch (an O(L) time loop) and is
    used as the default.
  - When ``mamba-ssm`` is importable, ``selective_scan_fn`` is used instead for a
    large speedup on GPU — same weights, same result.

This means a model trained on Colab with the CUDA kernel loads and runs (slowly)
on this CPU-only box, and unit tests need nothing but ``torch``.

``SelectiveSSM.step`` implements the O(1)-per-step recurrence used for
autoregressive generation, analogous to ``get_recurrent_runner`` in the S4 code.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

try:  # Optional CUDA fast path. Pure-torch fallback below is the default.
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _selective_scan_fn
    _HAS_MAMBA = True
except Exception:  # ImportError on CPU boxes, or CUDA/runtime errors.
    _selective_scan_fn = None
    _HAS_MAMBA = False


def _selective_scan_ref(u, delta, A, B, C, D, z):
    """Pure-PyTorch selective scan, matching ``mamba_ssm``'s reference semantics.

    Shapes: u, delta, z = ``[b, d, L]``; A = ``[d, n]``; B, C = ``[b, n, L]``;
    D = ``[d]``. ``delta`` is assumed already softplus-positive. Returns ``[b, d, L]``.
    """
    b, d, L = u.shape
    n = A.shape[1]
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))      # [b,d,L,n]
    deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)        # [b,d,L,n]
    h = u.new_zeros(b, d, n)
    ys = []
    for i in range(L):
        h = deltaA[:, :, i] * h + deltaB_u[:, :, i]
        ys.append(torch.einsum("bdn,bn->bd", h, C[:, :, i]))
    y = torch.stack(ys, dim=2)                                      # [b,d,L]
    y = y + u * D[None, :, None]
    y = y * F.silu(z)
    return y


class SelectiveSSM(nn.Module):
    """A single Mamba selective-SSM mixer (input-dependent SSM + gated output).

    Parameterization follows the reference Mamba block so that the optional
    ``mamba-ssm`` kernel and the pure-torch fallback share identical weights.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto"):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        # dt_proj keeps its bias (folded directly into delta, then softplus'd).
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # A is kept in log space and constrained negative via -exp; S4-style init.
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _ssm_params(self, x_conv):
        """Project conv output -> (delta, B, C). ``x_conv`` is ``[b, d_inner, L]``."""
        xt = x_conv.transpose(1, 2)                                # [b,L,d_inner]
        dbl = self.x_proj(xt)                                      # [b,L,dt_rank+2n]
        dt, B, C = torch.split(dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt)).transpose(1, 2)       # [b,d_inner,L]
        B = B.transpose(1, 2)                                      # [b,n,L]
        C = C.transpose(1, 2)                                      # [b,n,L]
        return delta, B, C

    def forward(self, x):
        """``x``: ``[b, L, d_model]`` -> ``[b, L, d_model]`` (causal)."""
        b, L, _ = x.shape
        xz = self.in_proj(x).transpose(1, 2)                       # [b,2*d_inner,L]
        xin, z = xz.chunk(2, dim=1)                                # each [b,d_inner,L]

        x_conv = self.conv1d(xin)[..., :L]                         # causal trim
        x_conv = F.silu(x_conv)

        A = -torch.exp(self.A_log.float())                         # [d_inner,n]
        delta, B, C = self._ssm_params(x_conv)

        if _HAS_MAMBA and x.is_cuda:
            # Fast path: dt bias already folded in, so pass delta_bias=None and
            # disable the kernel's softplus (we applied it above).
            y = _selective_scan_fn(
                x_conv, delta, A, B, C, self.D.float(), z=z,
                delta_bias=None, delta_softplus=False,
            )
        else:
            y = _selective_scan_ref(x_conv, delta, A, B, C, self.D.float(), z)

        y = y.transpose(1, 2)                                      # [b,L,d_inner]
        return self.out_proj(y)

    def allocate_state(self, batch_size, device, dtype=torch.float32):
        """Create zeroed (conv_state, ssm_state) for autoregressive ``step``."""
        conv_state = torch.zeros(batch_size, self.d_inner, self.d_conv, device=device, dtype=dtype)
        ssm_state = torch.zeros(batch_size, self.d_inner, self.d_state, device=device, dtype=dtype)
        return conv_state, ssm_state

    def step(self, x_t, conv_state, ssm_state):
        """Advance one timestep. ``x_t``: ``[b, d_model]``.

        Returns ``(y_t [b, d_model], conv_state, ssm_state)``. Equivalent to the
        last column of ``forward`` over the same prefix (see the round-trip test).
        """
        xz = self.in_proj(x_t)                                     # [b,2*d_inner]
        xin, z = xz.chunk(2, dim=-1)                               # each [b,d_inner]

        # Roll the depthwise-conv window and apply it to the newest sample.
        conv_state = torch.roll(conv_state, shifts=-1, dims=-1)
        conv_state[:, :, -1] = xin
        w = self.conv1d.weight.squeeze(1)                          # [d_inner,d_conv]
        x_conv = torch.sum(conv_state * w, dim=-1) + self.conv1d.bias
        x_conv = F.silu(x_conv)                                    # [b,d_inner]

        A = -torch.exp(self.A_log.float())                         # [d_inner,n]
        dbl = self.x_proj(x_conv)
        dt, B, C = torch.split(dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))                       # [b,d_inner]

        dA = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0))       # [b,d_inner,n]
        dB_u = delta.unsqueeze(-1) * B.unsqueeze(1) * x_conv.unsqueeze(-1)  # [b,d_inner,n]
        ssm_state = dA * ssm_state + dB_u
        y = torch.einsum("bdn,bn->bd", ssm_state, C)              # [b,d_inner]
        y = y + x_conv * self.D
        y = y * F.silu(z)
        return self.out_proj(y), conv_state, ssm_state


class ResidualMambaBlock(nn.Module):
    """One backbone block: ``LN -> Mamba -> +x`` then ``LN -> MLP(GELU) -> +x``.

    Mirrors the two-residual structure of ``S4Block`` (``sashimi.py:8``).
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, mlp_ratio=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mixer = SelectiveSSM(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model * mlp_ratio, d_model),
        )

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    def allocate_state(self, batch_size, device, dtype=torch.float32):
        return self.mixer.allocate_state(batch_size, device, dtype)

    def step(self, x_t, state):
        """Single-timestep update for generation. ``state`` = (conv_state, ssm_state)."""
        conv_state, ssm_state = state
        y, conv_state, ssm_state = self.mixer.step(self.norm1(x_t), conv_state, ssm_state)
        x_t = x_t + y
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, (conv_state, ssm_state)
