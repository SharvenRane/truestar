"""Number formats for the error budget: exact emulation in float64 of what each format stores.

``quantize(x, fmt)`` returns, as float64, the values a kernel in ``fmt`` would read for ``x``:

* ``fp32``, ``bf16``, ``fp16``: one rounding to the dtype (nearest even).
* ``fp8``: OCP E4M3 (max 448) with one float32 scale per tensor, ``amax / 448``.
* ``fp4``: E2M1 elements (values 0, 0.5, 1, 1.5, 2, 3, 4, 6) in blocks of 16 along the last dim,
  each block with an E4M3 scale, and one float32 scale per tensor (the two level NVFP4 layout).
  Elements round to the nearest grid value, ties to the even code.

``unit_roundoff(fmt)`` is the relative rounding of one element inside its range (half the spacing
at 1): fp32 2^-24, bf16 2^-8, fp16 2^-11, fp8 2^-4, fp4 2^-2.
"""

from __future__ import annotations

import torch

F64 = torch.float64
FORMATS = ("fp32", "bf16", "fp16", "fp8", "fp4")
E4M3_MAX = 448.0
E2M1_MAX = 6.0
FP4_BLOCK = 16
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=F64)
_DT = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
UNIT_ROUNDOFF = {"fp64": 2.0 ** -53, "fp32": 2.0 ** -24, "bf16": 2.0 ** -8, "fp16": 2.0 ** -11,
                 "fp8": 2.0 ** -4, "fp4": 2.0 ** -2}
# bits per stored element, scales included (fp4: 4 + 8 / 16)
BITS = {"fp64": 64.0, "fp32": 32.0, "bf16": 16.0, "fp16": 16.0, "fp8": 8.0, "fp4": 4.5}


def unit_roundoff(fmt: str) -> float:
    """Relative rounding of one element of ``fmt`` inside its range.

    Args:
        fmt: one of ``fp64``, ``fp32``, ``bf16``, ``fp16``, ``fp8``, ``fp4`` (KeyError otherwise).
    """
    return UNIT_ROUNDOFF[fmt]


def _e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float32).to(torch.float8_e4m3fn).to(F64)


def _e2m1(x: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 value of each element (|x| <= 6 assumed), ties to the even code."""
    a = x.abs().clamp(max=E2M1_MAX)
    grid = _E2M1.to(x.device)
    d = (a[..., None] - grid).abs()
    best = d.min(dim=-1, keepdim=True).values
    # among equally near values take the even code (index), the IEEE style tie rule
    tie = d <= best
    codes = torch.arange(8, device=x.device)
    pick = torch.where(tie, (codes % 2) * 8 + codes, torch.full_like(codes, 100)).argmin(dim=-1)
    return grid[pick] * torch.sign(x)


def quantize(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """The values ``fmt`` stores for ``x``, as float64 (see the module docstring).

    Scales come from the finite values; NaN and inf pass through unchanged. An all zero tensor is
    returned as a float64 copy.

    Args:
        x: tensor to quantize, any floating dtype.
        fmt: ``fp64``, ``fp32``, ``bf16``, ``fp16``, ``fp8`` or ``fp4`` (ValueError otherwise).

    Returns:
        float64 tensor of the shape of ``x``.
    """
    x = x.to(F64)
    if fmt == "fp64":
        return x
    if fmt in _DT:
        return x.to(_DT[fmt]).to(F64)
    fin = torch.isfinite(x)
    amax = float(x[fin].abs().max()) if bool(fin.any()) else 0.0
    if amax == 0.0:
        return x.clone()
    if not bool(fin.all()):
        # scale from the finite values; NaN and inf stay NaN and inf (never a silent float64 pass)
        q = quantize(torch.where(fin, x, torch.zeros_like(x)), fmt)
        return torch.where(fin, q, x)
    if fmt == "fp8":
        s = torch.tensor(amax / E4M3_MAX, dtype=torch.float32).to(F64)
        return _e4m3(x / s) * s
    if fmt == "fp4":
        g = torch.tensor(amax / (E4M3_MAX * E2M1_MAX), dtype=torch.float32).to(F64)
        last = x.shape[-1] if x.dim() else 1
        flat = x.reshape(-1, last)
        pad = (-last) % FP4_BLOCK
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        blocks = flat.reshape(flat.shape[0], -1, FP4_BLOCK)
        bmax = blocks.abs().amax(dim=-1, keepdim=True)
        sb = _e4m3(bmax / (E2M1_MAX * g))
        sb = torch.where(sb > 0, sb, torch.ones_like(sb))
        q = _e2m1(blocks / (sb * g)) * sb * g
        q = q.reshape(flat.shape[0], -1)[:, :last]
        return q.reshape(x.shape)
    raise ValueError(f"[TS023] errbudget: unknown format {fmt!r}; known: {', '.join(FORMATS)}")
