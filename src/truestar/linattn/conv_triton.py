"""The CUDA kernel of ``causal_conv_state`` (conv_state.py): Triton, written for Truestar.

One program per (block of channels, block of steps, batch row). Each output element reads its K
inputs from the state or from x (the window ``z[width - (K - 1) + t + j]`` of ``z = [s0 | x]``),
multiplies and adds them in tap order 0 .. K - 1 in float32 (float64 for float64 inputs), adds the
bias, applies SiLU and stores. The programs of step block 0 also write the new state, the last
``width`` entries of z. No value is summed across programs, so the result of an element depends on
its own inputs only: bitwise the same run to run, at every batch size and every launch grid.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:  # Triton is optional for the rest of Truestar
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised only without Triton
    triton = None
    tl = None


def available() -> bool:
    """True when Triton is installed and a CUDA GPU is visible."""
    return triton is not None and torch.cuda.is_available()


if triton is not None:
    @triton.jit
    def _conv_state_kernel(X, S0, Wt, Bias, Y, SN, C, T, WIDTH,
                           sxb, sxc, sxt, ssb, ssc, sst, swc, swk, syb, syc, syt, snb, snc, snt,
                           K: tl.constexpr, HAS_S0: tl.constexpr, HAS_BIAS: tl.constexpr, SILU: tl.constexpr,
                           F64: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_W: tl.constexpr):
        pc = tl.program_id(0)
        pt = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        c = pc * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c < C
        c64 = c.to(tl.int64)
        t = pt * BLOCK_T + tl.arange(0, BLOCK_T)
        tm = t < T
        if F64:
            acc = tl.zeros((BLOCK_C, BLOCK_T), dtype=tl.float64)
        else:
            acc = tl.zeros((BLOCK_C, BLOCK_T), dtype=tl.float32)
        for j in tl.static_range(K):
            p = t + (j - (K - 1))                 # the input's step in x; below 0 it is in the state
            wj = tl.load(Wt + c64 * swc + j * swk, mask=cm, other=0.0).to(acc.dtype)
            inx = p >= 0
            xv = tl.load(X + b * sxb + c64[:, None] * sxc + p.to(tl.int64)[None, :] * sxt,
                         mask=cm[:, None] & (tm & inx)[None, :], other=0.0).to(acc.dtype)
            if HAS_S0:
                sp = WIDTH + p
                sv = tl.load(S0 + b * ssb + c64[:, None] * ssc + sp.to(tl.int64)[None, :] * sst,
                             mask=cm[:, None] & (tm & (p < 0) & (sp >= 0))[None, :], other=0.0).to(acc.dtype)
                xv = tl.where(inx[None, :], xv, sv)
            acc = tl.fma(tl.broadcast_to(wj[:, None], xv.shape), xv, acc)   # one rounding, spelled out
        if HAS_BIAS:
            acc += tl.load(Bias + c64, mask=cm, other=0.0).to(acc.dtype)[:, None]
        if SILU:
            acc = acc / (1.0 + tl.exp(-acc))
        tl.store(Y + b * syb + c64[:, None] * syc + t.to(tl.int64)[None, :] * syt, acc.to(Y.dtype.element_ty),
                 mask=cm[:, None] & tm[None, :])
        if pt == 0:
            i = tl.arange(0, BLOCK_W)
            im = i < WIDTH
            src = T + i                           # the entry of z the new state's entry i copies
            fromx = src >= WIDTH
            nx = tl.load(X + b * sxb + c64[:, None] * sxc + (src - WIDTH).to(tl.int64)[None, :] * sxt,
                         mask=cm[:, None] & (im & fromx)[None, :], other=0.0)
            if HAS_S0:
                ns = tl.load(S0 + b * ssb + c64[:, None] * ssc + src.to(tl.int64)[None, :] * sst,
                             mask=cm[:, None] & (im & (src < WIDTH))[None, :], other=0.0)
                nx = tl.where(fromx[None, :], nx, ns)
            tl.store(SN + b * snb + c64[:, None] * snc + i.to(tl.int64)[None, :] * snt, nx.to(SN.dtype.element_ty),
                     mask=cm[:, None] & im[None, :])


def _pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def config(C: int, T: int) -> Tuple[int, int]:
    """(BLOCK_C, BLOCK_T): a fixed function of the shape (never of the device or the batch); the
    bits do not depend on it either, since no element is summed across programs."""
    BT = min(16, _pow2(T))
    BC = max(16, min(256, 1024 // BT))
    return BC, BT


def forward(x, s0, w, b, width: int, activation: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """The causal conv state forward in one Triton launch.

    Args:
        x: the ``[B, C, T]`` input.
        s0: the initial state, or None.
        w: the ``[C, K]`` weights.
        b: the bias, or None.
        width: the state width.
        activation: ``"silu"`` or none.

    Returns:
        The pair (output, final state).
    """
    B, C, T = x.shape
    K = w.shape[1]
    y = torch.empty((B, C, T), dtype=x.dtype, device=x.device)
    S = torch.empty((B, C, width), dtype=x.dtype, device=x.device)
    if B == 0 or C == 0:
        return y, S
    BC, BT = config(C, T)
    grid = (triton.cdiv(C, BC), max(1, triton.cdiv(T, BT)), B)
    s = s0 if s0 is not None else x
    bias = b if b is not None else w
    _conv_state_kernel[grid](x, s, w, bias, y, S, C, T, width,
                             *x.stride(), *s.stride(), *w.stride(), *y.stride(), *S.stride(),
                             K=K, HAS_S0=s0 is not None, HAS_BIAS=b is not None, SILU=activation == "silu",
                             F64=x.dtype == torch.float64, BLOCK_C=BC, BLOCK_T=BT, BLOCK_W=_pow2(max(1, width)),
                             num_warps=4, enable_fp_fusion=False)
    return y, S
