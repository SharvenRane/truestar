"""Routed expert execution: only the k routed experts of each token run (docs/MOE.md).

For tokens t and slots j (expert ``e = idx[t, j]``, weight ``w[t, j]``)::

    h[t, j] = gate_up[e] @ x[t]                       gate = h[:I], up = h[I:]
    a[t, j] = act(gate) * up
    y[t, j] = down[e] @ a[t, j]
    out[t]  = sum_j w[t, j] * y[t, j]                 j = 0, 1, ..., k-1, in float32

How it runs on CUDA (Triton, written for Truestar from the formulas above):

* **Routing plan** (``plan``): one stable sort of the T*k (token, slot) pairs by expert gives
  ``order`` (sorted position -> pair) and its inverse ``inv``; ``offsets[e]`` is where expert e's
  rows start. Each expert's rows are cut into tiles of ``BM`` rows; ``tile_expert`` and
  ``tile_row`` list them, padded to the static bound ``ceil(T*k / BM) + E`` with expert -1 (those
  programs return at once). Nothing is read back to the host: the launch grid has the static bound.
* **Up projection** (``_up_kernel``): one program per (row tile, column block of I) gathers its
  tokens' rows of x straight from x (no gathered copy), multiplies by the expert's gate and up rows
  in two float32 accumulators, and writes ``a = act(gate) * up`` (and ``h`` when training).
* **Down projection** (``_rows_kernel``): ``y = a @ down[e]^T`` per row tile, written in sorted
  order, unweighted.
* **Combine** (``_combine_kernel``): ``out[t] = sum_j w[t, j] * y[inv[t*k + j]]``, slot 0 first, in
  float32. A gather, no atomic adds.
* **Backward**: ``dw[t, j] = <dout[t], y[t, j]>`` (``_rowdot_kernel``); ``da = w * (dout[tok] @
  down[e])`` with the activation's derivative fused (``dh``); ``dx`` from ``dh @ gate_up[e]`` and the
  combine; the weight gradients ``d_down[e] = sum_r dys[r]^T a[r]`` and ``d_gate_up[e] = sum_r dh[r]^T
  x[tok(r)]`` by ``_wgrad_kernel``, one program per (expert, output tile) walking that expert's rows
  in order. No atomics, no split along any sum.

Determinism: every output element is written by one program; every sum runs in a fixed order set by
the block sizes, which ``config`` picks from the call's dims, dtype and float32 precision only (never
the GPU's SM count, never by timing). Two runs on one GPU give the same bits, forward and backward,
and a token's output row does not depend on the other tokens of the batch (the reduction block BK
is a function of the dtype and precision alone).

Float32 runs the same kernels (since 2026-11-28; before, one cuBLAS matmul per expert): strict
float32 is ``tl.dot`` with ``input_precision="ieee"``, one fused multiply add chain over the
reduction index in order per output element, on tiles taken from the contraction kernels' strict
float32 rules (kernel/triton_backend.py). TF32 (tensor cores) runs only when the caller's TF32
policy allows it: the compiled program's resolved ``allow_tf32`` (compiler/runtime.py), or for an
eager call PyTorch's float32 matmul precision as ``compiler.runtime.torch_allows_tf32`` reads it;
the float64 check then uses the TF32 tolerance (experts.tolerance). ``TRUESTAR_MOE_METHOD=segments``
keeps the cuBLAS form as a baseline for measurements only (TEMPORARY: it reads the expert offsets on
the host, cannot be captured into a CUDA graph and its bits can depend on the batch).
Float64, the CPU, and any activation the kernels do not know run the torch grouped form
(experts.grouped_experts_unchecked) instead.
"""

from __future__ import annotations

import math
import os
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F

try:  # Triton is optional for the rest of Truestar
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised only without Triton
    triton = None
    tl = None

ACTS = ("silu", "gelu", "gelu_tanh", "relu")
_ACT_ID = {a: i for i, a in enumerate(ACTS)}


def available() -> bool:
    return triton is not None and torch.cuda.is_available()


def act_fn(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """The torch function of an activation name of ``ACTS``."""
    if name == "silu":
        return F.silu
    if name == "gelu":
        return F.gelu
    if name == "gelu_tanh":
        return lambda t: F.gelu(t, approximate="tanh")
    if name == "relu":
        return F.relu
    raise ValueError(f"unknown expert activation {name!r}; known: {ACTS}")


def act_name(fn) -> Optional[str]:
    """The name in ``ACTS`` of an activation module or function, found by value: the candidate whose
    float64 outputs on a fixed probe are bitwise equal to ``fn``'s (NaN where it is NaN). None when
    no candidate matches (the layer then keeps the static form).

    The probe is not only [-6, 6]: a clamp (ReLU6, Hardtanh, ``clamp(0, c)``) agrees with relu up to
    its bound, a cut near zero or a tiny leaky slope agrees with relu away from zero, so the probe
    also carries every power of ten from 1e-300 to 1e300 with both signs, the largest finite
    float64, the smallest subnormal, signed zeros and both infinities."""
    if not callable(fn):
        return None
    tail = [10.0 ** e for e in range(-300, 301, 5)] + [torch.finfo(torch.float64).max, 5e-324,
                                                      float("inf")]
    tail = tail + [-t for t in tail] + [0.0, -0.0]
    probe = torch.cat([torch.linspace(-6.0, 6.0, 97, dtype=torch.float64),
                       torch.tensor(tail, dtype=torch.float64)])
    try:
        with torch.no_grad():
            got = fn(probe.clone())
    except Exception:  # noqa: BLE001  (an activation that refuses float64: not one of ours)
        return None
    if not isinstance(got, torch.Tensor) or got.shape != probe.shape or got.dtype != torch.float64:
        return None
    nan = torch.isnan(got)
    for name in ACTS:
        want = act_fn(name)(probe)
        if torch.equal(nan, torch.isnan(want)) and torch.equal(got[~nan], want[~nan]):
            return name
    return None


# ----------------------------------------------------------------------------- Triton kernels

if triton is not None:

    @triton.jit
    def _act(g, ACT: tl.constexpr):
        if ACT == 0:      # silu
            return g * (1.0 / (1.0 + tl.exp(-g)))
        elif ACT == 1:    # gelu (erf)
            return 0.5 * g * (1.0 + tl.math.erf(g * 0.7071067811865476))
        elif ACT == 2:    # gelu (tanh)
            u = 0.7978845608028654 * (g + 0.044715 * g * g * g)
            th = 2.0 / (1.0 + tl.exp(-2.0 * u)) - 1.0
            return 0.5 * g * (1.0 + th)
        else:             # relu, NaN kept
            return tl.where(g < 0.0, 0.0, g)

    @triton.jit
    def _act_grad(g, ACT: tl.constexpr):
        if ACT == 0:
            s = 1.0 / (1.0 + tl.exp(-g))
            return s * (1.0 + g * (1.0 - s))
        elif ACT == 1:
            cdf = 0.5 * (1.0 + tl.math.erf(g * 0.7071067811865476))
            pdf = 0.3989422804014327 * tl.exp(-0.5 * g * g)
            return cdf + g * pdf
        elif ACT == 2:
            u = 0.7978845608028654 * (g + 0.044715 * g * g * g)
            th = 2.0 / (1.0 + tl.exp(-2.0 * u)) - 1.0
            du = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * g * g)
            return 0.5 * (1.0 + th) + 0.5 * g * (1.0 - th * th) * du
        else:
            return tl.where(g > 0.0, 1.0, 0.0)

    @triton.jit
    def _up_kernel(x_ptr, order_ptr, te_ptr, tr_ptr, off_ptr, gu_ptr, a_ptr, h_ptr,
                   H, I, KS, s_x, s_ge, s_gn, s_a, s_h,
                   ACT: tl.constexpr, SAVE_H: tl.constexpr, PREC: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        t = tl.program_id(0)
        nb = tl.program_id(1)
        e = tl.load(te_ptr + t)
        if e < 0:
            return
        e = e.to(tl.int64)
        r0 = tl.load(tr_ptr + t)
        rend = tl.load(off_ptr + e + 1)
        rows = r0 + tl.arange(0, BM)
        rmask = rows < rend
        src = tl.load(order_ptr + rows, mask=rmask, other=0)
        tok = (src // KS).to(tl.int64)
        cols = nb * BN + tl.arange(0, BN)
        cmask = cols < I
        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        wbase = gu_ptr + e * s_ge
        for k0 in range(0, H, BK):
            kk = k0 + tl.arange(0, BK)
            kmask = kk < H
            a = tl.load(x_ptr + tok[:, None] * s_x + kk[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0)
            bmask = kmask[:, None] & cmask[None, :]
            bg = tl.load(wbase + cols[None, :].to(tl.int64) * s_gn + kk[:, None], mask=bmask, other=0.0)
            bu = tl.load(wbase + (cols[None, :] + I).to(tl.int64) * s_gn + kk[:, None], mask=bmask, other=0.0)
            acc_g = tl.dot(a, bg, acc_g, input_precision=PREC)
            acc_u = tl.dot(a, bu, acc_u, input_precision=PREC)
        omask = rmask[:, None] & cmask[None, :]
        r64 = rows.to(tl.int64)
        if SAVE_H:
            hp = h_ptr + r64[:, None] * s_h + cols[None, :]
            tl.store(hp, acc_g.to(h_ptr.dtype.element_ty), mask=omask)
            tl.store(hp + I, acc_u.to(h_ptr.dtype.element_ty), mask=omask)
        act = _act(acc_g, ACT) * acc_u
        tl.store(a_ptr + r64[:, None] * s_a + cols[None, :], act.to(a_ptr.dtype.element_ty), mask=omask)

    @triton.jit
    def _rows_kernel(a_ptr, order_ptr, w_ptr, te_ptr, tr_ptr, off_ptr, b_ptr, c_ptr, h_ptr,
                     NOUT, KD, KS, I, s_a, s_be, s_bn, s_bk, s_c, s_h,
                     GATHER: tl.constexpr, EPI: tl.constexpr, ACT: tl.constexpr, PREC: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """C[r, n] = sum_kk A[r, kk] B_e[kk, n] for the rows r of one expert tile.

        GATHER 0: A rows are rows r of a; 1: rows tok(r) of a (dout), and the product is scaled by
        w(r) in float32. EPI 0: store C; 1: the activation backward, with C the gradient of a (n in
        0..I): writes dgate at column n and dup at column I + n of c, reading h = (gate, up)."""
        t = tl.program_id(0)
        nb = tl.program_id(1)
        e = tl.load(te_ptr + t)
        if e < 0:
            return
        e = e.to(tl.int64)
        r0 = tl.load(tr_ptr + t)
        rend = tl.load(off_ptr + e + 1)
        rows = r0 + tl.arange(0, BM)
        rmask = rows < rend
        r64 = rows.to(tl.int64)
        if GATHER:
            src = tl.load(order_ptr + rows, mask=rmask, other=0)
            arow = (src // KS).to(tl.int64)
        else:
            arow = r64
        cols = nb * BN + tl.arange(0, BN)
        cmask = cols < NOUT
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        bbase = b_ptr + e * s_be
        for k0 in range(0, KD, BK):
            kk = k0 + tl.arange(0, BK)
            kmask = kk < KD
            a = tl.load(a_ptr + arow[:, None] * s_a + kk[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0)
            b = tl.load(bbase + kk[:, None].to(tl.int64) * s_bk + cols[None, :].to(tl.int64) * s_bn,
                        mask=kmask[:, None] & cmask[None, :], other=0.0)
            acc = tl.dot(a, b, acc, input_precision=PREC)
        if GATHER:
            wr = tl.load(w_ptr + src, mask=rmask, other=0.0).to(tl.float32)
            acc = acc * wr[:, None]
        omask = rmask[:, None] & cmask[None, :]
        if EPI == 0:
            tl.store(c_ptr + r64[:, None] * s_c + cols[None, :], acc.to(c_ptr.dtype.element_ty), mask=omask)
        else:
            hp = h_ptr + r64[:, None] * s_h + cols[None, :]
            g = tl.load(hp, mask=omask, other=0.0).to(tl.float32)
            u = tl.load(hp + I, mask=omask, other=0.0).to(tl.float32)
            dg = acc * u * _act_grad(g, ACT)
            du = acc * _act(g, ACT)
            cp = c_ptr + r64[:, None] * s_c + cols[None, :]
            tl.store(cp, dg.to(c_ptr.dtype.element_ty), mask=omask)
            tl.store(cp + I, du.to(c_ptr.dtype.element_ty), mask=omask)

    @triton.jit
    def _wgrad_kernel(p_ptr, q_ptr, order_ptr, w_ptr, off_ptr, o_ptr,
                      MD, ND, KS, s_p, s_q, s_oe, s_om,
                      P_GATHER: tl.constexpr, Q_GATHER: tl.constexpr, PREC: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """O[e, m, n] = sum over expert e's rows r, in order, of P[r, m] Q[r, n].

        P_GATHER: P rows are rows tok(r) of p (dout) times w(r) (the weighted output gradient);
        Q_GATHER: Q rows are rows tok(r) of q (x). Otherwise rows r themselves."""
        e = tl.program_id(0).to(tl.int64)
        mb = tl.program_id(1)
        nb = tl.program_id(2)
        start = tl.load(off_ptr + e)
        end = tl.load(off_ptr + e + 1)
        ms = mb * BM + tl.arange(0, BM)
        ns = nb * BN + tl.arange(0, BN)
        mmask = ms < MD
        nmask = ns < ND
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for r0 in range(start, end, BK):
            rows = r0 + tl.arange(0, BK)
            rmask = rows < end
            if P_GATHER or Q_GATHER:
                src = tl.load(order_ptr + rows, mask=rmask, other=0)
                tok = (src // KS).to(tl.int64)
            if P_GATHER:
                prow = tok
            else:
                prow = rows.to(tl.int64)
            if Q_GATHER:
                qrow = tok
            else:
                qrow = rows.to(tl.int64)
            pt = tl.load(p_ptr + prow[None, :] * s_p + ms[:, None], mask=mmask[:, None] & rmask[None, :], other=0.0)
            if P_GATHER:
                wr = tl.load(w_ptr + src, mask=rmask, other=0.0).to(tl.float32)
                pt = (pt.to(tl.float32) * wr[None, :]).to(p_ptr.dtype.element_ty)
            q = tl.load(q_ptr + qrow[:, None] * s_q + ns[None, :], mask=rmask[:, None] & nmask[None, :], other=0.0)
            acc = tl.dot(pt, q, acc, input_precision=PREC)
        tl.store(o_ptr + e * s_oe + ms[:, None].to(tl.int64) * s_om + ns[None, :], acc.to(o_ptr.dtype.element_ty),
                 mask=mmask[:, None] & nmask[None, :])

    @triton.jit
    def _combine_kernel(y_ptr, inv_ptr, w_ptr, o_ptr, H, s_y, s_o,
                        KS: tl.constexpr, HAS_W: tl.constexpr, BH: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BH + tl.arange(0, BH)
        cmask = cols < H
        acc = tl.zeros((BH,), dtype=tl.float32)
        for j in tl.static_range(KS):
            r = tl.load(inv_ptr + t * KS + j).to(tl.int64)
            v = tl.load(y_ptr + r * s_y + cols, mask=cmask, other=0.0).to(tl.float32)
            if HAS_W:
                v = v * tl.load(w_ptr + t * KS + j).to(tl.float32)
            acc = acc + v
        tl.store(o_ptr + t * s_o + cols, acc.to(o_ptr.dtype.element_ty), mask=cmask)

    @triton.jit
    def _rowdot_kernel(d_ptr, y_ptr, inv_ptr, o_ptr, H, s_d, s_y,
                       KS: tl.constexpr, BH: tl.constexpr):
        """o[t, j] = sum_h d[t, h] y[inv[t*k + j], h], in blocks of BH columns, in order."""
        t = tl.program_id(0).to(tl.int64)
        for j in tl.static_range(KS):
            r = tl.load(inv_ptr + t * KS + j).to(tl.int64)
            acc = tl.zeros((BH,), dtype=tl.float32)
            for c0 in range(0, H, BH):
                cols = c0 + tl.arange(0, BH)
                cmask = cols < H
                d = tl.load(d_ptr + t * s_d + cols, mask=cmask, other=0.0).to(tl.float32)
                v = tl.load(y_ptr + r * s_y + cols, mask=cmask, other=0.0).to(tl.float32)
                acc = acc + d * v
            tl.store(o_ptr + t * KS + j, tl.sum(acc, axis=0).to(o_ptr.dtype.element_ty))


# ----------------------------------------------------------------------------- launch configuration


def config(dtype: torch.dtype, T: int, k: int, E: int, H: int, I: int, tf32: bool = False) -> dict:
    """Block sizes and warps, from the call's dims, dtype and float32 precision only (so the order
    of every sum is a function of the call, never of the GPU or of timing). BK, the reduction
    block, depends on the dtype and the precision alone, so a token's bits do not depend on how many
    tokens share its batch.

    * 16 bit floats: tensor core tiles (the L4 sweep of 2026-11-27).
    * TF32 float32: tensor cores as well, the same tiles with a 32 wide reduction block.
    * Strict float32 (FMA units): the contraction kernels' measured strict float32 rule
      (kernel/triton_backend._ref_sm_ieee): the widest tile, 128 rows by 256 columns with a 16 wide
      reduction block and 8 warps, so each thread reuses every loaded operand for more outputs; the
      up projection keeps two accumulators (gate and up), so its 128 columns are that same tile. 64
      row tiles when an expert averages under 96 rows (a 128 row tile would be mostly padding). Each
      output element is one fused multiply add chain over the reduction index in order, so the tile
      never changes a bit in this precision."""
    half = dtype in (torch.bfloat16, torch.float16)
    rows = T * k / max(1, E)                     # average rows per expert
    if half:
        bm = 128 if rows >= 256 else 64
        return dict(BM=bm, BK=64, up=dict(BN=64, num_warps=8 if bm == 128 else 4, num_stages=3),
                    rows=dict(BN=128, num_warps=8 if bm == 128 else 4, num_stages=3),
                    wg=dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3))
    if tf32:
        bm = 128 if rows >= 256 else 64
        return dict(BM=bm, BK=32, up=dict(BN=64, num_warps=8 if bm == 128 else 4, num_stages=3),
                    rows=dict(BN=128, num_warps=8 if bm == 128 else 4, num_stages=3),
                    wg=dict(BM=128, BN=128, BK=32, num_warps=4, num_stages=3))
    if rows >= 96:
        return dict(BM=128, BK=16, up=dict(BN=128, num_warps=8, num_stages=3),
                    rows=dict(BN=256, num_warps=8, num_stages=3),
                    wg=dict(BM=128, BN=256, BK=16, num_warps=8, num_stages=3))
    return dict(BM=64, BK=16, up=dict(BN=64, num_warps=4, num_stages=3),
                rows=dict(BN=128, num_warps=4, num_stages=3),
                wg=dict(BM=128, BN=128, BK=16, num_warps=4, num_stages=3))


def plan(idx: torch.Tensor, E: int, BM: int):
    """(order, inv, offsets, tile_expert, tile_row, bad) of the routing, all on idx's device, no host
    sync. ``bad`` is a 0 dim bool tensor: some index is outside 0..E-1 (those slots are not run)."""
    dev = idx.device
    flat = idx.reshape(-1).to(torch.int64)
    N = flat.numel()
    sorted_e, order = torch.sort(flat, stable=True)
    offsets = torch.searchsorted(sorted_e, torch.arange(E + 1, device=dev, dtype=torch.int64))
    bad = (offsets[0] != 0) | (offsets[E] != N)
    counts = offsets[1:] - offsets[:-1]
    tiles = (counts + BM - 1) // BM
    tcum = torch.cumsum(tiles, 0)
    maxt = (N + BM - 1) // BM + E
    tid = torch.arange(maxt, device=dev, dtype=torch.int64)
    te = torch.searchsorted(tcum, tid, right=True)
    tc = te.clamp(max=E - 1)
    tr = offsets[tc] + (tid - (tcum - tiles)[tc]) * BM
    te = torch.where(te < E, te, torch.full_like(te, -1)).to(torch.int32)
    inv = torch.empty_like(order)
    inv.scatter_(0, order, torch.arange(N, device=dev, dtype=torch.int64))
    return order, inv, offsets, te, tr, bad


def _prec(dtype: torch.dtype, tf32: bool) -> str:
    return "tf32" if (dtype == torch.float32 and tf32) else "ieee"


def kernels_take(x: torch.Tensor, act: Optional[str]) -> bool:
    """True when the Triton kernels run this call (CUDA, Triton, a 16 or 32 bit float, a known act)."""
    return (available() and x.is_cuda and act in _ACT_ID
            and x.dtype in (torch.float32, torch.bfloat16, torch.float16))


class Saved:
    """What the backward reads: the method, its tensors (saved by autograd) and host side facts."""

    def __init__(self, method: str, tensors: Tuple[torch.Tensor, ...], meta=None):
        self.method, self.tensors, self.meta = method, tuple(tensors), meta


def method(dtype: torch.dtype, T: int, k: int, E: int, H: int, I: int) -> str:
    """'tiles': Truestar's own grouped kernels (Triton), for every dtype they take, float32 included
    (no host sync, CUDA graph capture, a token's bits independent of its batch).

    'segments' (one cuBLAS matmul per expert on its contiguous block of sorted rows, after one host
    read of the E + 1 offsets) is never chosen: it runs only when ``TRUESTAR_MOE_METHOD=segments``
    asks for it, as the vendor baseline of scripts/moe_routed_bench.py. TEMPORARY: it goes away once
    the strict float32 tiles are measured at parity (docs/MOE.md)."""
    forced = os.environ.get("TRUESTAR_MOE_METHOD", "").strip().lower()
    if forced in ("tiles", "segments"):
        return forced
    return "tiles"


def forward(x, idx, w, gate_up, down, act: str, save: bool = False, tf32: bool = False):
    """out [T, H] in x's dtype, the bad index flag, and (when ``save``) a ``Saved`` for the backward."""
    T, H = x.shape
    k = idx.shape[1]
    E, I2, _ = gate_up.shape
    if method(x.dtype, T, k, E, H, I2 // 2) == "segments":
        return _forward_segments(x, idx, w, gate_up, down, act, save, tf32)
    return _forward_tiles(x, idx, w, gate_up, down, act, save, tf32)


def backward(dout, x, idx, w, gate_up, down, act: str, saved: "Saved", tf32: bool = False):
    """(dx, dw, d_gate_up, d_down) from the saved forward buffers."""
    if saved.method == "segments":
        return _backward_segments(dout, x, idx, w, gate_up, down, act, saved, tf32)
    return _backward_tiles(dout, x, idx, w, gate_up, down, act, saved.tensors, tf32)


class _matmul_precision:
    """cuBLAS float32 matmuls with TF32 exactly as asked for this call, then the caller's setting."""

    def __init__(self, tf32: bool):
        self.tf32 = tf32

    def __enter__(self):
        self.prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.tf32

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32 = self.prev


def _act_grad_torch(g: torch.Tensor, act: str) -> torch.Tensor:
    """The activation's derivative at g (float32 math), the formulas of the Triton kernels."""
    g = g.float()
    if act == "silu":
        s = torch.sigmoid(g)
        return s * (1 + g * (1 - s))
    if act == "gelu":
        return 0.5 * (1 + torch.erf(g * 0.7071067811865476)) + g * 0.3989422804014327 * torch.exp(-0.5 * g * g)
    if act == "gelu_tanh":
        u = 0.7978845608028654 * (g + 0.044715 * g * g * g)
        th = torch.tanh(u)
        return 0.5 * (1 + th) + 0.5 * g * (1 - th * th) * 0.7978845608028654 * (1 + 3 * 0.044715 * g * g)
    return (g > 0).to(g.dtype)


def _segments_plan(idx, E):
    dev = idx.device
    flat = idx.reshape(-1).to(torch.int64)
    N = flat.numel()
    sorted_e, order = torch.sort(flat, stable=True)
    offsets = torch.searchsorted(sorted_e, torch.arange(E + 1, device=dev, dtype=torch.int64))
    inv = torch.empty_like(order)
    inv.scatter_(0, order, torch.arange(N, device=dev, dtype=torch.int64))
    host = offsets.tolist()                     # the one host read of the segments method
    bad = torch.tensor(host[0] != 0 or host[E] != N, device=dev)
    return order, inv, host, bad


def _segs(host, E, N):
    s = [(e, max(host[e], 0), min(host[e + 1], N)) for e in range(E)]
    return [t for t in s if t[2] > t[1]]


def _forward_segments(x, idx, w, gate_up, down, act, save, tf32):
    T, H = x.shape
    k = idx.shape[1]
    E, I2, _ = gate_up.shape
    I = I2 // 2
    N = T * k
    dt = x.dtype
    gate_up = gate_up.to(dt)
    down = down.to(dt)
    wf = w.reshape(-1).contiguous()
    order, inv, host, bad = _segments_plan(idx, E)
    segs = _segs(host, E, N)
    xs = x.index_select(0, order // k)
    h = torch.empty(N, 2 * I, device=x.device, dtype=dt)
    y = torch.empty(N, H, device=x.device, dtype=dt)
    with _matmul_precision(tf32):
        for e, a0, a1 in segs:
            torch.mm(xs[a0:a1], gate_up[e].t(), out=h[a0:a1])
        a = act_fn(act)(h[:, :I]) * h[:, I:]
        for e, a0, a1 in segs:
            torch.mm(a[a0:a1], down[e].t(), out=y[a0:a1])
    out = torch.empty(T, H, device=x.device, dtype=dt)
    if T and host[0] == 0 and host[E] == N:
        _combine_kernel[(T, triton.cdiv(H, 256))](y, inv, wf, out, H, y.stride(0), out.stride(0), KS=k, HAS_W=True,
                                                  BH=256, num_warps=4, enable_fp_fusion=False)
    elif T:
        out.zero_()
    saved = Saved("segments", (order, inv, xs, h, a, y), host) if save else None
    return out, bad, saved


def _backward_segments(dout, x, idx, w, gate_up, down, act, saved, tf32):
    order, inv, xs, h, a, y = saved.tensors
    host = saved.meta
    T, H = x.shape
    k = idx.shape[1]
    E, I2, _ = gate_up.shape
    I = I2 // 2
    N = T * k
    dt = x.dtype
    dout = dout.to(dt).contiguous()
    gate_up = gate_up.to(dt)
    down = down.to(dt)
    wf = w.reshape(-1).contiguous()
    dw = torch.empty(T, k, device=x.device, dtype=w.dtype)
    if T:
        _rowdot_kernel[(T,)](dout, y, inv, dw, H, dout.stride(0), y.stride(0), KS=k, BH=256, num_warps=4, enable_fp_fusion=False)
    dys = dout.index_select(0, order // k) * wf.index_select(0, order).to(dt)[:, None]
    da = torch.empty(N, I, device=x.device, dtype=dt)
    dxs = torch.empty(N, H, device=x.device, dtype=dt)
    d_down = torch.zeros(E, H, I, device=x.device, dtype=dt)
    d_gu = torch.zeros(E, 2 * I, H, device=x.device, dtype=dt)
    segs = _segs(host, E, N)
    with _matmul_precision(tf32):
        for e, a0, a1 in segs:
            torch.mm(dys[a0:a1], down[e], out=da[a0:a1])
        g, u = h[:, :I], h[:, I:]
        dh = torch.cat([(da * u * _act_grad_torch(g, act)).to(dt), (da * act_fn(act)(g)).to(dt)], 1)
        for e, a0, a1 in segs:
            torch.mm(dh[a0:a1], gate_up[e], out=dxs[a0:a1])
            torch.mm(dys[a0:a1].t(), a[a0:a1], out=d_down[e])
            torch.mm(dh[a0:a1].t(), xs[a0:a1], out=d_gu[e])
    dx = torch.empty(T, H, device=x.device, dtype=dt)
    if T:
        _combine_kernel[(T, triton.cdiv(H, 256))](dxs, inv, wf, dx, H, dxs.stride(0), dx.stride(0), KS=k,
                                                  HAS_W=False, BH=256, num_warps=4, enable_fp_fusion=False)
    return dx, dw, d_gu, d_down


def _forward_tiles(x, idx, w, gate_up, down, act, save, tf32):
    T, H = x.shape
    k = idx.shape[1]
    E, I2, _ = gate_up.shape
    I = I2 // 2
    N = T * k
    dt = x.dtype
    x = x.contiguous()
    gate_up = gate_up.to(dt).contiguous()
    down = down.to(dt).contiguous()
    wf = w.reshape(-1).contiguous()
    prec = _prec(dt, tf32)
    cfg = config(dt, T, k, E, H, I, prec == "tf32")
    BM, BK = cfg["BM"], cfg["BK"]
    order, inv, offsets, te, tr, bad = plan(idx, E, BM)
    nt = te.numel()
    a = torch.empty(N, I, device=x.device, dtype=dt)
    h = torch.empty(N, 2 * I, device=x.device, dtype=dt) if save else a
    up = cfg["up"]
    _up_kernel[(nt, triton.cdiv(I, up["BN"]))](
        x, order, te, tr, offsets, gate_up, a, h, H, I, k, x.stride(0), gate_up.stride(0), gate_up.stride(1),
        a.stride(0), h.stride(0), ACT=_ACT_ID[act], SAVE_H=bool(save), PREC=prec, BM=BM, BN=up["BN"], BK=BK,
        num_warps=up["num_warps"], num_stages=up["num_stages"], enable_fp_fusion=False)
    y = torch.empty(N, H, device=x.device, dtype=dt)
    rc = cfg["rows"]
    # y = a @ down[e]^T: B[kk, n] = down[e, n, kk]
    _rows_kernel[(nt, triton.cdiv(H, rc["BN"]))](
        a, order, wf, te, tr, offsets, down, y, a, H, I, k, I, a.stride(0), down.stride(0), down.stride(1),
        down.stride(2), y.stride(0), 0, GATHER=False, EPI=0, ACT=0, PREC=prec, BM=BM, BN=rc["BN"], BK=BK,
        num_warps=rc["num_warps"], num_stages=rc["num_stages"], enable_fp_fusion=False)
    out = torch.empty(T, H, device=x.device, dtype=dt)
    if T:
        _combine_kernel[(T, triton.cdiv(H, 256))](y, inv, wf, out, H, y.stride(0), out.stride(0), KS=k, HAS_W=True,
                                                  BH=256, num_warps=4, enable_fp_fusion=False)
    saved = Saved("tiles", (order, inv, offsets, te, tr, h, a, y)) if save else None
    return out, bad, saved


def _backward_tiles(dout, x, idx, w, gate_up, down, act, saved, tf32):
    order, inv, offsets, te, tr, h, a, y = saved
    T, H = x.shape
    k = idx.shape[1]
    E, I2, _ = gate_up.shape
    I = I2 // 2
    N = T * k
    dt = x.dtype
    dout = dout.to(dt).contiguous()
    x = x.contiguous()
    gate_up = gate_up.to(dt).contiguous()
    down = down.to(dt).contiguous()
    wf = w.reshape(-1).contiguous()
    prec = _prec(dt, tf32)
    cfg = config(dt, T, k, E, H, I, prec == "tf32")
    BM, BK = cfg["BM"], cfg["BK"]
    nt = te.numel()
    dw = torch.empty(T, k, device=x.device, dtype=w.dtype)
    if T:
        _rowdot_kernel[(T,)](dout, y, inv, dw, H, dout.stride(0), y.stride(0), KS=k, BH=256, num_warps=4, enable_fp_fusion=False)
    rc = cfg["rows"]
    dh = torch.empty(N, 2 * I, device=x.device, dtype=dt)
    # da = w * (dout[tok] @ down[e]): B[kk, n] = down[e, kk, n]; fused activation backward -> dh
    _rows_kernel[(nt, triton.cdiv(I, rc["BN"]))](
        dout, order, wf, te, tr, offsets, down, dh, h, I, H, k, I, dout.stride(0), down.stride(0), down.stride(2),
        down.stride(1), dh.stride(0), h.stride(0), GATHER=True, EPI=1, ACT=_ACT_ID[act], PREC=prec, BM=BM,
        BN=rc["BN"], BK=BK, num_warps=rc["num_warps"], num_stages=rc["num_stages"], enable_fp_fusion=False)
    # dxs = dh @ gate_up[e]: B[kk, n] = gate_up[e, kk, n]
    dxs = torch.empty(N, H, device=x.device, dtype=dt)
    _rows_kernel[(nt, triton.cdiv(H, rc["BN"]))](
        dh, order, wf, te, tr, offsets, gate_up, dxs, dh, H, 2 * I, k, I, dh.stride(0), gate_up.stride(0),
        gate_up.stride(2), gate_up.stride(1), dxs.stride(0), 0, GATHER=False, EPI=0, ACT=0, PREC=prec, BM=BM,
        BN=rc["BN"], BK=BK, num_warps=rc["num_warps"], num_stages=rc["num_stages"], enable_fp_fusion=False)
    dx = torch.empty(T, H, device=x.device, dtype=dt)
    if T:
        _combine_kernel[(T, triton.cdiv(H, 256))](dxs, inv, wf, dx, H, dxs.stride(0), dx.stride(0), KS=k,
                                                  HAS_W=False, BH=256, num_warps=4, enable_fp_fusion=False)
    wg = cfg["wg"]
    d_down = torch.empty(E, H, I, device=x.device, dtype=dt)
    _wgrad_kernel[(E, triton.cdiv(H, wg["BM"]), triton.cdiv(I, wg["BN"]))](
        dout, a, order, wf, offsets, d_down, H, I, k, dout.stride(0), a.stride(0), d_down.stride(0),
        d_down.stride(1), P_GATHER=True, Q_GATHER=False, PREC=prec, BM=wg["BM"], BN=wg["BN"], BK=wg["BK"],
        num_warps=wg["num_warps"], num_stages=wg["num_stages"], enable_fp_fusion=False)
    d_gu = torch.empty(E, 2 * I, H, device=x.device, dtype=dt)
    _wgrad_kernel[(E, triton.cdiv(2 * I, wg["BM"]), triton.cdiv(H, wg["BN"]))](
        dh, x, order, wf, offsets, d_gu, 2 * I, H, k, dh.stride(0), x.stride(0), d_gu.stride(0), d_gu.stride(1),
        P_GATHER=False, Q_GATHER=True, PREC=prec, BM=wg["BM"], BN=wg["BN"], BK=wg["BK"],
        num_warps=wg["num_warps"], num_stages=wg["num_stages"], enable_fp_fusion=False)
    return dx, dw, d_gu, d_down


# ----------------------------------------------------------------------------- the op


def _torch_forward(x, idx, w, gate_up, down, act):
    from .experts import grouped_experts_unchecked
    return grouped_experts_unchecked(x, idx, w, gate_up, down, act_fn(act))


def _tf32_allowed(x: torch.Tensor) -> bool:
    """The TF32 policy of an eager call: PyTorch's float32 matmul precision on CUDA, read the one
    way the compiled programs read it (compiler.runtime.torch_allows_tf32). Compiled programs pass
    their own resolved ``allow_tf32`` and never come here."""
    if not (x.is_cuda and x.dtype == torch.float32):
        return False
    from ..compiler.runtime import torch_allows_tf32
    return torch_allows_tf32()


def _raise_bad(bad: torch.Tensor, N: int, E: int) -> None:
    if bool(bad.item()):
        raise ValueError(f"[TS1180] expert indices outside 0..{E - 1} in {N} slots")


class _Routed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, w, gate_up, down, act, check):
        tf32 = _tf32_allowed(x)
        need = any(ctx.needs_input_grad[i] for i in (0, 2, 3, 4))
        out, bad, saved = forward(x, idx, w, gate_up, down, act, save=need, tf32=tf32)
        if check:
            _raise_bad(bad, idx.numel(), gate_up.shape[0])
        if need:
            ctx.save_for_backward(x, idx, w, gate_up, down, *saved.tensors)
            ctx.method, ctx.meta = saved.method, saved.meta
        ctx.act, ctx.tf32 = act, tf32
        ctx.dtypes = (w.dtype, gate_up.dtype, down.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        x, idx, w, gate_up, down, *saved = ctx.saved_tensors
        dx, dw, dgu, ddn = backward(dout, x, idx, w, gate_up, down, ctx.act, Saved(ctx.method, saved, ctx.meta),
                                    ctx.tf32)
        wdt, gdt, ddt = ctx.dtypes
        return dx, None, dw.to(wdt), dgu.to(gdt), ddn.to(ddt), None, None


def routed_experts(x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, gate_up: torch.Tensor,
                   down: torch.Tensor, act: str, check_index: bool = True) -> torch.Tensor:
    """The routed experts output [T, H] in x's dtype (formulas in the module docstring), with
    autograd. The Triton kernels on CUDA, else the torch grouped form. Unchecked against float64
    (``grouped_experts`` and the IR's library steps check it); an expert index outside 0..E-1 raises
    TS1180 (one host read) unless ``check_index`` is False."""
    if x.dim() != 2 or idx.shape[0] != x.shape[0] or w.shape != idx.shape:
        raise ValueError(f"routed_experts wants x [T, H], idx and w [T, k]; got {tuple(x.shape)}, "
                         f"{tuple(idx.shape)}, {tuple(w.shape)}")
    if not kernels_take(x, act):
        return _torch_forward(x, idx, w, gate_up, down, act)
    return _Routed.apply(x, idx, w, gate_up, down, act, check_index)


def flops(T: int, k: int, H: int, I: int, train: bool = False) -> float:
    """Matmul FLOPs of the routed experts (2 per multiply add): forward 6 T k H I, backward twice that."""
    f = 2.0 * T * k * (2 * I * H + I * H)
    return f * 3 if train else f
