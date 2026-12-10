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

GPUs without Triton tensor core dots (NVIDIA below sm_80, e.g. the T4, sm_75; ``fma_only``): Triton
3.7 lowers every ``tl.dot`` there to float32 fused multiply adds (compiled for sm_75: no mma.sync,
any dtype or precision), and the tensor core tiles above then spill registers to local memory (ptxas
-v for sm_75 at the T4 MoE row, float16 4096 tokens, 16 experts, 1024 x 1408: 21 to 70 KB of spill
traffic per thread in the up, down and weight gradient kernels). Those GPUs take the FMA rule of
``config`` instead: tiles of 64 rows, a 16 wide reduction block, at most 32 accumulators per thread,
no spills (tests/test_moe_sm75.py compiles every kernel variant for sm_75 and reads ptxas -v), and
strict float32 products (no TF32 units below sm_80). The same kernels, plan, slot order and combine
run; on these GPUs every output element is one fused multiply add chain over the reduction index in
order, so the tile sizes change no bit (the rule is picked by the GPU's architecture, a fact of the
device, never by timing). ``LAUNCHES`` counts the kernel launches per (rule, kernel).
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
    """True when Triton is installed and a CUDA GPU is visible."""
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
    raise ValueError(f"[TS023] unknown expert activation {name!r}; known: {ACTS}")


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
                   H, I, KS, s_x, s_ge, s_gn, s_a, s_h, s_gk,
                   ACT: tl.constexpr, SAVE_H: tl.constexpr, PREC: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SUB: tl.constexpr = 1):
        pid = tl.program_id(0)
        t = pid // SUB
        nb = tl.program_id(1)
        e = tl.load(te_ptr + t)
        if e < 0:
            return
        e = e.to(tl.int64)
        r0 = tl.load(tr_ptr + t) + (pid % SUB) * BM
        rend = tl.load(off_ptr + e + 1)
        if r0 >= rend:
            return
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
            bg = tl.load(wbase + cols[None, :].to(tl.int64) * s_gn + kk[:, None].to(tl.int64) * s_gk, mask=bmask,
                         other=0.0)
            bu = tl.load(wbase + (cols[None, :] + I).to(tl.int64) * s_gn + kk[:, None].to(tl.int64) * s_gk,
                         mask=bmask, other=0.0)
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
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SUB: tl.constexpr = 1):
        """C[r, n] = sum_kk A[r, kk] B_e[kk, n] for the rows r of one expert tile.

        GATHER 0: A rows are rows r of a; 1: rows tok(r) of a (dout), and the product is scaled by
        w(r) in float32. EPI 0: store C; 1: the activation backward, with C the gradient of a (n in
        0..I): writes dgate at column n and dup at column I + n of c, reading h = (gate, up)."""
        pid = tl.program_id(0)
        t = pid // SUB
        nb = tl.program_id(1)
        e = tl.load(te_ptr + t)
        if e < 0:
            return
        e = e.to(tl.int64)
        r0 = tl.load(tr_ptr + t) + (pid % SUB) * BM
        rend = tl.load(off_ptr + e + 1)
        if r0 >= rend:
            return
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

    @triton.jit
    def _transpose_kernel(src_ptr, dst_ptr, R, C, s_e, BR: tl.constexpr, BC: tl.constexpr):
        """dst[e, c, r] = src[e, r, c] for contiguous [E, R, C] src and [E, C, R] dst (a copy, no math)."""
        e = tl.program_id(2).to(tl.int64)
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        m = (r[:, None] < R) & (c[None, :] < C)
        v = tl.load(src_ptr + e * s_e + r[:, None].to(tl.int64) * C + c[None, :], mask=m)
        tl.store(dst_ptr + e * s_e + c[None, :].to(tl.int64) * R + r[:, None], v, mask=m)

    @triton.jit
    def _plan_kernel(sorted_ptr, order_ptr, off_ptr, scr_ptr, te_ptr, tr_ptr, inv_ptr, bad_ptr,
                     N, E, MAXT, BM, NSTEP, ESTEP,
                     BE: tl.constexpr, BT: tl.constexpr, BLOCK: tl.constexpr):
        """``plan_torch`` after its sort, in one launch (integers only, so the same values). Every
        program: inv[order[i]] = i for its BLOCK slots. Program 0: offsets (a binary search of each
        expert id in the sorted ids), the tiles per expert, their running sum, and for every tile id
        its expert (a binary search of the running sum, -1 past the last tile) and first row."""
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        o = tl.load(order_ptr + i, mask=m, other=0)
        tl.store(inv_ptr + o, i.to(tl.int64), mask=m)
        if pid == 0:
            ev = tl.arange(0, BE).to(tl.int64)          # expert ids 0..E (BE > E)
            lo = tl.zeros((BE,), dtype=tl.int64)
            hi = tl.zeros((BE,), dtype=tl.int64) + N
            for _s in range(NSTEP):                     # first index with sorted >= e (searchsorted left)
                act = lo < hi
                mid = (lo + hi) // 2
                v = tl.load(sorted_ptr + mid, mask=act, other=0)
                right = v < ev
                lo = tl.where(act & right, mid + 1, lo)
                hi = tl.where(act & (v >= ev), mid, hi)
            emask = ev <= E
            tl.store(off_ptr + ev, lo, mask=emask)
            first = tl.sum(tl.where(ev == 0, lo, 0), axis=0)
            last = tl.sum(tl.where(ev == E, lo, 0), axis=0)
            tl.store(bad_ptr, ((first != 0) | (last != N)).to(tl.int8))
            tl.debug_barrier()
            nxt = tl.load(off_ptr + ev + 1, mask=ev < E, other=0)
            cnt = tl.where(ev < E, nxt - lo, 0)
            tiles = (cnt + BM - 1) // BM
            tcum = tl.cumsum(tiles, axis=0)
            tl.store(scr_ptr + ev, tcum, mask=ev < E)
            tl.store(scr_ptr + E + ev, tcum - tiles, mask=ev < E)
            tl.debug_barrier()
            for t0 in range(0, MAXT, BT):
                tid = t0 + tl.arange(0, BT).to(tl.int64)
                tm = tid < MAXT
                lo2 = tl.zeros((BT,), dtype=tl.int64)
                hi2 = tl.zeros((BT,), dtype=tl.int64) + E
                for _s in range(ESTEP):                 # first e with tcum[e] > tid (searchsorted right)
                    act = lo2 < hi2
                    mid = (lo2 + hi2) // 2
                    c = tl.load(scr_ptr + mid, mask=act, other=0)
                    lo2 = tl.where(act & (c <= tid), mid + 1, lo2)
                    hi2 = tl.where(act & (c > tid), mid, hi2)
                tc = tl.minimum(lo2, E - 1)
                ofs = tl.load(off_ptr + tc, mask=tm, other=0)
                ts = tl.load(scr_ptr + E + tc, mask=tm, other=0)
                tl.store(tr_ptr + tid, ofs + (tid - ts) * BM, mask=tm)
                tl.store(te_ptr + tid, tl.where(lo2 < E, lo2, -1).to(tl.int32), mask=tm)


# ----------------------------------------------------------------------------- launch configuration


SMALL_GRID_UP = 2048     # strict float32 small grid thresholds of ``config`` (programs at the
SMALL_GRID_ROWS = 512    # 128 row tile: up 128 columns wide, the row kernels 256)
DA_TILE = dict(BM=32, BN=128, num_warps=4, num_stages=4)   # strict float32 da kernel, every batch
WG_TILE = dict(BM=128, BN=128, BK=16, num_warps=8, num_stages=2)   # strict float32 weight gradients
K_MAJOR_ROWS = 512       # rows per expert from which the forward reads n contiguous weight copies
# 16 bit tiles from HALF_ROWS rows per expert on (``config``): the forward's up and down projections and
# the backward's da, dx and gate_up weight gradient kernels. Order free
# keys only (rows per program, columns, warps, stages): BK, the reduction block of every sum, is the
# rule's, so every output and gradient keeps its bits (tests/test_moe_half_tiles.py).
HALF_UP = dict(BM=64, BN=128, num_warps=8, num_stages=3)
HALF_DOWN = dict(BM=64, BN=256, num_warps=8, num_stages=3)
HALF_DA = dict(BM=64, BN=128, num_warps=4, num_stages=3)
HALF_DX = dict(BM=64, BN=256, num_warps=8, num_stages=3)
HALF_WGU = dict(BM=128, BN=256, BK=64, num_warps=8, num_stages=3)
HALF_ROWS = 512


def config(dtype: torch.dtype, T: int, k: int, E: int, H: int, I: int, tf32: bool = False, device=None) -> dict:
    """Block sizes and warps, from the call's dims, dtype and float32 precision only (so the order
    of every sum is a function of the call, never of the GPU or of timing). BK, the reduction
    block, depends on the dtype and the precision alone, so a token's bits do not depend on how many
    tokens share its batch.

    * ``device`` without Triton tensor core dots (``fma_only``, NVIDIA below sm_80): ``FMA_RULE``
      for every dtype (64 row tiles, BK 16, no register spills on sm_75). There each output element
      is one fused multiply add chain over the reduction index in order, so these tiles give the
      bits any other tiles give on that device.

    * 16 bit floats: tensor core tiles (the L4 sweep of 2026-11-27). From ``HALF_ROWS`` rows per
      expert the forward's up projection runs 64 x 128 programs (``HALF_UP``), its down projection
      64 x 256 (``HALF_DOWN``), and the backward's da (``HALF_DA``), dx (``HALF_DX``) and gate_up
      weight gradient (``HALF_WGU``) kernels take wider tiles too. L40S at 1500 MHz, bfloat16, 12-09,
      every variant bitwise equal to the old tiles in the forward and every gradient: mixtral T8192
      forward 3.39 -> 2.72 ms, step 11.80 -> 9.19; qwen3 T8192 forward 6.48 -> 5.20, step 22.18 ->
      17.09; mixtral T2048 step 2.72 -> 2.48. Under 512 rows per expert they lost: the backward tiles
      at qwen3 T2048 (256 rows, step 5.12 -> 5.26), the forward tiles in its compiled training step
      (official bench, 5.01 -> 5.21) and at qwen3 T512 (64 rows, forward 1.102 -> 1.112).
    * TF32 float32: tensor cores as well, the same tiles with a 32 wide reduction block.
    * Strict float32 (FMA units): the contraction kernels' measured strict float32 rule
      (kernel/triton_backend._ref_sm_ieee): the widest tile, 128 rows by 256 columns with a 16 wide
      reduction block and 8 warps, so each thread reuses every loaded operand for more outputs; the
      up projection keeps two accumulators (gate and up), so its 128 columns are that same tile. 64
      row tiles when an expert averages under 96 rows (a 128 row tile would be mostly padding). Each
      output element is one fused multiply add chain over the reduction index in order, so the tile
      never changes a bit in this precision. Small grids (128 row tiles of ``T * k`` rows times the
      output column blocks under ``SMALL_GRID_UP`` for the up projection, ``SMALL_GRID_ROWS`` for
      the down, da and dx kernels): that kernel cuts each plan tile into two 64 row programs
      (``_sub``) with 4 warps, so a short batch fills more of the GPU (the L40S sweep of
      2026-12-05: mixtral T512 forward 2.32 -> 1.69 ms, step 4.93 -> 3.52 ms; no effect at large
      grids). A fixed program count from the dims, never the GPU's SM count.
      The da kernel (its epilogue reads h and writes two outputs per element) takes ``DA_TILE`` at
      every batch. Round 2 made it 64 rows by 256 columns on 8 warps: the 128 by 256 tile on 8
      warps, or 64 by 256 on 4, holds three tiles per thread at the epilogue and slows that kernel (isolated L40S
      times, mixtral dims: T512 0.39 -> 0.30 ms, T2048 1.51 -> 0.98, T8192 5.35 -> 3.71; qwen3
      T8192 7.6 -> 6.0). Round 3 (12-07, L40S at 1500 MHz, the benchmark's 0.5 s warm, every
      variant bitwise equal to the old tiles): ``DA_TILE`` 32 rows by 128 columns on 4 warps over 4
      stages and ``WG_TILE``, 128 by 128 weight gradient tiles on 8 warps over 2 stages (twice the
      programs of the 128 by 256 tile, each thread 64 accumulators). Training step (forward and
      backward): mixtral T512 5.24 -> 4.99 ms, T2048 10.91 -> 10.63, T8192 39.48 -> 38.60; qwen3
      T2048 24.06 -> 23.68, T8192 70.13 -> 69.01.
      Under 96 rows per expert (64 row tiles): the up projection takes 128 columns (two 64 x 128
      accumulators on 4 warps) instead of 64, and the weight gradients ``WG_TILE``: qwen3 T512
      forward 4.95 -> 3.62 ms, step 9.58 -> about 8.3 (12-07, same conditions, same bits).
      From ``K_MAJOR_ROWS`` rows per expert on (``tw``), the forward first copies gate_up and down
      to n contiguous layouts (``_k_major``, one transpose launch each) and the up and down kernels
      read those: Triton's strict float32 dot is slow on a k contiguous B operand (a dense 4096 x
      1024 x 7168 product: about 30 against 40 TFLOP/s). The copy costs a fixed time per call (the
      weights' size), the gain grows with the rows, so the rule is rows per expert (mixtral T8192:
      up 9.5 -> 6.0 ms, down 4.4 -> 3.4, copies 1.0). Timed as the benchmark times (each side warmed
      0.5 s, where the L40S runs at its 350 W cap): forward at 256 rows per expert, mixtral T1024
      2.63 -> 2.68 ms and qwen3 T2048 7.93 -> 8.80 (a loss); at 512, mixtral T2048 3.99 -> 3.61
      and qwen3 T4096 13.69 -> 13.06. Same products, same order: no bit changes."""
    if device is not None and fma_only(device):
        return {kk: (dict(v) if isinstance(v, dict) else v) for kk, v in FMA_RULE.items()}
    half = dtype in (torch.bfloat16, torch.float16)
    rows = T * k / max(1, E)                     # average rows per expert
    if half:
        bm = 128 if rows >= 256 else 64
        cfg = dict(BM=bm, BK=64, up=dict(BN=64, num_warps=8 if bm == 128 else 4, num_stages=3),
                   rows=dict(BN=128, num_warps=8 if bm == 128 else 4, num_stages=3),
                   wg=dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3))
        if rows >= HALF_ROWS:
            cfg["up"], cfg["down"] = dict(HALF_UP), dict(HALF_DOWN)
            cfg["da"], cfg["dx"], cfg["wgu"] = dict(HALF_DA), dict(HALF_DX), dict(HALF_WGU)
        return cfg
    if tf32:
        bm = 128 if rows >= 256 else 64
        return dict(BM=bm, BK=32, up=dict(BN=64, num_warps=8 if bm == 128 else 4, num_stages=3),
                    rows=dict(BN=128, num_warps=8 if bm == 128 else 4, num_stages=3),
                    wg=dict(BM=128, BN=128, BK=32, num_warps=4, num_stages=3))
    if rows >= 96:
        cfg = dict(BM=128, BK=16, up=dict(BN=128, num_warps=8, num_stages=3),
                   rows=dict(BN=256, num_warps=8, num_stages=3), wg=dict(WG_TILE))
        tiles = -(-T * k // 128)                 # plan tiles, about (no per expert padding)
        if tiles * -(-I // 128) < SMALL_GRID_UP:
            cfg["up"] = dict(BM=64, BN=128, num_warps=4, num_stages=3)
        for kname, nout in (("down", H), ("dx", H)):
            if tiles * -(-nout // 256) < SMALL_GRID_ROWS:
                cfg[kname] = dict(BM=64, BN=256, num_warps=4, num_stages=3)
        cfg["da"] = dict(DA_TILE)
        if rows >= K_MAJOR_ROWS:
            cfg["tw"] = True
        return cfg
    return dict(BM=64, BK=16, up=dict(BN=128, num_warps=4, num_stages=3),
                rows=dict(BN=128, num_warps=4, num_stages=3), wg=dict(WG_TILE))


def plan(idx: torch.Tensor, E: int, BM: int):
    """(order, inv, offsets, tile_expert, tile_row, bad) of the routing, all on idx's device, no host
    sync. ``bad`` is a 0 dim bool tensor: some index is outside 0..E-1 (those slots are not run).

    On CUDA with Triton: the stable sort, then ``_plan_kernel`` (one launch for what ``plan_torch``
    does in about twenty small torch ops, whose host time left the GPU idle before the first expert
    kernel at small batches); the same integers (tests/test_moe_small_grid.py compares them)."""
    N = idx.numel()
    if not (available() and idx.is_cuda and N > 0):
        return plan_torch(idx, E, BM)
    dev = idx.device
    sorted_e, order = torch.sort(idx.reshape(-1).to(torch.int64), stable=True)
    maxt = (N + BM - 1) // BM + E
    offsets = torch.empty(E + 1, device=dev, dtype=torch.int64)
    scr = torch.empty(2 * E, device=dev, dtype=torch.int64)
    te = torch.empty(maxt, device=dev, dtype=torch.int32)
    tr = torch.empty(maxt, device=dev, dtype=torch.int64)
    inv = torch.empty(N, device=dev, dtype=torch.int64)
    bad = torch.empty((), device=dev, dtype=torch.uint8)
    BLOCK = 1024
    _plan_kernel[(triton.cdiv(N, BLOCK),)](
        sorted_e, order, offsets, scr, te, tr, inv, bad, N, E, maxt, BM, N.bit_length(), E.bit_length(),
        BE=triton.next_power_of_2(E + 1), BT=64, BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)
    return order, inv, offsets, te, tr, bad.view(torch.bool)


def plan_torch(idx: torch.Tensor, E: int, BM: int):
    """``plan`` in torch ops (any device; the reference of ``_plan_kernel``)."""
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


def _prec(dtype: torch.dtype, tf32: bool, fma: bool = False) -> str:
    return "tf32" if (dtype == torch.float32 and tf32 and not fma) else "ieee"


def fma_only(device) -> bool:
    """True on a CUDA device where Triton emits no tensor core dot: NVIDIA below sm_80 (Triton 3.7
    compiles ``tl.dot`` for sm_75 to float32 fused multiply adds, every dtype). Such a device runs
    ``config``'s FMA rule and strict float32 products."""
    dev = torch.device(device)
    if dev.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(dev) < (8, 0)


# da (the rows kernel with the activation backward epilogue, which reads h and writes two outputs per
# element) takes 16 columns: from Triton 3.8 on, its float32 tanh GELU variant at 64 columns on 8
# warps spills 32 B on sm_75 (Triton 3.7.1 did not), and 32 columns still spill 12 B under 3.8.0. At
# 16 columns on 8 warps every activation in float32, float16 and bfloat16 spills nothing, at most 79
# registers (ptxas -v, Triton 3.8.0 and 3.9.0, 2026-12-09). On an FMA only GPU each output is one
# fused multiply add chain over the reduction index in order, so the column count changes no bit.
FMA_RULE = dict(BM=64, BK=16, up=dict(BN=64, num_warps=8, num_stages=2),
                rows=dict(BN=64, num_warps=8, num_stages=2), da=dict(BN=16, num_warps=8, num_stages=2),
                wg=dict(BM=64, BN=128, BK=16, num_warps=8, num_stages=2), rule="fma")

LAUNCHES: dict = {}   # (rule, kernel) -> launches of the tiles method (structural proof of the path taken)


def _sub(BM: int, kc: dict) -> Tuple[int, int]:
    """(sub tiles per plan tile, rows per program) of a row kernel: its config's own ``BM`` (a
    divisor of the plan's tile) cuts each plan tile into that many programs, in row order."""
    bm = int(kc.get("BM", BM))
    if bm <= 0 or BM % bm:
        raise ValueError(f"[TS023] row kernel tile {bm} does not divide the plan tile {BM}")
    return BM // bm, bm


def _k_major(wt: torch.Tensor) -> torch.Tensor:
    """The contiguous [E, N, K] weight ``wt`` as a view of the same shape whose K index is the outer
    one in memory (strides (N*K, 1, N)): one ``_transpose_kernel`` copy. The forward kernels read
    their weight tile as B[kk, n] = wt[e, n, kk]; with n contiguous instead of kk, Triton's strict
    float32 dot runs faster (the L40S sweep of 2026-12-05, docs in ``config``). The copy holds the
    same values, and every product and sum runs as before, so no bit changes."""
    E, N, K = wt.shape
    out = torch.empty(E, K, N, device=wt.device, dtype=wt.dtype)
    if wt.numel():
        _transpose_kernel[(triton.cdiv(N, 64), triton.cdiv(K, 64), E)](wt, out, N, K, N * K, BR=64, BC=64,
                                                                        num_warps=8, enable_fp_fusion=False)
    LAUNCHES[("copy", "transpose")] = LAUNCHES.get(("copy", "transpose"), 0) + 1
    return out.transpose(1, 2)


def _count(cfg: dict, *kernels: str) -> None:
    rule = cfg.get("rule", "mma")
    for kname in kernels:
        LAUNCHES[(rule, kname)] = LAUNCHES.get((rule, kname), 0) + 1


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


def forward(x, idx, w, gate_up, down, act: str, save: bool = False, tf32: bool = False, cfg: Optional[dict] = None,
            flag: Optional[list] = None):
    """out [T, H] in x's dtype, the bad index flag, and (when ``save``) a ``Saved`` for the backward.

    ``cfg``: the block sizes to use instead of ``config`` of this call's dims (the expert parallel
    path passes the single device call's, so every sum runs in that call's order). ``flag``: a list
    that receives ``_early_flag`` of the bad index flag, taken right after the plan (tiles method)."""
    T, H = x.shape
    k = idx.shape[1]
    E, I2, _ = gate_up.shape
    if method(x.dtype, T, k, E, H, I2 // 2) == "segments":
        return _forward_segments(x, idx, w, gate_up, down, act, save, tf32)
    return _forward_tiles(x, idx, w, gate_up, down, act, save, tf32, cfg, flag)


def backward(dout, x, idx, w, gate_up, down, act: str, saved: "Saved", tf32: bool = False,
             cfg: Optional[dict] = None):
    """(dx, dw, d_gate_up, d_down) from the saved forward buffers (``cfg`` as in ``forward``)."""
    if saved.method == "segments":
        return _backward_segments(dout, x, idx, w, gate_up, down, act, saved, tf32)
    return _backward_tiles(dout, x, idx, w, gate_up, down, act, saved.tensors, tf32, cfg)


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


def _forward_tiles(x, idx, w, gate_up, down, act, save, tf32, cfg=None, flag=None):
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
    fma = fma_only(x.device)
    prec = _prec(dt, tf32, fma)
    cfg = cfg or config(dt, T, k, E, H, I, prec == "tf32", device=x.device if fma else None)
    BM, BK = cfg["BM"], cfg["BK"]
    order, inv, offsets, te, tr, bad = plan(idx, E, BM)
    if flag is not None:
        early = _early_flag(bad)
        if early is not None:
            flag.append(early)
    _count(cfg, "up", "rows", "combine")
    nt = te.numel()
    a = torch.empty(N, I, device=x.device, dtype=dt)
    h = torch.empty(N, 2 * I, device=x.device, dtype=dt) if save else a
    up = cfg["up"]
    sub, bmk = _sub(BM, up)
    gw = _k_major(gate_up) if cfg.get("tw") else gate_up
    _up_kernel[(nt * sub, triton.cdiv(I, up["BN"]))](
        x, order, te, tr, offsets, gw, a, h, H, I, k, x.stride(0), gw.stride(0), gw.stride(1),
        a.stride(0), h.stride(0), gw.stride(2), ACT=_ACT_ID[act], SAVE_H=bool(save), PREC=prec, BM=bmk, BN=up["BN"],
        BK=BK, SUB=sub,
        num_warps=up["num_warps"], num_stages=up["num_stages"], enable_fp_fusion=False)
    y = torch.empty(N, H, device=x.device, dtype=dt)
    rc = cfg.get("down", cfg["rows"])
    # y = a @ down[e]^T: B[kk, n] = down[e, n, kk]
    sub, bmk = _sub(BM, rc)
    dw_ = _k_major(down) if cfg.get("tw") else down
    _rows_kernel[(nt * sub, triton.cdiv(H, rc["BN"]))](
        a, order, wf, te, tr, offsets, dw_, y, a, H, I, k, I, a.stride(0), dw_.stride(0), dw_.stride(1),
        dw_.stride(2), y.stride(0), 0, GATHER=False, EPI=0, ACT=0, PREC=prec, BM=bmk, BN=rc["BN"], BK=BK, SUB=sub,
        num_warps=rc["num_warps"], num_stages=rc["num_stages"], enable_fp_fusion=False)
    out = torch.empty(T, H, device=x.device, dtype=dt)
    if T:
        _combine_kernel[(T, triton.cdiv(H, 256))](y, inv, wf, out, H, y.stride(0), out.stride(0), KS=k, HAS_W=True,
                                                  BH=256, num_warps=4, enable_fp_fusion=False)
    saved = Saved("tiles", (order, inv, offsets, te, tr, h, a, y)) if save else None
    return out, bad, saved


def _backward_tiles(dout, x, idx, w, gate_up, down, act, saved, tf32, cfg=None):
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
    fma = fma_only(x.device)
    prec = _prec(dt, tf32, fma)
    cfg = cfg or config(dt, T, k, E, H, I, prec == "tf32", device=x.device if fma else None)
    BM, BK = cfg["BM"], cfg["BK"]
    nt = te.numel()
    _count(cfg, "rowdot", "rows", "rows", "combine", "wgrad", "wgrad")
    dw = torch.empty(T, k, device=x.device, dtype=w.dtype)
    if T:
        _rowdot_kernel[(T,)](dout, y, inv, dw, H, dout.stride(0), y.stride(0), KS=k, BH=256, num_warps=4, enable_fp_fusion=False)
    rc = cfg.get("da", cfg["rows"])
    dh = torch.empty(N, 2 * I, device=x.device, dtype=dt)
    # da = w * (dout[tok] @ down[e]): B[kk, n] = down[e, kk, n]; fused activation backward -> dh
    sub, bmk = _sub(BM, rc)
    _rows_kernel[(nt * sub, triton.cdiv(I, rc["BN"]))](
        dout, order, wf, te, tr, offsets, down, dh, h, I, H, k, I, dout.stride(0), down.stride(0), down.stride(2),
        down.stride(1), dh.stride(0), h.stride(0), GATHER=True, EPI=1, ACT=_ACT_ID[act], PREC=prec, BM=bmk,
        SUB=sub, BN=rc["BN"], BK=BK, num_warps=rc["num_warps"], num_stages=rc["num_stages"], enable_fp_fusion=False)
    # dxs = dh @ gate_up[e]: B[kk, n] = gate_up[e, kk, n]
    dxs = torch.empty(N, H, device=x.device, dtype=dt)
    rc = cfg.get("dx", cfg["rows"])
    sub, bmk = _sub(BM, rc)
    _rows_kernel[(nt * sub, triton.cdiv(H, rc["BN"]))](
        dh, order, wf, te, tr, offsets, gate_up, dxs, dh, H, 2 * I, k, I, dh.stride(0), gate_up.stride(0),
        gate_up.stride(2), gate_up.stride(1), dxs.stride(0), 0, GATHER=False, EPI=0, ACT=0, PREC=prec, BM=bmk,
        SUB=sub, BN=rc["BN"], BK=BK, num_warps=rc["num_warps"], num_stages=rc["num_stages"], enable_fp_fusion=False)
    dx = torch.empty(T, H, device=x.device, dtype=dt)
    if T:
        _combine_kernel[(T, triton.cdiv(H, 256))](dxs, inv, wf, dx, H, dxs.stride(0), dx.stride(0), KS=k,
                                                  HAS_W=False, BH=256, num_warps=4, enable_fp_fusion=False)
    wg = cfg.get("wgd", cfg["wg"])
    d_down = torch.empty(E, H, I, device=x.device, dtype=dt)
    _wgrad_kernel[(E, triton.cdiv(H, wg["BM"]), triton.cdiv(I, wg["BN"]))](
        dout, a, order, wf, offsets, d_down, H, I, k, dout.stride(0), a.stride(0), d_down.stride(0),
        d_down.stride(1), P_GATHER=True, Q_GATHER=False, PREC=prec, BM=wg["BM"], BN=wg["BN"], BK=wg["BK"],
        num_warps=wg["num_warps"], num_stages=wg["num_stages"], enable_fp_fusion=False)
    d_gu = torch.empty(E, 2 * I, H, device=x.device, dtype=dt)
    wg = cfg.get("wgu", cfg["wg"])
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
    if not (x.is_cuda and x.dtype == torch.float32) or fma_only(x.device):
        return False        # no TF32 units below sm_80: the products are strict float32 there
    from ..compiler.runtime import torch_allows_tf32
    return torch_allows_tf32()


def _early_flag(bad: torch.Tensor):
    """(pinned host copy, event) of the bad index flag, enqueued where it is called (right after the
    plan), or None when the stream is being captured into a CUDA graph or not on CUDA. Waiting on
    the event waits for the plan only, not for the expert kernels enqueued after it, so the eager
    call's TS1180 check no longer holds the host until the whole forward has run on the GPU (the
    backward's launches then queue behind the forward instead of after it)."""
    if not bad.is_cuda or torch.cuda.is_current_stream_capturing():
        return None
    host = torch.empty(bad.shape, dtype=bad.dtype, pin_memory=True)
    host.copy_(bad, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    return host, ev


def _raise_bad(bad: torch.Tensor, N: int, E: int, early=None) -> None:
    """TS1180 when some index is outside 0..E-1: one host read, of ``early`` (``_early_flag``) when
    given, else of ``bad`` itself."""
    if early is not None:
        host, ev = early
        ev.synchronize()
        hit = bool(host.item())
    else:
        hit = bool(bad.item())
    if hit:
        raise ValueError(f"[TS1180] expert indices outside 0..{E - 1} in {N} slots")


class _Routed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, w, gate_up, down, act, check):
        tf32 = _tf32_allowed(x)
        need = any(ctx.needs_input_grad[i] for i in (0, 2, 3, 4))
        early = [] if check else None
        out, bad, saved = forward(x, idx, w, gate_up, down, act, save=need, tf32=tf32, flag=early)
        if check:
            _raise_bad(bad, idx.numel(), gate_up.shape[0], early[0] if early else None)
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
    TS1180 (one host read, of a pinned copy of the flag taken right after the plan, so the host does not
    wait for the expert kernels: ``_early_flag``) unless ``check_index`` is False."""
    if x.dim() != 2 or idx.shape[0] != x.shape[0] or w.shape != idx.shape:
        raise ValueError(f"[TS023] routed_experts wants x [T, H], idx and w [T, k]; got {tuple(x.shape)}, "
                         f"{tuple(idx.shape)}, {tuple(w.shape)}")
    if not kernels_take(x, act):
        return _torch_forward(x, idx, w, gate_up, down, act)
    return _Routed.apply(x, idx, w, gate_up, down, act, check_index)


def flops(T: int, k: int, H: int, I: int, train: bool = False) -> float:
    """Matmul FLOPs of the routed experts (2 per multiply add): forward 6 T k H I, backward twice that."""
    f = 2.0 * T * k * (2 * I * H + I * H)
    return f * 3 if train else f
