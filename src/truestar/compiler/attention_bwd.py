"""Compiled ``attention_grad`` (docs/history/TRAINING_LOG.md, Attention backward; the IR op is ir/attention_grad.py).

A flash style backward: nothing score sized is stored or allocated. The probabilities are
recomputed tile by tile from q, k, v and each query row's log sum of exponentials.

CUDA, with the forward's log sum exp (``lse=``, natural log, the value torch's SDPA kernels return;
the compiled training step passes it): two Truestar Triton kernels, each the owner of what it writes.

1. ``_bwd_q``: one program per (query block, batch row), the heaviest (last when causal) first. It
   owns its query rows: it computes ``delta = rowsum(do * o)`` and ``lse2 = lse * log2(e)``, loops
   over the key blocks it sees in increasing order, recomputes ``p = exp2(s - lse2)`` and
   accumulates ``dq += ds k`` with ``ds = p (do v^T - delta)``. It stores dq and, for the second
   kernel, the two float32 rows ``lse2`` and ``delta`` (``[B * H, T]`` each).
2. ``_bwd_kv``: one program per (key block, batch row). It owns its keys: it loops over the query
   blocks that can see them (from the diagonal on when causal) in increasing order, recomputes
   ``p`` from the stored rows and accumulates ``dv += p^T do`` and ``dk += ds^T q``.

Without ``lse`` a third kernel runs first, ``_rowstats`` (one program per query block: an online
pass over the key blocks for ``lse2``, and ``delta``), and ``_bwd_q`` reads its rows. Folding that
pass into ``_bwd_q`` was measured and is slower (RTX 5070 Ti, bfloat16, 512 to 1024 tokens: 4% to
9% on the backward, because the dq tiles are not the row statistics' best tiles), so it is kept
only where the statistics cost one load: with the forward's log sum exp, where two kernels are 3%
to 6% faster than three.

float32 at up to ``DS_MAX_T`` tokens takes the stored schedule instead (five tile products per
pair of tiles, not seven): the row statistics (``_rowdelta`` with the forward's log sum exp,
``_rowstats`` without), then ``_bwd_kv_store``, which is ``_bwd_kv`` that also writes the score
gradients ``ds`` of its tiles to a workspace, then ``_bwd_q_ds`` with one product per tile,
``dq += ds k``. float32 products run on the CUDA cores, where the two saved products cost more than
reading ``ds`` back: measured on an RTX 5070 Ti at [8, 16, 512, 64] causal with the log sum exp,
1.58 ms against 2.46 for the recompute schedule (and 1.93 for the kernel before the recompute
schedule, which stored every head at once). 16 bit products run on the tensor cores and there the
stored schedule measured 15% to 20% slower than recompute (512 to 4096 tokens), so they keep
recompute (``DS_DTYPES``). The workspace is bounded: at most ``DS_WORKSPACE_BYTES`` (64 MiB) of
``[heads, T, T]``, the heads taken in groups that fit (each head is its own set of programs, so
the grouping changes no sum). Its tiles are 32 x 32 with one stage: a 64 x 32 tile beside the
stored tile, or a second stage, spills registers (3.0 and 11 ms for the same call). Which schedule
runs depends on the dtype and the sequence length: never on the batch, the data or the GPU.

Every output element is written by exactly one program and every sum runs in an order fixed by the
block table, which depends on the head dim and the dtype only (no atomics, no autotuning, no split
of the sequence), so the result has the same bits on every call and after a recompile. The number
of pipeline stages is chosen from the GPU's shared memory; it changes how loads overlap, never the
order of a sum, and the tests check the bits are the same at every stage count. float32 products use
IEEE float32 (``tl.dot`` with ``input_precision="ieee"``) unless the program allows TF32; 16 bit
operands multiply in their dtype with float32 accumulation, like the forward kernel.

CPU: the same passes in float32 torch over query blocks of 64 rows (the same formula).
"""

from __future__ import annotations

import math
import os
from typing import List, Optional

import torch

LOG2E = 1.4426950408889634

try:  # Triton is optional (CPU only installs)
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None


# (BM, BN, warps) of each kernel per (dtype, head dim bucket): BM query rows by BN keys. One row per
# dtype so that scripts/sweep_attention_grad.py can set float16 and bfloat16 apart; today they share
# their tiles. float32 tiles are sized for IEEE products on 64 KiB of shared memory (64 x 64 float32
# tiles for dk and dv spilled registers: 48 ms per layer on an L4). 16 bit head dim 64: swept with
# the forward's log sum exp on an RTX 5070 Ti (2026-11-28, B32 x S512 causal plus B16 x S1024 full,
# 3 stages): 64 x 32 for dq and 32 x 64 for dk and dv with 4 warps took 3.31 ms against 4.05 ms for
# the 128 x 64 and 64 x 128 tiles with 8 warps at 2 stages they replace. The sweep on the 26 SM
# laptop GPU (RTX 5060, three shapes, bfloat16 and float16) picked the same pair on two of its six
# rows and 32 x 32 or 32 x 64 tiles with 4 warps on the others, 9% to 26% ahead of the tiles before.
# float32 recompute (sequences past the stored schedule's limit): 32 x 32 for dk and dv; the 64 x 32
# tile it replaces was 2.5x slower on the laptop GPU at [8, 8, 256, 64]. One table for every GPU: a
# table per GPU class would give each class its own bits. Head dim 128 is not swept yet.
TILES = {
    (torch.float32, 64): {"q": (32, 64, 4), "kv": (32, 32, 4), "kv_ds": (32, 32, 4), "q_ds": (32, 32, 4),
                          "rowstats": (64, 64, 4)},
    (torch.float32, 128): {"q": (32, 32, 4), "kv": (32, 32, 4), "kv_ds": (32, 32, 4), "q_ds": (32, 32, 4),
                           "rowstats": (32, 32, 4)},
    (torch.bfloat16, 64): {"q": (64, 32, 4), "kv": (32, 64, 4), "rowstats": (64, 64, 4)},
    (torch.bfloat16, 128): {"q": (128, 32, 8), "kv": (32, 128, 8), "rowstats": (64, 64, 4)},
    (torch.float16, 64): {"q": (64, 32, 4), "kv": (32, 64, 4), "rowstats": (64, 64, 4)},
    (torch.float16, 128): {"q": (128, 32, 8), "kv": (32, 128, 8), "rowstats": (64, 64, 4)},
}


def configs(d: int, dtype: torch.dtype):
    """(BM, BN, warps) per kernel: a function of the head dim (64 and below, or up to 128) and the
    dtype only, never of the data, the GPU or its load, so the summation order is fixed by the
    shapes. ``TILES`` holds the table; scripts/sweep_attention_grad.py (q and kv tiles at 1, 2 and
    3 stages) is queued for an idle GPU and will retune it per dtype (docs/TRAINING.md)."""
    key = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32
    return dict(TILES[(key, 64 if d <= 64 else 128)])


# The stored schedule (float32, the forward's log sum exp given): up to this many bytes of score
# gradients at a time, and only for sequences one head of which fits.
DS_WORKSPACE_BYTES = 64 * 2 ** 20
DS_MAX_T = int(math.isqrt(DS_WORKSPACE_BYTES // 4))        # 4096 tokens
DS_DTYPES = {torch.float32}       # the dtypes that take the stored schedule (measured, docs/TRAINING.md)


def _ds_size(dtype: torch.dtype) -> int:
    return 4 if dtype == torch.float32 else 2


def stores_ds(dtype: torch.dtype, T: int, has_lse: bool = True) -> bool:
    """True when the backward takes the stored schedule: a function of the dtype and the sequence
    length only, so the choice (which fixes the order of the sums) never depends on the batch, the
    data or the GPU. (``has_lse`` is not used: with or without the forward's log sum exp.)"""
    return dtype in DS_DTYPES and 0 < T <= DS_MAX_T


def ds_heads(T: int, heads: int, dtype: torch.dtype = torch.float32) -> int:
    """Heads whose score gradients are held at once."""
    return max(1, min(heads, DS_WORKSPACE_BYTES // (_ds_size(dtype) * T * T)))


def _smem_per_block(device) -> int:
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device.index or 0)
        return int(props["max_shared_mem"])
    except Exception:  # noqa: BLE001
        return 64 * 1024


def stages(d: int, dtype: torch.dtype, smem: int) -> int:
    """Pipeline stages for the gradient kernels: the most, up to 3, whose streamed tiles fit the
    shared memory with room for the products (3 stages measured 3% to 11% faster than 2 for 16 bit
    operands; float32 keeps at most 2, as measured before). It does not change any sum's order."""
    cfg = configs(d, dtype)
    bd = max(16, 1 << (d - 1).bit_length())
    es = 2 if dtype != torch.float32 else 4
    most = 3 if dtype != torch.float32 else 2

    def need(ns: int) -> int:
        worst = 0
        for name in ("kv", "q"):
            bm, bn, _ = cfg[name][:3]
            stream = bm if name == "kv" else bn            # the rows loaded per loop step
            worst = max(worst, ns * 2 * stream * bd * es + 2 * bm * bn * es + 2 * bm * bd * es)
        return worst
    for ns in range(most, 1, -1):
        if need(ns) <= smem:
            return ns
    return 1


if triton is not None:

    @triton.jit
    def _rowstats(Q, K, O, DO, LSE, DELTA, sb, sh, st, ob, oh, ot, H, T, D, qk_scale,
                  CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                  PREC: tl.constexpr):
        pm = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        rm = pm * BM + tl.arange(0, BM)
        rd = tl.arange(0, BD)
        mm = rm < T
        md = rd < D
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        o = tl.load(O + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
        m = tl.full((BM,), float("-inf"), tl.float32)
        l = tl.zeros((BM,), tl.float32)
        hi = tl.minimum((pm + 1) * BM, T) if CAUSAL else T
        for n0 in range(0, hi, BN):
            rn = n0 + tl.arange(0, BN)
            mn = rn < T
            kt = tl.load(K + base + rn[None, :] * st + rd[:, None], mask=mn[None, :] & md[:, None], other=0.0)
            s = tl.dot(q, kt, input_precision=PREC) * qk_scale
            keep = mn[None, :]
            if CAUSAL:
                keep = keep & (rn[None, :] <= rm[:, None])
            s = tl.where(keep, s, float("-inf"))
            mnew = tl.maximum(m, tl.max(s, axis=1))
            l = l * tl.exp2(m - mnew) + tl.sum(tl.exp2(s - mnew[:, None]), axis=1)
            m = mnew
        lse = m + tl.log2(l)
        tl.store(LSE + bh.to(tl.int64) * T + rm, lse, mask=mm)
        tl.store(DELTA + bh.to(tl.int64) * T + rm, delta, mask=mm)

    @triton.jit
    def _kv_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, rd, md, k, v, dk, dv, qk_scale,
                 MASK: tl.constexpr, BM: tl.constexpr, PREC: tl.constexpr):
        # scores transposed ([keys, queries]) so no product result is transposed in registers. Query
        # rows past T load q = do = lse = delta = 0, so their p is 1 and every term they add is 0
        rm = m0 + tl.arange(0, BM)
        mm = rm < T
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        lse = tl.load(LSE + lbase + rm, mask=mm, other=0.0)
        delta = tl.load(DELTA + lbase + rm, mask=mm, other=0.0)
        s = tl.dot(k, tl.trans(q), input_precision=PREC) * qk_scale          # [BN, BM]
        p = tl.exp2(s - lse[None, :])
        if MASK:   # the causal diagonal
            p = tl.where(rn[:, None] <= rm[None, :], p, 0.0)
        dv += tl.dot(p.to(do.dtype), do, input_precision=PREC)
        dp = tl.dot(v, tl.trans(do), input_precision=PREC)
        ds = p * (dp - delta[None, :])
        dk += tl.dot(ds.to(q.dtype), q, input_precision=PREC)
        return dk, dv

    @triton.jit
    def _bwd_kv_one(pn, bh, Q, K, V, DO, LSE, DELTA, DK, DV, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, scale,
                CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                PREC: tl.constexpr):
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        lbase = bh.to(tl.int64) * T
        rn = pn * BN + tl.arange(0, BN)
        rd = tl.arange(0, BD)
        mn = rn < T
        md = rd < D
        k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        v = tl.load(V + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        dk = tl.zeros((BN, BD), tl.float32)
        dv = tl.zeros((BN, BD), tl.float32)
        if CAUSAL:
            lo = (pn * BN // BM) * BM                        # first query block that sees a key here
            full = tl.cdiv(pn * BN + BN - 1, BM) * BM        # first query block that sees all of them
            full = tl.minimum(full, tl.cdiv(T, BM) * BM)
            for m0 in range(lo, full, BM):
                dk, dv = _kv_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, rd, md, k, v,
                                  dk, dv, qk_scale, True, BM, PREC)
        else:
            full = 0
        for m0 in range(full, T, BM):
            dk, dv = _kv_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, rd, md, k, v,
                              dk, dv, qk_scale, False, BM, PREC)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        msk = mn[:, None] & md[None, :]
        tl.store(DK + gbase + rn[:, None] * gt + rd[None, :], (dk * scale).to(DK.dtype.element_ty), mask=msk)
        tl.store(DV + gbase + rn[:, None] * gt + rd[None, :], dv.to(DV.dtype.element_ty), mask=msk)

    @triton.jit
    def _bwd_kv(Q, K, V, DO, LSE, DELTA, DK, DV, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, scale,
                CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                PREC: tl.constexpr, PAIR: tl.constexpr):
        # PAIR (causal): this program also takes the mirror block, so every program has the same
        # number of tiles; each block is computed exactly as alone (same loops, same sums)
        pid = tl.program_id(0)
        blk = pid
        bh = tl.program_id(1)
        _bwd_kv_one(blk, bh, Q, K, V, DO, LSE, DELTA, DK, DV, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, scale, CAUSAL, BM, BN, BD, PREC)
        if PAIR:
            mirror = tl.cdiv(T, BN) - 1 - pid
            if mirror != pid:
                _bwd_kv_one(mirror, bh, Q, K, V, DO, LSE, DELTA, DK, DV, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, scale, CAUSAL, BM, BN, BD, PREC)

    @triton.jit
    def _q_tile(K, V, base, st, T, n0, rm, rd, md, q, do, lse, delta, dq, qk_scale,
                CAUSAL_MASK: tl.constexpr, TAIL_MASK: tl.constexpr, BN: tl.constexpr, PREC: tl.constexpr):
        rn = n0 + tl.arange(0, BN)
        mn = rn < T
        k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        v = tl.load(V + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision=PREC) * qk_scale
        p = tl.exp2(s - lse[:, None])
        if CAUSAL_MASK:
            p = tl.where(rn[None, :] <= rm[:, None], p, 0.0)
        if TAIL_MASK:   # keys past T: exp2(-lse) could overflow, so drop them explicitly
            p = tl.where(mn[None, :], p, 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision=PREC)
        ds = p * (dp - delta[:, None])
        return dq + tl.dot(ds.to(k.dtype), k, input_precision=PREC)

    @triton.jit
    def _bwd_q_one(pm, bh, Q, K, V, O, DO, LIN, LSE, DELTA, DQ, sb, sh, st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D,
               qk_scale, scale,
               CAUSAL: tl.constexpr, HAS_LSE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BD: tl.constexpr, PREC: tl.constexpr):
        nq = tl.cdiv(T, BM)
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        rm = pm * BM + tl.arange(0, BM)
        rd = tl.arange(0, BD)
        mm = rm < T
        md = rd < D
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        # With the forward's log sum exp (natural log) this program computes the statistics of the
        # rows it owns, delta = rowsum(o * do) and lse2, and leaves them for the dk and dv kernel;
        # without it _rowstats ran first and both are read.
        if HAS_LSE:
            o = tl.load(O + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
            delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
        if HAS_LSE:
            lin = tl.load(LIN + b.to(tl.int64) * lb + h.to(tl.int64) * lh + rm, mask=mm, other=0.0)
            lse = lin.to(tl.float32) * 1.4426950408889634
            tl.store(LSE + bh.to(tl.int64) * T + rm, lse, mask=mm)
            tl.store(DELTA + bh.to(tl.int64) * T + rm, delta, mask=mm)
        else:
            lse = tl.load(LSE + bh.to(tl.int64) * T + rm, mask=mm, other=0.0)
            delta = tl.load(DELTA + bh.to(tl.int64) * T + rm, mask=mm, other=0.0)
        dq = tl.zeros((BM, BD), tl.float32)
        if CAUSAL:
            hi = tl.minimum((pm + 1) * BM, T)
            full = (pm * BM // BN) * BN                  # key blocks wholly at or below the diagonal
            for n0 in range(0, full, BN):
                dq = _q_tile(K, V, base, st, T, n0, rm, rd, md, q, do, lse, delta, dq, qk_scale,
                             False, False, BN, PREC)
            for n0 in range(full, hi, BN):
                dq = _q_tile(K, V, base, st, T, n0, rm, rd, md, q, do, lse, delta, dq, qk_scale,
                             True, True, BN, PREC)
        else:
            full = (T // BN) * BN
            for n0 in range(0, full, BN):
                dq = _q_tile(K, V, base, st, T, n0, rm, rd, md, q, do, lse, delta, dq, qk_scale,
                             False, False, BN, PREC)
            for n0 in range(full, T, BN):
                dq = _q_tile(K, V, base, st, T, n0, rm, rd, md, q, do, lse, delta, dq, qk_scale,
                             False, True, BN, PREC)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        tl.store(DQ + gbase + rm[:, None] * gt + rd[None, :], (dq * scale).to(DQ.dtype.element_ty),
                 mask=mm[:, None] & md[None, :])


if triton is not None:

    @triton.jit
    def _bwd_q(Q, K, V, O, DO, LIN, LSE, DELTA, DQ, sb, sh, st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D,
               qk_scale, scale,
               CAUSAL: tl.constexpr, HAS_LSE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BD: tl.constexpr, PREC: tl.constexpr, PAIR: tl.constexpr):
        # PAIR (causal): this program also takes the mirror block, so every program has the same
        # number of tiles; each block is computed exactly as alone (same loops, same sums)
        pid = tl.program_id(0)
        blk = tl.cdiv(T, BM) - 1 - pid if CAUSAL and not PAIR else pid   # heaviest query block first
        bh = tl.program_id(1)
        _bwd_q_one(blk, bh, Q, K, V, O, DO, LIN, LSE, DELTA, DQ, sb, sh, st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D, qk_scale, scale, CAUSAL, HAS_LSE, BM, BN, BD, PREC)
        if PAIR:
            mirror = tl.cdiv(T, BM) - 1 - pid
            if mirror != pid:
                _bwd_q_one(mirror, bh, Q, K, V, O, DO, LIN, LSE, DELTA, DQ, sb, sh, st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D, qk_scale, scale, CAUSAL, HAS_LSE, BM, BN, BD, PREC)

    @triton.jit
    def _rowdelta(O, DO, LIN, LSE, DELTA, ob, oh, ot, lb, lh, H, T, D,
                  BM: tl.constexpr, BD: tl.constexpr):
        pm = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        rm = pm * BM + tl.arange(0, BM)
        rd = tl.arange(0, BD)
        mm = rm < T
        md = rd < D
        o = tl.load(O + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
        lse = tl.load(LIN + b.to(tl.int64) * lb + h.to(tl.int64) * lh + rm, mask=mm, other=0.0)
        tl.store(LSE + bh.to(tl.int64) * T + rm, lse.to(tl.float32) * 1.4426950408889634, mask=mm)
        tl.store(DELTA + bh.to(tl.int64) * T + rm, delta, mask=mm)

    @triton.jit
    def _kv_store_tile(Q, DO, LSE, DELTA, DS, base, obase, st, ot, lbase, dsbase, T, m0, rn, mn, rd, md, k, v, dk, dv,
                       qk_scale, MASK: tl.constexpr, BM: tl.constexpr, PREC: tl.constexpr):
        # as _kv_tile, and the tile's score gradients are stored
        rm = m0 + tl.arange(0, BM)
        mm = rm < T
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        lse = tl.load(LSE + lbase + rm, mask=mm, other=0.0)
        delta = tl.load(DELTA + lbase + rm, mask=mm, other=0.0)
        s = tl.dot(k, tl.trans(q), input_precision=PREC) * qk_scale          # [BN, BM]
        p = tl.exp2(s - lse[None, :])
        keep = mn[:, None] & mm[None, :]
        if MASK:   # the causal diagonal
            keep = keep & (rn[:, None] <= rm[None, :])
            p = tl.where(rn[:, None] <= rm[None, :], p, 0.0)
        dv += tl.dot(p.to(do.dtype), do, input_precision=PREC)
        dp = tl.dot(v, tl.trans(do), input_precision=PREC)
        ds = p * (dp - delta[None, :])
        # [queries, keys] of this head: each entry written once, by the program that owns its key
        tl.store(DS + dsbase + rm[None, :].to(tl.int64) * T + rn[:, None], ds.to(DS.dtype.element_ty), mask=keep)
        dk += tl.dot(ds.to(q.dtype), q, input_precision=PREC)
        return dk, dv

    @triton.jit
    def _bwd_kv_store_one(pn, local, Q, K, V, DO, LSE, DELTA, DK, DV, DS, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, BH0,
                      qk_scale, scale,
                      CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                      PREC: tl.constexpr):
        bh = local + BH0
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        lbase = bh.to(tl.int64) * T
        dsbase = local.to(tl.int64) * T * T
        rn = pn * BN + tl.arange(0, BN)
        rd = tl.arange(0, BD)
        mn = rn < T
        md = rd < D
        k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        v = tl.load(V + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        dk = tl.zeros((BN, BD), tl.float32)
        dv = tl.zeros((BN, BD), tl.float32)
        if CAUSAL:
            lo = (pn * BN // BM) * BM
            full = tl.cdiv(pn * BN + BN - 1, BM) * BM
            full = tl.minimum(full, tl.cdiv(T, BM) * BM)
            for m0 in range(lo, full, BM):
                dk, dv = _kv_store_tile(Q, DO, LSE, DELTA, DS, base, obase, st, ot, lbase, dsbase, T, m0, rn, mn, rd,
                                        md, k, v, dk, dv, qk_scale, True, BM, PREC)
        else:
            full = 0
        for m0 in range(full, T, BM):
            dk, dv = _kv_store_tile(Q, DO, LSE, DELTA, DS, base, obase, st, ot, lbase, dsbase, T, m0, rn, mn, rd,
                                    md, k, v, dk, dv, qk_scale, False, BM, PREC)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        msk = mn[:, None] & md[None, :]
        tl.store(DK + gbase + rn[:, None] * gt + rd[None, :], (dk * scale).to(DK.dtype.element_ty), mask=msk)
        tl.store(DV + gbase + rn[:, None] * gt + rd[None, :], dv.to(DV.dtype.element_ty), mask=msk)

    @triton.jit
    def _bwd_kv_store(Q, K, V, DO, LSE, DELTA, DK, DV, DS, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, BH0,
                      qk_scale, scale,
                      CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                      PREC: tl.constexpr, PAIR: tl.constexpr):
        # PAIR (causal): this program also takes the mirror block, so every program has the same
        # number of tiles; each block is computed exactly as alone (same loops, same sums)
        pid = tl.program_id(0)
        blk = pid
        local = tl.program_id(1)
        _bwd_kv_store_one(blk, local, Q, K, V, DO, LSE, DELTA, DK, DV, DS, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, BH0, qk_scale, scale, CAUSAL, BM, BN, BD, PREC)
        if PAIR:
            mirror = tl.cdiv(T, BN) - 1 - pid
            if mirror != pid:
                _bwd_kv_store_one(mirror, local, Q, K, V, DO, LSE, DELTA, DK, DV, DS, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, BH0, qk_scale, scale, CAUSAL, BM, BN, BD, PREC)

    @triton.jit
    def _bwd_q_ds_one(pm, local, DS, K, DQ, sb, sh, st, gb, gh, gt, H, T, D, BH0, scale,
                  CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                  PREC: tl.constexpr):
        # dq = ds k per query block, the key blocks in increasing order; entries above the diagonal
        # (never written) are masked on the load, so only written entries are read
        nq = tl.cdiv(T, BM)
        bh = local + BH0
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        rm = pm * BM + tl.arange(0, BM)
        rd = tl.arange(0, BD)
        mm = rm < T
        md = rd < D
        dsb = DS + local.to(tl.int64) * T * T + rm[:, None].to(tl.int64) * T
        dq = tl.zeros((BM, BD), tl.float32)
        hi = tl.minimum((pm + 1) * BM, T) if CAUSAL else T
        for n0 in range(0, hi, BN):
            rn = n0 + tl.arange(0, BN)
            mn = rn < T
            keep = mm[:, None] & mn[None, :]
            if CAUSAL:
                keep = keep & (rn[None, :] <= rm[:, None])
            ds = tl.load(dsb + rn[None, :], mask=keep, other=0.0)
            k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
            dq = tl.dot(ds.to(k.dtype), k, dq, input_precision=PREC)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        tl.store(DQ + gbase + rm[:, None] * gt + rd[None, :], (dq * scale).to(DQ.dtype.element_ty),
                 mask=mm[:, None] & md[None, :])


    @triton.jit
    def _bwd_q_ds(DS, K, DQ, sb, sh, st, gb, gh, gt, H, T, D, BH0, scale,
                  CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                  PREC: tl.constexpr, PAIR: tl.constexpr):
        # PAIR (causal): this program also takes the mirror block, so every program has the same
        # number of tiles; each block is computed exactly as alone (same loops, same sums)
        pid = tl.program_id(0)
        blk = tl.cdiv(T, BM) - 1 - pid if CAUSAL and not PAIR else pid   # heaviest query block first
        local = tl.program_id(1)
        _bwd_q_ds_one(blk, local, DS, K, DQ, sb, sh, st, gb, gh, gt, H, T, D, BH0, scale, CAUSAL, BM, BN, BD, PREC)
        if PAIR:
            mirror = tl.cdiv(T, BM) - 1 - pid
            if mirror != pid:
                _bwd_q_ds_one(mirror, local, DS, K, DQ, sb, sh, st, gb, gh, gt, H, T, D, BH0, scale, CAUSAL, BM, BN, BD, PREC)

def pairs(causal: bool) -> bool:
    """Causal launches pair block i with block n - 1 - i in one program (the kernels' PAIR), so every
    program has n + 1 tiles instead of 1 to n and a launch no longer waits for its longest program
    (a causal backward cost 0.89x of the full one at 4096 tokens in float32 without it, 2026-11-29).
    Each block is computed exactly as alone, so the bits do not change. TRUESTAR_ATTENTION_PAIR=0
    launches one block per program (for the bitwise test and the before/after benchmark)."""
    return causal and os.environ.get("TRUESTAR_ATTENTION_PAIR", "1") != "0"


def _grid(blocks: int, causal: bool) -> int:
    return triton.cdiv(blocks, 2) if pairs(causal) else blocks


def _as4(x: torch.Tensor) -> torch.Tensor:
    """[B, H, T, D] with unit stride on D."""
    if x.dim() == 3:
        x = x.unsqueeze(0)
    elif x.dim() > 4:
        x = x.reshape((-1,) + tuple(x.shape[-3:]))
    if x.stride(-1) != 1:
        x = x.contiguous()
    return x


def workspace_bytes(q, k, v, o, do, has_lse: bool = False) -> List[int]:
    """Bytes of each temporary _triton allocates for these operands (meta tensors are fine), for the
    memory planner: copies of operands whose strides it cannot read in place and the row statistics
    (two float32 rows). Nothing score sized."""
    if q.dim() < 2 or q.shape[-1] > 128 or q.numel() == 0:
        return []

    def as4(x):
        if x.dim() == 3:
            x = x.unsqueeze(0)
        elif x.dim() > 4:
            x = x.reshape((-1,) + tuple(x.shape[-3:]))
        return x

    q4, k4, v4, o4, do4 = (as4(t) for t in (q, k, v, o, do))
    out = []
    copied = set()
    for name, t in zip("qkvod", (q4, k4, v4, o4, do4)):
        if t.stride(-1) != 1:
            out.append(t.numel() * t.element_size())
            copied.add(name)
    if not (q4.stride() == k4.stride() == v4.stride()) and not copied & set("qkv"):
        out += [t.numel() * t.element_size() for t in (q4, k4, v4) if not t.is_contiguous()]
    if o4.stride() != do4.stride() and not copied & set("od"):
        out += [t.numel() * t.element_size() for t in (o4, do4) if not t.is_contiguous()]
    B, H, T, _ = q4.shape
    out += [B * H * T * 4, B * H * T * 4]
    if stores_ds(q.dtype, T, has_lse):     # and the score gradients of the heads held at once
        out.append(ds_heads(T, B * H, q.dtype) * T * T * _ds_size(q.dtype))
    return out


def _lse4(lse: torch.Tensor, B: int, H: int, T: int) -> torch.Tensor:
    """The forward's log sum exp as [B, H, T'] (T' >= T, unit stride on T): torch's flash kernel
    pads its rows, so only the first T entries of each row are read."""
    if lse.dim() == 2:
        lse = lse.unsqueeze(0)
    elif lse.dim() > 3:
        lse = lse.reshape((-1,) + tuple(lse.shape[-2:]))
    if tuple(lse.shape[:2]) != (B, H) or lse.shape[2] < T:
        raise ValueError(f"lse must be [.., H, T] = [{B}, {H}, {T}], got {tuple(lse.shape)}")
    if lse.stride(-1) != 1:
        lse = lse.contiguous()
    return lse


def _triton_ds(q4, k4, v4, o4, do4, lin, out, scale, causal, tf32, cfg, events, num_stages):
    """The stored schedule (``stores_ds``): dk, dv and the score gradients per key block, then dq
    from them, a group of heads at a time."""
    B, H, T, D = q4.shape
    BD = max(16, 1 << (D - 1).bit_length())
    cfg = {**configs(D, q4.dtype), **(cfg or {})}
    # one stage: a second stage of the streamed float32 tiles spills registers beside the stored tile
    # (measured 11 ms against 3 at [8, 16, 512, 64]); the stage count never changes a sum's order
    ns = num_stages or 1
    prec = "tf32" if tf32 and q4.dtype == torch.float32 else "ieee"
    sb, sh, st, _ = q4.stride()
    ob, oh, ot, _ = o4.stride()
    gb, gh, gt, _ = out[0].stride()
    qk_scale = float(scale) * LOG2E
    heads = ds_heads(T, B * H, q4.dtype)
    # in the operands' dtype: the recompute schedule rounds ds to it for the dq product as well
    ds = torch.empty((heads, T, T), dtype=q4.dtype, device=q4.device)
    lse2 = torch.empty((B * H, T), dtype=torch.float32, device=q4.device)
    delta = torch.empty_like(lse2)
    _mark(events)
    RM, RN, rw = cfg["rowstats"]
    if lin is None:
        _rowstats[(triton.cdiv(T, RM), B * H)](q4, k4, o4, do4, lse2, delta, sb, sh, st, ob, oh, ot, H, T, D,
                                              qk_scale, CAUSAL=causal, BM=RM, BN=RN, BD=BD, PREC=prec,
                                              num_warps=rw, num_stages=1, enable_fp_fusion=False)
    else:
        _rowdelta[(triton.cdiv(T, RM), B * H)](o4, do4, lin, lse2, delta, ob, oh, ot, lin.stride(0), lin.stride(1),
                                              H, T, D, BM=RM, BD=BD, num_warps=rw, num_stages=1,
                                              enable_fp_fusion=False)
    for bh0 in range(0, B * H, heads):
        n = min(heads, B * H - bh0)
        BM, BN, w = cfg.get("kv_ds") or cfg["kv"]
        _bwd_kv_store[(_grid(triton.cdiv(T, BN), causal), n)](q4, k4, v4, do4, lse2, delta, out[1], out[2], ds, sb, sh, st, ob, oh,
                                              ot, gb, gh, gt, H, T, D, bh0, qk_scale,
                                              float(scale), CAUSAL=causal, BM=BM, BN=BN, BD=BD, PREC=prec,
                                              PAIR=pairs(causal), num_warps=w, num_stages=ns,
                                              enable_fp_fusion=False)
        if bh0 == 0:
            _mark(events)
        BM, BN, w = cfg.get("q_ds") or cfg["q"]
        _bwd_q_ds[(_grid(triton.cdiv(T, BM), causal), n)](ds, k4, out[0], sb, sh, st, gb, gh, gt, H, T, D, bh0,
                                          float(scale), CAUSAL=causal, BM=BM, BN=BN, BD=BD, PREC=prec,
                                          PAIR=pairs(causal), num_warps=w,
                                          num_stages=ns, enable_fp_fusion=False)
    _mark(events)
    return out


def _triton(q, k, v, o, do, scale: float, causal: bool, tf32: bool, cfg=None, events=None,
            lse: Optional[torch.Tensor] = None, num_stages: Optional[int] = None,
            use_ds: bool = True) -> torch.Tensor:
    """``cfg`` overrides the block table, ``num_stages`` the stage count and ``events`` (a list)
    collects one CUDA event before and after each kernel (with ``lse``: before dq, between, after
    dk and dv; without it one more after the row statistics, which run first; in the stored schedule
    before, after the first dk and dv launch, at the end),
    ``use_ds=False`` keeps the recompute schedule: for scripts/bench_attention_grad.py and the tests only."""
    shape = q.shape
    q4, k4, v4, o4, do4 = (_as4(t) for t in (q, k, v, o, do))
    if not (q4.stride() == k4.stride() == v4.stride()):
        q4, k4, v4 = q4.contiguous(), k4.contiguous(), v4.contiguous()
    if o4.stride() != do4.stride():
        o4, do4 = o4.contiguous(), do4.contiguous()
    B, H, T, D = q4.shape
    out = torch.empty((3,) + tuple(q4.shape), dtype=q.dtype, device=q.device)
    if stores_ds(q.dtype, T) and use_ds:
        return _triton_ds(q4, k4, v4, o4, do4, None if lse is None else _lse4(lse, B, H, T), out, scale, causal,
                          tf32, cfg, events, num_stages).reshape((3,) + tuple(shape))
    lse2 = torch.empty((B * H, T), dtype=torch.float32, device=q.device)
    delta = torch.empty_like(lse2)
    BD = max(16, 1 << (D - 1).bit_length())
    cfg = {**configs(D, q.dtype), **(cfg or {})}
    ns = num_stages or stages(D, q.dtype, _smem_per_block(q.device))
    prec = "tf32" if tf32 and q.dtype == torch.float32 else "ieee"
    sb, sh, st, _ = q4.stride()
    ob, oh, ot, _ = o4.stride()
    gb, gh, gt, _ = out[0].stride()
    qk_scale = float(scale) * LOG2E
    # dq first: its programs own the query rows and leave lse2 and delta for the dk and dv kernel
    BM, BN, w = cfg["q"]
    _mark(events)
    if lse is None:
        lin, lb, lh = lse2, 0, 0
        RM, RN, rw = cfg["rowstats"]
        _rowstats[(triton.cdiv(T, RM), B * H)](q4, k4, o4, do4, lse2, delta, sb, sh, st, ob, oh, ot, H, T, D,
                                              qk_scale, CAUSAL=causal, BM=RM, BN=RN, BD=BD, PREC=prec,
                                              num_warps=rw, num_stages=1, enable_fp_fusion=False)
        _mark(events)
    else:
        lin = _lse4(lse, B, H, T)
        lb, lh = lin.stride(0), lin.stride(1)
    _bwd_q[(_grid(triton.cdiv(T, BM), causal), B * H)](q4, k4, v4, o4, do4, lin, lse2, delta, out[0], sb, sh,
                                       st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D, qk_scale, float(scale),
                                       CAUSAL=causal, HAS_LSE=lse is not None, BM=BM, BN=BN, BD=BD, PREC=prec,
                                       PAIR=pairs(causal), num_warps=w, num_stages=ns, enable_fp_fusion=False)
    _mark(events)
    BM, BN, w = cfg["kv"]
    _bwd_kv[(_grid(triton.cdiv(T, BN), causal), B * H)](q4, k4, v4, do4, lse2, delta, out[1], out[2], sb, sh,
                                        st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, float(scale),
                                        CAUSAL=causal, BM=BM, BN=BN, BD=BD, PREC=prec, PAIR=pairs(causal),
                                        num_warps=w, num_stages=ns, enable_fp_fusion=False)
    _mark(events)
    return out.reshape((3,) + tuple(shape))


def _mark(events) -> None:
    if events is not None:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events.append(e)


def _blocked_torch(q, k, v, o, do, scale: float, causal: bool, block: int = 64,
                   lse: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The passes in float32 torch, query blocks of ``block`` rows in increasing order. With ``lse``
    (natural log, [.., T]) the probabilities are ``exp(s - lse)`` instead of a softmax of the block."""
    dt = q.dtype
    q, k, v, o, do = (t.float() for t in (q, k, v, o, do))
    T = q.shape[-2]
    delta = (o * do).sum(-1, keepdim=True)
    if lse is not None:
        lse = lse.float()[..., :T].reshape(q.shape[:-1] + (1,))
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    for m0 in range(0, T, block):
        m1 = min(T, m0 + block)
        hi = m1 if causal else T
        s = torch.matmul(q[..., m0:m1, :], k[..., :hi, :].transpose(-1, -2)) * scale
        if causal:
            rows = torch.arange(m0, m1, device=q.device)[:, None]
            cols = torch.arange(hi, device=q.device)[None, :]
            s = s.masked_fill(cols > rows, -math.inf)
        p = torch.softmax(s, dim=-1) if lse is None else torch.exp(s - lse[..., m0:m1, :])
        dob = do[..., m0:m1, :]
        dv[..., :hi, :] += torch.matmul(p.transpose(-1, -2), dob)
        ds = p * (torch.matmul(dob, v[..., :hi, :].transpose(-1, -2)) - delta[..., m0:m1, :])
        dq[..., m0:m1, :] = torch.matmul(ds, k[..., :hi, :]) * scale
        dk[..., :hi, :] += torch.matmul(ds.transpose(-1, -2), q[..., m0:m1, :]) * scale
    return torch.stack([dq, dk, dv]).to(dt)


def attention_grad(q, k, v, o, do, scale: float, causal: bool, tf32: bool = False,
                   lse: Optional[torch.Tensor] = None) -> torch.Tensor:
    """dq, dk and dv stacked. ``lse`` (optional): the forward's natural log sum exp of the scaled,
    masked scores per query row, ``[.., H, T]`` float32 (a padded last dim is fine); with it the row
    statistics pass reads it instead of recomputing it from q and k."""
    if q.device.type == "meta":
        return torch.empty((3,) + tuple(q.shape), dtype=q.dtype, device="meta")
    if q.device.type == "cuda" and triton is not None and q.shape[-1] <= 128 and q.numel() > 0:
        return _triton(q, k, v, o, do, scale, causal, tf32, lse=lse)
    return _blocked_torch(q, k, v, o, do, scale, causal, lse=lse)


def tolerance_length(shape) -> int:
    """The longest sum of the op (for the kernel layer's growth factor)."""
    dims: List[int] = [d if isinstance(d, int) else 1024 for d in shape[-2:]]
    return max(dims)
