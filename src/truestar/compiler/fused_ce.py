"""Compiled ``fused_cross_entropy`` (EW-12; the IR op and its semantics are in ir/fused_ce.py).

Forward on CUDA: one Triton program per row of logits computes
``log(sum(exp(logits - max))) + max - logits[target]`` in chunks of at most ``CHUNK`` classes
(an online max and sum, so any class count fits), without materializing the [N, C]
log_softmax. The arithmetic is float32 for float32 and narrower logits and float64 for float64;
the per row losses are summed in that precision and rounded once to the logits dtype.
Offsets are 64 bit and both strides are honored, so a non contiguous or very large logits
tensor is read in place.

The backward is emitted as standard IR ops (``softmax(logits) - one_hot``) that the compiler
fuses normally (the grad rule is in ir/fused_ce.py).

CPU fallback: the same formulas through torch, float32 for float32 and narrower logits, float64
for float64.
"""

from __future__ import annotations

import torch

from .. import softmax_stable as _stable
from ..ir import fused_ce as _ir

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except Exception:  # noqa: BLE001
    triton = None

CHUNK = 4096   # classes per step of the online max and sum


def _next_pow2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


if triton is not None:

    @triton.jit
    def _ce_count(TARGET, N, IGNORE, OUT, LOW, BLOCK: tl.constexpr):
        """The scalars of a mean loss in one launch: OUT = [count, 1 / max(count, 1), LOW,
        (1 / max(count, 1)) / LOW] in float32, count = the targets that are not IGNORE. The count is
        an integer sum (exact); the divisions round to nearest (IEEE), as torch's reciprocal and
        division do, so these are the bits of the torch ops they replace."""
        acc = tl.zeros((BLOCK,), tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            t = tl.load(TARGET + offs, mask=offs < N, other=IGNORE)
            acc += (t != IGNORE).to(tl.int32)
        cnt = tl.sum(acc, axis=0).to(tl.float32)
        inv = tl.div_rn(tl.full((), 1.0, tl.float32), tl.maximum(cnt, 1.0))
        low = tl.full((), LOW, tl.float32)
        tl.store(OUT + 0, cnt)
        tl.store(OUT + 1, inv)
        tl.store(OUT + 2, low)
        tl.store(OUT + 3, tl.div_rn(inv, low))

    @triton.jit
    def _ce_check(TARGET, N, C, IGNORE, FLAG, FIRST: tl.constexpr, BLOCK: tl.constexpr):
        """FLAG = (FIRST ? 0 : FLAG) | any(target outside [0, C) and not IGNORE), one launch."""
        bad = tl.zeros((BLOCK,), tl.int32)
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            t = tl.load(TARGET + offs, mask=offs < N, other=IGNORE)
            bad |= (((t < 0) | (t >= C)) & (t != IGNORE)).to(tl.int32)
        hit = tl.max(bad, axis=0)
        if FIRST:
            tl.store(FLAG, hit.to(tl.uint8))
        else:
            tl.store(FLAG, (tl.load(FLAG).to(tl.int32) | hit).to(tl.uint8))

    @triton.jit
    def _fused_ce_fwd(LOGITS, TARGET, LOSS, IGNORE, C, stride_n, stride_c, GRAD, INV, grad_stride_n,
                      BLOCK_C: tl.constexpr, F64: tl.constexpr, GRADS: tl.constexpr, ONE: tl.constexpr = False):
        # ONE: the row is one chunk (C <= BLOCK_C). Its logits are loaded once and kept for the
        # gradient pass instead of loaded again: the same numbers in the same block and the same
        # arithmetic, so the same bits, one read of the row less (the Llama head's float32 logits,
        # 2040 x 4096: 33 MB less per step)
        row = tl.program_id(0).to(tl.int64)
        tgt = tl.load(TARGET + row).to(tl.int64)
        counted = tgt != IGNORE
        hit = counted & (tgt >= 0) & (tgt < C)
        base = LOGITS + row * stride_n
        if F64:
            m = tl.full((), float("-inf"), tl.float64)
            s = tl.zeros((), tl.float64)
            s_ex = tl.zeros((), tl.float64)
        else:
            m = tl.full((), float("-inf"), tl.float32)
            s = tl.zeros((), tl.float32)
            s_ex = tl.zeros((), tl.float32)
        nan_seen = tl.zeros((), tl.int32)
        # s_ex: the sum without the target's term. Where the target holds more than half the mass
        # (its term above s_ex) the loss is log1p(s_ex / e_t) and the target's gradient -s_ex / s:
        # lse - x_t and p_t - 1 are 0 there once 1 + s_ex / e_t rounds to 1, while the other
        # classes keep their gradients (softmax_stable.py). Every other row keeps its bits.
        if ONE:
            offs1 = tl.arange(0, BLOCK_C).to(tl.int64)
            mask1 = offs1 < C
            x1 = tl.load(base + offs1 * stride_c, mask=mask1, other=float("-inf"))
            x1 = x1.to(tl.float64) if F64 else x1.to(tl.float32)
            nan_seen += tl.sum((x1 != x1).to(tl.int32), axis=0)
            m_new = tl.maximum(m, tl.max(x1, axis=0))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            e1 = tl.exp(x1 - m_safe)
            s = s * tl.exp(m - m_safe) + tl.sum(e1, axis=0)
            s_ex = s_ex * tl.exp(m - m_safe) + tl.sum(tl.where(offs1 == tgt, 0.0, e1), axis=0)
            m = m_new
        else:
            for start in range(0, C, BLOCK_C):
                offs = start + tl.arange(0, BLOCK_C).to(tl.int64)
                mask = offs < C
                x = tl.load(base + offs * stride_c, mask=mask, other=float("-inf"))
                x = x.to(tl.float64) if F64 else x.to(tl.float32)
                nan_seen += tl.sum((x != x).to(tl.int32), axis=0)
                m_new = tl.maximum(m, tl.max(x, axis=0))
                # a running max of -inf (every class so far -inf) would make exp(-inf - -inf) = NaN
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                ex = tl.exp(x - m_safe)
                s = s * tl.exp(m - m_safe) + tl.sum(ex, axis=0)
                s_ex = s_ex * tl.exp(m - m_safe) + tl.sum(tl.where(offs == tgt, 0.0, ex), axis=0)
                m = m_new
        m_safe = tl.where(m == float("-inf"), 0.0, m)
        lse = tl.log(s) + m_safe
        x_t = tl.load(base + tl.where(hit, tgt, 0) * stride_c)
        x_t = x_t.to(tl.float64) if F64 else x_t.to(tl.float32)
        e_t = tl.exp(x_t - m_safe)
        big = hit & (e_t > s_ex)
        nll = tl.where(big, libdevice.log1p(s_ex / e_t), lse - x_t)
        nll = tl.where(nan_seen > 0, float("nan"), nll)
        nll = tl.where(hit, nll, 0.0)
        tl.store(LOSS + row, nll)
        if GRADS:
            # d loss / d logits of this row for a seed of 1: (softmax - one hot) * INV on a row whose
            # target is a class, 0 on every other row. A second pass in the same blocks, written to
            # GRAD (which may be LOGITS itself: a block is read before it is written).
            coef = tl.where(hit, tl.load(INV), 0.0)
            gbase = GRAD + row * grad_stride_n
            g_t = 0.0 - s_ex / s      # the target's entry where big
            if ONE:
                p1 = tl.exp(x1 - lse)
                p1 = tl.where(offs1 == tgt, tl.where(big, g_t, p1 - 1.0), p1)
                g1 = p1 * coef
                tl.store(gbase + offs1, g1.to(GRAD.dtype.element_ty), mask=mask1)
            else:
                for start in range(0, C, BLOCK_C):
                    offs = start + tl.arange(0, BLOCK_C).to(tl.int64)
                    mask = offs < C
                    x = tl.load(base + offs * stride_c, mask=mask, other=float("-inf"))
                    x = x.to(tl.float64) if F64 else x.to(tl.float32)
                    p = tl.exp(x - lse)
                    p = tl.where(offs == tgt, tl.where(big, g_t, p - 1.0), p)
                    g = p * coef
                    tl.store(gbase + offs, g.to(GRAD.dtype.element_ty), mask=mask)


def _acc_dtype(dt: torch.dtype) -> torch.dtype:
    return torch.float64 if dt == torch.float64 else torch.float32


def fused_cross_entropy(logits: torch.Tensor, target: torch.Tensor, reduction: str,
                        ignore_index: int) -> torch.Tensor:
    """Forward only: returns the 0 dim loss in ``logits``' dtype. Used by INDEX_IMPLS in runtime.py."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"[TS1823] fused_cross_entropy: reduction must be 'mean' or 'sum', got {reduction!r}")
    N, C = logits.shape
    acc = _acc_dtype(logits.dtype)
    if triton is not None and logits.device.type == "cuda":
        nll = torch.empty(N, dtype=acc, device=logits.device)
        if N:
            block = min(CHUNK, _next_pow2(C))
            _launch(_fused_ce_fwd, (N,), (logits, target, nll, int(ignore_index), C,
                                          logits.stride(0), logits.stride(1), nll, nll, 0),
                    dict(BLOCK_C=block, F64=acc == torch.float64, GRADS=False,
                         num_warps=max(1, min(8, block // 256)), enable_fp_fusion=False))
        counted = target != ignore_index
    else:
        with torch.no_grad():
            nll, counted = _ir.rows(logits.to(acc), target, int(ignore_index))
    return _ir.reduce_rows(nll, counted, reduction).to(logits.dtype)


# ----------------------------------------------------------------------------- linear + cross entropy
# Compiled ``linear_cross_entropy`` (ir/fused_ce.py): the logits are never held whole. The rows are
# walked in blocks of ``block_rows(C)`` rows, in increasing order; per block
#
#   1. ``_lce_gemm``: the block's logits ``x_blk w^T + b`` into a float32 workspace ``[rows, C]``;
#   2. ``_fused_ce_fwd`` (the EW-12 row kernel above, one program per row): the online max and sum
#      over the classes in ascending chunks gives the row's loss; with ``grads`` a second pass over
#      the same chunks writes ``(softmax - one hot) / count`` over the workspace;
#   3. with ``grads``: ``dx_blk = g w`` (each row of dx is owned by its block), then ``dw += g^T x_blk``
#      and ``db += sum of g``, accumulated in float32 block after block.
#
# Every output element is written by one program per launch, every sum inside a program runs in an
# order fixed by the tile table (a function of the dtype only), and the blocks follow each other in
# row order with a block size that depends on the class count only: no atomics, no split chosen from
# the data or the GPU, so the bits are the same on every call, and a row's loss and dx do not depend
# on the batch it is in. float32 products are IEEE (``input_precision="ieee"``) unless the program
# allows TF32; 16 bit operands multiply in their dtype and accumulate in float32.
#
# 16 bit operands: the logits accumulate in float32 and are not rounded to 16 bits; the gradient of
# the logits is stored in the operands' dtype for the two gradient products as ``(softmax - one hot)
# * LOW_SCALE`` (float16: 256, so a probability down to 2.4e-7 is a normal float16 number whatever the
# row count; the unscaled ``/ count`` would be subnormal below 6e-5 * count), and the products'
# float32 accumulators are multiplied by ``1 / (count * LOW_SCALE)`` before they are stored. dw is
# accumulated in float32 over the blocks and rounded once.
#
# float32 products on Lumen's GEMM: Triton's IEEE float32 ``tl.dot`` runs on the CUDA cores from a
# generic block layout, and the three products here measured 0.56x to 0.68x of torch's head plus loss
# on an RTX 5070 Ti (2026-11-28, scripts/bench_linear_ce.py). So when the program follows PyTorch's
# precision (``Options.cublas``, the name kept from the removed cuBLAS route) and asks for strict
# float32, the three products of a block run on Lumen's strict float32 GEMM (lumen/gemm_f32.py: the
# declared FMA chain; dw, whose A is the block's gradient read transposed, in the fixed split order
# of an A stored [K, M]) wherever Lumen takes the operands, else ``_lce_gemm``; the blocks, the row
# kernel, the order of the blocks and the float64 check are the same. 16 bit operands, TF32 and
# float64 always run ``_lce_gemm``.
#
# Memory above the outputs: the workspace (``WORK_ELEMENTS`` logits, 64 MiB in float32), for 16 bit
# operands a second one in their dtype for the gradient of group_blocks blocks and, when dw is 16 bit,
# its float32 accumulator.
#
# CPU: ``ir.fused_ce.linear_reference`` in float32 (float64 for float64), the same blocks of rows, its
# matrix products in ``_cpu_mm`` (the CPU executor's fixed order GEMM, any thread count).

WORK_ELEMENTS = 1 << 24      # logits per block of rows
ROW_MULTIPLE = 64            # a block is a whole number of GEMM row tiles


def block_rows(classes: int) -> int:
    """Rows per block: a function of the class count only (never of the batch, the data or the GPU)."""
    rows = WORK_ELEMENTS // max(1, classes)
    return max(ROW_MULTIPLE, rows // ROW_MULTIPLE * ROW_MULTIPLE)


# (BM, BN, BK, warps, stages) of ``_lce_gemm`` per (dtype class, product): "logits" is [rows, C] summed
# over D, "dx" [rows, D] summed over C, "dw" [C, D] summed over the block's rows. One row per product
# because their shapes differ by orders of magnitude: dx has few output tiles and a very long sum, so
# it takes small tiles (enough programs to fill the GPU), dw has many tiles and a short sum.
GEMM_TILES = {
    ("low", "logits"): (64, 128, 32, 8, 3), ("low", "dx"): (32, 64, 32, 4, 3), ("low", "dw"): (64, 128, 32, 8, 3),
    ("f32", "logits"): (64, 64, 32, 4, 3), ("f32", "dx"): (32, 32, 32, 4, 3), ("f32", "dw"): (64, 64, 32, 4, 3),
    ("f64", "logits"): (32, 32, 16, 4, 2), ("f64", "dx"): (32, 32, 16, 4, 2), ("f64", "dw"): (32, 32, 16, 4, 2),
}


# A 16 bit dx with enough output tiles takes the wide tile: its sum over the classes is long, and a
# 32 x 64 tile reloads the gradient block 4 times as often. Measured on an L40S (2026-12-05, the op
# alone, bfloat16, rows x classes x features): 2040 x 4096 x 512 (the Llama step's head) dx from 0.078
# to 0.046 ms, 512 x 1024 x 4096 (the mlp step's) 0.049 to 0.026 ms; with fewer than DX_WIDE_TILES
# tiles of 64 x 128 (8192 x 32000 x 1024: blocks of 512 rows, 64 tiles) the small tile keeps more
# programs running and stays. Only BM and BN move, which change
# no sum's order (BK and the K walk are the table's), so the bits are the same.
DX_WIDE = (64, 128, 32, 4, 3)
DX_WIDE_TILES = 128


def gemm_config(dtype: torch.dtype, role: str = "logits", m: int = 0, n: int = 0):
    """(BM, BN, BK, warps, stages) of ``_lce_gemm`` for one of the op's three products: a function of
    the dtype, the product and its output sizes (m, n) only, never of the GPU or a timing; BK and
    the K walk are the dtype's and the product's, so the order of every sum is fixed by the shapes.
    A large product may run another tile of the same BK (``_tuned``: it follows the GPU, its bits
    are this config's)."""
    key = "low" if dtype in (torch.float16, torch.bfloat16) else ("f64" if dtype == torch.float64 else "f32")
    if key == "low" and role == "dx" and -(-m // DX_WIDE[0]) * -(-n // DX_WIDE[1]) >= DX_WIDE_TILES:
        return DX_WIDE
    if key == "f32" and m and n:
        return small_fit(GEMM_TILES[(key, role)], m, n)
    return GEMM_TILES[(key, role)]


# A float32 product with few output tiles (a small batch head: 64 rows, 10 classes) ran as one or a
# handful of programs, each walking the whole sum alone: the logits of the S6 training MLP (64 x 10
# over 512) took 60 us of a 160 us step on an L40S (2026-12-09, one 64 x 64 program). Such a product
# takes smaller tiles, down to 16 x 16, until it has SMALL_PROGRAMS programs or cannot shrink. Only BM
# and BN move: BK, the warps and the K walk stay the table's, and an IEEE float32 tl.dot is a
# fused multiply add chain over k in order for each element, so every element's sum is the same
# sequence of roundings and the bits are the table's (tests/test_lce_small_tiles.py compares them).
SMALL_PROGRAMS = 64


def small_fit(cfg, m: int, n: int):
    """``cfg`` with BM and BN shrunk for a float32 product of ``m`` x ``n`` outputs (see above)."""
    bm, bn, bk, warps, stages = cfg

    def fit(t, v):
        p = 16
        while p < v and p < t:
            p *= 2
        return min(t, p)
    bm, bn = fit(bm, m), fit(bn, n)
    while -(-m // bm) * -(-n // bn) < SMALL_PROGRAMS and max(bm, bn) > 16:
        if bm >= bn:
            bm //= 2
        else:
            bn //= 2
    if (bm, bn) == (cfg[0], cfg[1]):
        return cfg
    return (bm, bn, bk, warps, stages)


if triton is not None:

    @triton.jit
    def _lce_gemm(A, B, C, BIAS, SCALE, M, N, K, sa_m, sa_k, sb_n, sb_k, sc_m, sc_n,
                  HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, ACC: tl.constexpr, F64: tl.constexpr,
                  OVERFLOW: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
        """C[m, n] (+)= SCALE * sum over k of A[m, k] B[n, k] (+ BIAS[n]), k ascending in steps of
        BK, one accumulator per element (float32, float64 for float64 operands). One program per C
        tile. SCALE is one float32 on the device."""
        pm = tl.program_id(0).to(tl.int64)
        pn = tl.program_id(1).to(tl.int64)
        rm = pm * BM + tl.arange(0, BM).to(tl.int64)
        rn = pn * BN + tl.arange(0, BN).to(tl.int64)
        mm = rm < M
        mn = rn < N
        if F64:
            acc = tl.zeros((BM, BN), tl.float64)
        else:
            acc = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK).to(tl.int64)
            mk = rk < K
            a = tl.load(A + rm[:, None] * sa_m + rk[None, :] * sa_k, mask=mm[:, None] & mk[None, :], other=0.0)
            b = tl.load(B + rk[:, None] * sb_k + rn[None, :] * sb_n, mask=mk[:, None] & mn[None, :], other=0.0)
            if F64:
                acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
            else:
                acc = tl.dot(a, b, acc, input_precision=PREC)
        if HAS_BIAS:
            bias = tl.load(BIAS + rn, mask=mn, other=0.0)
            acc += bias[None, :].to(acc.dtype)
        if OVERFLOW > 0.0:
            # a result that rounds to infinity in the declared 16 bit dtype is infinite (not rounded)
            inf = tl.where(acc > 0, float("inf"), float("-inf"))
            acc = tl.where(tl.abs(acc) >= OVERFLOW, inf, acc)
        if HAS_SCALE:
            acc = acc * tl.load(SCALE).to(acc.dtype)
        ptr = C + rm[:, None] * sc_m + rn[None, :] * sc_n
        msk = mm[:, None] & mn[None, :]
        if ACC:
            acc += tl.load(ptr, mask=msk, other=0.0).to(acc.dtype)
        tl.store(ptr, acc.to(C.dtype.element_ty), mask=msk)


if triton is not None:

    @triton.jit
    def _lce_gemm_ks(A, B, C, BIAS, M, N, K, CH, sa_m, sa_k, sb_n, sb_k, sc_m, sc_n,
                     HAS_BIAS: tl.constexpr, OVERFLOW: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, S: tl.constexpr):
        """C[m, n] = sum over the S chunks of k (chunk s: k in [s CH, (s + 1) CH)) of that chunk's
        sum (+ BIAS[n]): each chunk's sum is one float32 fused multiply add chain over its k
        ascending (a batched IEEE tl.dot, one batch per chunk), and the S chunk sums are added by
        one tl.sum over the chunk axis, a fixed order for a given S. One program per C tile; the S
        chains of a tile run side by side instead of one chain S times as long."""
        pm = tl.program_id(0).to(tl.int64)
        pn = tl.program_id(1).to(tl.int64)
        rm = pm * BM + tl.arange(0, BM).to(tl.int64)
        rn = pn * BN + tl.arange(0, BN).to(tl.int64)
        rs = tl.arange(0, S).to(tl.int64)
        mm = rm < M
        mn = rn < N
        acc = tl.zeros((S, BM, BN), tl.float32)
        for k0 in range(0, CH, BK):
            kk = k0 + tl.arange(0, BK).to(tl.int64)
            rk = rs[:, None] * CH + kk[None, :]                       # [S, BK]
            mk = (kk[None, :] < CH) & (rk < K)
            a = tl.load(A + rm[None, :, None] * sa_m + rk[:, None, :] * sa_k,
                        mask=mm[None, :, None] & mk[:, None, :], other=0.0)
            b = tl.load(B + rk[:, :, None] * sb_k + rn[None, None, :] * sb_n,
                        mask=mk[:, :, None] & mn[None, None, :], other=0.0)
            acc = tl.dot(a, b, acc, input_precision="ieee")
        out = tl.sum(acc, axis=0)
        if HAS_BIAS:
            bias = tl.load(BIAS + rn, mask=mn, other=0.0)
            out += bias[None, :].to(tl.float32)
        if OVERFLOW > 0.0:
            inf = tl.where(out > 0, float("inf"), float("-inf"))
            out = tl.where(tl.abs(out) >= OVERFLOW, inf, out)
        tl.store(C + rm[:, None] * sc_m + rn[None, :] * sc_n, out.to(C.dtype.element_ty),
                 mask=mm[:, None] & mn[None, :])


# The weight gradient of a 16 bit head over many blocks (GPT-2's: 8192 rows, 50304 classes, blocks of
# 320 rows) read and wrote its float32 accumulator once per block: 26 passes over 155 MB each way,
# 11.4 ms of the head's 35.3 ms on an L40S at 1500 MHz (2026-12-10), and dx, 120 programs of 32 x 64
# per block each walking all 50304 classes, took 14.3 ms. So such a head keeps the gradient of
# GROUP_BYTES worth of blocks (group_blocks) and runs dx once over the group's rows and dw through
# _lce_dw_group: per tile, each block's sum is the same chain from zero over that block's rows in
# steps of BK, scaled, then added to the running sum (its first block of the head takes the chain
# alone), in block order, so every rounding is the one the per block products make; the accumulator
# is read and written once per group. dx moves only BM and BN, which change no sum. The bits are the
# per block path's (tests/test_lce_group.py compares them).
GROUP_BYTES = 1 << 28

# _lce_dw_group takes 128 x 256 tiles (8 warps, 3 stages) with the table's BK when it has DX_WIDE_TILES of
# them: the GPT head's group of 2560 rows 2.61 ms at the table's 64 x 128, 1.57 ms (L40S, 1500 MHz,
# 2026-12-10, same bits for each of 11 tiles timed). Only BM, BN and the warps move.
DW_GROUP_WIDE = (128, 256, 8, 3)


if triton is not None:

    @triton.jit
    def _lce_dw_group(A, B, C, SCALE, M, N, K, KB, sa_m, sa_k, sb_n, sb_k, sc_m, sc_n,
                      HAS_SCALE: tl.constexpr, FIRST: tl.constexpr, PREC: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """C[m, n] = (... ((C + s P_0) + s P_1) ...) + s P_last, P_j = sum over k of block j (k in
        [j KB, (j + 1) KB), ascending in steps of BK) of A[m, k] B[n, k], one float32 chain from zero
        per block, s the float32 SCALE on the device (1 without it). FIRST: the first block's
        s P_0 is the start (no C read), as _lce_gemm without ACC stores it."""
        pm = tl.program_id(0).to(tl.int64)
        pn = tl.program_id(1).to(tl.int64)
        rm = pm * BM + tl.arange(0, BM).to(tl.int64)
        rn = pn * BN + tl.arange(0, BN).to(tl.int64)
        mm = rm < M
        mn = rn < N
        ptr = C + rm[:, None] * sc_m + rn[None, :] * sc_n
        msk = mm[:, None] & mn[None, :]
        if FIRST:
            run = tl.zeros((BM, BN), tl.float32)
        else:
            run = tl.load(ptr, mask=msk, other=0.0).to(tl.float32)
        for g0 in range(0, K, KB):
            kend = tl.minimum(g0 + KB, K)
            acc = tl.zeros((BM, BN), tl.float32)
            for k0 in range(g0, kend, BK):
                rk = k0 + tl.arange(0, BK).to(tl.int64)
                mk = rk < kend
                a = tl.load(A + rm[:, None] * sa_m + rk[None, :] * sa_k, mask=mm[:, None] & mk[None, :], other=0.0)
                b = tl.load(B + rk[:, None] * sb_k + rn[None, :] * sb_n, mask=mk[:, None] & mn[None, :], other=0.0)
                acc = tl.dot(a, b, acc, input_precision=PREC)
            if HAS_SCALE:
                acc = acc * tl.load(SCALE)
            if FIRST:
                run = tl.where(g0 == 0, acc, acc + run)
            else:
                run = acc + run
        tl.store(ptr, run.to(C.dtype.element_ty), mask=msk)


def group_blocks(x, w, grads: bool, lum: bool, fold: bool, dw_f32: bool) -> int:
    """Blocks of rows whose gradient is held at once (GROUP_BYTES above); 1: the per block products.
    16 bit operands with a float32 weight gradient accumulator only, a function of the shapes and
    dtypes, never of the GPU (the bits do not depend on it)."""
    if not grads or lum or fold or not dw_f32 or x.dtype not in LOW_SCALE:
        return 1
    rows = min(x.shape[0], block_rows(w.shape[0]))
    blocks = -(-x.shape[0] // rows)
    per = rows * w.shape[0] * x.element_size()
    return max(1, min(blocks, GROUP_BYTES // per))


def _dw_group(g, xg, dw, k: int, kb: int, scale, first: bool, tf32: bool) -> None:
    """dw (float32) over the k rows of g and xg in blocks of kb rows (_lce_dw_group)."""
    classes, d = dw.shape
    bm, bn, bk, warps, stages = gemm_config(g.dtype, "dw", classes, d)
    if -(-classes // DW_GROUP_WIDE[0]) * -(-d // DW_GROUP_WIDE[1]) >= DX_WIDE_TILES:
        bm, bn, warps, stages = DW_GROUP_WIDE
    prec = "tf32" if tf32 and g.dtype == torch.float32 else "ieee"
    _launch(_lce_dw_group, (triton.cdiv(classes, bm), triton.cdiv(d, bn)),
            (g, xg, dw, scale if scale is not None else dw, classes, d, k, kb, 1, g.stride(0), 1, xg.stride(0),
             dw.stride(0), dw.stride(1)),
            dict(HAS_SCALE=scale is not None, FIRST=bool(first), PREC=prec, BM=bm, BN=bn, BK=bk, num_warps=warps,
                 num_stages=stages, enable_fp_fusion=False))


def _group_products(gbuf, x, w, dx, dw_acc, db, glo: int, ghi: int, rows: int, scale, first: bool, tf32: bool,
                    ones) -> None:
    """dx, dw (and db) of the blocks of rows glo:ghi, whose gradient is gbuf[:ghi - glo] (group_blocks):
    dx in one product over the group's rows, dw through _dw_group, db block by block."""
    k = ghi - glo
    d = x.shape[1]
    classes = w.shape[0]
    g = gbuf[:k]
    xg = x[glo:ghi]
    with _declare(True, (gbuf, w, scale), (dx,)):
        _gemm(gbuf, w, dx[glo:ghi], k, d, classes, (gbuf.stride(0), 1), (1, w.stride(0)), tf32=tf32, scale=scale,
              role="dx")
    with _declare(True, (gbuf, xg, scale, ones), (dw_acc, db)):
        _dw_group(g, xg, dw_acc, k, rows, scale, first, tf32)
        if db is not None:
            for off in range(0, k, rows):
                m = min(k, off + rows) - off
                gb = gbuf[off:]
                _gemm(gb, ones, db, classes, 1, m, (1, gbuf.stride(0)), (1, 1), acc=not (first and off == 0),
                      tf32=tf32, scale=scale, role="dw")


# The logits of a small float32 head (S6: 64 rows, 10 classes, a sum over 512) run as a handful of
# programs even at 16 x 16 tiles (small_fit), each walking one chain of the whole sum: 15.6 us on an
# L40S for 4 programs. Such a product splits its sum into KSPLIT chunks of at least KSPLIT_MIN, summed
# in one program in a fixed order (_lce_gemm_ks). The split follows the classes and k only (never the
# rows, so a row's logits do not depend on its batch, and never the GPU),
# so the bits are the same on every GPU; they are not the one chain's bits (declared in the kernel
# set digest). Only the strict float32 logits without accumulate or scale take it. Each chunk's
# chain steps KSPLIT_BK k at a time; an IEEE tl.dot continues its accumulator, so the step moves no
# bits. L40S, 1500 MHz, CUDA graph timing, one chain against 8 chunks of 16 k steps: 64 x 10 x 512
# 15.6 to 8.2 us, 64 x 10 x 300 11.2 to 8.3, 33 x 7 x 1000 36.5 to 17.5, 128 x 16 x 256 8.9 to 5.6.
KSPLIT = 8
KSPLIT_MIN = 32
KSPLIT_BK = 16
KSPLIT_N = 64    # classes at most: a head this narrow runs few tiles at any batch


def ksplit_of(dtype, role: str, m: int, n: int, k: int, tf32: bool, acc: bool, scale) -> int:
    """Chunks of the split sum of one ``_lce_gemm`` product (1: the one chain). Never a function of m:
    a row's logits must not depend on the batch it came in (nor on the block of rows it is in)."""
    if dtype != torch.float32 or tf32 or acc or scale is not None or role != "logits" or n > KSPLIT_N:
        return 1
    s = 1
    while s < KSPLIT and k >= 2 * s * KSPLIT_MIN:
        s *= 2
    return s


def _gemm(a, b, c, m, n, k, sa, sb, bias=None, acc=False, tf32=False, scale=None, overflow=0.0, role="logits"):
    """Launch ``_lce_gemm``: ``sa`` = (stride of A along m, along k), ``sb`` = (along n, along k)."""
    base = gemm_config(a.dtype, role, m, n)
    f64 = a.dtype == torch.float64
    prec = "tf32" if tf32 and a.dtype == torch.float32 else "ieee"
    s = ksplit_of(a.dtype, role, m, n, k, tf32, acc, scale)
    if s > 1:
        bm, bn, _, warps, stages = base
        bk = KSPLIT_BK
        ch = -(-k // s)
        _launch(_lce_gemm_ks, (triton.cdiv(m, bm), triton.cdiv(n, bn)),
                (a, b, c, bias if bias is not None else c, m, n, k, ch, sa[0], sa[1], sb[0], sb[1],
                 c.stride(0), c.stride(1)),
                dict(HAS_BIAS=bias is not None, OVERFLOW=float(overflow), BM=bm, BN=bn, BK=bk, S=s,
                     num_warps=warps, num_stages=stages, enable_fp_fusion=False))
        return
    args = (a, b, c, bias if bias is not None else c, scale if scale is not None else c, m, n, k,
            sa[0], sa[1], sb[0], sb[1], c.stride(0), c.stride(1))
    flags = dict(HAS_BIAS=bias is not None, HAS_SCALE=scale is not None, ACC=acc, F64=f64,
                 OVERFLOW=float(overflow), PREC=prec)
    bm, bn, bk, warps, stages = _tuned(base, role, args, flags, m, n, k)
    _launch(_lce_gemm, (triton.cdiv(m, bm), triton.cdiv(n, bn)), args,
            dict(flags, BM=bm, BN=bn, BK=bk, num_warps=warps, num_stages=stages, enable_fp_fusion=False))


# Tuned tiles of the head's products (2026-12-06). Every (BM, BN, warps, stages) of ``_lce_gemm``
# sums each output element over k ascending in steps of the table's BK, one tl.dot per step, so a
# config that keeps BK writes the same bits as the table's (measured: 144 configs per product on
# the Llama head 2040 x 4096 x 512 and the mlp head 512 x 1024 x 4096, bfloat16, every one equal
# bit for bit on an A10G). Which of them is fastest follows the GPU (A10G, Llama head: logits 221
# to 169 us, dw 250 to 202 us; mlp head: logits 148 to 111, dx 140 to 96), so a product of at
# least TUNE_WORK multiply adds takes the fastest of TUNE_TILES with the table's BK, found by the
# kernel layer's search (kernel/tune.py: TRUESTAR_TUNE, its budget and its on disk cache), and the
# winner is compared bit for bit with the table's config on the call's own operands before it is
# used: a winner that differs is not used, and the table's config runs. So the bits are the
# table's in every mode: tuned, untuned (TRUESTAR_TUNE=off), cached, or a call made while a CUDA
# graph records (that call never searches: it uses a config found before, or the table's).
TUNE_WORK = 1 << 30
TUNE_TILES = ((64, 128, 4, 3), (128, 64, 4, 3), (128, 64, 8, 4), (128, 64, 8, 5), (64, 64, 4, 3),
              (128, 32, 4, 3), (128, 128, 4, 3), (128, 128, 8, 3), (64, 256, 8, 3), (128, 256, 8, 3))
_TUNED: dict = {}


def tune_candidates(base):
    """The configs a search times: the table's first, then TUNE_TILES with the table's BK."""
    out = [tuple(base)]
    for bm, bn, warps, stages in TUNE_TILES:
        c = (bm, bn, base[2], warps, stages)
        if c not in out:
            out.append(c)
    return out


def _tuned(base, role, args, flags, m, n, k):
    """The config of one product: the table's, or the tuned one (TUNE_TILES above)."""
    if flags["F64"] or m * n * k < TUNE_WORK:
        return base
    a = args[0]
    key = (role, a.dtype, args[2].dtype, m, n, k, args[8:14], tuple(sorted(flags.items())), a.device.index)
    got = _TUNED.get(key)
    if got is not None:
        return got
    from ..kernel import tune as T
    if T.mode() == "off" or torch.cuda.is_current_stream_capturing():
        return base
    got = _search(base, role, args, flags, m, n, k)
    _TUNED[key] = got
    return got


def _flags_text(flags) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(flags.items()))


def _search(base, role, args, flags, m, n, k):
    """The tuned config of one product (``_tuned``), checked bit for bit against ``base``."""
    from ..kernel import tune as T
    base = tuple(base)
    cands = tune_candidates(base)
    c = args[2]
    dev = torch.cuda.get_device_name(c.device)
    tkey = T.tune_key(f"lce_gemm-{role}", {"m": m, "n": n, "k": k},
                      [str(args[0].dtype), str(c.dtype), _flags_text(flags), str(list(args[8:14]))], dev)

    def ok(cfg):
        return None if isinstance(cfg, list) and tuple(cfg) in cands else "not a candidate tile"

    def launch_into(cfg, out, build=False):
        bm, bn, bk, warps, stages = cfg
        extra = tuple(out if t is c else t for t in args[3:5])
        full = (args[0], args[1], out, *extra, *args[5:12], out.stride(0), out.stride(1))
        meta = dict(flags, BM=bm, BN=bn, BK=bk, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
        if build:       # compile without launching (the search builds its candidates in threads)
            _lce_gemm.warmup(*full, grid=grid, **meta)
        else:
            _lce_gemm[grid](*full, **meta)

    cached = T.load(tkey, ok)
    rec = None
    if cached is not None:
        best = tuple(cached)
    else:
        scratch = torch.zeros_like(c)

        def make(cfg_d):
            cfg = tuple(cfg_d["tile"])
            return (lambda: launch_into(cfg, scratch)), (lambda: launch_into(cfg, scratch, build=True))
        try:
            best_d, rec = T.search(make, [{"tile": list(cfg)} for cfg in cands])
        except Exception:  # noqa: BLE001 (the table's config runs, as without tuning)
            return base
        best = tuple(best_d["tile"])
    if best != base:
        # the winner against the table's config, bit for bit, on this call's operands (an
        # accumulating product reads its output: both start from a copy of it)
        ref, got = c.clone(), c.clone()
        launch_into(base, ref)
        launch_into(best, got)
        w = {2: torch.int16, 4: torch.int32, 8: torch.int64}[c.element_size()]
        if not torch.equal(ref.view(w), got.view(w)):
            return base
    if rec is not None:
        T.store(tkey, list(best), rec)
    return best


class _LaunchSlot:
    """The lean launch state (kernel/compiler._lean_launch) of one launch form of this module's kernels."""

    __slots__ = ("lean",)

    def __init__(self):
        self.lean = [None, None]


_SLOTS: dict = {}
SLOTS_MAX = 512     # launch forms kept; any further one launches through Triton's JIT call


def _launch(fn, grid, args, meta):
    """``fn[grid](*args, **meta)`` (``meta`` pins enable_fp_fusion=False) through the kernel layer's
    lean launch: the binary Triton compiled for this form, called through its C launcher. A form is
    the grid, the meta values and every argument (a tensor's dtype, an int's value), so whatever Triton
    specializes on is in the key; the pointers' alignment is checked per call by the lean launch. The
    same binary as the JIT call, so the same bits (tests/test_plain_step_host.py)."""
    from ..kernel import compiler as KC
    T = torch.Tensor     # (the key holds id(fn): hashing a JITFunction runs Python code; fn is a module constant)
    try:
        key = (id(fn), grid, tuple([a.dtype if type(a) is T else a for a in args]), tuple(meta.items()))
        slot = _SLOTS.get(key)
    except TypeError:                     # an unhashable argument: the JIT call
        slot, key = None, None
    if slot is None:
        if key is None or len(_SLOTS) >= SLOTS_MAX:
            fn[grid](*args, **meta)
            return
        slot = _SLOTS[key] = _LaunchSlot()
    KC._lean_launch(slot, 0, fn, grid, meta, list(args))


LOW_SCALE = {torch.float16: 256.0, torch.bfloat16: 1.0}


def check_targets_into(target: torch.Tensor, classes: int, ignore_index: int, flag: torch.Tensor,
                       first: bool) -> bool:
    """runtime._ce_targets in one launch (_ce_check) for a contiguous 1 dim CUDA target: False when
    it does not apply (the caller runs the torch ops). The verdict is a boolean, the same either way."""
    if triton is None or not fold_scalars() or target.device.type != "cuda" or target.dim() != 1 \
            or not target.is_contiguous() or target.dtype not in (torch.int64, torch.int32) \
            or flag.dtype != torch.bool or flag.numel() != 1 or not flag.is_contiguous():
        return False
    _launch(_ce_check, (1,), (target, target.numel(), int(classes), int(ignore_index), flag.view(torch.uint8)),
            dict(FIRST=bool(first), BLOCK=1024, num_warps=4, enable_fp_fusion=False))
    return True


# False loads a one chunk row of logits again for its gradient pass (the kernel as it was)
# (a measurement hook, not an environment switch since 2026-12-09: tests and benchmarks set it).
ONE_PASS = True


def one_pass() -> bool:
    """``ONE_PASS = False`` loads a one chunk row of logits again for its gradient pass (the kernel as
    it was); the same bits either way (tests/test_native_linear_ce.py)."""
    return ONE_PASS


def fold_scalars() -> bool:
    """TRUESTAR_CE_SCALARS=0 computes a mean loss's count and scales with torch ops (seven small
    launches) instead of one _ce_count launch; the same bits either way."""
    import os
    return os.environ.get("TRUESTAR_CE_SCALARS", "1") != "0"


def _lumen_path(x, grads: bool, tf32: bool, out_dtype, logits_dtype, cublas: bool) -> bool:
    """The strict float32 blocks run on Lumen's GEMM (_lumen_mm), as _linear_triton decides it."""
    return (x.dtype == torch.float32 and cublas and not tf32 and (out_dtype or x.dtype) == torch.float32
            and logits_dtype is None)


# Rows of the logits workspace a program compiled with a memory budget asks for (the step's
# "work_rows", set by CompiledProgram._build): one chunk of Lumen's split order (gemm_f32.SPLIT_KM).
LOW_WORK_ROWS = 256


def _work_rows(x, w, b, grads: bool, lum: bool, want) -> int:
    """Rows of the logits workspace: the block (``block_rows``), or ``want`` rows (a memory budget's
    LOW_WORK_ROWS) where that keeps every bit. That is the strict float32 path on Lumen without a
    bias: there every row's logits, loss and dx are its own (Lumen's FMA chain is the same whatever
    the rows of the product), and the weight gradient keeps the split order of its block (chunks of
    SPLIT_KM rows, each an FMA chain from +0, added left to right, then the residual): ``_dw_fold``
    adds each chunk as it comes instead of holding every chunk's partial at once. ``want`` must be a
    whole number of chunks so a chunk never spans two passes, and Lumen must take the weight gradient
    of every block (else that block's product is the Triton GEMM over the whole block, which needs
    the whole block's gradient). Meta tensors are fine."""
    n_rows, classes = x.shape[0], w.shape[0]
    rows = min(n_rows, block_rows(classes))
    if not want or not lum or rows <= int(want) or x.dtype != torch.float32:
        return rows
    if grads:
        from ..lumen.gemm_f32 import SPLIT_KM, takes
        if b is not None or int(want) % SPLIT_KM:
            return rows
        res = torch.empty((classes, x.shape[1]), dtype=torch.float32, device="meta")
        for m in {rows, n_rows % rows or rows}:
            g = torch.empty((m, classes), dtype=torch.float32, device="meta").t()
            xb = torch.empty((m, x.shape[1]), dtype=torch.float32, device="meta")
            if not takes(g, xb, "kn", residual=res, out=res):
                return rows
    return int(want)


def _dw_fold(g, x, slo: int, shi: int, lo: int, tgt, dw, first: bool, block_len: int) -> None:
    """The weight gradient of rows slo:shi of the block that starts at row lo, g its gradient rows
    [shi - slo, classes]: each SPLIT_KM chunk is one Lumen product (an FMA chain from +0 over the
    chunk's rows, ORDER_FMA) added to the running sum ``tgt`` by the product's residual epilogue
    (add.rn), so after the block's last chunk ``tgt`` is ((p0 + p1) + ...) + p_last, the sum the
    split order's combine forms. The first block sums into dw itself; a later block sums into its own
    buffer, then the caller adds dw (the combine's residual). A later block of one chunk adds dw in its
    product's epilogue, as the unsplit product does. Lumen refusing a chunk raises (TS1600): the
    caller checked every block (_work_rows), so no product silently takes another order."""
    from ..lumen import gemm_f32
    from ..lumen.gemm_f32 import SPLIT_KM
    if not first and block_len <= SPLIT_KM:
        gemm_f32.matmul(g.t(), x[slo:shi], "kn", residual=dw, out=dw)
        return
    for c0 in range(slo, shi, SPLIT_KM):
        c1 = min(shi, c0 + SPLIT_KM)
        gemm_f32.matmul(g[c0 - slo:c1 - slo].t(), x[c0:c1], "kn", residual=None if c0 == lo else tgt, out=tgt)


def _dw_split_elems(x, w, grads: bool, lum: bool) -> int:
    """float32 elements of the split partials of the weight gradient block product on Lumen (its
    left factor is the block's logit gradient transposed, [classes, rows] read along rows), held
    once for every block; 0 when there is none."""
    if not (grads and lum) or x.shape[0] == 0:
        return 0
    from ..lumen.gemm_f32 import split_workspace_elems
    rows = min(x.shape[0], block_rows(w.shape[0]))
    return split_workspace_elems(w.shape[0], x.shape[1], rows, "km")


def linear_workspace_bytes(x, w, grads: bool, out_dtype=None, tf32: bool = False, logits_dtype=None,
                           cublas: bool = False, grad_dtype=None, bias=None, target=None, reduction=None,
                           work_rows=None):
    """Bytes of each temporary the CUDA path allocates for these operands (meta tensors are fine).
    ``bias``, ``target`` and ``reduction``, when given (the memory plan passes them), add the small
    temporaries _linear_triton holds next to the block buffers: the row of ones of the bias
    gradient product, the mean's count and scales, and the loss's sum before its division.
    ``work_rows``: as linear_cross_entropy takes it (_work_rows decides the same way)."""
    n_rows, classes = x.shape[0], w.shape[0]
    if n_rows == 0:
        return []
    rows = min(n_rows, block_rows(classes))
    low = x.dtype in LOW_SCALE
    acc = 8 if x.dtype == torch.float64 else 4
    lum = (_lumen_path(x, grads, tf32, out_dtype, logits_dtype, cublas)
           and (grad_dtype or out_dtype or x.dtype) == (out_dtype or x.dtype))
    wrows = _work_rows(x, w, bias, grads, lum, work_rows)
    fold = grads and wrows < rows
    out = [wrows * classes * acc, n_rows * acc]
    if reduction is not None:
        # the same test _linear_triton makes for its one launch count (_ce_count)
        if reduction == "mean" and acc == 4 and fold_scalars() and target is not None and target.dim() == 1 \
                and target.is_contiguous():
            out += [4 * acc, acc]         # _ce_count's four scalars; nll.sum() before / count
            if (out_dtype or x.dtype) != torch.float32:
                out.append(acc)           # the quotient before its cast to the loss's dtype
        else:
            out += [n_rows, acc]          # the counted mask and the reciprocal (or the ones) it keeps
    if grads and bias is not None:
        out.append(rows * x.element_size())     # the ones the bias gradient product reads
        if (grad_dtype or out_dtype or x.dtype) != (torch.float64 if acc == 8 else torch.float32):
            out.append(classes * acc)           # the bias gradient's sums before their cast
    if grads and low:
        od = out_dtype or x.dtype
        g16 = grad_dtype or od
        dw_f32 = od in LOW_SCALE or (g16 in LOW_SCALE and n_rows > rows) or g16 == torch.float32
        out.append(rows * group_blocks(x, w, grads, lum, fold, dw_f32) * classes * x.element_size())
        if (out_dtype or x.dtype) in LOW_SCALE or (grad_dtype in LOW_SCALE and n_rows > rows):
            out.append(w.numel() * 4)
    if fold:
        # a later block of more than one chunk sums into its own buffer before dw takes it (_dw_fold)
        from ..lumen.gemm_f32 import SPLIT_KM
        if any(min(n_rows, lo + rows) - lo > SPLIT_KM for lo in range(rows, n_rows, rows)):
            out.append(classes * x.shape[1] * 4)
        return out
    split = _dw_split_elems(x, w, grads, lum)
    if split:
        out.append(split * 4)
    return out


def _lumen_mm(a, bm, out, b_layout: str, bias=None, residual=None, workspace=None) -> bool:
    """One strict float32 product of a block on Lumen's GEMM (lumen/gemm_f32.py: the declared
    ascending FMA chain, the same bits whatever the rows of the block); False where Lumen does not
    take the operands (the Triton product then runs)."""
    from ..lumen import gemm_f32
    from ..lumen.errors import LumenError
    try:
        gemm_f32.matmul(a, bm, b_layout=b_layout, bias=bias, residual=residual, out=out, workspace=workspace)
    except LumenError:
        return False
    return True


class _Nothing:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# torch releases from which the declared parts are off by default (lce_parts_on). Measured on an
# L40S, S1 bench, graph medians interleaved off/on: under torch 2.11 (Triton 3.6) the parts made mlp
# bf16 adamw 1.8% faster (1.668 to 1.636 ms) and llama sgd 0.8 to 1.2% faster; under torch 2.15 (Triton
# 3.9) they made mlp bf16 adamw 0.9% slower (1.743 to 1.762 ms) and llama sgd about 1% slower (bf16
# 1.461 to 1.478, fp16 1.563 to 1.574 ms): there the overlapped products slow the update kernels
# they run beside by more than the overlap saves. The kernels and bits are the same either way.
LCE_PARTS_OFF_FROM = (2, 15)


def _torch_release() -> tuple:
    """(major, minor) of the running torch."""
    import re
    import torch
    m = re.match(r"(\d+)\.(\d+)", torch.__version__)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def lce_parts_on() -> bool:
    """Whether the linear cross entropy's products declare their parts: TRUESTAR_LCE_PARTS 1 or 0
    decides; unset or auto, on below torch LCE_PARTS_OFF_FROM and off from it."""
    import os
    v = os.environ.get("TRUESTAR_LCE_PARTS", "auto").strip().lower()
    if v in ("0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    return _torch_release() < LCE_PARTS_OFF_FROM


def _declare(on: bool, reads, writes):
    """compiler/branched.py ``declare`` for one product of ``_linear_triton`` (``on`` and
    ``lce_parts_on()``), else a context that does nothing."""
    if not on or not lce_parts_on():
        return _Nothing()
    from .branched import declare
    return declare([t for t in reads if t is not None], [t for t in writes if t is not None])


def _declare_loss(reads, writes):
    """compiler/branched.py ``declare`` for the mean loss of ``_linear_triton`` when the products
    declare no parts (``lce_parts_on()`` false), else a context that does nothing."""
    if lce_parts_on():
        return _Nothing()
    from .branched import declare
    return declare(reads, writes)


def _linear_triton(x, w, b, target, reduction, ignore_index, grads, tf32, out_dtype, logits_dtype, cublas=False,
                   grad_dtype=None, work_rows=None):
    n_rows, d = x.shape
    classes = w.shape[0]
    acc = _acc_dtype(x.dtype)
    low = x.dtype in LOW_SCALE
    dev = x.device
    if x.stride(1) != 1:
        x = x.contiguous()
    if w.stride(1) != 1:
        w = w.contiguous()
    nll = torch.empty(n_rows, dtype=acc, device=dev)
    count = None
    # 1 / max(count, 1) on the device (no host read: the step may be recorded into a CUDA graph)
    if reduction == "mean" and acc == torch.float32 and fold_scalars() and target.dim() == 1 \
            and target.is_contiguous():
        # one launch for the count, its reciprocal, the gradient coefficient and its scale (_ce_count)
        sc = torch.empty(4, dtype=acc, device=dev)
        _launch(_ce_count, (1,), (target, n_rows, int(ignore_index), sc, float(LOW_SCALE.get(x.dtype, 1.0))),
                dict(BLOCK=1024, num_warps=4, enable_fp_fusion=False))
        count, inv = sc[0], sc[1:2]
        coef, scale = inv, None
        if grads and low:
            coef, scale = sc[2:3], sc[3:4]
    else:
        counted = target != ignore_index
        if reduction == "mean":
            inv = torch.reciprocal(torch.clamp(counted.sum().to(acc), min=1.0)).reshape(1)
        else:
            inv = torch.ones(1, dtype=acc, device=dev)
        coef, scale = inv, None
        if grads and low:
            # the stored gradient of the logits is (softmax - one hot) * LOW_SCALE; the products undo it
            coef = torch.full((1,), LOW_SCALE[x.dtype], dtype=acc, device=dev)
            scale = inv / LOW_SCALE[x.dtype]
    rows = min(n_rows, block_rows(classes))
    gd = grad_dtype or out_dtype
    lum = _lumen_path(x, grads, tf32, out_dtype, logits_dtype, cublas) and scale is None and gd == out_dtype
    # rows of the logits workspace: the block, or fewer where that keeps every bit (_work_rows)
    wrows = _work_rows(x, w, b, grads, lum, work_rows)
    fold = grads and wrows < rows
    if fold:
        from ..lumen.gemm_f32 import SPLIT_KM
    work = torch.empty((wrows, classes), dtype=acc, device=dev)
    dx = dw = db = dw_acc = None
    if grads:
        # a 16 bit dx and, over one block of rows, a 16 bit dw take each product's float32 result
        # rounded once at its store, as a cast of the float32 gradient rounds it (grad_dtype)
        dx = torch.empty((n_rows, d), dtype=gd, device=dev)
        dw = torch.empty((classes, d), dtype=gd, device=dev)
        dw_acc = torch.empty((classes, d), dtype=torch.float32, device=dev) \
            if out_dtype in LOW_SCALE or (gd in LOW_SCALE and n_rows > rows) else dw
        if b is not None:
            db = torch.empty((classes, 1), dtype=acc, device=dev)
            ones = torch.ones((1, rows), dtype=x.dtype, device=dev)
    # blocks whose gradient is held at once: dx and dw run once per group (GROUP_BYTES above)
    group = group_blocks(x, w, grads, lum, fold, dw_acc is not None and dw_acc.dtype == torch.float32)
    gbuf = torch.empty((wrows * group, classes), dtype=x.dtype, device=dev) if grads and low else work
    block = min(CHUNK, _next_pow2(classes))
    # the split partials of the weight gradient product, one buffer for every block (planned by
    # linear_workspace_bytes; a buffer per block would be a temporary the plan does not see); the
    # folded form (fold) needs none
    split = 0 if fold else _dw_split_elems(x, w, grads, lum)
    dw_ws = torch.empty(split, dtype=torch.float32, device=dev) if split else None
    fbuf = None              # fold: a later block's chunk sum before it is added to dw (_dw_fold)
    first = True
    for lo in range(0, n_rows, rows):
        hi = min(n_rows, lo + rows)
        glo = lo - (lo // rows) % group * rows       # the group's first row
        gb = gbuf[lo - glo:] if group > 1 else gbuf
        if fold and not first and hi - lo > SPLIT_KM and fbuf is None:
            fbuf = torch.empty((classes, d), dtype=torch.float32, device=dev)
        for slo in range(lo, hi, wrows):      # one pass unless fold: then wrows rows at a time
            shi = min(hi, slo + wrows)
            m = shi - slo
            xb = x[slo:shi]
            # logits of the block: work[m, c] = sum_k x[m, k] w[c, k] (+ b[c])
            if not (lum and _lumen_mm(xb, w, work[:m], "nk", bias=b)):
                _gemm(xb, w, work, m, classes, d, (xb.stride(0), 1), (w.stride(0), 1), bias=b, tf32=tf32,
                      overflow=_ir.overflow_threshold(logits_dtype) if logits_dtype is not None else 0.0)
            _launch(_fused_ce_fwd, (m,), (work, target[slo:shi], nll[slo:shi], int(ignore_index), classes,
                                          work.stride(0), 1, gb, coef, gbuf.stride(0)),
                    dict(BLOCK_C=block, F64=acc == torch.float64, GRADS=grads, ONE=classes <= block and one_pass(),
                         num_warps=max(1, min(8, block // 256)), enable_fp_fusion=False))
            if not grads:
                continue
            if group > 1:
                continue
            # dx and dw (with db) each declare what they read and write (compiler/branched.py
            # declare): in a branched replay of the step the two products, which read the same block
            # gradient and write different outputs, run beside each other instead of one after the
            # other; neither fills the GPU alone (the Llama head's dx is 128 programs on an L40S)
            # dx[m, k] = sum_c g[m, c] w[c, k]
            with _declare(not lum, (gbuf, w, scale), (dx,)):
                if not (lum and _lumen_mm(gbuf[:m], w, dx[slo:shi], "kn")):
                    _gemm(gbuf, w, dx[slo:shi], m, d, classes, (gbuf.stride(0), 1), (1, w.stride(0)), tf32=tf32,
                          scale=scale, role="dx")
            if fold:
                _dw_fold(gbuf[:m], x, slo, shi, lo, dw_acc if first else fbuf, dw_acc, first, hi - lo)
                continue
            # dw[c, k] += sum_m g[m, c] x[m, k]
            with _declare(not lum, (gbuf, xb, scale, ones if db is not None else None), (dw_acc, db)):
                if not (lum and _lumen_mm(gbuf[:m].t(), xb, dw_acc, "kn", residual=None if first else dw_acc,
                                          workspace=dw_ws)):
                    _gemm(gbuf, xb, dw_acc, classes, d, m, (1, gbuf.stride(0)), (1, xb.stride(0)), acc=not first,
                          tf32=tf32, scale=scale, role="dw")
                if db is not None:
                    _gemm(gbuf, ones, db, classes, 1, m, (1, gbuf.stride(0)), (1, 1), acc=not first, tf32=tf32,
                          scale=scale, role="dw")
        if fold and not first and hi - lo > SPLIT_KM:
            dw_acc.add_(fbuf)        # the block's sum, then the residual: the combine's add.rn order
        if group > 1 and (hi == n_rows or (lo // rows + 1) % group == 0):
            _group_products(gbuf, x, w, dx, dw_acc, db, glo, hi, rows, scale, glo == 0, tf32,
                            ones if db is not None else None)
        first = False
    if count is not None:
        # _ir.reduce_rows with the count computed above. Declared as a part of its own when the
        # products declare none (lce_parts_on false, the torch 2.15 default): in a branched replay
        # the products after this step then wait for its gradients, not for its loss. A part the
        # captured kernels do not match is refused and takes the step's other parts with it
        # (branched._step_units), and torch's reduce kernel passes a parameter block whose stale words
        # can fall inside a device allocation outside the declared tensors (3 of 200 S6 steps refused
        # on an L40S), so with the products' parts on it is not declared: those parts are the larger
        # overlap
        total = torch.empty((), dtype=nll.dtype, device=dev)
        mean = torch.empty((), dtype=nll.dtype, device=dev)
        with _declare_loss((nll, count), (total, mean)):
            torch.sum(nll, dim=0, out=total)
            torch.div(total, count, out=mean)
        loss = mean.to(out_dtype)
    else:
        loss = _ir.reduce_rows(nll, counted, reduction).to(out_dtype)
    if not grads:
        return [loss]
    if dw_acc is not dw:
        dw.copy_(dw_acc)
    out = [loss, dx, dw]
    if db is not None:
        out.append(db.reshape(classes).to(out_dtype).to(gd))
    return out


def linear_cross_entropy(x, w, b, target, reduction: str, ignore_index: int, grads: bool = False,
                         tf32: bool = False, out_dtype=None, logits_dtype=None, cublas: bool = False,
                         grad_dtype=None, work_rows=None):
    """[loss] or, with ``grads``, [loss, dx, dw(, db)] (the gradients for a seed of 1), every result
    in ``out_dtype`` (default: the dtype of x). ``grad_dtype``: the gradients rounded from
    ``out_dtype`` to that 16 bit dtype (ir/fused_ce.py; the Triton path stores the products' float32
    results in it, the rounding a cast of the float32 gradient makes). ``work_rows``: None (the
    block) or the rows of the logits workspace a memory budget asks for (LOW_WORK_ROWS), taken where
    every bit stays the same (_work_rows)."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"[TS1823] linear_cross_entropy: reduction must be 'mean' or 'sum', got {reduction!r}")
    dt = out_dtype or x.dtype
    gd = grad_dtype or dt
    if x.device.type == "meta":
        out = [torch.empty((), dtype=dt, device="meta")]
        if grads:
            out += [torch.empty(x.shape, dtype=gd, device="meta"), torch.empty(w.shape, dtype=gd, device="meta")]
            if b is not None:
                out.append(torch.empty(b.shape, dtype=gd, device="meta"))
        return out
    if triton is not None and x.device.type == "cuda" and x.shape[0] > 0:
        return _linear_triton(x, w, b, target, reduction, int(ignore_index), grads, tf32, dt, logits_dtype,
                              cublas, gd, work_rows)
    acc = torch.float64 if torch.float64 in (x.dtype, dt) else torch.float32
    if grads and logits_dtype is None and len(_ir.linear_blocks(x.shape[0], w.shape[0], WORK_ELEMENTS)) == 1:
        with torch.no_grad():
            out = _linear_one_block(x.to(acc), w.to(acc), None if b is None else b.to(acc), target, reduction,
                                    int(ignore_index))
        return [o.to(dt) for o in out]
    with torch.no_grad():
        out = _ir.linear_reference(x.to(acc), w.to(acc), None if b is None else b.to(acc), target, reduction,
                                   int(ignore_index), grads, block_elements=WORK_ELEMENTS,
                                   logits_dtype=logits_dtype, mm=_mm_for(x))
    return [o.to(dt) if i == 0 else o.to(dt).to(gd) for i, o in enumerate(out)]



def _cpu_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b of two 2D CPU float tensors under the CPU executor's contraction contract
    (kernel/cpu_backend.acc_mode, docs/SEMANTICS.md SEM-MATMUL-4): float32 operands under the float32
    contract in kernel/cpu_mm32.mm32 (one float32 accumulator per element from +0.0, one fused
    multiply add per product, k in increasing order), every other case in kernel/cpu_shared.contract
    (float64 accumulators, k in order), rounded once to the operands' dtype. Only outputs are split
    between threads, so the bits are the same at any torch or numba thread count. torch.matmul here
    was MKL, whose sums depend on its thread count: dw differed between 1 and 2 torch threads on an
    A10G box, dx on the CPU test box (tests/test_cpu_linear_ce_block.py, 2026-12-09)."""
    from .cpu_matmul import matmul
    return matmul(a, b)


def _mm_for(x: torch.Tensor):
    """The matrix product of this op for operands on x's device: _cpu_mm on the CPU."""
    return _cpu_mm if x.device.type == "cpu" else torch.matmul


def _linear_one_block(x, w, b, target, reduction: str, ignore_index: int):
    """[loss, dx, dw(, db)] of ir/fused_ce.linear_reference (mm=_mm_for(x)) with grads for a batch of
    one block of rows and no 16 bit logits: the same operations on the same operands, so the same bits,
    without the zero filled gradient buffers the blocks accumulate into. A block's dx was copied
    into its zeros (the copy is the value itself); dw, db and the loss were added to zeros, here
    zero is added to them (an addition of +0.0 is exact in either order: -0.0 becomes +0.0, a NaN
    stays that NaN)."""
    c = w.shape[0]
    t = target.to(torch.int64)
    if _every_row_counted(t, c, ignore_index):
        return _linear_one_block_all(x, w, b, t, reduction)
    counted = t != ignore_index
    hit = counted & (t >= 0) & (t < c)
    zero = torch.zeros((), dtype=x.dtype)
    mm = _mm_for(x)
    logits = mm(x, w.transpose(0, 1))
    if b is not None:
        logits = logits + b
    lsm = torch.log_softmax(logits, dim=1)
    del logits
    idx = torch.where(hit, t, 0).unsqueeze(1)
    nll, g, gt = _stable.pick(lsm, idx)     # the reference's stable target entry and loss
    del lsm
    total = zero + torch.where(hit, nll, zero).sum()
    g.scatter_(1, idx, gt.unsqueeze(1))
    g = g * hit.unsqueeze(1).to(x.dtype)
    dx = mm(g, w)
    dw = mm(g.transpose(0, 1), x).add_(zero)
    db = g.sum(0).add_(zero) if b is not None else None
    n = counted.sum().to(x.dtype)
    loss = total / n if reduction == "mean" else total
    if reduction == "mean":
        inv = 1.0 / torch.clamp(n, min=1.0)     # no counted row: every gradient is already 0
        dx, dw = dx * inv, dw * inv
        db = db * inv if db is not None else None
    return [loss, dx, dw] + ([db] if db is not None else [])


def _every_row_counted(t, classes: int, ignore_index: int) -> bool:
    """Whether every target of a CPU int64 batch is a class in [0, classes) while ignore_index is
    none of them (so no target equals it): every row is counted and hits. From the host's copy, its
    range in one pass."""
    if t.device.type != "cpu" or not t.numel() or 0 <= ignore_index < classes:
        return False
    a = t.numpy()
    return int(a.min()) >= 0 and int(a.max()) < classes


def _linear_one_block_all(x, w, b, t, reduction: str):
    """_linear_one_block when every row is counted and hits (_every_row_counted): the same
    operations on the same operands without the masks, each of which is the identity then:
    where(hit, t, 0) is t, where(hit, v, zero) is v, g * 1.0 is g (a NaN keeps its bits), the count
    is the number of rows (exact in either float type) and clamp(n, min=1.0) is n. Measured 0.46
    to 0.33 ms on the S7 training row (64 rows, 10 classes: each torch call there costs about
    10 us after the step's large kernels)."""
    zero = torch.zeros((), dtype=x.dtype)
    mm = _mm_for(x)
    logits = mm(x, w.transpose(0, 1))
    if b is not None:
        logits = logits + b
    lsm = torch.log_softmax(logits, dim=1)
    del logits
    idx = t.unsqueeze(1)
    nll, g, gt = _stable.pick(lsm, idx)
    del lsm
    total = zero + nll.sum()
    g.scatter_(1, idx, gt.unsqueeze(1))
    dx = mm(g, w)
    dw = mm(g.transpose(0, 1), x).add_(zero)
    db = g.sum(0).add_(zero) if b is not None else None
    n = torch.full((), float(t.shape[0]), dtype=x.dtype)
    loss = total / n if reduction == "mean" else total
    if reduction == "mean":
        inv = 1.0 / n
        dx, dw = dx * inv, dw * inv
        db = db * inv if db is not None else None
    return [loss, dx, dw] + ([db] if db is not None else [])


def linear_tolerance_length(x_shape, w_shape) -> int:
    """The longest sum of the op (for the kernel layer's growth factor)."""
    dims = [d if isinstance(d, int) else 4096 for d in (x_shape[0], w_shape[0], w_shape[1])]
    return max(dims)
