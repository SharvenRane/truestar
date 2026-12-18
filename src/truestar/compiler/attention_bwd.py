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

IEEE float32 at up to ``DS_MAX_T`` tokens takes the stored schedule instead (five tile products per
pair of tiles, not seven): the row statistics (``_rowdelta`` with the forward's log sum exp,
``_rowstats`` without), then ``_bwd_kv_store``, which is ``_bwd_kv`` that also writes the score
gradients ``ds`` of its tiles to a workspace, then ``_bwd_q_ds`` with one product per tile,
``dq += ds k``. float32 products run on the CUDA cores, where the two saved products cost more than
reading ``ds`` back: measured on an RTX 5070 Ti at [8, 16, 512, 64] causal with the log sum exp,
1.58 ms against 2.46 for the recompute schedule (and 1.93 for the kernel before the recompute
schedule, which stored every head at once). 16 bit products run on the tensor cores and there the
stored schedule measured 15% to 20% slower than recompute (512 to 4096 tokens), so they keep
recompute (``DS_DTYPES``). The workspace is bounded: at most ``DS_WORKSPACE_BYTES`` (256 MiB) of
``[heads, T, T]``, the heads taken in groups that fit (each head is its own set of programs, so
the grouping changes no sum). Its tiles are 32 x 32 with one stage: a 64 x 32 tile beside the
stored tile, or a second stage, spills registers (3.0 and 11 ms for the same call). Which schedule
runs depends on the dtype and the sequence length: never on the batch, the data or the GPU.

Every output element is written by exactly one program and every sum runs in an order fixed by the
block table, which depends on the head dim and the dtype only (no atomics, no autotuning, no split
of the sequence), so the result has the same bits on every call and after a recompile. The number
of pipeline stages is chosen from the GPU's shared memory; it changes how loads overlap, never the
order of a sum, and the tests check the bits are the same at every stage count. 16 bit operands
multiply in their dtype with float32 accumulation, like the forward kernel.

float32 products (``precision``): TF32 when the program allows it; otherwise by default ``x3``
(TRUESTAR_ATTENTION_F32): each tile product a b is three float16 tensor core products. Every row of a
and column of b is scaled by a power of two so its largest entry lies in [2^13, 2^14) (exact, and
inside float16's range for any finite input), split into a float16 high part and a float16 low part
scaled by 2^12, and a b = ha hb + (la hb + ha lb) 2^-12, each partial summed by the tensor core over
the tile only, joined by one IEEE fma, the scalings undone. On GeForce Blackwell a float16 tensor
core product runs about 2x a TF32 one and 2x the FMA units (measured: 53, 47 and 25 TFLOPS on an
RTX 5070 Ti), so three of them beat both the IEEE FMA kernels and the 3xTF32 products of torch's
float32 SDPA. Error against float64: on random signs at or below the IEEE kernels and torch's
deterministic SDPA; with every product of one sign (q, k, v and dO all positive) the tensor core
truncates its partial sums toward zero and ds = p (dp - delta) cancels, so the head dim long products
are summed over parts of 16 (_kdot) and dp and delta are both taken against the head's first value
row (_vctr, _delta: dp then sums terms of both signs). dq on one sign inputs is 0.29x and 0.39x the
IEEE kernels' error at head dims 64 and 128 (L40S, 2026-12-09; 2.5x and 2.2x before the centering,
on an L40S and an A10G alike; tests/test_attention_x3.py bounds it at 2x). The scalings come from the
row's or column's own values, so a sample's bits never depend on its batch. ``ieee`` keeps the FMA
kernels (``tl.dot`` with ``input_precision="ieee"``). Both take, up to ``DS_MAX_T`` tokens, the
stored schedule below (x3 since 12-06: ``x3_stores``; TRUESTAR_ATTENTION_X3_STORED=0 keeps the x3
recompute schedule and its bits).

CPU: the same passes in float32 torch over query blocks of 64 rows (the same formula).
"""

from __future__ import annotations

import math
import os
from typing import List, Optional

import torch

from ..kernel.f32products import f32_products  # noqa: F401 (re exported; torch free home)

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
# table per GPU class would give each class its own bits. Head dim 128: the 64 x 32 and 32 x 64
# tiles give the same bits as the 128 x 32 and 32 x 128 tiles they replace (the inner loop step
# along the sequence is 32 in both; the grid is split differently, the sums are the same) and
# reach 3 pipeline stages on an L40S at 90 KiB vs the 131 KiB the larger tiles needed; measured
# 1.22x on an L40S at [2, 8, 2048, 128] bfloat16 causal (2026-12-05).
# Head dim 128, 16 bit, 2026-12-09 (Triton 3.9, L40S at 1500 MHz, [2, 8, 8192, 128] bfloat16): 128 query
# rows with 8 warps for dq and 128 keys with 8 warps for dk and dv, both at 2 stages (a fourth entry:
# the kernel's own stage count). dq 6.30 to 4.58 ms causal and 8.98 to 7.92 full; dk and dv 3.85 to
# 3.40 and 7.14 to 6.37. The key step of dq (32) and the query step of dk and dv (32) stay, and every
# gradient kept every bit in the search (tests/test_attention_bwd_tiles.py); 64 rows spilled registers.
TILES = {
    (torch.float32, 64): {"q": (32, 64, 4), "kv": (32, 32, 4), "kv_ds": (32, 32, 4), "q_ds": (32, 32, 4),
                          "rowstats": (64, 64, 4)},
    (torch.float32, 128): {"q": (32, 32, 4), "kv": (32, 32, 4), "kv_ds": (32, 32, 4), "q_ds": (32, 32, 4),
                           "rowstats": (32, 32, 4)},
    (torch.bfloat16, 64): {"q": (64, 32, 4), "kv": (32, 64, 4), "rowstats": (64, 64, 4)},
    (torch.bfloat16, 128): {"q": (128, 32, 8, 2), "kv": (32, 128, 8, 2), "rowstats": (64, 64, 4)},
    (torch.float16, 64): {"q": (64, 32, 4), "kv": (32, 64, 4), "rowstats": (64, 64, 4)},
    (torch.float16, 128): {"q": (128, 32, 8, 2), "kv": (32, 128, 8, 2), "rowstats": (64, 64, 4)},
}


# float32 with split products (``f32_products() == "x3"``): tensor core tiles, measured on an RTX
# 5070 Ti at [4, 16, 2048, 64] (scripts/sweep_attention_grad.py; reports/attention_0.3.md). Head dim
# 64, dk and dv: 32 keys per program instead of 64 (2026-12-06, L40S, one stage, S3 rows S 1024 to
# 16384 causal and full: the kv kernel 3.87 to 3.23 ms at [16, 16, 1024, 64] causal). The keys per
# program never change a sum: each key's dk and dv walk the queries in steps of BM (32) either way,
# and the split products scale by maxima over that step only (tests/test_attention_bwd_tiles.py).
# Head dim 128, dk and dv: 32 keys per program as well (2026-12-09). With 64 keys Triton 3.8.0 allocates
# 106496 B of shared memory at one stage (sm_86 and sm_89 alike; 90112 B under Triton 3.9.0), over the
# 101376 B one block has on an A10G or an L40S, so the recompute schedule raised OutOfResources there
# (tests/test_xfmr_train_perf.py, head dim 128 float32). 32 keys take 65536 B (3.8.0) and 57344 B
# (3.9.0), and give the same bits for the reason above (tests/test_attention_bwd_tiles.py).
TILES_X3 = {
    64: {"q": (64, 32, 4), "kv": (32, 32, 4), "rowstats": (64, 64, 4)},
    128: {"q": (64, 32, 4), "kv": (32, 32, 4), "rowstats": (64, 64, 4)},
}


def _rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def precision(dtype: torch.dtype, tf32: bool, portable: bool = False) -> str:
    """The kernels' PREC: "tf32" when the program allows TF32, "x3" or "ieee" for float32 otherwise
    (f32_products), "ieee" for 16 bit operands (multiplied in their dtype). The same gates as the
    forward (kernel/compiler._f32_x3): IEEE in the same bits modes (``portable``: same_bits or
    portable tensor cores) and on AMD (a ROCm build of torch)."""
    if dtype != torch.float32:
        return "ieee"
    if tf32:
        return "tf32"
    return "ieee" if portable or _rocm() else f32_products()


# sm_75 (T4) only, owner approved 12-01: the tables above need 66 to 115 KiB of shared memory at one
# stage on sm_75 code, over its 64 KiB (Kaggle T4, 12-01), so a T4 takes these smaller tiles in every
# dtype and precision mode. Its backward bits then differ from other GPUs' (documented for float32
# attention, docs/CROSS_CHIP.md); sm_80 and newer never read this table, so their bits do not move.
# Still fixed by the shapes and dtype only (never the data or the batch), and checked by the first call.
TILES_SM75 = {
    64: {"q": (32, 16, 4), "kv": (16, 32, 4), "kv_ds": (16, 16, 4), "q_ds": (16, 16, 4), "rowstats": (32, 32, 4)},
    128: {"q": (16, 16, 4), "kv": (16, 16, 4), "kv_ds": (16, 16, 4), "q_ds": (16, 16, 4), "rowstats": (16, 32, 4)},
}


def sm75(device) -> bool:
    """True on an sm_75 GPU (T4): the backward takes TILES_SM75."""
    try:     # the tensors' own device, never the current one; a ROCm GPU is never sm_75
        return device is not None and torch.device(device).type == "cuda" and not torch.version.hip and \
            tuple(torch.cuda.get_device_capability(device)) == (7, 5)
    except (RuntimeError, AssertionError):
        return False


def configs(d: int, dtype: torch.dtype, prec: str = "ieee", device=None):
    """The tile configs of the attention backward for a head width and dtype.

    Args:
        d: the head width.
        dtype: the dtype.
        prec: the precision class.
        device: the tensors' device; on an sm_75 GPU the ``TILES_SM75`` tiles are used.

    Returns:
        The configs.
    """
    if sm75(device):
        return dict(TILES_SM75[64 if d <= 64 else 128])
    return _configs(d, dtype, prec)


def _configs(d: int, dtype: torch.dtype, prec: str = "ieee"):
    """(BM, BN, warps) per kernel: a function of the head dim (64 and below, or up to 128) and the
    dtype only, never of the data, the GPU or its load, so the summation order is fixed by the
    shapes. ``TILES`` holds the table; scripts/sweep_attention_grad.py (q and kv tiles at 1, 2 and
    3 stages) is queued for an idle GPU and will retune it per dtype (docs/TRAINING.md)."""
    if prec == "x3" and dtype == torch.float32:
        return dict(TILES_X3[64 if d <= 64 else 128])
    key = dtype if dtype in (torch.bfloat16, torch.float16) else torch.float32
    return dict(TILES[(key, 64 if d <= 64 else 128)])


# The stored schedule (float32): up to this many bytes of score gradients at a time, and only for
# sequences up to DS_MAX_T. 256 MiB since 12-06 (64 before): more heads per launch fill the GPU
# (the grouping changes no sum, so no bit); A10G x3 [16, 16, 1024, 64] causal 14.3 -> 11.4 ms, full
# 23.1 -> 20.7, [8, 16, 2048, 64] causal 28.6 -> 23.5 (64 -> 256 MiB).
DS_WORKSPACE_BYTES = 256 * 2 ** 20
DS_MAX_T = 4096
DS_DTYPES = {torch.float32}       # the dtypes that take the stored schedule (measured, docs/TRAINING.md)
# x3 products store where the workspace holds 4 heads or more (4096 tokens): with one head a causal
# launch is 64 programs and ran 1.6x slower than recomputing; with 4, [4, 16, 4096, 64] causal ran
# 78.5 -> 51.6 ms against the recompute schedule, full 150.3 -> 89.0 (A10G)
X3_DS_MAX_T = int(math.isqrt(DS_WORKSPACE_BYTES // (4 * 4)))


def _ds_size(dtype: torch.dtype) -> int:
    return 4 if dtype == torch.float32 else 2


def stores_ds(dtype: torch.dtype, T: int, has_lse: bool = True, prec: Optional[str] = None) -> bool:
    """True when the backward takes the stored schedule: a function of the dtype and the sequence
    length only, so the choice (which fixes the order of the sums) never depends on the batch, the
    data or the GPU. (``has_lse`` is not used: with or without the forward's log sum exp.)"""
    if prec is None:
        prec = precision(dtype, False)
    if prec == "x3" and not (x3_stores() and T <= X3_DS_MAX_T):
        return False
    return dtype in DS_DTYPES and 0 < T <= DS_MAX_T


def x3_stores() -> bool:
    """True (the default) when float32 under x3 products takes the stored schedule as well: five
    products per tile pair instead of seven, up to X3_DS_MAX_T tokens, 1.5x to 3.3x faster on an
    A10G, other bits than the x3 recompute schedule, which
    TRUESTAR_ATTENTION_X3_STORED=0 keeps."""
    return os.environ.get("TRUESTAR_ATTENTION_X3_STORED", "1") != "0"


def ds_heads(T: int, heads: int, dtype: torch.dtype = torch.float32) -> int:
    """Heads whose score gradients are held at once."""
    return max(1, min(heads, DS_WORKSPACE_BYTES // (_ds_size(dtype) * T * T)))


_SMEM_CACHE: dict = {}


def _smem_per_block(device) -> int:
    idx = device.index or 0
    cached = _SMEM_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(idx)
        val = int(props["max_shared_mem"])
    except Exception:  # noqa: BLE001
        val = 64 * 1024
    _SMEM_CACHE[idx] = val
    return val


def stages(d: int, dtype: torch.dtype, smem: int, prec: str = "ieee", device=None) -> int:
    """Pipeline stages for the gradient kernels: the most, up to 3, whose streamed tiles fit the
    shared memory with room for the products (3 stages measured 3% to 11% faster than 2 for 16 bit
    operands; float32 keeps at most 2, as measured before). It does not change any sum's order."""
    if prec == "x3" and dtype == torch.float32:
        # float32 split products: one stage. The kernels hold the float16 high and low parts of each
        # streamed tile beside it, and a second stage cost more than it hid: at [16, 16, 1024, 64]
        # causal on an L40S the backward took 9.53 ms at 2 stages and 7.17 ms at 1 (1.33x to 1.39x at
        # S 1024 to 16384, causal and full; head dim 128 already planned 1). Bits unchanged.
        return 1
    cfg = configs(d, dtype, prec, device=device)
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
    def _pz(y, POSZ: tl.constexpr):
        """POSZ (attention_grad(pos_zero=True)): +0.0 stored where the cast gives -0.0, the value
        0 + y has; every other value, NaN and infinities included, is stored as it is."""
        if POSZ:
            y = tl.where(y == 0, tl.zeros_like(y), y)
        return y

    @triton.jit
    def _p2(m):
        """Powers of two s and 1 / s per entry of m >= 0 with m * s in [2^13, 2^14) (clamped to the
        normal range), from the exponent bits: exact scalings, so a scaled product is the product."""
        e = (m.to(tl.int32, bitcast=True) >> 23) & 0xFF
        fs = tl.minimum(tl.maximum(267 - e, 1), 253)
        return (fs << 23).to(tl.float32, bitcast=True), ((254 - fs) << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _p2e(m):
        """_p2's scaling s and the exponent of 1 / s as an int32 (1 / s = 2^ie)."""
        e = (m.to(tl.int32, bitcast=True) >> 23) & 0xFF
        fs = tl.minimum(tl.maximum(267 - e, 1), 253)
        return (fs << 23).to(tl.float32, bitcast=True), 127 - fs

    @triton.jit
    def _unscale(r, iea, ieb):
        """r [M, N] times 2^(iea[m] + ieb[n]) with the two exponents added as integers first: one
        exact multiply when the combined power is a normal float32, else two (the first clamped to
        the normal range). Multiplying by 2^iea and then 2^ieb overflowed in between for a huge row
        of a with a tiny column of b whose product is in range (q x 1e34, k / 1e34)."""
        e = iea[:, None] + ieb[None, :]
        f1 = tl.minimum(tl.maximum(e, -126), 127)
        p1 = ((f1 + 127) << 23).to(tl.float32, bitcast=True)
        p2 = ((e - f1 + 127) << 23).to(tl.float32, bitcast=True)
        return r * p1 * p2

    @triton.jit
    def _x3(a, b):
        """float32 a [M, K] @ b [K, N] as three float16 tensor core products, from a zero
        accumulator. Each row of a and each column of b is first scaled by a power of two so its
        largest entry lies in [2^13, 2^14) (inside float16's range, never overflowing), then split
        into a float16 high part h = fp16(x) and a float16 low part l = fp16((x - h) * 2^12), which
        together carry 22 to 23 bits of x. a b = ha hb + (la hb + ha lb) 2^-12 (the la lb term is
        below 2^-24 of the product), each partial an exact float16 product summed in float32 by
        the tensor core over K only, then one IEEE fma joins them and the scalings are undone."""
        sa, iea = _p2e(tl.max(tl.abs(a), axis=1))
        sb, ieb = _p2e(tl.max(tl.abs(b), axis=0))
        a = a * sa[:, None]
        b = b * sb[None, :]
        ah = a.to(tl.float16)
        bh = b.to(tl.float16)
        al = ((a - ah.to(tl.float32)) * 4096.0).to(tl.float16)
        bl = ((b - bh.to(tl.float32)) * 4096.0).to(tl.float16)
        z = tl.zeros((a.shape[0], b.shape[1]), tl.float32)
        main = tl.dot(ah, bh, z)  # tf32-guard: float16 halves of float32 operands (x3 split)
        small = tl.dot(al, bh, tl.dot(ah, bl, z))  # tf32-guard: float16 halves of float32 operands (x3 split)
        return _unscale(tl.fma(small, 1.0 / 4096.0, main), iea, ieb)

    @triton.jit
    def _mm(a, b, PREC: tl.constexpr):
        """One tile product from a zero accumulator: tl.dot with the input precision PREC ("ieee",
        "tf32"), or the float16 split product _x3 for PREC "x3"."""
        if PREC == "x3":
            return _x3(a, b)
        else:
            return tl.dot(a, b, input_precision=PREC)

    @triton.jit
    def _halves(x):
        """[A, B, 2n] to [A, B, n]: element i is x[2i] + x[2i + 1], one IEEE add of two fixed operands
        (the add commutes exactly, so neither the layout nor the thread that adds can move a bit)."""
        a, b = tl.split(tl.reshape(x, [x.shape[0], x.shape[1], x.shape[2] // 2, 2]))
        return a + b

    @triton.jit
    def _rowsum_zero(BM: tl.constexpr, EXACT: tl.constexpr):
        """The empty accumulator of _rowsum_into: [BM, 1] for EXACT 3, [BM, 16] otherwise."""
        if EXACT == 3:
            return tl.zeros((BM, 1), tl.float32)
        else:
            return tl.zeros((BM, 16), tl.float32)

    @triton.jit
    def _rowsum_tree(pd, acc, BN: tl.constexpr):
        """EXACT 3: acc [BM, 1] plus the row sums of pd [BM, BN] (BN 16, 32, 64 or 128). Keys in groups
        of 16 aligned to the key index; inside a group a fixed pairwise tree of four levels of _halves;
        the group sums join acc one by one in increasing key order. Every add has fixed operands, so
        the bits follow the keys alone: not BM, BN (a multiple of 16), warps or the chip (plain IEEE
        float32 adds). pd + 0.0 first: whatever product feeds pd, every tree operand is a rounded
        value, so no compiler may fuse a multiply into the first level (a fused level would depend on
        where the tile sat in registers)."""
        BM: tl.constexpr = pd.shape[0]
        G: tl.constexpr = BN // 16
        t = tl.reshape(pd + 0.0, [BM, G, 16])
        t = _halves(_halves(_halves(_halves(t))))      # [BM, G, 1] by the reshape below
        t = tl.reshape(t, [BM, G])
        if G == 1:
            return acc + t
        elif G == 2:
            g0, g1 = tl.split(t)
            return (acc + g0[:, None]) + g1[:, None]
        elif G == 4:
            ev, od = tl.split(tl.reshape(t, [BM, 2, 2]))     # g = 2a + b: b 0 (g 0, 2), b 1 (g 1, 3)
            g0, g2 = tl.split(ev)
            g1, g3 = tl.split(od)
            return (((acc + g0[:, None]) + g1[:, None]) + g2[:, None]) + g3[:, None]
        else:
            tl.static_assert(G == 8, "_rowsum_tree: BN must be 16, 32, 64 or 128")
            b0, b1 = tl.split(tl.reshape(t, [BM, 4, 2]))     # g = 2a + b: b0 = g 0, 2, 4, 6; b1 = g 1, 3, 5, 7
            e0, e1 = tl.split(tl.reshape(b0, [BM, 2, 2]))    # a = 2c + d: e0 = a 0, 2 (g 0, 4); e1 = a 1, 3 (g 2, 6)
            o0, o1 = tl.split(tl.reshape(b1, [BM, 2, 2]))    # o0 = g 1, 5; o1 = g 3, 7
            g0, g4 = tl.split(e0)
            g2, g6 = tl.split(e1)
            g1, g5 = tl.split(o0)
            g3, g7 = tl.split(o1)
            acc = (((acc + g0[:, None]) + g1[:, None]) + g2[:, None]) + g3[:, None]
            return (((acc + g4[:, None]) + g5[:, None]) + g6[:, None]) + g7[:, None]

    @triton.jit
    def _rowsum_into(pd, acc, BN: tl.constexpr, EXACT: tl.constexpr):
        """acc (_rowsum_zero) plus the row sums of the float32 tile pd [BM, BN]; _rowsum_of reads the sum.
        EXACT 3: _rowsum_tree, acc [BM, 1]. Otherwise acc [BM, 16]:
        EXACT 1: an IEEE product with a ones block, so all 16 columns hold the sum (one fma per key,
        keys in increasing order). EXACT 2 (exact_mode): pd split into three bfloat16 parts, h =
        bf16(pd), m = bf16(pd - h), l = bf16(pd - h - m) (24 significant bits: pd but for its last
        rounding), each a tensor core product with ones in its own columns (h 0 to 4, m 5 to 9, l 10
        to 14), so a column only ever adds its own part: groups of 16 keys in increasing key order,
        and exact zeros from the other parts' products. Each group is added with the chip's tensor
        core alignment instead of 16 ordered fma, so the bits follow the chip; they do not depend on
        BM, BN (a multiple of 16) or the warps."""
        if EXACT == 3:
            return _rowsum_tree(pd, acc, BN)
        elif EXACT == 2:
            c = tl.arange(0, 16)[None, :]
            h = pd.to(tl.bfloat16)
            r = pd - h.to(tl.float32)
            m = r.to(tl.bfloat16)
            lo = (r - m.to(tl.float32)).to(tl.bfloat16)
            z = tl.zeros((BN, 16), tl.bfloat16)
            acc = tl.dot(h, tl.where(c < 5, 1.0, 0.0).to(tl.bfloat16) + z, acc)  # tf32-guard: bf16
            acc = tl.dot(m, tl.where((c >= 5) & (c < 10), 1.0, 0.0).to(tl.bfloat16) + z, acc)  # tf32-guard: bf16
            return tl.dot(lo, tl.where((c >= 10) & (c < 15), 1.0, 0.0).to(tl.bfloat16) + z, acc)  # tf32-guard: bf16
        else:
            return tl.dot(pd, tl.full((BN, 16), 1.0, tl.float32), acc, input_precision="ieee")

    @triton.jit
    def _rowsum_of(acc, EXACT: tl.constexpr):
        """The row sums _rowsum_into gathered in acc: EXACT 2 adds the parts' columns (0, 5, 10) as
        (h + m) + l, each read exactly; EXACT 1 has the sum in every column (no sum here); EXACT 3 keeps
        it in its one column."""
        if EXACT == 3:
            return tl.sum(acc, axis=1)     # one column: the value itself
        elif EXACT == 2:
            c = tl.arange(0, 16)[None, :]
            h = tl.max(tl.where(c == 0, acc, float("-inf")), axis=1)
            m = tl.max(tl.where(c == 5, acc, float("-inf")), axis=1)
            lo = tl.max(tl.where(c == 10, acc, float("-inf")), axis=1)
            return (h + m) + lo
        else:
            return tl.max(acc, axis=1)

    @triton.jit
    def _mmu(a, b, PREC: tl.constexpr):
        """_mm for a left operand whose entries lie in [0, 1] (softmax weights): with "x3" its rows
        need no scaling (float16 holds them, the low part keeps 2^-36 absolute), only b's columns."""
        if PREC == "x3":
            sb, ib = _p2(tl.max(tl.abs(b), axis=0))
            b = b * sb[None, :]
            ah = a.to(tl.float16)
            al = ((a - ah.to(tl.float32)) * 4096.0).to(tl.float16)
            bh = b.to(tl.float16)
            bl = ((b - bh.to(tl.float32)) * 4096.0).to(tl.float16)
            z = tl.zeros((a.shape[0], b.shape[1]), tl.float32)
            main = tl.dot(ah, bh, z)  # tf32-guard: float16 halves of float32 operands (x3 split)
            small = tl.dot(al, bh, tl.dot(ah, bl, z))  # tf32-guard: float16 halves of float32 operands (x3 split)
            return tl.fma(small, 1.0 / 4096.0, main) * ib[None, :]
        else:
            return tl.dot(a, b, input_precision=PREC)

    @triton.jit
    def _lhs(a, PREC: tl.constexpr):
        """A left operand that stays in registers across a loop, prepared once: for "x3" its row
        scaled float16 high and low parts and the rows' inverse scalings (the same values _x3 makes
        from it on every call), else (a, a, a)."""
        if PREC == "x3":
            sa, iea = _p2e(tl.max(tl.abs(a), axis=1))
            a = a * sa[:, None]
            ah = a.to(tl.float16)
            al = ((a - ah.to(tl.float32)) * 4096.0).to(tl.float16)
            return ah, al, iea
        else:
            return a, a, a

    @triton.jit
    def _half(a):
        M: tl.constexpr = a.shape[0]
        K: tl.constexpr = a.shape[1]
        return tl.split(tl.reshape(a, (M, K // 2, 2)))

    @triton.jit
    def _kd2(a, b):
        a0, a1 = _half(a)
        b0, b1 = _half(tl.trans(b))
        z = tl.zeros((a.shape[0], b.shape[1]), tl.float32)
        return tl.dot(a0, tl.trans(b0), z) + tl.dot(a1, tl.trans(b1), z)  # tf32-guard: float16 halves of float32 operands (x3 split)

    @triton.jit
    def _kd4(a, b):
        a0, a1 = _half(a)
        b0, b1 = _half(tl.trans(b))
        return _kd2(a0, tl.trans(b0)) + _kd2(a1, tl.trans(b1))

    @triton.jit
    def _kd8(a, b):
        a0, a1 = _half(a)
        b0, b1 = _half(tl.trans(b))
        return _kd4(a0, tl.trans(b0)) + _kd4(a1, tl.trans(b1))

    @triton.jit
    def _kdot(a, b):
        """float16 a [M, K] @ b [K, N] summed by the tensor core over parts of 16 of K only (K split
        into 2, 4 or 8 interleaved parts, each from a zero accumulator), the parts added in IEEE
        float32 in a fixed tree. A tensor core chains its partial sums with truncation, so a long
        chain of one sign products drifts toward zero (one sign q, k, v and dO gave
        dq 2.2e-4 against 5.0e-5 for the IEEE kernels); short chains joined by rounded adds do not."""
        K: tl.constexpr = a.shape[1]
        if K == 128:
            return _kd8(a, b)
        elif K == 64:
            return _kd4(a, b)
        elif K == 32:
            return _kd2(a, b)
        else:
            return tl.dot(a, b, tl.zeros((a.shape[0], b.shape[1]), tl.float32))  # tf32-guard: float16 halves of float32 operands (x3 split)

    @triton.jit
    def _mml(ah, al, ia, b, PREC: tl.constexpr):
        """_mm(a, b, PREC) for a left operand prepared by _lhs: the same bits."""
        if PREC == "x3":
            sb, ieb = _p2e(tl.max(tl.abs(b), axis=0))
            b = b * sb[None, :]
            bh = b.to(tl.float16)
            bl = ((b - bh.to(tl.float32)) * 4096.0).to(tl.float16)
            z = tl.zeros((ah.shape[0], b.shape[1]), tl.float32)
            main = _kdot(ah, bh)        # K = the head dim: chunked
            small = tl.dot(al, bh, tl.dot(ah, bl, z))  # tf32-guard: float16 halves of float32 operands (x3 split)
            return _unscale(tl.fma(small, 1.0 / 4096.0, main), ia, ieb)
        else:
            return tl.dot(ah, b, input_precision=PREC)


if triton is not None:

    @triton.jit
    def _vctr(v, V, base, rd, md, PREC: tl.constexpr):
        """v tile with the head's first value row subtracted under PREC "x3" (else v as loaded).
        dp = do . v and delta = rowsum(do * o) are both taken against that row c (dp - delta is
        do . (v - c) - do . (o - c) exactly), so the split product of dp sums terms of both signs:
        on one sign data the tensor core's truncated partial sums drifted dp toward zero by about
        1.8e-7 relative, against an unbiased delta, and the cancellation in dq amplified it (dq
        2.5x the IEEE kernels' error on an L40S and an A10G). Keys past T load 0 and become -c; their
        probabilities or stores are masked as before."""
        if PREC == "x3":
            c = tl.load(V + base + rd, mask=md, other=0.0)
            return v - c[None, :]
        else:
            return v

    @triton.jit
    def _delta(o, do, V, base, rd, md, PREC: tl.constexpr):
        """delta = rowsum(do * o), against the first value row under "x3" (see _vctr)."""
        if PREC == "x3":
            c = tl.load(V + base + rd, mask=md, other=0.0)
            return tl.sum(do.to(tl.float32) * (o.to(tl.float32) - c[None, :]), axis=1)
        else:
            return tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)

    @triton.jit
    def _finite(x):
        """x with non finite entries as 0, finite entries bit for bit: an operand of a causal diagonal
        tile product, so a masked pair's exact 0 coefficient never meets inf or NaN. The exponent bits
        are tested in x's own width (a float32 compare of a float16 tile cost 3% at 16384 tokens)."""
        if x.dtype == tl.float32:
            e = x.to(tl.int32, bitcast=True) & 0x7F800000
            return tl.where(e != 0x7F800000, x, tl.zeros_like(x))
        elif x.dtype == tl.float16:
            e = x.to(tl.int16, bitcast=True) & 0x7C00
            return tl.where(e != 0x7C00, x, tl.zeros_like(x))
        else:
            e = x.to(tl.int16, bitcast=True) & 0x7F80
            return tl.where(e != 0x7F80, x, tl.zeros_like(x))

    @triton.jit
    def _rowstats(Q, K, V, O, DO, LSE, DELTA, sb, sh, st, ob, oh, ot, H, T, D, qk_scale,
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
        delta = _delta(o, do, V, base, rd, md, PREC)
        m = tl.full((BM,), float("-inf"), tl.float32)
        l = tl.zeros((BM,), tl.float32)
        qh, ql, iq = _lhs(q, PREC)
        hi = tl.minimum((pm + 1) * BM, T) if CAUSAL else T
        for n0 in range(0, hi, BN):
            rn = n0 + tl.arange(0, BN)
            mn = rn < T
            kt = tl.load(K + base + rn[None, :] * st + rd[:, None], mask=mn[None, :] & md[:, None], other=0.0)
            s = _mml(qh, ql, iq, kt, PREC) * qk_scale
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
    def _kv_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, rd, md, kh, kl, ik, vh, vl, iv, dk, dv, qk_scale,
                 MASK: tl.constexpr, BM: tl.constexpr, PREC: tl.constexpr):
        # scores transposed ([keys, queries]) so no product result is transposed in registers. Query
        # rows past T load q = do = lse = delta = 0, so their p is 1 and every term they add is 0
        rm = m0 + tl.arange(0, BM)
        mm = rm < T
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        lse = tl.load(LSE + lbase + rm, mask=mm, other=0.0)
        delta = tl.load(DELTA + lbase + rm, mask=mm, other=0.0)
        s = _mml(kh, kl, ik, tl.trans(q), PREC) * qk_scale          # [BN, BM]
        p = tl.exp2(s - lse[None, :])
        if MASK:   # the causal diagonal
            p = tl.where(rn[:, None] <= rm[None, :], p, 0.0)
        dv += _mmu(p.to(do.dtype), do, PREC)
        dp = _mml(vh, vl, iv, tl.trans(do), PREC)
        ds = p * (dp - delta[None, :])
        if MASK:   # masked pairs: exact zeros, not 0 * a NaN dp or delta
            ds = tl.where(rn[:, None] <= rm[None, :], ds, 0.0)
            q = _finite(q)
        dk += _mm(ds.to(q.dtype), q, PREC)
        return dk, dv

    @triton.jit
    def _bwd_kv_one(pn, bh, Q, K, V, DO, LSE, DELTA, DK, DV, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, scale,
                CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                PREC: tl.constexpr, POSZ: tl.constexpr = False):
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
        kh, kl, ik = _lhs(k, PREC)
        vh, vl, iv = _lhs(_vctr(v, V, base, rd, md, PREC), PREC)
        if CAUSAL:
            lo = (pn * BN // BM) * BM                        # first query block that sees a key here
            full = tl.cdiv(pn * BN + BN - 1, BM) * BM        # first query block that sees all of them
            full = tl.minimum(full, tl.cdiv(T, BM) * BM)
            for m0 in range(lo, full, BM):
                dk, dv = _kv_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, rd, md, kh, kl, ik,
                                  vh, vl, iv, dk, dv, qk_scale, True, BM, PREC)
        else:
            full = 0
        for m0 in range(full, T, BM):
            dk, dv = _kv_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, rd, md, kh, kl, ik,
                              vh, vl, iv, dk, dv, qk_scale, False, BM, PREC)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        msk = mn[:, None] & md[None, :]
        tl.store(DK + gbase + rn[:, None] * gt + rd[None, :], _pz((dk * scale).to(DK.dtype.element_ty), POSZ), mask=msk)
        tl.store(DV + gbase + rn[:, None] * gt + rd[None, :], _pz(dv.to(DV.dtype.element_ty), POSZ), mask=msk)

    @triton.jit
    def _bwd_kv(Q, K, V, DO, LSE, DELTA, DK, DV, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, scale,
                CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                PREC: tl.constexpr, PAIR: tl.constexpr, POSZ: tl.constexpr = False):
        # PAIR (causal): this program also takes the mirror block, so every program has the same
        # number of tiles; each block is computed exactly as alone (same loops, same sums)
        pid = tl.program_id(0)
        blk = pid
        bh = tl.program_id(1)
        _bwd_kv_one(blk, bh, Q, K, V, DO, LSE, DELTA, DK, DV, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, scale, CAUSAL, BM, BN, BD, PREC, POSZ)
        if PAIR:
            mirror = tl.cdiv(T, BN) - 1 - pid
            if mirror != pid:
                _bwd_kv_one(mirror, bh, Q, K, V, DO, LSE, DELTA, DK, DV, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, scale, CAUSAL, BM, BN, BD, PREC, POSZ)

    @triton.jit
    def _q_tile(K, V, base, st, T, n0, rm, rd, md, qh, ql, iq, doh, dol, ido, lse, delta, dq, pdp, pk, qk_scale,
                CAUSAL_MASK: tl.constexpr, TAIL_MASK: tl.constexpr, BN: tl.constexpr, PREC: tl.constexpr,
                EXACT: tl.constexpr):
        # EXACT (16 bit operands): also sums the row's p * dp (pdp) and p k (pk), for the delta
        # correction of _bwd_q_one
        rn = n0 + tl.arange(0, BN)
        mn = rn < T
        k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        v = _vctr(tl.load(V + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0),
                  V, base, rd, md, PREC)
        s = _mml(qh, ql, iq, tl.trans(k), PREC) * qk_scale
        p = tl.exp2(s - lse[:, None])
        if CAUSAL_MASK:
            p = tl.where(rn[None, :] <= rm[:, None], p, 0.0)
        if TAIL_MASK:   # keys past T: exp2(-lse) could overflow, so drop them explicitly
            p = tl.where(mn[None, :], p, 0.0)
        dp = _mml(doh, dol, ido, tl.trans(v), PREC)
        ds = p * (dp - delta[:, None])
        if CAUSAL_MASK:   # masked pairs: exact zeros, not 0 * a NaN dp or 0 * an inf key
            ds = tl.where(rn[None, :] <= rm[:, None], ds, 0.0)
            k = _finite(k)
        if EXACT:
            pd = p * dp
            if CAUSAL_MASK:
                pd = tl.where(rn[None, :] <= rm[:, None], pd, 0.0)
            # the row sums in an order fixed by the keys alone (_rowsum_into: ones product, tensor core
            # split or pairwise tree), the same under any tile shape or warp count (tl.sum's tree follows
            # the layout, so the bits followed the q tile: tests/test_attention_grad.py d128 tiles)
            pdp = _rowsum_into(pd, pdp, BN, EXACT)
            pk = pk + _mm(p.to(k.dtype), k, PREC)
        return dq + _mm(ds.to(k.dtype), k, PREC), pdp, pk

    @triton.jit
    def _bwd_q_one(pm, bh, Q, K, V, O, DO, LIN, LSE, DELTA, DQ, sb, sh, st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D,
               qk_scale, scale,
               CAUSAL: tl.constexpr, HAS_LSE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BD: tl.constexpr, PREC: tl.constexpr, POSZ: tl.constexpr = False, EXACT: tl.constexpr = False):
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
            delta = _delta(o, do, V, base, rd, md, PREC)
        if HAS_LSE:
            lin = tl.load(LIN + b.to(tl.int64) * lb + h.to(tl.int64) * lh + rm, mask=mm, other=0.0)
            lse = lin.to(tl.float32) * 1.4426950408889634
            tl.store(LSE + bh.to(tl.int64) * T + rm, lse, mask=mm)
            tl.store(DELTA + bh.to(tl.int64) * T + rm, delta, mask=mm)
        else:
            lse = tl.load(LSE + bh.to(tl.int64) * T + rm, mask=mm, other=0.0)
            delta = tl.load(DELTA + bh.to(tl.int64) * T + rm, mask=mm, other=0.0)
        dq = tl.zeros((BM, BD), tl.float32)
        pdp = _rowsum_zero(BM, EXACT)          # the ordered row sums (_q_tile)
        pk = tl.zeros((BM, BD), tl.float32)
        qh, ql, iq = _lhs(q, PREC)
        doh, dol, ido = _lhs(do, PREC)
        if CAUSAL:
            hi = tl.minimum((pm + 1) * BM, T)
            full = (pm * BM // BN) * BN                  # key blocks wholly at or below the diagonal
            for n0 in range(0, full, BN):
                dq, pdp, pk = _q_tile(K, V, base, st, T, n0, rm, rd, md, qh, ql, iq, doh, dol, ido, lse, delta, dq,
                                      pdp, pk, qk_scale, False, False, BN, PREC, EXACT)
            for n0 in range(full, hi, BN):
                dq, pdp, pk = _q_tile(K, V, base, st, T, n0, rm, rd, md, qh, ql, iq, doh, dol, ido, lse, delta, dq,
                                      pdp, pk, qk_scale, True, True, BN, PREC, EXACT)
        else:
            full = (T // BN) * BN
            for n0 in range(0, full, BN):
                dq, pdp, pk = _q_tile(K, V, base, st, T, n0, rm, rd, md, qh, ql, iq, doh, dol, ido, lse, delta, dq,
                                      pdp, pk, qk_scale, False, False, BN, PREC, EXACT)
            for n0 in range(full, T, BN):
                dq, pdp, pk = _q_tile(K, V, base, st, T, n0, rm, rd, md, qh, ql, iq, doh, dol, ido, lse, delta, dq,
                                      pdp, pk, qk_scale, False, True, BN, PREC, EXACT)
        if EXACT:
            # delta = rowsum(o * do) reads the forward's 16 bit o, rounded about 2^-9 away from the
            # p v the probabilities here give; every ds of the row carries that error and their sum,
            # 0 in exact math, no longer cancels, so dq took -(delta error) * scale * sum p k (the
            # keys' common part, large in a ViT: 0.0953 against a bar of 0.0305 on blocks.11 of
            # ViT-B/16, DONE_05_ATTNBWD197.md). sum p dp is that row's delta from the same p: dq
            # gets the difference times sum p k, and the dk and dv kernel reads the new delta
            prow = _rowsum_of(pdp, EXACT)
            dq = dq - (prow - delta)[:, None] * pk
            tl.store(DELTA + bh.to(tl.int64) * T + rm, prow, mask=mm)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        tl.store(DQ + gbase + rm[:, None] * gt + rd[None, :], _pz((dq * scale).to(DQ.dtype.element_ty), POSZ),
                 mask=mm[:, None] & md[None, :])


if triton is not None:

    @triton.jit
    def _bwd_q(Q, K, V, O, DO, LIN, LSE, DELTA, DQ, sb, sh, st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D,
               qk_scale, scale,
               CAUSAL: tl.constexpr, HAS_LSE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BD: tl.constexpr, PREC: tl.constexpr, PAIR: tl.constexpr, POSZ: tl.constexpr = False,
               EXACT: tl.constexpr = False):
        # PAIR (causal): this program also takes the mirror block, so every program has the same
        # number of tiles; each block is computed exactly as alone (same loops, same sums)
        pid = tl.program_id(0)
        blk = tl.cdiv(T, BM) - 1 - pid if CAUSAL and not PAIR else pid   # heaviest query block first
        bh = tl.program_id(1)
        _bwd_q_one(blk, bh, Q, K, V, O, DO, LIN, LSE, DELTA, DQ, sb, sh, st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D, qk_scale, scale, CAUSAL, HAS_LSE, BM, BN, BD, PREC, POSZ, EXACT)
        if PAIR:
            mirror = tl.cdiv(T, BM) - 1 - pid
            if mirror != pid:
                _bwd_q_one(mirror, bh, Q, K, V, O, DO, LIN, LSE, DELTA, DQ, sb, sh, st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D, qk_scale, scale, CAUSAL, HAS_LSE, BM, BN, BD, PREC, POSZ, EXACT)

    @triton.jit
    def _rowpdp(Q, K, V, DO, LSE, DELTA, sb, sh, st, ob, oh, ot, H, T, D, qk_scale,
                CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, PREC: tl.constexpr,
                EXACT: tl.constexpr = 1):
        """delta as sum p dp over the keys, from the row statistics in LSE (one pass of two tile
        products): the one pass order's 16 bit delta, for the reason given at _bwd_q_one's EXACT."""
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
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        lse = tl.load(LSE + bh.to(tl.int64) * T + rm, mask=mm, other=0.0)
        qh, ql, iq = _lhs(q, PREC)
        doh, dol, ido = _lhs(do, PREC)
        acc = _rowsum_zero(BM, EXACT)          # the dq kernel's ordered row sums (_q_tile)
        hi = tl.minimum((pm + 1) * BM, T) if CAUSAL else T
        for n0 in range(0, hi, BN):
            rn = n0 + tl.arange(0, BN)
            mn = rn < T
            k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
            v = _vctr(tl.load(V + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0),
                      V, base, rd, md, PREC)
            s = _mml(qh, ql, iq, tl.trans(k), PREC) * qk_scale
            keep = mn[None, :] & mm[:, None]
            if CAUSAL:
                keep = keep & (rn[None, :] <= rm[:, None])
            p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.0)
            dp = _mml(doh, dol, ido, tl.trans(v), PREC)
            acc = _rowsum_into(tl.where(keep, p * dp, 0.0), acc, BN, EXACT)
        tl.store(DELTA + bh.to(tl.int64) * T + rm, _rowsum_of(acc, EXACT), mask=mm)

    @triton.jit
    def _rowdelta(O, DO, LIN, LSE, DELTA, V, sb, sh, ob, oh, ot, lb, lh, H, T, D,
                  BM: tl.constexpr, BD: tl.constexpr, PREC: tl.constexpr = "ieee"):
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
        delta = _delta(o, do, V, b.to(tl.int64) * sb + h.to(tl.int64) * sh, rd, md, PREC)
        lse = tl.load(LIN + b.to(tl.int64) * lb + h.to(tl.int64) * lh + rm, mask=mm, other=0.0)
        tl.store(LSE + bh.to(tl.int64) * T + rm, lse.to(tl.float32) * 1.4426950408889634, mask=mm)
        tl.store(DELTA + bh.to(tl.int64) * T + rm, delta, mask=mm)

    @triton.jit
    def _kv_store_tile(Q, DO, LSE, DELTA, DS, base, obase, st, ot, lbase, dsbase, T, m0, rn, mn, rd, md,
                       kh, kl, ik, vh, vl, iv, dk, dv,
                       qk_scale, MASK: tl.constexpr, BM: tl.constexpr, PREC: tl.constexpr):
        # as _kv_tile (the same products: k and v prepared once by _lhs), and the tile's score
        # gradients are stored
        rm = m0 + tl.arange(0, BM)
        mm = rm < T
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        lse = tl.load(LSE + lbase + rm, mask=mm, other=0.0)
        delta = tl.load(DELTA + lbase + rm, mask=mm, other=0.0)
        s = _mml(kh, kl, ik, tl.trans(q), PREC) * qk_scale          # [BN, BM]
        p = tl.exp2(s - lse[None, :])
        keep = mn[:, None] & mm[None, :]
        if MASK:   # the causal diagonal
            keep = keep & (rn[:, None] <= rm[None, :])
            p = tl.where(rn[:, None] <= rm[None, :], p, 0.0)
        dv += _mmu(p.to(do.dtype), do, PREC)
        dp = _mml(vh, vl, iv, tl.trans(do), PREC)
        ds = p * (dp - delta[None, :])
        if MASK:   # masked pairs: exact zeros, not 0 * a NaN dp or delta
            ds = tl.where(rn[:, None] <= rm[None, :], ds, 0.0)
            q = _finite(q)
        # [queries, keys] of this head: each entry written once, by the program that owns its key
        tl.store(DS + dsbase + rm[None, :].to(tl.int64) * T + rn[:, None], ds.to(DS.dtype.element_ty), mask=keep)
        dk += _mm(ds.to(q.dtype), q, PREC)
        return dk, dv

    @triton.jit
    def _bwd_kv_store_one(pn, local, Q, K, V, DO, LSE, DELTA, DK, DV, DS, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, BH0,
                      qk_scale, scale,
                      CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                      PREC: tl.constexpr, POSZ: tl.constexpr = False):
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
        kh, kl, ik = _lhs(k, PREC)
        vh, vl, iv = _lhs(_vctr(v, V, base, rd, md, PREC), PREC)
        dk = tl.zeros((BN, BD), tl.float32)
        dv = tl.zeros((BN, BD), tl.float32)
        if CAUSAL:
            lo = (pn * BN // BM) * BM
            full = tl.cdiv(pn * BN + BN - 1, BM) * BM
            full = tl.minimum(full, tl.cdiv(T, BM) * BM)
            for m0 in range(lo, full, BM):
                dk, dv = _kv_store_tile(Q, DO, LSE, DELTA, DS, base, obase, st, ot, lbase, dsbase, T, m0, rn, mn, rd,
                                        md, kh, kl, ik, vh, vl, iv, dk, dv, qk_scale, True, BM, PREC)
        else:
            full = 0
        for m0 in range(full, T, BM):
            dk, dv = _kv_store_tile(Q, DO, LSE, DELTA, DS, base, obase, st, ot, lbase, dsbase, T, m0, rn, mn, rd,
                                    md, kh, kl, ik, vh, vl, iv, dk, dv, qk_scale, False, BM, PREC)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        msk = mn[:, None] & md[None, :]
        tl.store(DK + gbase + rn[:, None] * gt + rd[None, :], _pz((dk * scale).to(DK.dtype.element_ty), POSZ), mask=msk)
        tl.store(DV + gbase + rn[:, None] * gt + rd[None, :], _pz(dv.to(DV.dtype.element_ty), POSZ), mask=msk)

    @triton.jit
    def _bwd_kv_store(Q, K, V, DO, LSE, DELTA, DK, DV, DS, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, BH0,
                      qk_scale, scale,
                      CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                      PREC: tl.constexpr, PAIR: tl.constexpr, POSZ: tl.constexpr = False):
        # PAIR (causal): this program also takes the mirror block, so every program has the same
        # number of tiles; each block is computed exactly as alone (same loops, same sums)
        pid = tl.program_id(0)
        blk = pid
        local = tl.program_id(1)
        _bwd_kv_store_one(blk, local, Q, K, V, DO, LSE, DELTA, DK, DV, DS, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, BH0, qk_scale, scale, CAUSAL, BM, BN, BD, PREC, POSZ)
        if PAIR:
            mirror = tl.cdiv(T, BN) - 1 - pid
            if mirror != pid:
                _bwd_kv_store_one(mirror, local, Q, K, V, DO, LSE, DELTA, DK, DV, DS, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, BH0, qk_scale, scale, CAUSAL, BM, BN, BD, PREC, POSZ)

    @triton.jit
    def _bwd_q_ds_one(pm, local, DS, K, DQ, sb, sh, st, gb, gh, gt, H, T, D, BH0, scale,
                  CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                  PREC: tl.constexpr, POSZ: tl.constexpr = False):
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
        # causal: key blocks wholly at or below the diagonal, then the diagonal ones, whose keys are
        # taken finite (a masked pair's 0 times an inf key is NaN); same blocks, same order
        full = (pm * BM // BN) * BN if CAUSAL else hi
        for n0 in range(0, full, BN):
            rn = n0 + tl.arange(0, BN)
            mn = rn < T
            keep = mm[:, None] & mn[None, :]
            if CAUSAL:
                keep = keep & (rn[None, :] <= rm[:, None])
            ds = tl.load(dsb + rn[None, :], mask=keep, other=0.0)
            k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
            if PREC == "x3":     # as _q_tile: each tile's product from zero, added in IEEE float32
                dq += _mm(ds.to(k.dtype), k, PREC)
            else:
                dq = tl.dot(ds.to(k.dtype), k, dq, input_precision=PREC)
        for n0 in range(full, hi, BN):
            rn = n0 + tl.arange(0, BN)
            mn = rn < T
            keep = mm[:, None] & mn[None, :] & (rn[None, :] <= rm[:, None])
            ds = tl.load(dsb + rn[None, :], mask=keep, other=0.0)
            k = _finite(tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0))
            if PREC == "x3":
                dq += _mm(ds.to(k.dtype), k, PREC)
            else:
                dq = tl.dot(ds.to(k.dtype), k, dq, input_precision=PREC)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        tl.store(DQ + gbase + rm[:, None] * gt + rd[None, :], _pz((dq * scale).to(DQ.dtype.element_ty), POSZ),
                 mask=mm[:, None] & md[None, :])


    @triton.jit
    def _bwd_q_ds(DS, K, DQ, sb, sh, st, gb, gh, gt, H, T, D, BH0, scale,
                  CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                  PREC: tl.constexpr, PAIR: tl.constexpr, POSZ: tl.constexpr = False):
        # PAIR (causal): this program also takes the mirror block, so every program has the same
        # number of tiles; each block is computed exactly as alone (same loops, same sums)
        pid = tl.program_id(0)
        blk = tl.cdiv(T, BM) - 1 - pid if CAUSAL and not PAIR else pid   # heaviest query block first
        local = tl.program_id(1)
        _bwd_q_ds_one(blk, local, DS, K, DQ, sb, sh, st, gb, gh, gt, H, T, D, BH0, scale, CAUSAL, BM, BN, BD, PREC, POSZ)
        if PAIR:
            mirror = tl.cdiv(T, BM) - 1 - pid
            if mirror != pid:
                _bwd_q_ds_one(mirror, local, DS, K, DQ, sb, sh, st, gb, gh, gt, H, T, D, BH0, scale, CAUSAL, BM, BN, BD, PREC, POSZ)

if triton is not None:

    # ---- the one pass schedule (opt in, ``order()``): dk, dv and dq from one visit of each tile pair
    #
    # A program owns a key block (as _bwd_kv) and computes each tile's score gradients once, for dk,
    # dv and the tile's dq share. dq lives in a float32 workspace; the shares of one query tile are
    # added in increasing key block order, the order the two kernel schedule sums them in, because a
    # turn counter per query tile lets key block n add only after key blocks 0 to n - 1 have. The
    # visit order makes the turns arrive in order on their own: programs launch key block major
    # (the batch row is grid dim 0, the fastest), so key block n starts after block n - 1 and, both
    # walking their query tiles upward, it reaches a shared tile later. A program only ever waits for
    # a program with a smaller launch index, which started first: no wait cycle, the progress
    # assumption of every in order dispatch scheme (decoupled look back). Tiles: BM queries by BN
    # keys with BM the dk and dv kernel's query step and BN the dq kernel's key step, so each dk and
    # dv entry and each dq share is the sum the two kernel schedule computes (tests compare the bits).

    @triton.jit
    def _op_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, mn, rd, md, kh, kl, ik, vh, vl, iv, dk,
                 dv, qk_scale, MASK: tl.constexpr, BM: tl.constexpr, PREC: tl.constexpr):
        # _kv_tile's sums, plus the tile's score gradients [BN, BM] (masked pairs and keys past T as 0)
        rm = m0 + tl.arange(0, BM)
        mm = rm < T
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        lse = tl.load(LSE + lbase + rm, mask=mm, other=0.0)
        delta = tl.load(DELTA + lbase + rm, mask=mm, other=0.0)
        s = _mml(kh, kl, ik, tl.trans(q), PREC) * qk_scale          # [BN, BM]
        p = tl.exp2(s - lse[None, :])
        if MASK:
            p = tl.where(rn[:, None] <= rm[None, :], p, 0.0)
        dv += _mmu(p.to(do.dtype), do, PREC)
        dp = _mml(vh, vl, iv, tl.trans(do), PREC)
        ds = p * (dp - delta[None, :])
        if MASK:
            ds = tl.where(rn[:, None] <= rm[None, :], ds, 0.0)
            q = _finite(q)
        dk += _mm(ds.to(q.dtype), q, PREC)
        return dk, dv, tl.where(mn[:, None], ds, 0.0)

    @triton.jit
    def _op_dq(DQ, DQW, SEM, ds, kq, pn, bh, gbase, gt, T, m0, rd, md, nq, scale, LAST,
               BM: tl.constexpr, BD: tl.constexpr, PREC: tl.constexpr, POSZ: tl.constexpr):
        # add this key block's share to the query tile's dq on its turn
        rm = m0 + tl.arange(0, BM)
        qi = m0 // BM
        turn = SEM + bh.to(tl.int64) * nq + qi
        wq = DQW + (bh.to(tl.int64) * nq * BM + rm[:, None]) * BD + tl.arange(0, BD)[None, :]
        if pn > 0:
            seen = tl.atomic_add(turn, 0, sem="acquire")
            while seen < pn:
                seen = tl.atomic_add(turn, 0, sem="acquire")
            dq = tl.load(wq, cache_modifier=".cg")
        else:
            dq = tl.zeros((BM, BD), tl.float32)
        dq = dq + _mm(tl.trans(ds).to(kq.dtype), kq, PREC)
        if pn == LAST:
            mm = rm < T
            tl.store(DQ + gbase + rm[:, None] * gt + rd[None, :], _pz((dq * scale).to(DQ.dtype.element_ty), POSZ),
                     mask=mm[:, None] & md[None, :])
        else:
            tl.store(wq, dq, cache_modifier=".cg")
            tl.debug_barrier()
            tl.atomic_add(turn, 1, sem="release")

    @triton.jit
    def _bwd_onepass(Q, K, V, DO, LSE, DELTA, DQ, DK, DV, DQW, SEM, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D,
                     qk_scale, scale, CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                     PREC: tl.constexpr, POSZ: tl.constexpr = False):
        bh = tl.program_id(0)
        pn = tl.program_id(1)
        nq = tl.cdiv(T, BM)
        nk = tl.cdiv(T, BN)
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        lbase = bh.to(tl.int64) * T
        rn = pn * BN + tl.arange(0, BN)
        rd = tl.arange(0, BD)
        mn = rn < T
        md = rd < D
        k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        v = tl.load(V + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        dk = tl.zeros((BN, BD), tl.float32)
        dv = tl.zeros((BN, BD), tl.float32)
        kh, kl, ik = _lhs(k, PREC)
        vh, vl, iv = _lhs(_vctr(v, V, base, rd, md, PREC), PREC)
        if CAUSAL:
            kf = _finite(k)      # the dq kernel's diagonal operand
            lo = (pn * BN // BM) * BM
            full = tl.cdiv(pn * BN + BN - 1, BM) * BM
            full = tl.minimum(full, nq * BM)
            for m0 in range(lo, full, BM):
                dk, dv, ds = _op_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, mn, rd, md, kh, kl,
                                      ik, vh, vl, iv, dk, dv, qk_scale, True, BM, PREC)
                last = tl.minimum((m0 + BM - 1) // BN, nk - 1)
                _op_dq(DQ, DQW, SEM, ds, kf, pn, bh, gbase, gt, T, m0, rd, md, nq, scale, last, BM, BD, PREC, POSZ)
            for m0 in range(full, T, BM):
                dk, dv, ds = _op_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, mn, rd, md, kh, kl,
                                      ik, vh, vl, iv, dk, dv, qk_scale, False, BM, PREC)
                last = tl.minimum((m0 + BM - 1) // BN, nk - 1)
                _op_dq(DQ, DQW, SEM, ds, k, pn, bh, gbase, gt, T, m0, rd, md, nq, scale, last, BM, BD, PREC, POSZ)
        else:
            for m0 in range(0, T, BM):
                dk, dv, ds = _op_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rn, mn, rd, md, kh, kl,
                                      ik, vh, vl, iv, dk, dv, qk_scale, False, BM, PREC)
                _op_dq(DQ, DQW, SEM, ds, k, pn, bh, gbase, gt, T, m0, rd, md, nq, scale, nk - 1, BM, BD, PREC, POSZ)
        msk = mn[:, None] & md[None, :]
        tl.store(DK + gbase + rn[:, None] * gt + rd[None, :], _pz((dk * scale).to(DK.dtype.element_ty), POSZ), mask=msk)
        tl.store(DV + gbase + rn[:, None] * gt + rd[None, :], _pz(dv.to(DV.dtype.element_ty), POSZ), mask=msk)

    @triton.jit
    def _op_dq2(DQ, DQW, SEM, dsa, ka, dsb, kb, pn, bh, gbase, gt, T, m0, rd, md, nq, scale, LAST,
                TWO: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr, PREC: tl.constexpr, POSZ: tl.constexpr):
        # _op_dq for a program that owns two key blocks: their shares added in key order on one turn
        rm = m0 + tl.arange(0, BM)
        qi = m0 // BM
        turn = SEM + bh.to(tl.int64) * nq + qi
        wq = DQW + (bh.to(tl.int64) * nq * BM + rm[:, None]) * BD + tl.arange(0, BD)[None, :]
        if pn > 0:
            seen = tl.atomic_add(turn, 0, sem="acquire")
            while seen < pn:
                seen = tl.atomic_add(turn, 0, sem="acquire")
            dq = tl.load(wq, cache_modifier=".cg")
        else:
            dq = tl.zeros((BM, BD), tl.float32)
        dq = dq + _mm(tl.trans(dsa).to(ka.dtype), ka, PREC)
        if TWO:
            dq = dq + _mm(tl.trans(dsb).to(kb.dtype), kb, PREC)
        if pn == LAST:
            mm = rm < T
            tl.store(DQ + gbase + rm[:, None] * gt + rd[None, :], _pz((dq * scale).to(DQ.dtype.element_ty), POSZ),
                     mask=mm[:, None] & md[None, :])
        else:
            tl.store(wq, dq, cache_modifier=".cg")
            tl.debug_barrier()
            tl.atomic_add(turn, 1, sem="release")

    @triton.jit
    def _bwd_onepass2(Q, K, V, DO, LSE, DELTA, DQ, DK, DV, DQW, SEM, sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D,
                      qk_scale, scale, CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                      PREC: tl.constexpr, POSZ: tl.constexpr = False):
        # _bwd_onepass with two key blocks per program (a = 2 pn, b = 2 pn + 1; BM == BN): half the turns
        # and half the dq workspace traffic per key; each block's sums are the ones it has alone
        bh = tl.program_id(0)
        pn = tl.program_id(1)
        nq = tl.cdiv(T, BM)
        npr = tl.cdiv(T, 2 * BN)
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        lbase = bh.to(tl.int64) * T
        rd = tl.arange(0, BD)
        md = rd < D
        ra = 2 * pn * BN + tl.arange(0, BN)
        rb = ra + BN
        ma = ra < T
        mb = rb < T
        ka = tl.load(K + base + ra[:, None] * st + rd[None, :], mask=ma[:, None] & md[None, :], other=0.0)
        va = tl.load(V + base + ra[:, None] * st + rd[None, :], mask=ma[:, None] & md[None, :], other=0.0)
        kb = tl.load(K + base + rb[:, None] * st + rd[None, :], mask=mb[:, None] & md[None, :], other=0.0)
        vb = tl.load(V + base + rb[:, None] * st + rd[None, :], mask=mb[:, None] & md[None, :], other=0.0)
        dka = tl.zeros((BN, BD), tl.float32)
        dva = tl.zeros((BN, BD), tl.float32)
        dkb = tl.zeros((BN, BD), tl.float32)
        dvb = tl.zeros((BN, BD), tl.float32)
        kah, kal, iak = _lhs(ka, PREC)
        vah, val, iav = _lhs(_vctr(va, V, base, rd, md, PREC), PREC)
        kbh, kbl, ibk = _lhs(kb, PREC)
        vbh, vbl, ibv = _lhs(_vctr(vb, V, base, rd, md, PREC), PREC)
        if CAUSAL:
            m0 = 2 * pn * BN                      # a's diagonal; b sees none of these rows
            dka, dva, dsa = _op_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, ra, ma, rd, md, kah, kal,
                                     iak, vah, val, iav, dka, dva, qk_scale, True, BM, PREC)
            _op_dq2(DQ, DQW, SEM, dsa, _finite(ka), dsa, ka, pn, bh, gbase, gt, T, m0, rd, md, nq, scale,
                    tl.minimum((m0 + BM - 1) // (2 * BN), npr - 1), False, BM, BD, PREC, POSZ)
            m0 = m0 + BM                          # a sees all of these rows, b's diagonal
            if m0 < T:
                dka, dva, dsa = _op_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, ra, ma, rd, md, kah,
                                         kal, iak, vah, val, iav, dka, dva, qk_scale, False, BM, PREC)
                dkb, dvb, dsb = _op_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rb, mb, rd, md, kbh,
                                         kbl, ibk, vbh, vbl, ibv, dkb, dvb, qk_scale, True, BM, PREC)
                _op_dq2(DQ, DQW, SEM, dsa, ka, dsb, _finite(kb), pn, bh, gbase, gt, T, m0, rd, md, nq, scale,
                        tl.minimum((m0 + BM - 1) // (2 * BN), npr - 1), True, BM, BD, PREC, POSZ)
            start = m0 + BM
        else:
            start = 0
        for m0 in range(start, T, BM):
            dka, dva, dsa = _op_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, ra, ma, rd, md, kah, kal,
                                     iak, vah, val, iav, dka, dva, qk_scale, False, BM, PREC)
            dkb, dvb, dsb = _op_tile(Q, DO, LSE, DELTA, base, obase, st, ot, lbase, T, m0, rb, mb, rd, md, kbh, kbl,
                                     ibk, vbh, vbl, ibv, dkb, dvb, qk_scale, False, BM, PREC)
            last = npr - 1
            if CAUSAL:
                last = tl.minimum((m0 + BM - 1) // (2 * BN), npr - 1)
            _op_dq2(DQ, DQW, SEM, dsa, ka, dsb, kb, pn, bh, gbase, gt, T, m0, rd, md, nq, scale, last, True, BM, BD,
                    PREC, POSZ)
        tl.store(DK + gbase + ra[:, None] * gt + rd[None, :], _pz((dka * scale).to(DK.dtype.element_ty), POSZ),
                 mask=ma[:, None] & md[None, :])
        tl.store(DV + gbase + ra[:, None] * gt + rd[None, :], _pz(dva.to(DV.dtype.element_ty), POSZ),
                 mask=ma[:, None] & md[None, :])
        tl.store(DK + gbase + rb[:, None] * gt + rd[None, :], _pz((dkb * scale).to(DK.dtype.element_ty), POSZ),
                 mask=mb[:, None] & md[None, :])
        tl.store(DV + gbase + rb[:, None] * gt + rd[None, :], _pz(dvb.to(DV.dtype.element_ty), POSZ),
                 mask=mb[:, None] & md[None, :])


if triton is not None:

    # ---- a boolean mask (``attention_grad(..., mask=)``): the window, document and any other mask
    #
    # Each query row's live keys lie in [first, last + 1) of its row of the mask, and each key's live
    # query rows in [first, last + 1) of its column. ``_mask_rows`` and ``_mask_cols_done`` find those
    # ranges once per call and mask slice (a mask broadcast over the batch and the heads is one slice);
    # min and max are exact in any order, so the ranges do not depend on the tiles. A dq program then
    # walks only the key blocks inside its rows' union of ranges, a dk and dv program only the query
    # blocks inside its keys' union, in increasing order as the unmasked kernels do; a tile it visits reads the mask
    # (the pairs it leaves out are exact zeros) unless every pair of it is live (the interior ranges:
    # rows or columns whose live entries are one unbroken run), where it is computed as unmasked. A block outside the union is
    # dead for every row (or key) of the program, so leaving it out adds nothing.

    @triton.jit
    def _mask_rows(M, RLO, RHI, ILO, IHI, CLO, CHI, CCNT, mb, mh, mr, mc, RH, T, CAUSAL: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr):
        # one read of the mask: each program's rows get their ranges whole; each column's first and
        # last + 1 live row and live count are integer atomics (min, max, add: the same result in
        # any order), finished by _mask_cols_done
        pm = tl.program_id(0)
        sl = tl.program_id(1)                  # the mask slice: (batch, head) of the range arrays
        base = (sl // RH).to(tl.int64) * mb + (sl % RH).to(tl.int64) * mh
        cb = sl.to(tl.int64) * T
        rm = pm * BM + tl.arange(0, BM)
        mm = rm < T
        lo = tl.full((BM,), 0, tl.int32) + T
        hi = tl.zeros((BM,), tl.int32)
        cnt = tl.zeros((BM,), tl.int32)
        end = tl.minimum((pm + 1) * BM, T) if CAUSAL else T
        for n0 in range(0, end, BN):
            rn = n0 + tl.arange(0, BN)
            mn = rn < T
            ok = mm[:, None] & mn[None, :]
            if CAUSAL:
                ok = ok & (rn[None, :] <= rm[:, None])
            m = tl.load(M + base + rm[:, None].to(tl.int64) * mr + rn[None, :].to(tl.int64) * mc, mask=ok, other=0)
            live = ok & (m != 0)
            lo = tl.minimum(lo, tl.min(tl.where(live, rn[None, :], T), axis=1))
            hi = tl.maximum(hi, tl.max(tl.where(live, rn[None, :] + 1, 0), axis=1))
            cnt += tl.sum(live.to(tl.int32), axis=1)
            clo = tl.min(tl.where(live, rm[:, None], T), axis=0)
            chi = tl.max(tl.where(live, rm[:, None] + 1, 0), axis=0)
            ccn = tl.sum(live.to(tl.int32), axis=0)
            any_ = chi > 0
            tl.atomic_min(CLO + cb + rn, clo, mask=mn & any_, sem="relaxed")
            tl.atomic_max(CHI + cb + rn, chi, mask=mn & any_, sem="relaxed")
            tl.atomic_add(CCNT + cb + rn, ccn, mask=mn & any_, sem="relaxed")
        tl.store(RLO + cb + rm, lo, mask=mm)
        tl.store(RHI + cb + rm, hi, mask=mm)
        whole = (cnt == hi - lo) & (cnt > 0)      # every key of [lo, hi) live: no mask load needed there
        tl.store(ILO + cb + rm, tl.where(whole, lo, T), mask=mm)
        tl.store(IHI + cb + rm, tl.where(whole, hi, 0), mask=mm)

    @triton.jit
    def _mask_cols_done(CLO, CHI, CNT_ILO, IHI, T, BN: tl.constexpr):
        # the columns' interior ranges from their counts (CNT_ILO holds the count and takes the first)
        pn = tl.program_id(0)
        sl = tl.program_id(1)
        rn = pn * BN + tl.arange(0, BN)
        mn = rn < T
        cb = sl.to(tl.int64) * T
        lo = tl.load(CLO + cb + rn, mask=mn, other=0)
        hi = tl.load(CHI + cb + rn, mask=mn, other=0)
        cnt = tl.load(CNT_ILO + cb + rn, mask=mn, other=0)
        whole = (cnt == hi - lo) & (cnt > 0)
        tl.store(CNT_ILO + cb + rn, tl.where(whole, lo, T), mask=mn)
        tl.store(IHI + cb + rn, tl.where(whole, hi, 0), mask=mn)

    @triton.jit
    def _keep_tile(M, mbase, mr, mc, rm, rn, mm, mn, CAUSAL: tl.constexpr):
        """[rows, keys] pairs a masked tile keeps: inside T, causal when asked, and live in the mask."""
        ok = mm[:, None] & mn[None, :]
        if CAUSAL:
            ok = ok & (rn[None, :] <= rm[:, None])
        m = tl.load(M + mbase + rm[:, None].to(tl.int64) * mr + rn[None, :].to(tl.int64) * mc, mask=ok, other=0)
        return ok & (m != 0)

    @triton.jit
    def _walk(lo, hi, ilo, ihi, B: tl.constexpr):
        """The block walk of a masked program: [start, a) masked, [a, b) whole (every pair live: the
        interior ranges of mask_ranges), [b, hi) masked; all on the grid of B from 0, in order."""
        start = (lo // B) * B
        a = tl.minimum(tl.maximum(((ilo + B - 1) // B) * B, start), hi)
        b = tl.maximum(tl.minimum((ihi // B) * B, hi), a)
        return start, a, b

    @triton.jit
    def _rs_tile(qh, ql, iq, m, l, K, M, base, mbase, mr, mc, st, rm, rd, mm, md, n0, T, qk_scale,
                 CAUSAL: tl.constexpr, MASKED: tl.constexpr, BN: tl.constexpr, PREC: tl.constexpr):
        rn = n0 + tl.arange(0, BN)
        mn = rn < T
        kt = tl.load(K + base + rn[None, :] * st + rd[:, None], mask=mn[None, :] & md[:, None], other=0.0)
        s = _mml(qh, ql, iq, kt, PREC) * qk_scale
        if MASKED:
            s = tl.where(_keep_tile(M, mbase, mr, mc, rm, rn, mm, mn, CAUSAL), s, float("-inf"))
        mnew = tl.maximum(m, tl.max(s, axis=1))
        msafe = tl.where(mnew == float("-inf"), 0.0, mnew)
        l = l * tl.exp2(m - msafe) + tl.sum(tl.exp2(s - msafe[:, None]), axis=1)
        return mnew, l

    @triton.jit
    def _rowstats_m(Q, K, V, O, DO, LSE, DELTA, M, RLO, RHI, ILO, IHI, sb, sh, st, ob, oh, ot, mb, mh, mr, mc,
                    rsb, rsh, H, T, D, qk_scale, CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    BD: tl.constexpr, PREC: tl.constexpr):
        # _rowstats over each row's live keys; a row with none keeps max -inf (its lse is -inf and
        # no tile of it is ever read with p other than 0)
        pm = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        mbase = b.to(tl.int64) * mb + h.to(tl.int64) * mh
        rbase = b.to(tl.int64) * rsb + h.to(tl.int64) * rsh
        rm = pm * BM + tl.arange(0, BM)
        rd = tl.arange(0, BD)
        mm = rm < T
        md = rd < D
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        o = tl.load(O + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        delta = _delta(o, do, V, base, rd, md, PREC)
        m = tl.full((BM,), float("-inf"), tl.float32)
        l = tl.zeros((BM,), tl.float32)
        qh, ql, iq = _lhs(q, PREC)
        lo = tl.min(tl.load(RLO + rbase + rm, mask=mm, other=T))
        hi = tl.max(tl.load(RHI + rbase + rm, mask=mm, other=0))
        ilo = tl.max(tl.load(ILO + rbase + rm, mask=mm, other=0))
        ihi = tl.min(tl.load(IHI + rbase + rm, mask=mm, other=T))
        start, a, bb = _walk(lo, hi, ilo, ihi, BN)
        for n0 in range(start, a, BN):
            m, l = _rs_tile(qh, ql, iq, m, l, K, M, base, mbase, mr, mc, st, rm, rd, mm, md, n0, T, qk_scale,
                            CAUSAL, True, BN, PREC)
        for n0 in range(a, bb, BN):
            m, l = _rs_tile(qh, ql, iq, m, l, K, M, base, mbase, mr, mc, st, rm, rd, mm, md, n0, T, qk_scale,
                            CAUSAL, False, BN, PREC)
        for n0 in range(bb, hi, BN):
            m, l = _rs_tile(qh, ql, iq, m, l, K, M, base, mbase, mr, mc, st, rm, rd, mm, md, n0, T, qk_scale,
                            CAUSAL, True, BN, PREC)
        lse = m + tl.log2(l)
        tl.store(LSE + bh.to(tl.int64) * T + rm, lse, mask=mm)
        tl.store(DELTA + bh.to(tl.int64) * T + rm, delta, mask=mm)

    @triton.jit
    def _q_tile_m(qh, ql, iq, doh, dol, ido, lse, delta, dq, pdp, pk, K, V, M, base, mbase, mr, mc, st, rm, rd,
                  mm, md, n0, T, qk_scale, CAUSAL: tl.constexpr, MASKED: tl.constexpr, BN: tl.constexpr,
                  PREC: tl.constexpr, EXACT: tl.constexpr):
        # one key block of _bwd_q_m; unmasked (MASKED False) only where every pair is live, where
        # the masked form's selects keep every value as is
        rn = n0 + tl.arange(0, BN)
        mn = rn < T
        k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        v = _vctr(tl.load(V + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0),
                  V, base, rd, md, PREC)
        s = _mml(qh, ql, iq, tl.trans(k), PREC) * qk_scale
        dp = _mml(doh, dol, ido, tl.trans(v), PREC)
        if MASKED:
            keep = _keep_tile(M, mbase, mr, mc, rm, rn, mm, mn, CAUSAL)
            p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.0)
            ds = tl.where(keep, p * (dp - delta[:, None]), 0.0)
            pp = tl.where(keep, p * dp, 0.0)
            k = _finite(k)        # a masked pair: an exact 0, never 0 * an inf key
        else:
            p = tl.exp2(s - lse[:, None])
            ds = p * (dp - delta[:, None])
            pp = p * dp
        if EXACT:
            pdp = _rowsum_into(pp, pdp, BN, EXACT)
            pk = pk + _mm(p.to(k.dtype), k, PREC)
        dq = dq + _mm(ds.to(k.dtype), k, PREC)
        return dq, pdp, pk

    @triton.jit
    def _bwd_q_m(Q, K, V, O, DO, LIN, LSE, DELTA, DQ, M, RLO, RHI, ILO, IHI, sb, sh, st, ob, oh, ot, gb, gh, gt,
                 lb, lh, mb, mh, mr, mc, rsb, rsh, H, T, D, qk_scale, scale,
                 CAUSAL: tl.constexpr, HAS_LSE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 BD: tl.constexpr, PREC: tl.constexpr, POSZ: tl.constexpr = False, EXACT: tl.constexpr = False):
        # _bwd_q_one over the key blocks of its rows' live ranges; the blocks every row keeps whole
        # skip the mask (_walk)
        pm = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        mbase = b.to(tl.int64) * mb + h.to(tl.int64) * mh
        rbase = b.to(tl.int64) * rsb + h.to(tl.int64) * rsh
        rm = pm * BM + tl.arange(0, BM)
        rd = tl.arange(0, BD)
        mm = rm < T
        md = rd < D
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        if HAS_LSE:
            o = tl.load(O + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
            delta = _delta(o, do, V, base, rd, md, PREC)
            lin = tl.load(LIN + b.to(tl.int64) * lb + h.to(tl.int64) * lh + rm, mask=mm, other=0.0)
            lse = lin.to(tl.float32) * 1.4426950408889634
            tl.store(LSE + bh.to(tl.int64) * T + rm, lse, mask=mm)
            tl.store(DELTA + bh.to(tl.int64) * T + rm, delta, mask=mm)
        else:
            lse = tl.load(LSE + bh.to(tl.int64) * T + rm, mask=mm, other=0.0)
            delta = tl.load(DELTA + bh.to(tl.int64) * T + rm, mask=mm, other=0.0)
        dq = tl.zeros((BM, BD), tl.float32)
        pdp = _rowsum_zero(BM, EXACT)
        pk = tl.zeros((BM, BD), tl.float32)
        qh, ql, iq = _lhs(q, PREC)
        doh, dol, ido = _lhs(do, PREC)
        lo = tl.min(tl.load(RLO + rbase + rm, mask=mm, other=T))
        hi = tl.max(tl.load(RHI + rbase + rm, mask=mm, other=0))
        ilo = tl.max(tl.load(ILO + rbase + rm, mask=mm, other=0))
        ihi = tl.min(tl.load(IHI + rbase + rm, mask=mm, other=T))
        start, a, bb = _walk(lo, hi, ilo, ihi, BN)
        for n0 in range(start, a, BN):
            dq, pdp, pk = _q_tile_m(qh, ql, iq, doh, dol, ido, lse, delta, dq, pdp, pk, K, V, M, base, mbase, mr, mc,
                                    st, rm, rd, mm, md, n0, T, qk_scale, CAUSAL, True, BN, PREC, EXACT)
        for n0 in range(a, bb, BN):
            dq, pdp, pk = _q_tile_m(qh, ql, iq, doh, dol, ido, lse, delta, dq, pdp, pk, K, V, M, base, mbase, mr, mc,
                                    st, rm, rd, mm, md, n0, T, qk_scale, CAUSAL, False, BN, PREC, EXACT)
        for n0 in range(bb, hi, BN):
            dq, pdp, pk = _q_tile_m(qh, ql, iq, doh, dol, ido, lse, delta, dq, pdp, pk, K, V, M, base, mbase, mr, mc,
                                    st, rm, rd, mm, md, n0, T, qk_scale, CAUSAL, True, BN, PREC, EXACT)
        if EXACT:
            prow = _rowsum_of(pdp, EXACT)
            dq = dq - (prow - delta)[:, None] * pk
            tl.store(DELTA + bh.to(tl.int64) * T + rm, prow, mask=mm)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        tl.store(DQ + gbase + rm[:, None] * gt + rd[None, :], _pz((dq * scale).to(DQ.dtype.element_ty), POSZ),
                 mask=mm[:, None] & md[None, :])

    @triton.jit
    def _kv_tile_m(kh, kl, ik, vh, vl, iv, dk, dv, Q, DO, LSE, DELTA, M, base, obase, lbase, mbase, mr, mc, st, ot,
                   rn, rd, mn, md, m0, T, qk_scale, CAUSAL: tl.constexpr, MASKED: tl.constexpr,
                   BM: tl.constexpr, PREC: tl.constexpr):
        # one query block of _bwd_kv_m; unmasked only where every pair is live
        rm = m0 + tl.arange(0, BM)
        mm = rm < T
        q = tl.load(Q + base + rm[:, None] * st + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        do = tl.load(DO + obase + rm[:, None] * ot + rd[None, :], mask=mm[:, None] & md[None, :], other=0.0)
        lse = tl.load(LSE + lbase + rm, mask=mm, other=0.0)
        delta = tl.load(DELTA + lbase + rm, mask=mm, other=0.0)
        s = _mml(kh, kl, ik, tl.trans(q), PREC) * qk_scale
        if MASKED:
            keep = tl.trans(_keep_tile(M, mbase, mr, mc, rm, rn, mm, mn, CAUSAL))      # [keys, rows]
            p = tl.where(keep, tl.exp2(s - lse[None, :]), 0.0)
        else:
            p = tl.exp2(s - lse[None, :])
        dv += _mmu(p.to(do.dtype), do, PREC)
        dp = _mml(vh, vl, iv, tl.trans(do), PREC)
        if MASKED:
            ds = tl.where(keep, p * (dp - delta[None, :]), 0.0)
        else:
            ds = p * (dp - delta[None, :])
        dk += _mm(ds.to(q.dtype), _finite(q) if MASKED else q, PREC)
        return dk, dv

    @triton.jit
    def _bwd_kv_m(Q, K, V, DO, LSE, DELTA, DK, DV, M, CLO, CHI, ILO, IHI, sb, sh, st, ob, oh, ot, gb, gh, gt,
                  mb, mh, mr, mc, rsb, rsh, H, T, D, qk_scale, scale,
                  CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                  PREC: tl.constexpr, POSZ: tl.constexpr = False):
        # _bwd_kv_one over the query blocks of its keys' live ranges; the blocks every key keeps
        # whole skip the mask (_walk)
        pn = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        base = b.to(tl.int64) * sb + h.to(tl.int64) * sh
        obase = b.to(tl.int64) * ob + h.to(tl.int64) * oh
        mbase = b.to(tl.int64) * mb + h.to(tl.int64) * mh
        rbase = b.to(tl.int64) * rsb + h.to(tl.int64) * rsh
        lbase = bh.to(tl.int64) * T
        rn = pn * BN + tl.arange(0, BN)
        rd = tl.arange(0, BD)
        mn = rn < T
        md = rd < D
        k = tl.load(K + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        v = tl.load(V + base + rn[:, None] * st + rd[None, :], mask=mn[:, None] & md[None, :], other=0.0)
        dk = tl.zeros((BN, BD), tl.float32)
        dv = tl.zeros((BN, BD), tl.float32)
        kh, kl, ik = _lhs(k, PREC)
        vh, vl, iv = _lhs(_vctr(v, V, base, rd, md, PREC), PREC)
        lo = tl.min(tl.load(CLO + rbase + rn, mask=mn, other=T))
        hi = tl.max(tl.load(CHI + rbase + rn, mask=mn, other=0))
        ilo = tl.max(tl.load(ILO + rbase + rn, mask=mn, other=0))
        ihi = tl.min(tl.load(IHI + rbase + rn, mask=mn, other=T))
        start, a, bb = _walk(lo, hi, ilo, ihi, BM)
        for m0 in range(start, a, BM):
            dk, dv = _kv_tile_m(kh, kl, ik, vh, vl, iv, dk, dv, Q, DO, LSE, DELTA, M, base, obase, lbase, mbase, mr,
                                mc, st, ot, rn, rd, mn, md, m0, T, qk_scale, CAUSAL, True, BM, PREC)
        for m0 in range(a, bb, BM):
            dk, dv = _kv_tile_m(kh, kl, ik, vh, vl, iv, dk, dv, Q, DO, LSE, DELTA, M, base, obase, lbase, mbase, mr,
                                mc, st, ot, rn, rd, mn, md, m0, T, qk_scale, CAUSAL, False, BM, PREC)
        for m0 in range(bb, hi, BM):
            dk, dv = _kv_tile_m(kh, kl, ik, vh, vl, iv, dk, dv, Q, DO, LSE, DELTA, M, base, obase, lbase, mbase, mr,
                                mc, st, ot, rn, rd, mn, md, m0, T, qk_scale, CAUSAL, True, BM, PREC)
        gbase = b.to(tl.int64) * gb + h.to(tl.int64) * gh
        msk = mn[:, None] & md[None, :]
        tl.store(DK + gbase + rn[:, None] * gt + rd[None, :], _pz((dk * scale).to(DK.dtype.element_ty), POSZ), mask=msk)
        tl.store(DV + gbase + rn[:, None] * gt + rd[None, :], _pz(dv.to(DV.dtype.element_ty), POSZ), mask=msk)


# False launches one causal block per program, for the bitwise test and the before/after benchmark
# (a measurement hook, not an environment switch since 2026-12-09: tests and benchmarks set it).
PAIR = True


def pairs(causal: bool) -> bool:
    """Causal launches pair block i with block n - 1 - i in one program (the kernels' PAIR), so every
    program has n + 1 tiles instead of 1 to n and a launch no longer waits for its longest program
    (a causal backward cost 0.89x of the full one at 4096 tokens in float32 without it, 2026-11-29).
    Each block is computed exactly as alone, so the bits do not change. ``PAIR = False`` launches one
    block per program (for the bitwise test and the before/after benchmark)."""
    return causal and PAIR



def order() -> str:
    """The recompute schedule's tile visit order: "two" (default), the dq kernel then the dk and dv
    kernel, each recomputing the probabilities (seven tile products per pair of tiles); "onepass"
    (TRUESTAR_ATTENTION_BWD_ORDER=onepass, opt in), one kernel that visits each pair once (five
    products) and adds the dq shares through a float32 workspace in turn, key blocks in increasing
    order (``_bwd_onepass``). Both are bitwise reproducible run to run; docs/TRAINING.md (Attention
    backward visit order) states which bits they share. The stored schedule (``stores_ds``) is not
    affected."""
    v = os.environ.get("TRUESTAR_ATTENTION_BWD_ORDER", "two").strip().lower()
    if v not in ("two", "onepass"):
        raise ValueError(f"[TS1828] TRUESTAR_ATTENTION_BWD_ORDER={v!r}: use 'two' (default) or 'onepass'")
    return v


def exact_delta(dtype: torch.dtype) -> bool:
    """True for 16 bit operands: the recompute schedule takes each row's delta as sum p dp over its
    keys (the probabilities the backward recomputes) instead of rowsum(o * do) over the forward's
    16 bit o, whose rounding (about 2^-9) every score gradient of the row then carries. Their sum,
    0 in exact math, stops cancelling, and dq takes that error times the scaled sum p k: 0.0953 on
    ViT-B/16 blocks.11 against a bar of 0.0305, 0.0112 with this delta (DONE_05_ATTNBWD197.md).
    The two visit order corrects dq in its dq kernel (one more tile product there) and stores the
    new delta for dk and dv; the one pass order runs _rowpdp first. A function of the dtype only, so
    the bits stay fixed by the shapes. float32 keeps rowsum(o * do): its o is rounded at 2^-24."""
    return dtype in (torch.float16, torch.bfloat16)


# The exact delta's row sums, measured on an L40S at 1500 MHz, bf16 causal, dq kernel ms (step ms):
#   [4, 8, 4096, 128]: ones product (1) 2.395 (5.225), tree (3) 1.991 (4.819)
#   [4, 16, 4096, 64]: ones product (1) 2.217, tensor core split (2) 1.934 (4.598), tree (3) 1.717 (4.380)
#   [16, 8, 1024, 128]: 1 0.795 (1.878), 3 0.691 (1.780); [16, 16, 1024, 64]: 2 0.585 (1.552), 3 0.522 (1.484)
# The tree is the fastest at both head dims (2026-12-16, DONE_07_S3ATTN.md). Mode 2 stays selectable for
# comparison; nothing picks it.


def exact_mode(dtype: torch.dtype, portable: bool = False, d: int = 64) -> int:
    """The kernels' EXACT: 0 without the exact delta (exact_delta), 1 for its row sums as an IEEE
    product with a ones block (one fma per key and column on the CUDA cores, 16 columns), 2 for the
    tensor core split of that product, 3 for a fixed pairwise tree of IEEE adds over 16 key groups
    (_rowsum_tree: one add per key, 17 to 22% off the dq kernel against 1 and 2). 3 on NVIDIA outside
    the same bits modes; ``portable`` (same_bits, portable tensor cores) and AMD keep 1, the order
    fixed sum their recorded bits use. A function of the dtype and the mode, so the bits stay fixed
    by the shapes (``d`` is kept for callers; no head dim changes the mode)."""
    if not exact_delta(dtype):
        return 0
    return 1 if portable or _rocm() else 3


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


def workspace_bytes(q, k, v, o, do, has_lse: bool = False, tf32: bool = False, portable: bool = False,
                    mask=None) -> List[int]:
    """Bytes of each temporary _triton allocates for these operands (meta tensors are fine), for the
    memory planner: copies of operands whose strides it cannot read in place and the row statistics
    (two float32 rows); with a mask, its eight int32 range rows per mask slice. Nothing score sized."""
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
    if mask is not None:          # the masked order: the range rows of each mask slice (mask_ranges)
        m4 = mask.expand(tuple(q.shape[:-1]) + (T,))
        lead = 1
        for d, s in zip(m4.shape[:-2], m4.stride()[:-2]):
            lead *= d if s else 1
        return out + [lead * T * 4] * 8
    if stores_ds(q.dtype, T, has_lse, precision(q.dtype, tf32, portable)):     # and the score gradients of the heads held at once
        out.append(ds_heads(T, B * H, q.dtype) * T * T * _ds_size(q.dtype))
    elif order() == "onepass":     # the float32 dq workspace and the turn counters
        cfg = configs(q4.shape[-1], q.dtype, precision(q.dtype, tf32, portable), device=q.device)
        BM, BD = cfg["kv"][0], max(16, 1 << (q4.shape[-1] - 1).bit_length())
        nq = -(-T // BM)
        out += [B * H * nq * BM * BD * 4, B * H * nq * 4]
    return out


def _lse4(lse: torch.Tensor, B: int, H: int, T: int) -> torch.Tensor:
    """The forward's log sum exp as [B, H, T'] (T' >= T, unit stride on T): torch's flash kernel
    pads its rows, so only the first T entries of each row are read."""
    if lse.dim() == 2:
        lse = lse.unsqueeze(0)
    elif lse.dim() > 3:
        lse = lse.reshape((-1,) + tuple(lse.shape[-2:]))
    if tuple(lse.shape[:2]) != (B, H) or lse.shape[2] < T:
        raise ValueError(f"[TS1828] lse must be [.., H, T] = [{B}, {H}, {T}], got {tuple(lse.shape)}")
    if lse.stride(-1) != 1:
        lse = lse.contiguous()
    return lse


def _triton_ds(q4, k4, v4, o4, do4, lin, out, scale, causal, prec, cfg, events, num_stages, pos_zero=False):
    """The stored schedule (``stores_ds``): dk, dv and the score gradients per key block, then dq
    from them, a group of heads at a time."""
    B, H, T, D = q4.shape
    BD = max(16, 1 << (D - 1).bit_length())
    cfg = {**configs(D, q4.dtype, device=q4.device), **(cfg or {})}
    # one stage: a second stage of the streamed float32 tiles spills registers beside the stored tile
    # (measured 11 ms against 3 at [8, 16, 512, 64]); the stage count never changes a sum's order
    ns = num_stages or 1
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
    RM, RN, rw = cfg["rowstats"][:3]
    if lin is None:
        _rowstats[(triton.cdiv(T, RM), B * H)](q4, k4, v4, o4, do4, lse2, delta, sb, sh, st, ob, oh, ot, H, T, D,
                                              qk_scale, CAUSAL=causal, BM=RM, BN=RN, BD=BD, PREC=prec,
                                              num_warps=rw, num_stages=1, enable_fp_fusion=False)
    else:
        _rowdelta[(triton.cdiv(T, RM), B * H)](o4, do4, lin, lse2, delta, v4, sb, sh, ob, oh, ot, lin.stride(0),
                                              lin.stride(1), H, T, D, BM=RM, BD=BD, PREC=prec, num_warps=rw,
                                              num_stages=1,
                                              enable_fp_fusion=False)
    for bh0 in range(0, B * H, heads):
        n = min(heads, B * H - bh0)
        BM, BN, w = (cfg.get("kv_ds") or cfg["kv"])[:3]
        _bwd_kv_store[(_grid(triton.cdiv(T, BN), causal), n)](q4, k4, v4, do4, lse2, delta, out[1], out[2], ds, sb, sh, st, ob, oh,
                                              ot, gb, gh, gt, H, T, D, bh0, qk_scale,
                                              float(scale), CAUSAL=causal, BM=BM, BN=BN, BD=BD, PREC=prec,
                                              PAIR=pairs(causal), POSZ=bool(pos_zero), num_warps=w, num_stages=ns,
                                              enable_fp_fusion=False)
        if bh0 == 0:
            _mark(events)
        BM, BN, w = (cfg.get("q_ds") or cfg["q"])[:3]
        _bwd_q_ds[(_grid(triton.cdiv(T, BM), causal), n)](ds, k4, out[0], sb, sh, st, gb, gh, gt, H, T, D, bh0,
                                          float(scale), CAUSAL=causal, BM=BM, BN=BN, BD=BD, PREC=prec,
                                          PAIR=pairs(causal), POSZ=bool(pos_zero), num_warps=w,
                                          num_stages=ns, enable_fp_fusion=False)
    _mark(events)
    return out


def _triton(q, k, v, o, do, scale: float, causal: bool, tf32: bool, cfg=None, events=None,
            lse: Optional[torch.Tensor] = None, num_stages: Optional[int] = None,
            use_ds: bool = True, portable: bool = False, out_order=None, pos_zero: bool = False,
            schedule: Optional[str] = None, mask: Optional[torch.Tensor] = None, ranges=None) -> torch.Tensor:
    """``cfg`` overrides the block table, ``num_stages`` the stage count and ``events`` (a list)
    collects one CUDA event before and after each kernel (with ``lse``: before dq, between, after
    dk and dv; without it one more after the row statistics, which run first; in the stored schedule
    before, after the first dk and dv launch, at the end),
    ``use_ds=False`` keeps the recompute schedule: for scripts/bench_attention_grad.py and the tests only.
    ``schedule``: the recompute schedule's visit order, "two" or "onepass" (None follows ``order()``)."""
    shape = q.shape
    q4, k4, v4, o4, do4 = (_as4(t) for t in (q, k, v, o, do))
    if not (q4.stride() == k4.stride() == v4.stride()):
        q4, k4, v4 = q4.contiguous(), k4.contiguous(), v4.contiguous()
    if o4.stride() != do4.stride():
        o4, do4 = o4.contiguous(), do4.contiguous()
    B, H, T, D = q4.shape
    out = _out_buffer((3,) + tuple(q4.shape), q.dtype, q.device, out_order if q.dim() == 4 else None)
    prec = precision(q.dtype, tf32, portable)
    if mask is not None:       # a boolean mask: the two kernel recompute order over its live ranges
        cfg = {**mask_configs(D, q.dtype, prec, device=q.device), **(cfg or {})}
        ns = num_stages or stages(D, q.dtype, _smem_per_block(q.device), prec, device=q.device)
        return _triton_masked(q4, k4, v4, o4, do4, mask4(mask, q4.shape), lse, out, scale, causal, prec, cfg,
                              events, ns, pos_zero, exact_mode(q.dtype, portable, D), num_stages,
                              ranges=ranges).reshape((3,) + tuple(shape))
    if stores_ds(q.dtype, T, prec=prec) and use_ds:
        return _triton_ds(q4, k4, v4, o4, do4, None if lse is None else _lse4(lse, B, H, T), out, scale, causal,
                          prec, cfg, events, num_stages, pos_zero).reshape((3,) + tuple(shape))
    lse2 = torch.empty((B * H, T), dtype=torch.float32, device=q.device)
    delta = torch.empty_like(lse2)
    BD = max(16, 1 << (D - 1).bit_length())
    cfg = {**configs(D, q.dtype, prec, device=q.device), **(cfg or {})}
    ns = num_stages or stages(D, q.dtype, _smem_per_block(q.device), prec, device=q.device)
    sb, sh, st, _ = q4.stride()
    ob, oh, ot, _ = o4.stride()
    gb, gh, gt, _ = out[0].stride()
    qk_scale = float(scale) * LOG2E
    sched = schedule or order()
    if sched in ("onepass", "onepass1"):
        return _triton_onepass(q4, k4, v4, o4, do4, lse, out, lse2, delta, scale, causal, prec, cfg, events, ns,
                               pos_zero, exact_mode(q.dtype, portable, D), two=sched == "onepass").reshape((3,) + tuple(shape))
    # dq first: its programs own the query rows and leave lse2 and delta for the dk and dv kernel
    BM, BN, w, nsq = _tile(cfg["q"], ns, num_stages)
    _mark(events)
    if lse is None:
        lin, lb, lh = lse2, 0, 0
        RM, RN, rw = cfg["rowstats"][:3]
        _rowstats[(triton.cdiv(T, RM), B * H)](q4, k4, v4, o4, do4, lse2, delta, sb, sh, st, ob, oh, ot, H, T, D,
                                              qk_scale, CAUSAL=causal, BM=RM, BN=RN, BD=BD, PREC=prec,
                                              num_warps=rw, num_stages=1, enable_fp_fusion=False)
        _mark(events)
    else:
        lin = _lse4(lse, B, H, T)
        lb, lh = lin.stride(0), lin.stride(1)
    _bwd_q[(_grid(triton.cdiv(T, BM), causal), B * H)](q4, k4, v4, o4, do4, lin, lse2, delta, out[0], sb, sh,
                                       st, ob, oh, ot, gb, gh, gt, lb, lh, H, T, D, qk_scale, float(scale),
                                       CAUSAL=causal, HAS_LSE=lse is not None, BM=BM, BN=BN, BD=BD, PREC=prec,
                                       PAIR=pairs(causal), POSZ=bool(pos_zero), EXACT=exact_mode(q.dtype, portable, D), num_warps=w,
                                       num_stages=nsq,
                                       enable_fp_fusion=False)
    _mark(events)
    BM, BN, w, nskv = _tile(cfg["kv"], ns, num_stages)
    _bwd_kv[(_grid(triton.cdiv(T, BN), causal), B * H)](q4, k4, v4, do4, lse2, delta, out[1], out[2], sb, sh,
                                        st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, float(scale),
                                        CAUSAL=causal, BM=BM, BN=BN, BD=BD, PREC=prec, PAIR=pairs(causal),
                                        POSZ=bool(pos_zero), num_warps=w, num_stages=nskv, enable_fp_fusion=False)
    _mark(events)
    return out.reshape((3,) + tuple(shape))


def mask4(mask: torch.Tensor, shape) -> torch.Tensor:
    """The mask as [B, H, T, T] over q's [B, H, T, D] (``_as4``), a view where the broadcast allows
    (stride 0 along a broadcast dim); a bool mask is read as its bytes."""
    lead = tuple(shape[:-1]) + (shape[-2],)
    m = mask.expand(lead)
    if m.dim() == 3:
        m = m.unsqueeze(0)
    elif m.dim() > 4:
        m = m.reshape((-1,) + tuple(m.shape[-3:]))
    return m.view(torch.uint8) if m.dtype == torch.bool else m


MASK_RANGE_TILE = (32, 512)     # (rows, keys) per step of _mask_rows: any size gives the same ranges;
# wide key steps read the mask in long runs (L40S, [8192, 8192]: 0.25 ms against 0.52 at 64 x 64)


def mask_ranges(m4: torch.Tensor, causal: bool, slices=None):
    """Row ranges (first, last + 1, and the same where every key between is live, else [T, 0)), then the
    column ranges likewise: eight int32 [slices, T] of a [B, H, T, T] mask (``mask4``), and the range
    strides (batch, head). A slice per batch row and head the mask varies along: a mask broadcast
    over both is one slice. Rows with no live key get [T, 0). ``slices`` (RB, RH): that many instead,
    one per batch row and head index of ``m4`` (``mask_scan``: the mask's own leading sizes)."""
    B, H, T, _ = m4.shape
    mb, mh, mr, mc = m4.stride()
    RB, RH = (B if mb else 1), (H if mh else 1)
    if slices is not None:
        RB, RH = slices
        mb, mh = (mb if RB > 1 else 0), (mh if RH > 1 else 0)
    rr = [torch.empty((RB * RH, T), dtype=torch.int32, device=m4.device) for _ in range(4)]
    rr += [torch.full((RB * RH, T), T, dtype=torch.int32, device=m4.device)]
    rr += [torch.zeros((RB * RH, T), dtype=torch.int32, device=m4.device) for _ in range(3)]
    BM, BN = MASK_RANGE_TILE
    _mask_rows[(triton.cdiv(T, BM), RB * RH)](m4, *rr[:4], rr[4], rr[5], rr[6], mb, mh, mr, mc, RH, T,
                                             CAUSAL=causal, BM=BM, BN=BN, num_warps=4, num_stages=2,
                                             enable_fp_fusion=False)
    _mask_cols_done[(triton.cdiv(T, 1024), RB * RH)](rr[4], rr[5], rr[6], rr[7], T, BN=1024, num_warps=4,
                                                    enable_fp_fusion=False)
    return rr, (RH * T if mb else 0), (T if mh else 0)


# The widest head dim the Triton kernels take; wider ones run the float32 torch blocks.
BWD_MAX_HEAD = 128


def mask_scan(mask: torch.Tensor, causal: bool):
    """The eight range arrays of ``mask_ranges`` for a boolean mask of 2 dims [T, T] or 4 dims
    [B or 1, H or 1, T, T], each shaped as the mask's rows (``mask.shape[:-1]``, int32). One read of
    the mask, made before the attention forward (compiler/runtime.MaskScanStep): its kernel reads the
    four row arrays (the row ranges and interior runs compiler/lower.mask_live_ranges computes
    otherwise) and the backward takes all eight (``attention_grad(ranges=)``). ``causal``: the scan
    keeps keys j <= i only, as the backward's own scan does; the forward reads the same scores with
    them (every key they leave out is masked by the causal condition too)."""
    shape = tuple(mask.shape[:-1])
    if mask.device.type == "meta":
        return [torch.empty(shape, dtype=torch.int32, device="meta") for _ in range(8)]
    m4 = mask if mask.dim() == 4 else mask[None, None]
    m4 = m4.view(torch.uint8) if m4.dtype == torch.bool else m4
    rr, _, _ = mask_ranges(m4, causal, slices=(m4.shape[0], m4.shape[1]))
    return [r.view(shape) for r in rr]


# The masked kernels' tiles, 16 bit operands: (BM, BN, warps, stages) per kernel, measured on an L40S
# (2026-12-09, Triton 3.9, [4, 16, 4096, 64] and [2, 8, 8192, 128] bfloat16 under the S3 window mask).
# Head dim 128 at the unmasked table's 64 query rows spilled 44 registers in the dq kernel; 32 rows
# with 2 stages take 1.19 ms there against 1.76, and 32 keys per dk and dv program 0.98 against 1.29.
# A function of the head dim and dtype only: the masked kernels' bits are fixed by the shapes, the
# mask and these tiles. float32 and sm_75 keep configs().
MASK_TILES = {
    64: {"q": (64, 32, 4, 3), "kv": (32, 64, 4, 2), "rowstats": (64, 64, 4, 1)},
    128: {"q": (32, 32, 4, 2), "kv": (32, 32, 4, 2), "rowstats": (64, 64, 4, 1)},
}


def mask_configs(d: int, dtype: torch.dtype, prec: str = "ieee", device=None):
    """The masked kernels' tile configs: ``MASK_TILES`` for 16 bit operands, else ``configs``."""
    if dtype in (torch.float16, torch.bfloat16) and not sm75(device):
        return dict(MASK_TILES[64 if d <= 64 else 128])
    return configs(d, dtype, prec, device=device)


def _tile(c, ns, forced=None):
    """(BM, BN, warps, stages) of a config entry: ``forced`` stages when given (the num_stages argument),
    else the entry's own when it has them, else ``ns``."""
    return (c[0], c[1], c[2], forced or (c[3] if len(c) > 3 else ns))


def _triton_masked(q4, k4, v4, o4, do4, m4, lse, out, scale, causal, prec, cfg, events, ns, pos_zero, exact,
                   num_stages=None, ranges=None):
    """The two kernel recompute order under a boolean mask: the mask's live ranges (``mask_ranges``),
    the row statistics without the forward's log sum exp (``_rowstats_m``), the dq kernel over each
    query block's live key blocks (``_bwd_q_m``, the exact delta of 16 bit operands as in
    ``_bwd_q_one``) and the dk and dv kernel over each key block's live query blocks (``_bwd_kv_m``).
    Every block is visited in increasing order, so the bits are fixed by the shapes, the mask and the
    tiles."""
    B, H, T, D = q4.shape
    BD = max(16, 1 << (D - 1).bit_length())
    sb, sh, st, _ = q4.stride()
    ob, oh, ot, _ = o4.stride()
    gb, gh, gt, _ = out[0].stride()
    mb, mh, mr, mc = m4.stride()
    qk_scale = float(scale) * LOG2E
    lse2 = torch.empty((B * H, T), dtype=torch.float32, device=q4.device)
    delta = torch.empty_like(lse2)
    _mark(events)
    if ranges is None:
        rr, rsb, rsh = mask_ranges(m4, causal)
    else:       # the forward's scan (mask_scan): one slice per mask batch row and head, as it made them
        RB, RH = (ranges[0].shape[0], ranges[0].shape[1]) if ranges[0].dim() == 3 else (1, 1)
        rr = [r.reshape(RB * RH, T) for r in ranges]
        rsb, rsh = (RH * T if RB > 1 else 0), (T if RH > 1 else 0)
    _mark(events)
    if lse is None:
        lin, lb, lh = lse2, 0, 0
        RM, RN, rw, _ = _tile(cfg["rowstats"], 1)
        _rowstats_m[(triton.cdiv(T, RM), B * H)](q4, k4, v4, o4, do4, lse2, delta, m4, *rr[:4], sb, sh, st, ob, oh,
                                                ot, mb, mh, mr, mc, rsb, rsh, H, T, D, qk_scale, CAUSAL=causal,
                                                BM=RM, BN=RN, BD=BD, PREC=prec, num_warps=rw, num_stages=1,
                                                enable_fp_fusion=False)
        _mark(events)
    else:
        lin = _lse4(lse, B, H, T)
        lb, lh = lin.stride(0), lin.stride(1)
    BM, BN, w, nsq = _tile(cfg["q"], ns, num_stages)
    _bwd_q_m[(triton.cdiv(T, BM), B * H)](q4, k4, v4, o4, do4, lin, lse2, delta, out[0], m4, *rr[:4], sb, sh, st,
                                         ob, oh, ot, gb, gh, gt, lb, lh, mb, mh, mr, mc, rsb, rsh, H, T, D, qk_scale,
                                         float(scale), CAUSAL=causal, HAS_LSE=lse is not None, BM=BM, BN=BN, BD=BD,
                                         PREC=prec, POSZ=bool(pos_zero), EXACT=exact, num_warps=w,
                                         num_stages=nsq, enable_fp_fusion=False)
    _mark(events)
    BM, BN, w, nskv = _tile(cfg["kv"], ns, num_stages)
    _bwd_kv_m[(triton.cdiv(T, BN), B * H)](q4, k4, v4, do4, lse2, delta, out[1], out[2], m4, *rr[4:], sb, sh, st,
                                          ob, oh, ot, gb, gh, gt, mb, mh, mr, mc, rsb, rsh, H, T, D, qk_scale,
                                          float(scale), CAUSAL=causal, BM=BM, BN=BN, BD=BD, PREC=prec,
                                          POSZ=bool(pos_zero), num_warps=w, num_stages=nskv, enable_fp_fusion=False)
    _mark(events)
    return out


def _triton_onepass(q4, k4, v4, o4, do4, lse, out, lse2, delta, scale, causal, prec, cfg, events, ns, pos_zero,
                    exact, two: bool = True):
    """The one pass order: the row statistics (the dq kernel's tile rows with the forward's log sum
    exp, ``_rowstats`` without), then ``_bwd_onepass2`` over (batch row, pair of key blocks) where
    the dq kernel's key step equals the dk and dv kernel's query step (``two``; every 16 bit table),
    else ``_bwd_onepass`` over (batch row, key block). ``two=False`` (schedule "onepass1", tests and
    measurement only) keeps one key block per program; both give the same bits."""
    B, H, T, D = q4.shape
    BD = max(16, 1 << (D - 1).bit_length())
    sb, sh, st, _ = q4.stride()
    ob, oh, ot, _ = o4.stride()
    gb, gh, gt, _ = out[0].stride()
    qk_scale = float(scale) * LOG2E
    _mark(events)
    if lse is None:
        RM, RN, rw = cfg["rowstats"][:3]
        _rowstats[(triton.cdiv(T, RM), B * H)](q4, k4, v4, o4, do4, lse2, delta, sb, sh, st, ob, oh, ot, H, T, D,
                                              qk_scale, CAUSAL=causal, BM=RM, BN=RN, BD=BD, PREC=prec,
                                              num_warps=rw, num_stages=1, enable_fp_fusion=False)
    else:
        lin = _lse4(lse, B, H, T)
        RM, _, rw = cfg["q"][:3]      # the rows the dq kernel computes the statistics over
        _rowdelta[(triton.cdiv(T, RM), B * H)](o4, do4, lin, lse2, delta, v4, sb, sh, ob, oh, ot, lin.stride(0),
                                              lin.stride(1), H, T, D, BM=RM, BD=BD, PREC=prec, num_warps=rw,
                                              num_stages=1,
                                              enable_fp_fusion=False)
    if exact_delta(q4.dtype):      # delta as sum p dp (exact_delta), over the dq kernel's tiles
        RM, RN, rw = cfg["q"][:3]
        _rowpdp[(triton.cdiv(T, RM), B * H)](q4, k4, v4, do4, lse2, delta, sb, sh, st, ob, oh, ot, H, T, D, qk_scale,
                                            CAUSAL=causal, BM=RM, BN=RN, BD=BD, PREC=prec, EXACT=exact, num_warps=rw,
                                            num_stages=1, enable_fp_fusion=False)
    _mark(events)
    BM, w = cfg["kv"][0], cfg["kv"][2]
    BN = cfg["q"][1]
    nq = triton.cdiv(T, BM)
    dqw = torch.empty((B * H, nq * BM, BD), dtype=torch.float32, device=q4.device)
    sem = torch.zeros((B * H * nq,), dtype=torch.int32, device=q4.device)
    kern, per = (_bwd_onepass2, 2 * BN) if two and BM == BN else (_bwd_onepass, BN)
    kern[(B * H, triton.cdiv(T, per))](q4, k4, v4, do4, lse2, delta, out[0], out[1], out[2], dqw, sem,
                                              sb, sh, st, ob, oh, ot, gb, gh, gt, H, T, D, qk_scale, float(scale),
                                              CAUSAL=causal, BM=BM, BN=BN, BD=BD, PREC=prec, POSZ=bool(pos_zero),
                                              num_warps=w, num_stages=ns, enable_fp_fusion=False)
    _mark(events)
    return out


def _out_buffer(shape, dtype, device, order=None) -> torch.Tensor:
    """The stacked [3, B, H, T, D] result, stored in the dim ``order`` (outermost first; the last dim
    innermost) the program planned for its readers (compiler/layout_chain.py choose_source_orders):
    the kernels write every gradient through its strides, so the entries are the same in any order."""
    if order is None or list(order) == list(range(len(shape))):
        return torch.empty(shape, dtype=dtype, device=device)
    order = [int(d) for d in order]
    if sorted(order) != list(range(len(shape))) or order[-1] != len(shape) - 1:
        raise ValueError(f"[TS1829] out_order {order} is not an order of {len(shape)} dims with the last one innermost")
    phys = torch.empty([shape[d] for d in order], dtype=dtype, device=device)
    return phys.permute(*[order.index(k) for k in range(len(shape))])


def _mark(events) -> None:
    if events is not None:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events.append(e)


def _blocked_torch(q, k, v, o, do, scale: float, causal: bool, block: int = 64,
                   lse: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The passes in float32 torch, query blocks of ``block`` rows in increasing order. With ``lse``
    (natural log, [.., T]) the probabilities are ``exp(s - lse)`` instead of a softmax of the block.
    ``mask`` (boolean, broadcast to [.., T, T]): a pair it masks has probability 0, and a row with no
    live key has none (its gradients are 0, as the forward's zero rows).
    On the CPU the five products of a block are compiler/cpu_matmul.matmul (the CPU executor's fixed
    order GEMM): torch.matmul there was MKL, whose sums followed its thread count (dq and dk of one
    head of 1500 rows differed between 1 and 2 torch threads, tests/test_cpu_thread_bits.py)."""
    from .cpu_matmul import matmul_for
    mm = matmul_for(q)
    dt = q.dtype
    q, k, v, o, do = (t.float() for t in (q, k, v, o, do))
    T = q.shape[-2]
    delta = (o * do).sum(-1, keepdim=True)
    if lse is not None:
        lse = lse.float()[..., :T].reshape(q.shape[:-1] + (1,))
    if mask is not None:
        mask = mask.to(q.device).bool().expand(q.shape[:-1] + (T,))
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    for m0 in range(0, T, block):
        m1 = min(T, m0 + block)
        hi = m1 if causal else T
        s = mm(q[..., m0:m1, :], k[..., :hi, :].transpose(-1, -2)) * scale
        if causal:
            rows = torch.arange(m0, m1, device=q.device)[:, None]
            cols = torch.arange(hi, device=q.device)[None, :]
            s = s.masked_fill(cols > rows, -math.inf)
        if mask is not None:
            keep = mask[..., m0:m1, :hi]
            s = s.masked_fill(~keep, -math.inf)
        p = torch.softmax(s, dim=-1) if lse is None else torch.exp(s - lse[..., m0:m1, :])
        if mask is not None:       # 0, not the NaN of a softmax over no live key
            p = torch.where(keep, p, torch.zeros((), dtype=p.dtype, device=p.device))
        dob = do[..., m0:m1, :]
        dv[..., :hi, :] += mm(p.transpose(-1, -2), dob)
        dp = mm(dob, v[..., :hi, :].transpose(-1, -2))
        # 16 bit operands: the block's delta as sum p dp over its keys (exact_delta), not o's
        dlt = (p * dp).sum(-1, keepdim=True) if exact_delta(dt) else delta[..., m0:m1, :]
        ds = p * (dp - dlt)
        dq[..., m0:m1, :] = mm(ds, k[..., :hi, :]) * scale
        dk[..., :hi, :] += mm(ds.transpose(-1, -2), q[..., m0:m1, :]) * scale
    return torch.stack([dq, dk, dv]).to(dt)


def attention_grad(q, k, v, o, do, scale: float, causal: bool, tf32: bool = False,
                   lse: Optional[torch.Tensor] = None, portable: bool = False, out_order=None,
                   pos_zero: bool = False, mask: Optional[torch.Tensor] = None, ranges=None) -> torch.Tensor:
    """dq, dk and dv stacked. ``mask`` (optional): the forward's boolean mask, broadcast to [.., T, T]
    (True = attend); a row with no live key has gradient 0 (``_triton_masked``). ``lse`` (optional): the forward's natural log sum exp of the scaled,
    masked scores per query row, ``[.., H, T]`` float32 (a padded last dim is fine); with it the row
    statistics pass reads it instead of recomputing it from q and k. ``portable``: the program runs
    in a same bits mode (same_bits or portable tensor cores): float32 products stay IEEE.
    ``out_order``: the dims of the result, outermost first, in which to store it (``_out_buffer``; CUDA
    with 4 dim operands; elsewhere the result is contiguous, the same entries). ``pos_zero``: +0.0 is
    stored where -0.0 would be, the entries ``0 + x`` has (every other value, NaN included, as it is):
    a program that sums dq, dk and dv into zero padded pieces of one tensor reads this result as that
    sum's view instead (layout_chain.merge_zero_cats); off by default. ``ranges`` (optional, with
    ``mask``): the mask's eight range arrays as ``mask_scan`` made them for the forward (the same
    numbers ``mask_ranges`` gives here, so the same bits); the backward then reads the mask once less."""
    if q.device.type == "meta":
        return torch.empty((3,) + tuple(q.shape), dtype=q.dtype, device="meta")
    if q.device.type == "cuda" and triton is not None and q.shape[-1] <= BWD_MAX_HEAD and q.numel() > 0:
        return _fitted(q, k, v, o, do, scale, causal, tf32, lse, portable, out_order, pos_zero, mask, ranges)
    r = _blocked_torch(q, k, v, o, do, scale, causal, lse=lse, mask=mask)
    return r + 0.0 if pos_zero else r


def _fitted(q, k, v, o, do, scale, causal, tf32, lse, portable, out_order=None, pos_zero=False, mask=None,
            ranges=None):
    """``_triton`` with its pipeline stages lowered while a kernel is over this GPU's shared memory (a
    T4's 64 KiB: the stage estimate of ``stages`` can be short of what Triton allocates). Stages never
    change a sum's order, so every count gives the same bits; the tiles, which do, are never changed
    here: when one stage is still over, TS700 names the need and the limit (Kaggle T4 suite 2026-12-01).
    Only an sm_75 GPU plans other tiles (TILES_SM75, through ``configs``); every other GPU keeps its
    table and its bits, or this refusal (docs/CROSS_CHIP.md)."""
    from ..kernel.triton_backend import ConfigResourceError
    prec = precision(q.dtype, tf32, portable)
    ds = stores_ds(q.dtype, q.shape[-2], prec=prec) and mask is None     # the stored schedule runs at 1 stage already
    ns = None
    while True:
        try:
            return _triton(q, k, v, o, do, scale, causal, tf32, lse=lse, portable=portable, num_stages=ns,
                           out_order=out_order, pos_zero=pos_zero, mask=mask, ranges=ranges)
        except Exception as e:   # noqa: BLE001 (only Triton's OutOfResources is handled here)
            if type(e).__name__ != "OutOfResources":
                raise
            cur = ns or (1 if ds else stages(q.shape[-1], q.dtype, _smem_per_block(q.device), prec, device=q.device))
            if cur > 1:
                ns = cur - 1
                continue
            err = ConfigResourceError(
                f"[TS700] attention backward (head dim {q.shape[-1]}, {str(q.dtype).replace('torch.', '')}): "
                f"needs {getattr(e, 'required', '?')} bytes of shared memory at one pipeline stage and this GPU "
                f"allows {getattr(e, 'limit', '?')}; no config with the same bits fits")
            if getattr(e, "name", "") == "shared memory":
                err.shared = (int(e.required), int(e.limit))
            raise err from None


def tolerance_length(shape) -> int:
    """The longest sum of the op (for the kernel layer's growth factor)."""
    dims: List[int] = [d if isinstance(d, int) else 1024 for d in shape[-2:]]
    return max(dims)
