"""Order free float32 sums: the same bits for any summation order, split, tile or SM count.

Docs: docs/ORDER_FREE_SUM.md. Author: Sharven Rane, 2026-11-24.

A float32 sum normally depends on the order of its additions, so a reduction gives other bits when
its block size, split count or number of programs changes. An order free sum (``osum``) instead
turns every term into an exact integer on one fixed point grid chosen from the row, adds the
integers (integer addition is associative, so every order gives the same total), and rounds the
total to float32 once.

The grid ("anchor"). Let ``emax`` be the largest biased exponent field among the finite terms of
the row (1 for an all zero or subnormal row). Every finite term is below ``2**(emax - 126)`` in
magnitude. The grid step is ``2**L`` with ``L = emax - 126 - PRECISION_BITS``, so each term is kept
to ``PRECISION_BITS`` (39) bits below the top of the row's range: a term ``x`` becomes the integer
``q = round_half_even(x / 2**L)``, ``|q| < 2**39``. ``emax`` is a maximum, which is exact and order
free too, so the grid itself does not depend on the order.

Exactness of the integer sum: ``MAX_TERMS`` (2**24 - 1) terms of magnitude below ``2**39`` add up to
less than ``2**63``, so the int64 total never overflows and is exact whatever the order. The only
roundings are one per term onto the grid (at most ``2**(L-1)`` each, so at most
``max|x| * 2**-39`` per term) and the final conversion to float32 (half an ulp of the result, plus a
second rounding only when the result is subnormal). For the same terms this is both independent of
the order and usually far more accurate than a float32 pairwise or sequential sum.

Special values: any NaN term, or both +inf and -inf, gives NaN; otherwise any +inf gives +inf and
any -inf gives -inf (counted as integers, so also order free). A zero total is +0.0 even when every
term is -0.0 (IEEE would give -0.0).

This module holds the definition. It is computed three ways that must agree bit for bit:

* :func:`order_free_sum` with torch integer ops on any device (CPU, CUDA), with optional chunking
  and permutation to show order freedom;
* :func:`order_free_sum_numpy` in NumPy (used by tests as an independent second implementation);
* the kernel IR reduction ``osum`` (``K.order_free_sum(axis, body)``), emitted by the Triton and
  numba backends (kernel/triton_backend.py, kernel/cpu_backend.py) with the same integer steps.

The binned variant (second half of this file, IR op ``bsum``) needs no anchor: its grid is fixed by
the float32 format, its int64 state merges by addition, and its result is the exact sum rounded once.
It is a different function from the anchored sum and never replaces its bits.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

PRECISION_BITS = 39            # bits kept below the top of the row's range
MAX_TERMS = (1 << 24) - 1      # n * 2**39 < 2**63: the int64 total cannot overflow
_SHIFT_UP = PRECISION_BITS - 24  # 15: a term at the row's top exponent is shifted left by this


class OrderFreeSumError(ValueError):
    """An order free sum cannot run as asked (too many terms, a dtype it does not take)."""

    code = "TS1080"


# --------------------------------------------------------------------------- torch implementation


def _fields(x):
    """(bits, biased exponent field, effective exponent >= 1, integer significand) of float32 x."""
    import torch

    bits = x.contiguous().view(torch.int32)
    e = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    ee = torch.clamp(e, min=1)
    m = torch.where(e > 0, mant | 0x800000, mant).to(torch.int64)
    return bits, e, ee, m


def anchor(x, dim: int = -1, keepdim: bool = True):
    """The row's anchor exponent emax (int32): largest exponent field among finite terms, >= 1."""
    import torch

    _, e, ee, _ = _fields(x)
    ee = torch.where(e == 0xFF, torch.ones_like(ee), ee)
    if x.shape[dim] == 0:
        shape = list(x.shape)
        if keepdim:
            shape[dim] = 1
        else:
            del shape[dim]
        return torch.ones(shape, dtype=torch.int32, device=x.device)
    return ee.amax(dim=dim, keepdim=keepdim)


def quantize(x, emax):
    """Integer grid values q (int64) of float32 terms x for the anchor emax (broadcast to x), and
    the special value masks (nan, +inf, -inf)."""
    import torch

    bits, e, ee, m = _fields(x)
    sh = (ee - emax + _SHIFT_UP).to(torch.int64)
    left = m << torch.clamp(sh, min=0)
    s = torch.clamp(-sh, min=1, max=62)
    hi = m >> s
    rem = m & ((torch.ones_like(m) << s) - 1)
    half = torch.ones_like(m) << (s - 1)
    up = (rem > half) | ((rem == half) & ((hi & 1) == 1))
    right = hi + up.to(torch.int64)
    q = torch.where(sh >= 0, left, right)
    fin = e != 0xFF
    q = torch.where(fin, q, torch.zeros_like(q))
    q = torch.where(bits < 0, -q, q)
    nan = (e == 0xFF) & ((bits & 0x7FFFFF) != 0)
    pinf = bits == 0x7F800000
    ninf = bits == -8388608      # 0xFF800000 as int32
    return q, nan, pinf, ninf


def finish(total, emax, nan, pinf, ninf):
    """Round the exact integer total on the grid of emax to float32 (counts are int64 tensors)."""
    import torch

    f = total.to(torch.float32)
    L = emax.to(torch.int64) - 126 - PRECISION_BITS
    low = L < -126
    a = torch.where(low, L + 64, L)
    scale_a = ((a + 127) << 23).to(torch.int32).view(torch.float32)
    r = f * scale_a
    r = torch.where(low, r * (2.0 ** -64), r)       # float32 times an exact power of two
    r = torch.where(total == 0, 0.0, r)
    r = torch.where(ninf > 0, float("-inf"), r)
    r = torch.where(pinf > 0, float("inf"), r)
    return torch.where((nan > 0) | ((pinf > 0) & (ninf > 0)), float("nan"), r)


def order_free_sum(x, dim: int = -1, keepdim: bool = False, chunks: Optional[int] = None,
                   perm=None):
    """Order free sum of a float32 tensor along dim, with torch integer ops on x's device.

    chunks and perm only exist to show order freedom: the terms are permuted by perm (an index
    tensor along dim), cut into `chunks` partial sums (each an exact int64 partial on the shared
    grid), and the partials added in reverse order. Every choice gives the same bits."""
    import torch

    if x.dtype != torch.float32:
        raise OrderFreeSumError(f"order free sums take float32 terms, got {x.dtype} "
                                "(widen half precision terms to float32 first, which is exact)")
    dim = dim % x.dim() if x.dim() else 0
    n = x.shape[dim]
    if n > MAX_TERMS:
        raise OrderFreeSumError(f"an order free sum takes at most {MAX_TERMS} terms per row "
                                f"(2**24 - 1), got {n}: the int64 total could overflow")
    if perm is not None:
        x = x.index_select(dim, perm.to(x.device))
    emax = anchor(x, dim, keepdim=True)
    q, nan, pinf, ninf = quantize(x, emax)
    if chunks and chunks > 1 and n:
        parts = [p.sum(dim=dim, keepdim=True) for p in torch.tensor_split(q, chunks, dim=dim)]
        total = parts[-1]
        for p in reversed(parts[:-1]):
            total = total + p
    else:
        total = q.sum(dim=dim, keepdim=True)
    cnt = lambda b: b.to(torch.int64).sum(dim=dim, keepdim=True)  # noqa: E731
    r = finish(total, emax, cnt(nan), cnt(pinf), cnt(ninf))
    return r if keepdim else r.squeeze(dim)


def error_bound(x, dim: int = -1):
    """Proven bound on |order_free_sum(x) - exact sum| per row, in float64, before the final
    rounding: n * 2**(L - 1) with L the grid exponent (the final rounding adds half an ulp of the
    float32 result, plus a second rounding only for subnormal results)."""
    import torch

    emax = anchor(x, dim, keepdim=False).to(torch.float64)
    n = x.shape[dim]
    return n * torch.pow(torch.tensor(2.0, dtype=torch.float64, device=x.device),
                         emax - 126 - PRECISION_BITS - 1)


# --------------------------------------------------------------------------- NumPy implementation


def order_free_sum_numpy(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """The same definition in NumPy (an independent implementation for the tests)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    axis = axis % x.ndim
    if x.shape[axis] > MAX_TERMS:
        raise OrderFreeSumError(f"at most {MAX_TERMS} terms per row")
    bits = x.view(np.int32).astype(np.int64)
    e = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    ee = np.maximum(e, 1)
    m = np.where(e > 0, mant | 0x800000, mant)
    fin = e != 0xFF
    if x.shape[axis] == 0:
        emax = np.ones(x.shape[:axis] + (1,) + x.shape[axis + 1:], np.int64)
    else:
        emax = np.where(fin, ee, 1).max(axis=axis, keepdims=True)
    sh = ee - emax + _SHIFT_UP
    q = np.zeros_like(m)
    up = sh >= 0
    q[up] = m[up] << sh[up]
    s = np.clip(-sh, 1, 62)
    hi = m >> s
    rem = m & ((np.int64(1) << s) - 1)
    half = np.int64(1) << (s - 1)
    rnd = hi + ((rem > half) | ((rem == half) & ((hi & 1) == 1)))
    q = np.where(up, q, rnd)
    q = np.where(fin, q, 0)
    q = np.where(bits < 0, -q, q)
    total = q.sum(axis=axis, keepdims=True)
    nan = ((e == 0xFF) & (mant != 0)).sum(axis=axis, keepdims=True)
    pinf = (bits == 0x7F800000).sum(axis=axis, keepdims=True)
    ninf = (bits == -8388608).sum(axis=axis, keepdims=True)
    f = total.astype(np.float32)
    L = emax - 126 - PRECISION_BITS
    low = L < -126
    a = np.where(low, L + 64, L)
    scale = ((a + 127) << 23).astype(np.int32).view(np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        r = f * scale
        r = np.where(low, r * np.float32(2.0 ** -64), r).astype(np.float32)
    r = np.where(total == 0, np.float32(0.0), r)
    r = np.where(ninf > 0, np.float32(-np.inf), r)
    r = np.where(pinf > 0, np.float32(np.inf), r)
    r = np.where((nan > 0) | ((pinf > 0) & (ninf > 0)), np.float32(np.nan), r)
    return np.squeeze(r.astype(np.float32), axis=axis)


# --------------------------------------------------------------------------- standalone CUDA sum

_CUDA = {}


def _cuda_kernels():
    if "anchor" in _CUDA:
        return _CUDA["anchor"], _CUDA["sum"]
    import triton
    import triton.language as tl

    @triton.jit
    def ts_osum_anchor(p_x, p_out, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
        pid = tl.program_id(0)
        best = tl.full((BLOCK,), 1, tl.int32)
        for it in range(ITERS):
            off = (pid * ITERS + it) * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(p_x + off, mask=off < N, other=0.0)
            bits = x.to(tl.int32, bitcast=True)
            e = (bits >> 23) & 255
            ee = tl.where(e == 255, 1, tl.maximum(e, 1))
            best = tl.maximum(best, ee)
        tl.store(p_out + pid, tl.max(best, axis=0))

    @triton.jit
    def ts_osum_part(p_x, p_anchor, p_out, N, NPROG, BLOCK: tl.constexpr, ITERS: tl.constexpr,
                     PB: tl.constexpr):
        pid = tl.program_id(0)
        pa = tl.arange(0, PB)
        emax = tl.max(tl.load(p_anchor + pa, mask=pa < NPROG, other=1), axis=0)
        acc = tl.zeros((BLOCK,), tl.int64)
        nan = tl.zeros((BLOCK,), tl.int32)
        pinf = tl.zeros((BLOCK,), tl.int32)
        ninf = tl.zeros((BLOCK,), tl.int32)
        for it in range(ITERS):
            off = (pid * ITERS + it) * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(p_x + off, mask=off < N, other=0.0)
            bits = x.to(tl.int32, bitcast=True)
            e = (bits >> 23) & 255
            mant = bits & 8388607
            ee = tl.maximum(e, 1)
            m = tl.where(e > 0, mant | 8388608, mant).to(tl.int64)
            sh = (ee - emax + 15).to(tl.int64)
            left = m << tl.maximum(sh, 0)
            s = tl.minimum(tl.maximum(-sh, 1), 62)
            hi = m >> s
            rem = m & ((tl.full(m.shape, 1, tl.int64) << s) - 1)
            half = tl.full(m.shape, 1, tl.int64) << (s - 1)
            up = (rem > half) | ((rem == half) & ((hi & 1) == 1))
            q = tl.where(sh >= 0, left, hi + up.to(tl.int64))
            q = tl.where(e == 255, 0, q)
            q = tl.where(bits < 0, -q, q)
            acc += q
            nan += ((e == 255) & (mant != 0)).to(tl.int32)
            pinf += (bits == 2139095040).to(tl.int32)
            ninf += (bits == -8388608).to(tl.int32)
        tl.store(p_out + pid * 4 + 0, tl.sum(acc, axis=0))
        tl.store(p_out + pid * 4 + 1, tl.sum(nan, axis=0).to(tl.int64))
        tl.store(p_out + pid * 4 + 2, tl.sum(pinf, axis=0).to(tl.int64))
        tl.store(p_out + pid * 4 + 3, tl.sum(ninf, axis=0).to(tl.int64))

    @triton.jit
    def ts_osum_finish(p_anchor, p_parts, p_out, NPROG, PB: tl.constexpr):
        pa = tl.arange(0, PB)
        ok = pa < NPROG
        emax = tl.max(tl.load(p_anchor + pa, mask=ok, other=1), axis=0)
        tot = tl.sum(tl.load(p_parts + pa * 4, mask=ok, other=0), axis=0)
        nan = tl.sum(tl.load(p_parts + pa * 4 + 1, mask=ok, other=0), axis=0)
        pinf = tl.sum(tl.load(p_parts + pa * 4 + 2, mask=ok, other=0), axis=0)
        ninf = tl.sum(tl.load(p_parts + pa * 4 + 3, mask=ok, other=0), axis=0)
        L = emax - 165
        low = L < -126
        sc = ((tl.where(low, L + 64, L) + 127) << 23).to(tl.float32, bitcast=True)
        r = tot.to(tl.float32) * sc
        r = tl.where(low, r * 5.421010862427522e-20, r)
        r = tl.where(tot == 0, 0.0, r)
        r = tl.where(ninf > 0, float("-inf"), r)
        r = tl.where(pinf > 0, float("inf"), r)
        r = tl.where((nan > 0) | ((pinf > 0) & (ninf > 0)), float("nan"), r)
        tl.store(p_out, r)

    _CUDA["anchor"], _CUDA["sum"], _CUDA["finish"] = ts_osum_anchor, ts_osum_part, ts_osum_finish
    return ts_osum_anchor, ts_osum_part


def _sm_count(device) -> int:
    import torch
    key = ("sms", str(device))
    if key not in _CUDA:
        _CUDA[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _CUDA[key]


def order_free_sum_cuda(x, block: int = 1024, programs: Optional[int] = None):
    """Order free sum of every element of a float32 CUDA tensor with two Triton kernels: a max of
    exponent fields per program, then an int64 partial per program, added on the device. The
    number of programs (default: 4 per SM) and the block size change the order of every addition
    and never the bits."""
    import torch

    if x.dtype != torch.float32 or not x.is_cuda:
        raise OrderFreeSumError(f"order_free_sum_cuda takes a float32 CUDA tensor, got {x.dtype} on {x.device}; "
                                "order_free_sum(x.reshape(-1)) takes a float32 tensor on any device")
    x = x.reshape(-1).contiguous()
    n = x.numel()
    if n > MAX_TERMS:
        raise OrderFreeSumError(f"at most {MAX_TERMS} terms, got {n}")
    if programs is None:
        programs = 4 * _sm_count(x.device)
    programs = min(programs, 8192)
    tiles = max(1, -(-n // block))
    programs = max(1, min(programs, tiles))
    iters = -(-tiles // programs)
    programs = -(-tiles // iters)
    k_anchor, k_sum = _cuda_kernels()
    pb = 1 << max(0, programs - 1).bit_length()
    a = torch.empty(programs, dtype=torch.int32, device=x.device)
    k_anchor[(programs,)](x, a, n, BLOCK=block, ITERS=iters, enable_fp_fusion=False)
    parts = torch.empty(programs * 4, dtype=torch.int64, device=x.device)
    k_sum[(programs,)](x, a, parts, n, programs, BLOCK=block, ITERS=iters, PB=pb, enable_fp_fusion=False)
    out = torch.empty((), dtype=torch.float32, device=x.device)
    _CUDA["finish"][(1,)](a, parts, out, programs, PB=pb, enable_fp_fusion=False)
    return out


def describe() -> Tuple[str, ...]:
    """One line facts for reports."""
    return (f"order free sum: int64 total on a grid {PRECISION_BITS} bits below the row's top "
            f"exponent, at most {MAX_TERMS} terms per row",)


# =========================================================================== binned order free sum
#
# The anchored sum above needs the row's largest exponent before it can put any term on its grid,
# so a reduction whose maximum is not already known reads its terms twice, and two partial sums on
# different anchors cannot be added. The binned sum fixes its grid by the float32 format instead.
#
# Every finite float32 x is exactly m * 2**(ee - 150), m an integer below 2**24 and ee = max(e, 1)
# with e its biased exponent field (subnormals: e = 0, ee = 1, no hidden bit). In units of 2**-149,
# the smallest subnormal, x is the integer m << (ee - 1): its lowest bit position ee - 1 is in
# [0, 253] and its highest below 277. Bin j holds the bit positions [32 j, 32 j + 32); BINS = 9
# bins cover positions 0 to 287. A term with p = ee - 1 starts in bin p >> 5, and w = m << (p & 31)
# is below 2**55, so the term is exactly lo * 2**(32 j) + hi * 2**(32 (j + 1)) with lo = w mod 2**32
# and hi = w >> 32 < 2**23: two integers on fixed global grids that depend on the term's own
# exponent field only. The state of a row is the integer vector of per bin sums of these parts
# (signed by the term), plus counts of terms, NaN, +inf, -inf and -0.0 terms. Each entry of the
# state is a sum of integers that are each a function of one term, so the state is a function of
# the multiset of terms, and merging two states is adding them: any order, chunking, block size or
# merge tree gives the same state, not only the same result.
#
# Headroom (lemma): a term adds at most 2**32 - 1 in magnitude to any bin, so with at most
# BINNED_MAX_TERMS = 2**31 - 1 terms every bin stays within (2**31 - 1)(2**32 - 1) < 2**63 - 2**32.
# The finish adds one carry of magnitude at most 2**31 to each bin, still below 2**63. More terms
# are refused (TS1082), in a state merge too (the count is part of the state).
#
# Finish: the exact total T = sum_j bin_j * 2**(32 j) (units of 2**-149) is normalized by carries
# (bins 0 to 8 in [0, 2**32), a signed carry bin 9), negated to a magnitude when negative, and
# rounded once to float32, nearest even, from its top 24 bits, a guard bit and a sticky bit. The
# grid step 2**-149 is the float32 subnormal step, so a total below 2**24 units is a float32 value
# exactly (its bit pattern is the integer itself), and a total at or beyond 2**128 - 2**103 rounds
# to infinity, as IEEE nearest even rounding does. So the result is the correctly rounded exact
# sum: the float32 nearest to the exact rational sum of the terms, ties to even.
#
# Special values follow the anchored contract: any NaN, or both infinities, give NaN (the canonical
# quiet NaN 0x7FC00000, payloads are not kept); else any +inf gives +inf and any -inf gives -inf.
# A zero total is -0.0 when the row has terms and every one is -0.0, else +0.0, which is the sign
# IEEE gives a sum that is exactly zero (the anchored sum always gives +0.0 here).
#
# The binned and the anchored sum are different functions: the anchored one rounds each term to a
# grid 39 bits below the row's top first, so its total is not the exact sum (it differs when the
# row's terms span more than 39 bits or its total cancels). The binned sum is a named variant of its
# own (IR op ``bsum``, ``compile(order_free="binned")``); it never replaces the ``osum`` bits.

BIN_BITS = 32                      # bit positions per bin
BINS = 9                           # bins 0..8: positions 0..287 of the 2**-149 grid
BINNED_MAX_TERMS = (1 << 31) - 1   # n * (2**32 - 1) + 2**31 < 2**63: no bin can overflow
S_COUNT, S_NAN, S_PINF, S_NINF, S_NEGZ = BINS, BINS + 1, BINS + 2, BINS + 3, BINS + 4
STATE_WIDTH = BINS + 5             # bins, then the counts of terms, NaN, +inf, -inf, -0.0
_LOW32 = (1 << 32) - 1
_NAN_BITS, _INF_BITS = 0x7FC00000, 0x7F800000


class BinnedSumError(OrderFreeSumError):
    """A binned order free sum cannot run as asked: not float32 terms, more than
    BINNED_MAX_TERMS terms in a row or in a merge, or a state of the wrong shape."""

    code = "TS1082"


def _binned_parts(x):
    """(start bin, signed low part, signed high part, nan, +inf, -inf, -0.0) of float32 terms x."""
    import torch

    bits, e, ee, m = _fields(x)
    pos = (ee - 1).to(torch.int64)
    k0 = pos >> 5
    w = m << (pos & 31)
    lo = w & _LOW32
    hi = w >> 32
    fin = e != 0xFF
    neg = bits < 0
    zero = torch.zeros_like(lo)
    lo = torch.where(fin, torch.where(neg, -lo, lo), zero)
    hi = torch.where(fin, torch.where(neg, -hi, hi), zero)
    nan = (e == 0xFF) & ((bits & 0x7FFFFF) != 0)
    pinf = bits == 0x7F800000
    ninf = bits == -8388608
    negz = bits == -(1 << 31)
    return k0, lo, hi, nan, pinf, ninf, negz


def binned_state(x, dim: int = -1):
    """The binned state of float32 terms x along dim: an int64 tensor of x's shape without dim,
    with a last axis of STATE_WIDTH (BINS bin sums, then the counts of terms, NaN, +inf, -inf and
    -0.0 terms). Runs with torch integer ops on x's device; integer scatter adds are exact in any
    order, so the state is the same on every device."""
    import torch

    if x.dtype != torch.float32:
        raise BinnedSumError(f"binned sums take float32 terms, got {x.dtype} (TS1082; widen half "
                             "precision terms to float32 first, which is exact)")
    if x.dim() == 0:
        x = x.reshape(1)
        dim = 0
    x = x.movedim(dim % x.dim(), -1)
    n = x.shape[-1]
    if n > BINNED_MAX_TERMS:
        raise BinnedSumError(f"a binned sum takes at most {BINNED_MAX_TERMS} terms per row "
                             f"(2**31 - 1), got {n} (TS1082): a bin could overflow int64")
    k0, lo, hi, nan, pinf, ninf, negz = _binned_parts(x.contiguous())
    lead = x.shape[:-1]
    bins = torch.zeros(lead + (BINS,), dtype=torch.int64, device=x.device)
    if n:
        bins.scatter_add_(-1, k0, lo)
        bins.scatter_add_(-1, k0 + 1, hi)
    cnt = lambda b: b.to(torch.int64).sum(-1, keepdim=True)  # noqa: E731
    count = torch.full(lead + (1,), n, dtype=torch.int64, device=x.device)
    return torch.cat([bins, count, cnt(nan), cnt(pinf), cnt(ninf), cnt(negz)], -1)


def _check_state(s):
    import torch

    if s.dtype != torch.int64 or s.dim() == 0 or s.shape[-1] != STATE_WIDTH:
        raise BinnedSumError(f"a binned state is an int64 tensor with a last axis of {STATE_WIDTH}, "
                             f"got {s.dtype} of shape {tuple(s.shape)} (TS1082)")


def binned_merge(a, b):
    """The state of the union of two multisets of terms: a + b. Refused (TS1082) when the merged
    term count passes BINNED_MAX_TERMS, where a bin could overflow."""
    _check_state(a)
    _check_state(b)
    s = a + b
    if s.numel() and int(s[..., S_COUNT].max()) > BINNED_MAX_TERMS:
        raise BinnedSumError(f"a merged binned state would hold more than {BINNED_MAX_TERMS} terms "
                             "(TS1082): a bin could overflow int64")
    return s


def _carry(d):
    """Carry normalize a list of BINS + 1 int64 tensors: bins 0..BINS-1 to [0, 2**32), the signed
    rest into the last."""
    for j in range(BINS):
        c = d[j] >> BIN_BITS
        d[j] = d[j] - (c << BIN_BITS)
        d[j + 1] = d[j + 1] + c
    return d


def binned_finish(state):
    """The float32 sum of a binned state: the exact total rounded once to nearest even (shape:
    the state's shape without its last axis)."""
    import torch

    _check_state(state)
    st = state
    zero = torch.zeros_like(st[..., 0])
    d = _carry([st[..., j] for j in range(BINS)] + [zero])
    neg = d[BINS] < 0
    d = _carry([torch.where(neg, -v, v) for v in d])
    over = (d[BINS] != 0) | (d[BINS - 1] >= (1 << (277 - BIN_BITS * (BINS - 1))))
    k, dk, dk1 = zero - 1, zero, zero
    pre = torch.zeros_like(neg)          # a nonzero bin below k - 1
    below = torch.zeros_like(neg)        # a nonzero bin below j - 1, as j runs
    for j in range(BINS):
        nzj = d[j] != 0
        k = torch.where(nzj, j, k)
        dk = torch.where(nzj, d[j], dk)
        dk1 = torch.where(nzj, d[j - 1] if j else zero, dk1)
        pre = torch.where(nzj, below, pre)
        if j:
            below = below | (d[j - 1] != 0)
    tot0 = (k < 0) & (d[BINS] == 0)
    bl = torch.frexp(dk.to(torch.float64))[1].to(torch.int64)    # bit length of dk (exact, < 2**32)
    sh = torch.clamp(bl + 7, min=8)
    x = (dk << 31) | (dk1 >> 1)          # the top two bins less one bit: 63 bits
    m = x >> sh
    rem = x & ((torch.ones_like(x) << sh) - 1)
    half = torch.ones_like(x) << (sh - 1)
    sticky = ((dk1 & 1) != 0) | pre
    up = (rem > half) | ((rem == half) & (sticky | ((m & 1) == 1)))
    m = m + up.to(torch.int64)
    field = BIN_BITS * k + bl - 23
    cr = m >> 24
    m = m >> cr
    field = field + cr
    exact = (k == 0) & (dk < (1 << 24))
    mag = torch.where(exact, dk, torch.where(over | (field >= 255), _INF_BITS, ((field - 1) << 23) + m))
    out = torch.where(neg, mag - (1 << 31), mag)
    allneg0 = (st[..., S_COUNT] > 0) & (st[..., S_NEGZ] == st[..., S_COUNT])
    out = torch.where(tot0, torch.where(allneg0, -(1 << 31), 0), out)
    pinf, ninf = st[..., S_PINF] > 0, st[..., S_NINF] > 0
    out = torch.where(ninf, -8388608, out)
    out = torch.where(pinf, _INF_BITS, out)
    out = torch.where((st[..., S_NAN] > 0) | (pinf & ninf), _NAN_BITS, out)
    return out.to(torch.int32).view(torch.float32)


class BinnedState:
    """The mergeable state of a binned order free sum: an int64 tensor ``t`` of shape
    (rows..., STATE_WIDTH). ``merge`` adds two states (the sum of the union of their terms, in any
    order or tree), ``finish`` rounds once to float32.

    Example:
        >>> import torch
        >>> a = BinnedState.of(torch.tensor([1.0, 2.0 ** -40]))
        >>> b = BinnedState.of(torch.tensor([-1.0]))
        >>> a.merge(b).finish().item() == 2.0 ** -40
        True
    """

    __slots__ = ("t",)

    def __init__(self, t):
        _check_state(t)
        self.t = t

    @classmethod
    def of(cls, x, dim: int = -1) -> "BinnedState":
        """The state of float32 terms x along dim (binned_state)."""
        return cls(binned_state(x, dim))

    @classmethod
    def empty(cls, shape=(), device=None) -> "BinnedState":
        """The state of no terms (its finish is +0.0), for rows of the given shape."""
        import torch
        return cls(torch.zeros(tuple(shape) + (STATE_WIDTH,), dtype=torch.int64, device=device))

    def merge(self, other: "BinnedState") -> "BinnedState":
        """The state of both term multisets (binned_merge)."""
        return BinnedState(binned_merge(self.t, other.t))

    def finish(self):
        """The float32 sum (binned_finish)."""
        return binned_finish(self.t)

    @property
    def count(self):
        """Terms per row (an int64 tensor)."""
        return self.t[..., S_COUNT]


def binned_sum(x, dim: int = -1, keepdim: bool = False, chunks: Optional[int] = None, perm=None):
    """Binned order free sum of a float32 tensor along dim: the exact sum of the terms rounded once
    to float32 (correctly rounded), one pass, no anchor. chunks and perm only exist to show order
    freedom: the terms are permuted by perm, cut into `chunks` states and merged in reverse order."""
    import torch

    if x.dtype != torch.float32:
        raise BinnedSumError(f"binned sums take float32 terms, got {x.dtype} (TS1082)")
    if x.dim() == 0:
        return binned_finish(binned_state(x))
    dim = dim % x.dim()
    if perm is not None:
        x = x.index_select(dim, perm.to(x.device))
    if chunks and chunks > 1 and x.shape[dim]:
        parts = [binned_state(p, dim) for p in torch.tensor_split(x, chunks, dim=dim)]
        st = parts[-1]
        for p in reversed(parts[:-1]):
            st = binned_merge(st, p)
    else:
        st = binned_state(x, dim)
    r = binned_finish(st)
    return r.unsqueeze(dim) if keepdim else r


# ---- NumPy: an independent implementation (np.add.at for the bins, Python integers for the finish)


def binned_state_numpy(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """The binned state in NumPy: shape x.shape without axis, plus a last axis of STATE_WIDTH."""
    x = np.moveaxis(np.asarray(x), axis, -1)
    if x.dtype != np.float32:
        raise BinnedSumError(f"binned sums take float32 terms, got {x.dtype} (TS1082)")
    n = x.shape[-1]
    if n > BINNED_MAX_TERMS:
        raise BinnedSumError(f"at most {BINNED_MAX_TERMS} terms per row (TS1082)")
    lead = x.shape[:-1]
    flat = np.ascontiguousarray(x).reshape(int(np.prod(lead, dtype=np.int64)), n)
    u = flat.view(np.uint32).astype(np.int64)
    e = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    sign = u >> 31
    m = np.where(e == 0, frac, frac + (1 << 23))
    p = np.maximum(e, 1) - 1
    w = m << (p % 32)
    fin = e != 0xFF
    s = np.where(sign == 1, -1, 1) * fin
    out = np.zeros((flat.shape[0], STATE_WIDTH), np.int64)
    rows = np.repeat(np.arange(flat.shape[0]), n)
    np.add.at(out, (rows, (p // 32).ravel()), (s * (w % (1 << 32))).ravel())
    np.add.at(out, (rows, (p // 32 + 1).ravel()), (s * (w // (1 << 32))).ravel())
    out[:, S_COUNT] = n
    out[:, S_NAN] = ((e == 0xFF) & (frac != 0)).sum(1)
    out[:, S_PINF] = ((e == 0xFF) & (frac == 0) & (sign == 0)).sum(1)
    out[:, S_NINF] = ((e == 0xFF) & (frac == 0) & (sign == 1)).sum(1)
    out[:, S_NEGZ] = (u == (1 << 31)).sum(1)
    return out.reshape(lead + (STATE_WIDTH,))


def _finish_bits_int(st) -> int:
    """float32 bits (unsigned) of one state row, with Python integers."""
    st = [int(v) for v in st]
    if st[S_NAN] or (st[S_PINF] and st[S_NINF]):
        return _NAN_BITS
    if st[S_PINF]:
        return _INF_BITS
    if st[S_NINF]:
        return 0xFF800000
    t = sum(st[j] << (BIN_BITS * j) for j in range(BINS))
    if t == 0:
        return 0x80000000 if st[S_COUNT] and st[S_NEGZ] == st[S_COUNT] else 0
    sgn = 0x80000000 if t < 0 else 0
    a = abs(t)
    top = a.bit_length() - 1
    if top <= 23:
        return sgn | a                  # subnormal or the smallest binade: exact
    sh = top - 23
    m, rem = a >> sh, a & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    if rem > half or (rem == half and m & 1):
        m += 1
    if m == 1 << 24:
        m, sh = m >> 1, sh + 1
    field = sh + 1
    if field >= 255:
        return sgn | _INF_BITS
    return sgn | (((field - 1) << 23) + m)


def binned_finish_numpy(state: np.ndarray) -> np.ndarray:
    """float32 sums of NumPy binned states (rounded with Python integers, one row at a time)."""
    st = np.asarray(state, np.int64)
    flat = st.reshape(-1, STATE_WIDTH)
    bits = np.array([_finish_bits_int(r) for r in flat], np.uint32)
    return bits.view(np.float32).reshape(st.shape[:-1])


def binned_sum_numpy(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """The binned order free sum in NumPy (an independent implementation for the tests)."""
    return binned_finish_numpy(binned_state_numpy(x, axis))
