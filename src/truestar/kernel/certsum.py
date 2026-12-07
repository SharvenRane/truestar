"""Certified order free sums: a fast float64 pass with a proven bound, the exact path only where
the bound cannot decide the bits.

Docs: docs/ORDER_FREE_SUM.md, section "Certify or fall back". Author: Sharven Rane, 2026-12-06.

The order free sum of a row (kernel/ordersum.py) is a fixed function of its terms: every term is
rounded onto the row's grid ``2**L`` to the integer ``q_i``, the integers are added exactly to
``T``, and ``T`` is rounded once by ``ordersum.finish``. Call that last step ``F(T)``. The exact
path computes ``T`` with integer arithmetic for every term. This module computes the same bits
faster for most rows:

1. Fast value. ``X~`` is the float64 sum of the finite terms, in any order (the loop is compiled
   with reassociation allowed, so LLVM vectorizes it), and ``A~`` the float64 sum of their
   magnitudes, in any order too.
2. Bound. Let ``X`` be the exact sum of the terms and ``S = T * 2**L`` the exactly specified sum.
   For any order of float64 additions ``|X~ - X| <= g * A`` with ``g = (n - 1) u / (1 - (n - 1) u)``
   and ``u = 2**-53`` (an addition tree of n leaves puts at most n - 1 roundings on any leaf's
   path; float32 terms are multiples of 2**-149, so no partial sum underflows into a lost bit).
   The same holds for ``A~``, so ``A <= A~ / (1 - g)``. A term whose exponent field is at least
   ``emax - 15`` lies on the grid exactly; any other term moves by at most ``2**(L - 1)``, so
   ``|X - S| <= k * 2**(L - 1)`` with ``k`` the number of such small nonzero terms. The float64
   bound ``B = fl(fl(n * 2**-52 * A~) + k * 2**L)`` is at least ``|X~ - S|``: each of its two
   parts is twice what it must cover, which pays for the two float64 roundings (proof in the
   docs).
3. Certificate. In units of the grid, ``T`` lies in ``[lo, hi]`` with ``lo`` and ``hi`` the
   float64 values ``(X~ -+ B) * 2**-L`` moved one float64 step outwards (``nextafter``), which
   covers the rounding of the subtraction and the addition. ``G(t)``, the finish step applied to a
   real ``t`` (float32 conversion, then the same power of two scalings), is a composition of round
   to nearest steps and multiplications by positive constants, so it is nondecreasing, and it is
   ``F(T)`` at every nonzero integer ``T``. If ``lo > 0`` or ``hi < 0`` (so ``T != 0``, whose
   result is +0.0) and ``G(lo)`` and ``G(hi)`` have the same bits, every ``T`` in between gives
   those bits: they are the exact path's bits. This is the filtered predicate of computational
   geometry applied to a rounding: decide with a cheap value and a proven error, recompute only
   when the decision is too close to call.
4. Fallback. Any other row (the interval holds a rounding boundary of the output, or zero) runs
   the exact integer path, transcribed from the definition, in the same compiled kernel.

Rows with a NaN or an infinity take their result from the special value counts, as the exact path
does (no sum is needed). A row whose terms are all zeros returns +0.0 (``A~ = 0`` exactly then).

So the output bits are the order free sum's bits for every input, by construction, and the
counters say how many rows took which way. Needs numba (the ``cpu-kernels`` extra). CPU only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

from .ordersum import MAX_TERMS, PRECISION_BITS, OrderFreeSumError

_SHIFT_UP = PRECISION_BITS - 24          # 15: exponent fields at least emax - 15 are on the grid

# Row ways (the per row code the kernel writes).
WAY_CERTIFIED = 0     # fast value and bound decided the bits
WAY_FALLBACK = 1      # exact integer path
WAY_SPECIAL = 2       # NaN or infinity among the terms: result from the counts
WAY_ZERO = 3          # every term is +0 or -0: +0.0
WAY_RECOUNTED = 4     # decided after a second pass counted the terms the grid moves


@dataclass
class FilterCounts:
    """How many rows took each way in one call (``rows`` is their total)."""

    rows: int = 0
    certified: int = 0      # decided by the fast pass and the bound (recounted included)
    recounted: int = 0      # of those, decided only after the second pass counted small terms
    fallback: int = 0
    special: int = 0
    zero: int = 0

    @property
    def fallback_rate(self) -> float:
        """The share of rows that took the fallback sum (0.0 with no rows)."""
        return self.fallback / self.rows if self.rows else 0.0

    def as_dict(self) -> Dict[str, float]:
        """The counts and the fallback rate as a dict."""
        return {"rows": self.rows, "certified": self.certified, "recounted": self.recounted,
                "fallback": self.fallback,
                "special": self.special, "zero": self.zero, "fallback_rate": self.fallback_rate}


# Totals over every call in this process, for reports (reset with reset_counts()).
TOTALS = FilterCounts()


def reset_counts() -> None:
    """Start the process wide filter counts (TOTALS) again from zero."""
    global TOTALS
    TOTALS = FilterCounts()


_KERNELS: dict = {}


def _kernels():
    if "rows" in _KERNELS:
        return _KERNELS["rows"]
    try:
        import numba
    except ImportError as exc:     # pragma: no cover - numba is in the test extra
        raise RuntimeError("[TS022] certified_order_free_sum needs numba (pip install truestar[cpu-kernels]); "
                           "ordersum.order_free_sum computes the same bits without it") from exc

    @numba.njit(fastmath={"reassoc"}, cache=False)
    def fast_pass(row, rowf, n):
        """One pass: the largest magnitude bits (a special value shows as >= 0x7F800000), the
        float64 sum and the float64 magnitude sum, in any order (reassociation is allowed: the
        bound holds for every order, so LLVM may vectorize)."""
        s = 0.0
        a = 0.0
        maxab = np.int32(0)
        for i in range(n):
            maxab = max(maxab, row[i] & 0x7FFFFFFF)
            v = np.float64(rowf[i])
            s += v
            a += abs(v)
        return maxab, s, a

    @numba.njit(cache=False)
    def max_bits(row, n):
        maxab = np.int32(0)
        for i in range(n):
            maxab = max(maxab, row[i] & 0x7FFFFFFF)
        return maxab

    @numba.njit(cache=False)
    def count_small(row, n, small_below):
        """Nonzero terms whose exponent field is below emax - 15 (the only ones the grid moves)."""
        k = 0
        for i in range(n):
            ab = row[i] & 0x7FFFFFFF
            k += 1 if (ab != 0 and ab < small_below) else 0
        return k

    @numba.njit(cache=False)
    def specials(row, n):
        nan = 0
        pinf = 0
        ninf = 0
        for i in range(n):
            ab = row[i] & 0x7FFFFFFF
            if ab > 0x7F800000:
                nan += 1
            elif ab == 0x7F800000:
                if row[i] > 0:
                    pinf += 1
                else:
                    ninf += 1
        return nan, pinf, ninf

    @numba.njit(cache=False)
    def finish_real(t, L):
        """The finish step on a real t in grid units (float64), a float32 value."""
        f = np.float32(t)
        if L < -126:
            r = f * np.float32(math.ldexp(1.0, L + 64))
            r = r * np.float32(2.0 ** -64)
        else:
            r = f * np.float32(math.ldexp(1.0, L))
        return r

    @numba.njit(cache=False)
    def certify(s, B, L):
        """(True, value) when every T in [(s - B) 2**-L, (s + B) 2**-L] gives the same bits."""
        t = math.ldexp(s, -L)
        b = math.ldexp(B, -L)
        lo = np.nextafter(t - b, -np.inf)
        hi = np.nextafter(t + b, np.inf)
        if lo > 0.0 or hi < 0.0:
            glo = finish_real(lo, L)
            ghi = finish_real(hi, L)
            # same sign and never NaN here, so equal values are equal bits
            if glo == ghi:
                return True, glo
        return False, np.float32(0.0)

    @numba.njit(cache=False)
    def exact_total(row, n, emax):
        """The exact path: every term's grid integer, added in int64 (kernel/ordersum.py)."""
        tot = np.int64(0)
        for i in range(n):
            b = np.int64(row[i])
            e = (b >> 23) & 0xFF
            if e == 0xFF:
                continue
            mant = b & 0x7FFFFF
            ee = max(e, np.int64(1))
            m = (mant | 0x800000) if e > 0 else mant
            sh = ee - emax + 15
            if sh >= 0:
                q = m << sh
            else:
                s = min(-sh, np.int64(62))
                hi = m >> s
                rem = m & ((np.int64(1) << s) - 1)
                half = np.int64(1) << (s - 1)
                q = hi + (1 if (rem > half or (rem == half and (hi & 1) == 1)) else 0)
            tot += -q if row[i] < 0 else q
        return tot

    @numba.njit(cache=False)
    def finish_int(tot, L):
        if tot == 0:
            return np.float32(0.0)
        f = np.float32(tot)
        if L < -126:
            r = f * np.float32(math.ldexp(1.0, L + 64))
            r = r * np.float32(2.0 ** -64)
        else:
            r = f * np.float32(math.ldexp(1.0, L))
        return r

    @numba.njit(parallel=True, cache=False)
    def rows_kernel(xb, xf, out, way, bound_scale, grid_term, force_exact):
        R, n = xb.shape
        # (n - 1) u (1 + 2**-25), exact in float64 (at most 50 bits): see the module docstring
        cn = (n - 1) * 2.0 ** -53 * (1.0 + 2.0 ** -25)
        for r in numba.prange(R):
            row = xb[r]
            if force_exact:
                maxab, s, a = max_bits(row, n), 0.0, 0.0
            else:
                maxab, s, a = fast_pass(row, xf[r], n)
            if maxab >= 0x7F800000:
                nan, pinf, ninf = specials(row, n)
                if nan > 0 or (pinf > 0 and ninf > 0):
                    out[r] = np.float32(np.nan)
                elif pinf > 0:
                    out[r] = np.float32(np.inf)
                else:
                    out[r] = np.float32(-np.inf)
                way[r] = WAY_SPECIAL
                continue
            emax = max(maxab >> 23, 1)
            L = emax - 126 - 39
            if not force_exact:
                if a == 0.0:
                    out[r] = np.float32(0.0)
                    way[r] = WAY_ZERO
                    continue
                B1 = (cn * a) * bound_scale
                # first try: every term counted as moved by the grid (k = n), no second pass
                g = (n * (1.0 + 2.0 ** -25)) * math.ldexp(1.0, L - 1) if grid_term else 0.0
                ok, v = certify(s, B1 + g, L)
                if ok:
                    out[r] = v
                    way[r] = WAY_CERTIFIED
                    continue
                if grid_term:
                    small_below = (emax - 15) << 23 if emax > 15 else 0
                    k = count_small(row, n, small_below)
                    if k < n:
                        ok, v = certify(s, B1 + (k * (1.0 + 2.0 ** -25)) * math.ldexp(1.0, L - 1), L)
                        if ok:
                            out[r] = v
                            way[r] = WAY_RECOUNTED
                            continue
            out[r] = finish_int(exact_total(row, n, np.int64(emax)), L)
            way[r] = WAY_FALLBACK

    _KERNELS["rows"] = rows_kernel
    return rows_kernel


def certified_order_free_sum(x, dim: int = -1, keepdim: bool = False, return_counts: bool = False,
                             _bound_scale: float = 1.0, _grid_term: bool = True,
                             _force_exact: bool = False):
    """Order free sum of a float32 CPU tensor along dim, certified row by row.

    The result has the bits of ``ordersum.order_free_sum(x, dim, keepdim)`` for every input.
    With ``return_counts=True`` it returns ``(result, FilterCounts)``; the process totals are in
    ``certsum.TOTALS`` either way. The underscore arguments exist for the tests: they weaken the
    bound (``_bound_scale`` below 1, ``_grid_term=False``) to show that the adversarial inputs
    need it, or force the exact path for timing."""
    import torch

    if x.dtype != torch.float32:
        raise OrderFreeSumError(f"order free sums take float32 terms, got {x.dtype} "
                                "(widen half precision terms to float32 first, which is exact)")
    if x.device.type != "cpu":
        raise OrderFreeSumError(f"certified_order_free_sum runs on the CPU, got a tensor on {x.device}; "
                                "ordersum.order_free_sum takes any device")
    dim = dim % x.dim() if x.dim() else 0
    n = x.shape[dim] if x.dim() else 1
    if n > MAX_TERMS:
        raise OrderFreeSumError(f"an order free sum takes at most {MAX_TERMS} terms per row "
                                f"(2**24 - 1), got {n}: the int64 total could overflow")
    xm = x.reshape(1) if x.dim() == 0 else x.movedim(dim, -1)
    lead = xm.shape[:-1]
    rows = int(np.prod(lead)) if len(lead) else 1
    xf = xm.reshape(rows, n).contiguous().numpy()
    xb = xf.view(np.int32)
    out = np.zeros(rows, np.float32)
    way = np.zeros(rows, np.int8)
    if rows and n:
        _kernels()(xb, xf, out, way, float(_bound_scale), bool(_grid_term), bool(_force_exact))
    elif rows:
        way[:] = WAY_ZERO
    res = torch.from_numpy(out).reshape(lead)
    if keepdim and x.dim():
        res = res.unsqueeze(dim)
    cnt = np.bincount(way, minlength=5)
    c = FilterCounts(rows=rows, certified=int(cnt[WAY_CERTIFIED] + cnt[WAY_RECOUNTED]),
                     recounted=int(cnt[WAY_RECOUNTED]), fallback=int(cnt[WAY_FALLBACK]),
                     special=int(cnt[WAY_SPECIAL]), zero=int(cnt[WAY_ZERO]))
    for f in ("rows", "certified", "recounted", "fallback", "special", "zero"):
        setattr(TOTALS, f, getattr(TOTALS, f) + getattr(c, f))
    return (res, c) if return_counts else res
