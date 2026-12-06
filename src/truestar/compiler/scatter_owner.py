"""Owner computes gather: ``scatter_add`` of whole rows on the CPU without a shared write.

Docs: docs/SCATTER.md.

A ``scatter_add(x, index, src) dim 0`` whose index is the same along every column (an embedding's
gradient, an ``index_select`` backward: ``index[m, c] = ids[m]``) adds source row ``m`` to output
row ``ids[m]``. The column walker (compiler/gather_native.py) gives every column one lane that walks
all ``M`` ids in increasing position and adds into the output, so the sum of a repeated id is taken
in position order. This module computes the same sums the other way round:

1. one stable counting sort of the ids (``row_order``): the count of each id, an exclusive scan of
   the counts (the segment offsets) and every position placed at its segment's cursor in increasing
   position order, so segment ``r`` lists the positions with id ``r`` in increasing order;
2. each output row (the owner) starts from its row of ``x`` and adds the source rows of its segment
   in that order (``scatter_rows``).

Both forms start from ``x[r, c]`` and add ``src[m, c]`` for the same ``m`` in the same order, one
rounding per add in the input's dtype, so the results are the same bits (tests/test_scatter_owner.py
checks NaN payloads, infinities and -0 too). Every output row is written by one prange iteration
and nothing else, so there are no atomics and the thread count never changes a bit.

The sort depends on the ids only. ``SortCache`` keeps the orders computed in one program call and
gives an order back when the ids are equal (compared entry by entry against a saved copy, so a
reused buffer or another tensor with the same entries is never confused), so every scatter of one
call that reads the same token ids (several embeddings indexed by the same ids) sorts once.

A separate named variant, ``order="order_free"``, sums each owner's terms with the order free sum
of kernel/ordersum.py (exact integer sum on the row's grid, one rounding). It gives other bits than
the position order sum (usually closer to the exact sum) and the same bits for any order of the
ids; it is never the default (``TRUESTAR_SCATTER_ORDER=order_free`` or the ``order`` argument).
"""

from __future__ import annotations

import functools
from typing import Dict, List, Optional, Tuple

import torch

ORDERS = ("position", "order_free")
_INT = (torch.int64, torch.int32, torch.int16, torch.int8)
_FLOATS = (torch.float32, torch.float64)


class ScatterOwnerError(ValueError):
    """A row scatter asked for something it does not take (a layout, a dtype, an order name)."""

    code = "TS2150"


def applies(x_shape, i_shape, i_stride, src_shape) -> bool:
    """True when a dim 0 ``scatter_add`` is a scatter of whole rows this module computes.

    Args:
        x_shape: shape of the input added into, a tuple of ints.
        i_shape: shape of the index, a tuple of ints.
        i_stride: strides of the index, a tuple of ints.
        src_shape: shape of the source, a tuple of ints.
    Returns:
        bool: x, index and src are 2D, the index holds at least one entry and is the same along its
        columns (column stride 0, or one column), and the shapes are the ones scatter_add takes.
    """
    return (len(x_shape) == 2 and len(i_shape) == 2 and len(src_shape) == 2 and x_shape[0] > 0
            and i_shape[0] >= 1 and 1 <= i_shape[1] <= x_shape[1] and src_shape[0] >= i_shape[0]
            and src_shape[1] >= i_shape[1] and (i_shape[1] == 1 or i_stride[1] == 0))


def workspace_bytes(n_rows: int, m: int) -> int:
    """Bytes of the int64 arrays of one row order (offsets, cursors, the order, a copy of the ids).

    Args:
        n_rows: rows of the output, an int.
        m: entries of the ids, an int.
    Returns:
        int: ``(2 * n_rows + 1 + 2 * m) * 8``.
    """
    return (2 * n_rows + 1 + 2 * m) * 8


class ScatterOrderError(ValueError):
    """``TRUESTAR_SCATTER_ORDER`` or an ``order`` argument names no order of the row scatter."""

    code = "TS2151"


def scatter_order() -> str:
    """The order compiled CPU row scatters sum in, from ``TRUESTAR_SCATTER_ORDER``.

    Returns:
        str: ``"position"`` (default, unset or empty) or ``"order_free"``.
    Raises:
        ScatterOrderError: (TS2151) the variable holds another value.
    """
    import os
    v = os.environ.get("TRUESTAR_SCATTER_ORDER", "").strip() or "position"
    if v not in ORDERS:
        raise ScatterOrderError(f"[TS2151] TRUESTAR_SCATTER_ORDER={v!r} is not one of {list(ORDERS)}")
    return v


# ----------------------------------------------------------------------------- numba kernels


@functools.lru_cache(maxsize=None)
def _kernels():
    import numba
    import numpy as np

    @numba.njit(cache=True)
    def ts_owner_sort(ids, stride, M, N, off, cur, perm, flag):
        # a stable counting sort: count each id, scan the counts, then place every position at its
        # id's cursor in increasing position order; an id outside [-N, N) sets the flag and is
        # clamped (the run raises after it, like every index check)
        for r in range(N + 1):
            off[r] = 0
        for m in range(M):
            k = np.int64(ids[m * stride])
            if k < -N or k >= N:
                flag[0] = 1
            if k < 0:
                k += N
            if k < 0:
                k = 0
            if k > N - 1:
                k = N - 1
            off[k + 1] += 1
        for r in range(N):
            off[r + 1] += off[r]
            cur[r] = off[r]
        for m in range(M):
            k = np.int64(ids[m * stride])
            if k < 0:
                k += N
            if k < 0:
                k = 0
            if k > N - 1:
                k = N - 1
            perm[cur[k]] = m
            cur[k] += 1

    @numba.njit(parallel=True, cache=True)
    def ts_owner_sum(of, xf, sf, perm, off, N, C, CA, XS0, XS1, SS0, SS1):
        # one iteration per output row: its row of x, then the source rows of its segment added in
        # increasing position order (the column walker's additions, in its order)
        for r in numba.prange(N):
            ob = r * C
            xb = r * XS0
            if XS1 == 1:
                of[ob:ob + C] = xf[xb:xb + C]
            else:
                for c in range(C):
                    of[ob + c] = xf[xb + c * XS1]
            row = of[ob:ob + CA]
            if SS1 == 1:
                for q in range(off[r], off[r + 1]):
                    sb = perm[q] * SS0
                    srow = sf[sb:sb + CA]
                    for c in range(CA):
                        row[c] = row[c] + srow[c]
            else:
                for q in range(off[r], off[r + 1]):
                    sb = perm[q] * SS0
                    for c in range(CA):
                        row[c] = row[c] + sf[sb + c * SS1]

    @numba.njit(cache=True)
    def _grid(b, emax):
        # one float32 term (its int32 bits) on the grid of emax: (q, nan, +inf, -inf), the integer
        # steps of kernel/ordersum.quantize
        e = (b >> 23) & 0xFF
        mant = b & 0x7FFFFF
        if e == 0xFF:
            if mant != 0:
                return 0, 1, 0, 0
            if b > 0:
                return 0, 0, 1, 0
            return 0, 0, 0, 1
        ee = e if e > 1 else 1
        m = (mant | 0x800000) if e > 0 else mant
        sh = ee - emax + 15
        if sh >= 0:
            q = m << sh
        else:
            s = -sh
            if s > 62:
                s = 62
            hi = m >> s
            rem = m & ((np.int64(1) << s) - 1)
            half = np.int64(1) << (s - 1)
            q = hi + (1 if (rem > half or (rem == half and (hi & 1) == 1)) else 0)
        if b < 0:
            q = -q
        return q, 0, 0, 0

    @numba.njit(cache=True)
    def _expo(b):
        e = (b >> 23) & 0xFF
        if e == 0xFF:
            return 1
        return e if e > 1 else 1

    @numba.njit(cache=True)
    def _finish(total, emax, nan, pinf, ninf):
        # kernel/ordersum.finish: the exact total rounded to float32 once, then the special values
        if nan > 0 or (pinf > 0 and ninf > 0):
            return np.float32(np.nan)
        if pinf > 0:
            return np.float32(np.inf)
        if ninf > 0:
            return np.float32(-np.inf)
        if total == 0:
            return np.float32(0.0)
        f = np.float32(total)
        L = emax - 126 - 39
        if L < -126:
            return (f * np.float32(2.0 ** (L + 64))) * np.float32(2.0 ** -64)
        return f * np.float32(2.0 ** L)

    @numba.njit(parallel=True, cache=True)
    def ts_owner_osum(of, ob_, xb, sb, perm, off, N, C, CA, XS0, XS1, SS0, SS1):
        # one iteration per output row: every column's terms (x, then the segment's source rows)
        # summed by the order free sum: the anchor (largest exponent field), then the integers.
        # of and ob_ are the float32 and the int32 view of the output (columns past CA are copied
        # as bits)
        for r in numba.prange(N):
            ob = r * C
            x0 = r * XS0
            for c in range(CA, C):
                ob_[ob + c] = xb[x0 + c * XS1]
            emax = np.empty(CA, np.int64)
            for c in range(CA):
                emax[c] = _expo(np.int64(xb[x0 + c * XS1]))
            for q in range(off[r], off[r + 1]):
                s0 = perm[q] * SS0
                for c in range(CA):
                    v = _expo(np.int64(sb[s0 + c * SS1]))
                    if v > emax[c]:
                        emax[c] = v
            tot = np.zeros(CA, np.int64)
            cnt = np.zeros((CA, 3), np.int64)
            for c in range(CA):
                q_, a, p, n = _grid(np.int64(xb[x0 + c * XS1]), emax[c])
                tot[c] += q_
                cnt[c, 0] += a
                cnt[c, 1] += p
                cnt[c, 2] += n
            for q in range(off[r], off[r + 1]):
                s0 = perm[q] * SS0
                for c in range(CA):
                    q_, a, p, n = _grid(np.int64(sb[s0 + c * SS1]), emax[c])
                    tot[c] += q_
                    cnt[c, 0] += a
                    cnt[c, 1] += p
                    cnt[c, 2] += n
            for c in range(CA):
                of[ob + c] = _finish(tot[c], emax[c], cnt[c, 0], cnt[c, 1], cnt[c, 2])

    from ..kernel.cpu_threads import locked
    return ts_owner_sort, locked(ts_owner_sum), locked(ts_owner_osum)


# ----------------------------------------------------------------------------- the order, and its cache


class RowOrder:
    """The stable counting sort of one id vector: ``off`` (int64, rows + 1: segment ``r`` is
    ``perm[off[r]:off[r + 1]]``), ``perm`` (int64, positions in increasing order per segment),
    ``bad`` (an id was outside ``[-rows, rows)``) and ``ids`` (the copy the cache compares)."""
    __slots__ = ("ids", "rows", "off", "perm", "bad")

    def __init__(self, ids, rows, off, perm, bad):
        self.ids, self.rows, self.off, self.perm, self.bad = ids, rows, off, perm, bad


def _flat(t: torch.Tensor):
    """A 1D numpy view of every element ``t`` can address from its first one (no copy)."""
    span = 1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride())) if t.numel() else 1
    return torch.as_strided(t, (span,), (1,), t.storage_offset()).numpy()


def row_order(ids: torch.Tensor, rows: int) -> RowOrder:
    """The stable counting sort of ``ids`` over ``rows`` segments (negative ids count from the end).

    Args:
        ids: a 1D CPU integer tensor (any stride), the id of every source row.
        rows: the number of output rows (segments), an int above 0.
    Returns:
        RowOrder: the segment offsets, the positions in increasing order per segment, and whether an
        id is out of range (such an id is clamped into the order; the caller raises).
    """
    import numpy as np
    if ids.dim() != 1 or ids.dtype not in _INT or ids.device.type != "cpu" or rows < 1:
        raise ScatterOwnerError(f"[TS2150] row_order takes a 1D CPU integer tensor and rows >= 1, got "
                                f"{tuple(ids.shape)} {ids.dtype} on {ids.device} and rows={rows}")
    M = ids.shape[0]
    off = np.empty(rows + 1, np.int64)
    cur = np.empty(rows, np.int64)
    perm = np.empty(M, np.int64)
    flag = np.zeros(1, np.int8)
    if M:
        _kernels()[0](_flat(ids), ids.stride(0), M, rows, off, cur, perm, flag)
    else:
        off[:] = 0
    return RowOrder(ids.clone(), rows, off, perm, bool(flag[0]))


class SortCache:
    """The row orders computed during one program call, found again by the ids' entries.

    ``get`` returns a saved order when a saved copy of the ids is equal entry by entry to ``ids``
    (same dtype, same length, same rows) and sorts otherwise; ``hits`` and ``sorts`` count both."""

    def __init__(self):
        self.orders: Dict[Tuple[int, int, torch.dtype], List[RowOrder]] = {}
        self.hits = 0
        self.sorts = 0

    def get(self, ids: torch.Tensor, rows: int) -> RowOrder:
        """The order of ``ids`` over ``rows`` segments, sorted once per distinct id vector.

        Args:
            ids: a 1D CPU integer tensor, the id of every source row.
            rows: the number of output rows, an int.
        Returns:
            RowOrder: as ``row_order`` gives it.
        """
        key = (rows, ids.shape[0], ids.dtype)
        for o in self.orders.get(key, ()):
            if torch.equal(o.ids, ids):
                self.hits += 1
                return o
        o = row_order(ids, rows)
        self.sorts += 1
        self.orders.setdefault(key, []).append(o)
        return o


# ----------------------------------------------------------------------------- the scatter


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32) if t.dtype == torch.float32 else t


def scatter_rows(x: torch.Tensor, index: torch.Tensor, src: torch.Tensor, order: str = "position",
                 sorts: Optional[SortCache] = None, out: Optional[torch.Tensor] = None
                 ) -> Tuple[torch.Tensor, bool]:
    """``x.clone().scatter_add_(0, index, src)`` for an index the same along its columns, by owner
    computes gather on the CPU: one stable counting sort of the ids, then every output row sums its
    own source rows.

    Args:
        x: the 2D float32 or float64 CPU tensor added into (not written).
        index: a 2D CPU integer tensor whose columns repeat one id per row (``ids[:, None]``
            expanded, or one column); negative ids count from the end.
        src: a 2D CPU tensor of x's dtype, at least index's shape.
        order: ``"position"`` (default): repeated ids are added in increasing position, the bits of
            the column walker and of torch's CPU scatter_add; ``"order_free"``: each owner's terms
            (its x entry and its source entries) are summed by the order free sum
            (kernel/ordersum.py, float32 only): other bits, the same for any order of the ids.
        sorts: a SortCache that keeps the order for later scatters with the same ids, or None.
        out: a contiguous tensor of x's shape and dtype to write, or None (a new one).
    Returns:
        (out, bad): the result, and whether an id was outside ``[-rows, rows)`` (the result is then
        not the scatter; raise).
    Raises:
        ScatterOwnerError: (TS2150) a layout, device or dtype this function does not take.
        ScatterOrderError: (TS2151) order is not one of ORDERS.
        OrderFreeSumError: (TS1080) order_free with more than 2**24 - 2 source rows.
    """
    if order not in ORDERS:
        raise ScatterOrderError(f"[TS2151] scatter order {order!r} is not one of {list(ORDERS)}")
    if any(t.device.type != "cpu" for t in (x, index, src)):
        raise ScatterOwnerError("[TS2150] the row scatter runs on CPU tensors")
    if x.dtype not in _FLOATS or src.dtype != x.dtype or index.dtype not in _INT:
        raise ScatterOwnerError(f"[TS2150] the row scatter takes float32 or float64 x and src of one dtype and "
                                f"an integer index, got {x.dtype}, {src.dtype}, {index.dtype}")
    if not applies(tuple(x.shape), tuple(index.shape), tuple(index.stride()), tuple(src.shape)):
        raise ScatterOwnerError(f"[TS2150] not a scatter of whole rows: x {tuple(x.shape)}, index "
                                f"{tuple(index.shape)} stride {tuple(index.stride())}, src {tuple(src.shape)} "
                                "(2D, dim 0, the index the same along its columns)")
    if order == "order_free":
        from ..kernel.ordersum import MAX_TERMS, OrderFreeSumError
        if x.dtype != torch.float32:
            raise OrderFreeSumError(f"[TS1080] the order free row scatter takes float32, got {x.dtype}")
        if index.shape[0] + 1 > MAX_TERMS:
            raise OrderFreeSumError(f"[TS1080] the order free row scatter takes at most {MAX_TERMS - 1} source "
                                    f"rows, got {index.shape[0]}")
    N, C = x.shape
    ids = index[:, 0]
    o = sorts.get(ids, N) if sorts is not None else row_order(ids, N)
    if out is None:
        out = torch.empty((N, C), dtype=x.dtype)
    elif tuple(out.shape) != (N, C) or out.dtype != x.dtype or not out.is_contiguous() or out.device.type != "cpu":
        raise ScatterOwnerError("[TS2150] out must be a contiguous CPU tensor of x's shape and dtype")
    _, ssum, osum = _kernels()
    geo = (N, C, index.shape[1], x.stride(0), x.stride(1), src.stride(0), src.stride(1))
    if order == "position":
        ssum(out.reshape(-1).numpy(), _flat(x), _flat(src), o.perm, o.off, *geo)
    else:
        osum(out.reshape(-1).numpy(), _bits(out).reshape(-1).numpy(), _flat(_bits(x)), _flat(_bits(src)),
             o.perm, o.off, *geo)
    return out, o.bad


def describe() -> Tuple[str, ...]:
    """The two orders of the row scatter, one line each (for reports and docs).

    Returns:
        tuple of str: one line per order in ORDERS.
    """
    return ("position: repeated ids added in increasing position (default; the column walker's bits)",
            "order_free: each owner's terms by the order free sum (float32; opt in, other bits)")
