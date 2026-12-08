"""Order free all reduce: a float32 sum over ranks whose bits do not depend on the world size, the
order summands arrive in, how a collective cuts the buffer into chunks, or how gradients are split
into buckets.

Docs: docs/PARALLEL.md, section "Order free gradient all reduce". Author: Sharven Rane, 2026-12-05.

What it computes. Every element of the result is the order free sum (docs/ORDER_FREE_SUM.md,
kernel/ordersum.py) of that element's summands over every contribution of every rank. A rank may hold
any number of contributions (zero, one per micro batch, ...). Per element:

1. Anchor. Each rank takes, per element, the largest exponent field ``emax`` among the finite values
   of its contributions (1 when there is none), as one byte. One MAX all reduce of those bytes gives
   the anchor of the whole sum. A maximum is exact, so the anchor is the same whatever the order.
2. Grid. Each rank writes each contribution as int64 integers ``q = round_half_even(x / 2**L)`` with
   ``L = emax - 126 - GRID_BITS`` (ordersum.quantize) and adds its own integers. ``|q| <= GRID_TOP``.
3. One integer SUM all reduce of those int64 partials, plus one int64 slot that counts the
   contributions. Integer addition is associative and commutative, so the total is the same integer
   for any tree, any chunking and any number of ranks, provided it does not overflow.
4. Headroom. With N contributions in all, ``|total| <= N * GRID_TOP``. ``SUMMAND_LIMIT * GRID_TOP <
   2**63`` (tests/test_gridsum.py checks it in Python, proofs/lean/TruestarProofs/Headroom.lean
   proves it at the generated constants), so for ``N <= SUMMAND_LIMIT`` the int64 total is the exact
   integer sum. For a larger N every rank refuses with TS1088 after the sum (the count is part of
   the same all reduce, so every rank sees the same N and refuses together; nothing waits). A total
   that may have wrapped is never returned, and nothing is clipped.
5. One rounding back to float32 (ordersum.finish).

Special values ride on the anchor all reduce: one extra byte per rank says whether the rank holds any
NaN or infinity in this buffer. When the maximum of that byte is set, one more MAX all reduce of three
bytes per element (NaN, +inf, -inf present) runs, and the element follows ordersum's rule: NaN when any
NaN or both infinities, else the infinity. A zero total is +0.0, also when every summand is -0.0.

So the result equals ``ordersum.order_free_sum(torch.stack(all contributions), dim=0)`` bit for bit.
It is NOT the rank order float sum the data parallel path uses by default (gradsync.py, comm.py): that
one rounds after every addition. Error against the exact sum (proven, docs/ORDER_FREE_SUM.md): at most
``N * 2**(L - 1)`` from the grid, which is at most ``N * max|x| * 2**-39`` with ``max|x|`` the largest
summand of that element, plus half an ulp of the float32 result (and a second rounding only when the
result is subnormal). ``error_bound`` returns the first part.

Wire bytes per element: 1 (anchor) + 8 (int64) = 9, against 4 for a float32 all reduce (2.25x), plus
1 + 8 bytes per buffer, plus 3 per element when a NaN or infinity is present (``wire_bytes``).

The arithmetic is written as a generator (`program`) that yields each collective it needs and gets
its result back. `order_free_all_reduce` drives it with a communicator (simulated ranks, gloo or NCCL
processes); parallel/schedsim.py drives the same generator for many ranks in one thread under a
seeded schedule.

Written from the definitions above; no code from any library is used.
"""

from __future__ import annotations

from typing import Generator, Optional, Sequence, Tuple

import torch

from ..kernel import ordersum as _os

# Literals on purpose: scripts/gen_lean_constants.py reads them with ast into Constants.lean.
GRID_BITS = 39                    # bits kept below the top of each element's range (ordersum.PRECISION_BITS)
SUMMAND_LIMIT = 16777215           # 2**24 - 1 contributions in one sum, over every rank
GRID_TOP = 549755781120           # (2**24 - 1) * 2**15 = 2**39 - 2**15: the largest |q| quantize returns
INT64_LIMIT = 9223372036854775808  # 2**63

assert GRID_BITS == _os.PRECISION_BITS and SUMMAND_LIMIT == _os.MAX_TERMS
assert GRID_TOP == ((1 << 24) - 1) << (GRID_BITS - 24) and INT64_LIMIT == 1 << 63

CODE = "TS1088"


class OrderFreeReduceError(ValueError):
    """TS1088: an order free all reduce cannot run as asked (not float32, or more contributions than the
    int64 total has headroom for)."""

    code = CODE


def headroom_ok(count: int) -> bool:
    """True when ``count`` contributions of at most GRID_TOP each cannot leave the int64 range."""
    return 0 <= count <= SUMMAND_LIMIT and count * GRID_TOP < INT64_LIMIT


def _stack(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.float32:
        raise OrderFreeReduceError(f"[{CODE}] an order free all reduce takes float32 values, got {x.dtype}: "
                                   "float64 needs more grid bits than one int64 holds, and a half precision "
                                   "result would be rounded twice; keep the default rank order sum for them")
    if x.dim() == 1:
        return x.reshape(1, -1)
    if x.dim() != 2:
        raise OrderFreeReduceError(f"[{CODE}] pass one flat contribution (n,) or a stack (k, n), got shape "
                                   f"{tuple(x.shape)}")
    return x


Request = Tuple[str, torch.Tensor, str]


def encode(x: torch.Tensor, emax: torch.Tensor) -> torch.Tensor:
    """The grid integers (int64) of float32 `x` (k, n) on the anchors `emax` (n,), 0 for NaN and
    infinities: the integers of ``ordersum.quantize``, computed in float64. ``x / 2**L`` is exact in
    float64 (a float32 times a power of two from ``2**-89`` to ``2**164``, built from its bits, so no
    library power is involved), below ``2**39`` in magnitude, so ``torch.round`` (half to even) of it
    is the exact grid integer and converts to int64 exactly. tests/test_gridsum.py compares it with
    ``ordersum.quantize`` on every case."""
    scale = ((165 - emax.to(torch.int64) + 1023) << 52).view(torch.float64)
    v = torch.round(x.double() * scale)
    return torch.where(torch.isfinite(x), v, 0.0).to(torch.int64)


def round_back(total: torch.Tensor, emax: torch.Tensor) -> torch.Tensor:
    """``ordersum.finish`` for totals with no NaN or infinity, with fewer passes: one conversion of the
    int64 total to float32 (round to nearest even), times ``2**L`` built from its bits (exact), split
    in two factors only where ``2**L`` is below float32's normal range (the result is then subnormal
    and rounds a second time, as the definition says). A zero total converts to +0.0."""
    f = total.to(torch.float32)
    L = emax.to(torch.int32) - (126 + GRID_BITS)
    low = L < -126
    if bool(low.any()):
        sc = ((torch.where(low, L + 64, L) + 127) << 23).view(torch.float32)
        return torch.where(low, (f * sc) * (2.0 ** -64), f * sc)
    return f * ((L + 127) << 23).view(torch.float32)


def program(x: torch.Tensor, purpose: str = "order free all reduce") -> Generator[Request, torch.Tensor,
                                                                                    torch.Tensor]:
    """The rank's side of one order free all reduce of `x`, the rank's contributions: (n,) for one,
    (k, n) for k of them (k may be 0). Yields ``("max" | "sum", tensor, what)`` for each collective and
    expects the reduced tensor back; returns the (n,) float32 sum. Every rank must call it with the
    same n."""
    x = _stack(x).detach().contiguous()
    k, n = x.shape
    dev = x.device
    if k:
        e = (x.view(torch.int32) >> 23) & 0xFF
        nonfinite = e == 0xFF
        emax = torch.where(nonfinite, 1, torch.clamp(e, min=1)).amax(dim=0).to(torch.int32)
        special = bool(nonfinite.any())
    else:
        emax = torch.ones(n, dtype=torch.int32, device=dev)
        special = False
    msg = torch.cat([emax.to(torch.uint8), torch.tensor([int(special)], dtype=torch.uint8, device=dev)])
    got = yield ("max", msg, f"{purpose}: anchor max ({n} entries)")
    emax = got[:n].to(torch.int32)
    any_special = bool(got[n])
    local = encode(x, emax).sum(dim=0) if k else torch.zeros(n, dtype=torch.int64, device=dev)
    if any_special:
        if k:
            flags = torch.stack([torch.isnan(x).any(0), (x == float("inf")).any(0),
                                 (x == float("-inf")).any(0)]).to(torch.uint8).reshape(-1)
        else:
            flags = torch.zeros(3 * n, dtype=torch.uint8, device=dev)
        fl = yield ("max", flags, f"{purpose}: NaN and infinity flags ({n} entries)")
        fl = fl.reshape(3, n).to(torch.int64)
        c_nan, c_pinf, c_ninf = fl[0], fl[1], fl[2]
    msg = torch.cat([local, torch.tensor([k], dtype=torch.int64, device=dev)])
    tot = yield ("sum", msg, f"{purpose}: int64 grid sum ({n} entries)")
    count = int(tot[n])
    if not headroom_ok(count):
        raise OrderFreeReduceError(
            f"[{CODE}] {purpose}: {count} contributions in one order free sum; at most {SUMMAND_LIMIT} "
            f"(2**24 - 1) fit, since each grid integer is up to {GRID_TOP} and the int64 total must stay "
            "below 2**63. The total is not used (it may have wrapped); sum fewer contributions at once, "
            "for example by adding micro batches before the sync")
    if any_special:
        return _os.finish(tot[:n], emax, c_nan, c_pinf, c_ninf)
    return round_back(tot[:n], emax)


def all_reduce_maximum(comm, t: torch.Tensor, group: Sequence[int], purpose: str) -> torch.Tensor:
    """Elementwise maximum over `group` with the communicator's own MAX when it has one, else an all
    gather and a maximum (exact either way)."""
    f = getattr(comm, "all_reduce_maximum", None)
    if f is not None:
        return f(t, group, purpose)
    if len(group) == 1:
        return t.clone()
    return comm.all_gather(t.unsqueeze(0), group, 0, purpose).amax(dim=0)


def drive(gen, comm, group: Sequence[int]) -> torch.Tensor:
    """Run a `program` generator with `comm`'s collectives over `group`."""
    try:
        req = next(gen)
        while True:
            op, t, what = req
            r = all_reduce_maximum(comm, t, group, what) if op == "max" else comm.all_reduce(t, group, what)
            req = gen.send(r)
    except StopIteration as stop:
        return stop.value


def order_free_all_reduce(comm, x: torch.Tensor, group: Sequence[int],
                          purpose: str = "order free all reduce") -> torch.Tensor:
    """Order free float32 sum over `group` of this rank's contributions `x` ((n,) or (k, n))."""
    return drive(program(x, purpose), comm, tuple(group))


def error_bound(all_contributions: torch.Tensor) -> torch.Tensor:
    """Proven bound per element on |result - exact sum| before the final float32 rounding, in float64:
    ``N * 2**(L - 1)`` (``all_contributions`` is the (N, n) stack of every rank's contributions). The
    final rounding adds half an ulp of the result (two roundings for a subnormal result)."""
    return _os.error_bound(_stack(all_contributions), dim=0)


def wire_bytes(n: int, special: bool = False) -> dict:
    """Bytes one rank puts into the collectives for one buffer of n float32 entries, against a float32
    all reduce of the same buffer (the bytes an algorithm moves scale both by the same factor)."""
    order_free = (n + 1) + 8 * (n + 1) + (3 * n if special else 0)
    return {"entries": n, "float32": 4 * n, "order_free": order_free,
            "ratio": order_free / (4 * n) if n else float("nan")}


def reference(all_contributions: torch.Tensor) -> torch.Tensor:
    """What the all reduce must return: the order free sum of every contribution, in one process."""
    return _os.order_free_sum(_stack(all_contributions), dim=0)


__all__ = ["GRID_BITS", "SUMMAND_LIMIT", "GRID_TOP", "INT64_LIMIT", "OrderFreeReduceError", "headroom_ok",
           "program", "drive", "order_free_all_reduce", "all_reduce_maximum", "error_bound", "wire_bytes",
           "reference"]
