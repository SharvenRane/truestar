"""Range contracts for exact integer contractions: the narrowest accumulator that provably holds the sum.

Docs: docs/ACC_WIDTH.md. Author: Sharven Rane, 2026-12-05. Proof: T10 in docs/PROOFS.md
(proofs/lean/TruestarProofs/AccWidth.lean), instantiated at the constants below.

Several exact paths of Truestar multiply small integers (int8 codes, 7 bit digits, CRT residues)
and add the products in an integer accumulator. Integer addition is exact and order free only while
the sum fits the register; past that, two's complement wraps silently. Today the width is chosen
from the worst case of the operand dtype (``K * 127**2 < 2**31``), or int64 is used everywhere.

A range contract chooses the width ahead of time from what is known before the call:

* the weight side ``w`` (a constant at inference, or a structural bound such as a digit range) is
  certified once: per output channel the L1 norm ``sum_k |w_nk|`` and, for every window of ``L``
  consecutive K columns, the largest such sum;
* the activation side is declared: ``|a_k| <= A`` (the dtype itself for int8, A = 128, or a digit
  bound). A call whose operand exceeds ``A`` is refused (TS1340): the sticky flag of this module is
  set and checked, never cleared by the call, and nothing wraps or saturates.

The lemma (triangle inequality): for any subset S of a chunk C,

    |sum_{k in S} a_k w_k| <= sum_{k in S} |a_k| |w_k| <= A * sum_{k in C} |w_k|.

So when ``A * L1(C) <= INT32_MAX`` for every chunk C of the K walk and every channel, every partial
sum the hardware may form (any order, tile, grouping or split inside the chunk) fits a signed int32;
a wrapping unit returns the exact integer and a saturating unit never saturates. Chunk totals are
then added in int64, exact while ``A * L1 <= INT64_MAX``. Either width returns the same exact
integer, so the bits of everything computed from it do not change.

Choice (``AccPlan.width``):

* ``int32``: ``A * max_n L1_n <= INT32_MAX``: one int32 accumulator over the whole K;
* ``int32_chunks``: the largest chunk ``L`` (a multiple of ``align``) with ``A * max window L1 <=
  INT32_MAX``; ``ceil(K / L)`` int32 partial sums combined in int64;
* ``int64``: a single product can exceed int32 (``L`` would be 0), or the caller asked for no
  chunks; one int64 accumulator;
* refused (TS1341): ``A * max_n L1_n > INT64_MAX``, or the caller's accumulator is narrower than
  the contract allows (``require_width``).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Literal values (scripts/gen_lean_constants.py reads them with ast and the Lean instances check them).
INT32_MAX = 2147483647            # 2**31 - 1: largest signed int32
INT64_MAX = 9223372036854775807   # 2**63 - 1: largest signed int64
INT8_MAG = 128                    # |v| <= 128 for every int8 v: the dtype is the activation bound
RESIDUE_MAG = 128                 # |r| <= 128 for a balanced residue mod m <= 256 (kernel/ozaki2.py)
CODES = ("TS1340", "TS1341")
WIDTHS = ("int32", "int32_chunks", "int64")


class AccumulatorRangeError(ValueError):
    """TS1340: an operand exceeded the bound its accumulator was certified for. Refused, never
    wrapped or clipped."""

    code = "TS1340"

    def __init__(self, msg: str):
        super().__init__(f"TS1340: {msg}")


class AccumulatorWidthError(ValueError):
    """TS1341: no exact accumulator width (or not the caller's) holds the certified bound."""

    code = "TS1341"

    def __init__(self, msg: str):
        super().__init__(f"TS1341: {msg}")


# ------------------------------------------------------------------------------- sticky flag


class OverflowFlag:
    """One int32 word: bit 0 is set when a call saw an operand above its declared bound.

    Sticky: once set it stays set until :meth:`reset`, so a check at a step boundary sees every
    violation since the last reset. On CPU each guarded call notes and checks at once (the call is
    refused). The GPU design is one device int32 that kernels OR into and the host reads once per
    step; no GPU kernel relies on a declared (non dtype) bound yet, so it is not built."""

    def __init__(self) -> None:
        self.word = np.zeros(1, dtype=np.int32)
        self.first: Optional[str] = None

    def note(self, violated: bool, what: str = "") -> None:
        """OR a violation into the word (the first one's description is kept)."""
        if violated:
            self.word[0] |= np.int32(1)
            if self.first is None:
                self.first = what or "an operand above its declared bound"

    @property
    def set(self) -> bool:
        """True while a violation is noted and not reset."""
        return bool(self.word[0])

    def check(self) -> None:
        """Raise TS1340 if the flag is set (it stays set)."""
        if self.word[0]:
            raise AccumulatorRangeError(f"{self.first}; the accumulator width was certified for the "
                                        f"declared bound only, so the call is refused")

    def reset(self) -> None:
        """Clear the word (only at a step boundary, after the refusal was handled)."""
        self.word[0] = 0
        self.first = None


# ------------------------------------------------------------------------------- certificate


@dataclass(frozen=True)
class AccPlan:
    """The accumulator a contraction uses, chosen ahead of time (shown by ``as_dict`` in reports)."""

    k: int                       # contracted length
    channels: int                # output channels certified
    act_bound: int               # declared |a| <= act_bound
    weight_max: int              # max |w|
    l1_max: int                  # max over channels of sum_k |w_nk|
    width: str                   # one of WIDTHS
    chunk: int                   # K columns per int32 partial sum (k for int32, 0 for int64)
    chunks: int                  # int32 partial sums per output (1 for int32 and int64)
    channels_int32: int          # channels whose own A * L1 fits int32 over the whole K
    source: str = "weights"      # "weights" (certified from a tensor) or "static" (from bounds)
    fingerprint: str = ""        # sha256 prefix of the certified weight bytes
    notes: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def bound(self) -> int:
        """Certified bound on every partial sum over the whole K: act_bound * l1_max."""
        return self.act_bound * self.l1_max

    @property
    def headroom_bits(self) -> float:
        """log2(INT32_MAX / bound): above 0 means one int32 holds the whole K."""
        return math.log2(INT32_MAX / self.bound) if self.bound else math.inf

    def check_operand(self, amax: int, flag: Optional[OverflowFlag] = None, what: str = "activation",
                      bound: Optional[int] = None) -> None:
        """The per call check: ``amax`` (max |a| of this call) within the declared bound (the
        activation bound unless ``bound`` is given), else the sticky flag is set and TS1340 raised."""
        b = self.act_bound if bound is None else int(bound)
        f = flag if flag is not None else OverflowFlag()
        f.note(int(amax) > b, f"{what} max |v| = {int(amax)} is above the declared bound {b}")
        f.check()

    def require_width(self, width: str, what: str = "this kernel") -> None:
        """Refuse (TS1341) if ``width`` (the accumulator a fixed kernel uses over the whole K) is
        narrower than this plan allows."""
        if width == "int32" and self.width != "int32":
            raise AccumulatorWidthError(
                f"{what} accumulates K = {self.k} in one int32, but the certified bound "
                f"{self.act_bound} * {self.l1_max} = {self.bound} is above 2**31 - 1: the sum could wrap")
        if width == "int64" and self.bound > INT64_MAX:
            raise AccumulatorWidthError(f"the certified bound {self.bound} is above 2**63 - 1")

    def as_dict(self) -> Dict[str, Any]:
        """The record as plain values (for a report or a log line)."""
        d = dict(self.__dict__)
        d["notes"] = list(self.notes)
        d["bound"] = self.bound
        d["headroom_bits"] = None if self.bound == 0 else round(self.headroom_bits, 3)
        return d


def _abs_int64(w) -> np.ndarray:
    """|w| as an int64 NumPy array [N, K] (torch or NumPy input, any integer dtype)."""
    try:
        import torch
        if isinstance(w, torch.Tensor):
            if w.is_floating_point() or w.is_complex():
                raise AccumulatorWidthError(f"a range contract certifies integer weights, got {w.dtype}")
            w = w.detach().to("cpu", torch.int64).numpy()
    except ImportError:  # pragma: no cover
        pass
    w = np.asarray(w)
    if not np.issubdtype(w.dtype, np.integer):
        raise AccumulatorWidthError(f"a range contract certifies integer weights, got {w.dtype}")
    if w.dtype == np.uint64 and w.size and int(w.max()) > INT64_MAX:
        raise AccumulatorWidthError("weights above 2**63 - 1 have no exact int64 accumulator")
    w = w.astype(np.int64)
    if w.size and int(w.min()) == np.iinfo(np.int64).min:
        raise AccumulatorWidthError("a weight of -2**63 has no exact int64 magnitude")
    return np.abs(w)


def max_window_l1(wabs: np.ndarray, length: int) -> int:
    """max over channels n and starts s of sum_{s <= k < s + length} |w_nk| (exact, Python int)."""
    K = wabs.shape[1]
    if length <= 0 or K == 0:
        return 0
    length = min(length, K)
    big = wabs.size and int(wabs.max()) * K >= 2 ** 62
    p = np.zeros((wabs.shape[0], K + 1), dtype=object if big else np.int64)
    # int64 prefix sums while K * max|w| < 2**62, Python integers beyond: exact either way
    np.cumsum(wabs.astype(object) if big else wabs, axis=1, out=p[:, 1:])
    if wabs.shape[0] == 0:
        return 0
    return int((p[:, length:] - p[:, :-length]).max())


def _largest_chunk(wabs: np.ndarray, act_bound: int, limit: int, align: int) -> int:
    """Largest L (a multiple of align, at most K rounded up to align) such that every window of L
    columns satisfies act_bound * window L1 <= limit; 0 if not even ``align`` columns fit."""
    K = wabs.shape[1]
    units = -(-K // align)

    def fits(u: int) -> bool:
        return act_bound * max_window_l1(wabs, u * align) <= limit

    if not fits(1):
        return 0
    lo, hi = 1, units          # fits(lo) holds; the window sum is monotone in its length
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo * align


def _plan(wabs: np.ndarray, l1: np.ndarray, act_bound: int, align: int, allow_chunks: bool,
          source: str, fingerprint: str, notes=()) -> AccPlan:
    N, K = wabs.shape
    if act_bound < 0:
        raise AccumulatorWidthError(f"the declared activation bound must be >= 0, got {act_bound}")
    l1_max = int(max(l1)) if N else 0
    wmax = int(wabs.max()) if wabs.size else 0
    bound = act_bound * l1_max
    if bound > INT64_MAX:
        raise AccumulatorWidthError(
            f"the certified bound {act_bound} * {l1_max} = {bound} is above 2**63 - 1: no exact "
            f"integer accumulator Truestar has holds this contraction")
    fit32 = int(sum(1 for v in l1 if act_bound * int(v) <= INT32_MAX))
    if bound <= INT32_MAX:
        return AccPlan(K, N, act_bound, wmax, l1_max, "int32", K, 1, fit32, source, fingerprint, tuple(notes))
    chunk = _largest_chunk(wabs, act_bound, INT32_MAX, align) if allow_chunks else 0
    if chunk == 0:
        return AccPlan(K, N, act_bound, wmax, l1_max, "int64", 0, 1, fit32, source, fingerprint, tuple(notes))
    return AccPlan(K, N, act_bound, wmax, l1_max, "int32_chunks", chunk, -(-K // chunk), fit32,
                   source, fingerprint, tuple(notes))


def certify(w, act_bound: int, align: int = 1, allow_chunks: bool = True) -> AccPlan:
    """The accumulator plan of a contraction with integer weights ``w`` [N, K] (K the contracted
    axis, last) and activations declared ``|a| <= act_bound``. Done once per weight tensor."""
    if align < 1:
        raise AccumulatorWidthError(f"align must be >= 1, got {align}")
    wabs = _abs_int64(w)
    if wabs.ndim != 2:
        raise AccumulatorWidthError(f"certify takes [N, K] weights, got shape {tuple(wabs.shape)}")
    l1 = [int(v) for v in channel_l1(wabs)]
    fp = hashlib.sha256(np.ascontiguousarray(wabs).tobytes() + repr(wabs.shape).encode()).hexdigest()[:16]
    return _plan(wabs, np.asarray(l1, dtype=object), int(act_bound), align, allow_chunks, "weights", fp)


def channel_l1(w) -> np.ndarray:
    """Per output channel L1 norms sum_k |w_nk| (Python ints in an object array) of [N, K] weights."""
    wabs = _abs_int64(w)
    if wabs.size and int(wabs.max()) * wabs.shape[1] < 2 ** 62:
        return wabs.sum(axis=1).astype(object)
    return wabs.astype(object).sum(axis=1) if wabs.size else np.zeros(wabs.shape[0], dtype=object)


def static_plan(k: int, act_bound: int, weight_bound: int, terms_per_column: int = 1,
                note: str = "") -> AccPlan:
    """The plan of a contraction known only by bounds: ``k`` columns, ``terms_per_column`` products
    per column (several digit pairs of one weight add into one accumulator), each ``|a| <=
    act_bound`` times ``|w| <= weight_bound``. Every channel is the worst case."""
    t = int(k) * int(terms_per_column)
    w = np.full((1, t), int(weight_bound), dtype=np.int64)
    p = _plan(w, np.asarray([t * int(weight_bound)], dtype=object), int(act_bound), 1, True,
              "static", "", (note,) if note else ())
    if p.width == "int32_chunks":
        # the chunk is in products; convert to columns, rounding down
        cols = p.chunk // max(1, terms_per_column)
        if cols == 0:
            return AccPlan(k, 1, p.act_bound, p.weight_max, p.l1_max, "int64", 0, 1, 0, "static", "", p.notes)
        return AccPlan(k, 1, p.act_bound, p.weight_max, p.l1_max, "int32_chunks", cols, -(-k // cols), 0,
                       "static", "", p.notes)
    return AccPlan(k, 1, p.act_bound, p.weight_max, p.l1_max, p.width, k if p.width == "int32" else 0, 1,
                   p.channels_int32, "static", "", p.notes)


def plan_from_norms(l1, k: int, act_bound: int, weight_max: int, fingerprint: str = "") -> AccPlan:
    """The plan of a kernel with no K chunks (one accumulator over the whole K) from per channel
    L1 norms computed elsewhere (on the device): ``int32`` or ``int64``, never ``int32_chunks``."""
    l1 = [int(v) for v in l1]
    l1_max = max(l1) if l1 else 0
    bound = int(act_bound) * l1_max
    if bound > INT64_MAX:
        raise AccumulatorWidthError(f"the certified bound {act_bound} * {l1_max} = {bound} is above 2**63 - 1")
    fit32 = sum(1 for v in l1 if int(act_bound) * v <= INT32_MAX)
    width = "int32" if bound <= INT32_MAX else "int64"
    return AccPlan(int(k), len(l1), int(act_bound), int(weight_max), l1_max, width,
                   int(k) if width == "int32" else 0, 1, fit32, "weights", fingerprint)


# ------------------------------------------------------------------------------- CPU execution


def _amax(a) -> int:
    import torch
    if isinstance(a, torch.Tensor):
        return int(a.to(torch.int64).abs().max()) if a.numel() else 0
    a = np.asarray(a)
    return int(np.abs(a.astype(np.int64)).max()) if a.size else 0


@dataclass(frozen=True, eq=False)
class CertifiedWeight:
    """A weight bound to its plan: an integer copy taken when it was certified (int32 when the
    plan's width allows), so a later change to the original cannot run under a stale plan."""

    plan: AccPlan
    data: Any                    # torch integer tensor [N, K], CPU


def certify_weight(w, act_bound: int, align: int = 1, allow_chunks: bool = True) -> CertifiedWeight:
    """``certify`` plus the copy :func:`contract` multiplies by. Done once per weight tensor."""
    import torch

    plan = certify(w, act_bound, align, allow_chunks)
    t = w.detach().to("cpu") if isinstance(w, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(w))
    narrow = plan.width != "int64" and plan.weight_max <= INT32_MAX
    return CertifiedWeight(plan, t.to(torch.int32 if narrow else torch.int64).contiguous().clone())


def contract(a, w, plan: Optional[AccPlan] = None, flag: Optional[OverflowFlag] = None):
    """Exact a [M, K] @ w[N, K]^T as an int64 torch tensor [M, N], on the CPU, in the width the plan
    chose: one int32 matmul, int32 chunks added in int64, or one int64 matmul.

    ``w`` is the :class:`CertifiedWeight` of :func:`certify_weight` (its plan is used), or a plain
    integer tensor with a ``static_plan``, whose weight bound is then checked per call as well.
    The per call check refuses (TS1340) an ``a`` above the declared bound; nothing wraps."""
    import torch

    if isinstance(w, CertifiedWeight):
        plan, w_t = w.plan, w.data
    elif plan is not None and plan.source == "static":
        w_t = w if isinstance(w, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(w))
    else:
        raise AccumulatorWidthError("contract: a weight plan runs only with the CertifiedWeight that "
                                    "certify_weight returned (a plain tensor takes a static_plan)")
    a_t = a if isinstance(a, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(a))
    if a_t.dim() != 2 or w_t.dim() != 2 or a_t.shape[1] != w_t.shape[1] or w_t.shape[1] != plan.k:
        raise AccumulatorWidthError(f"contract: a {tuple(a_t.shape)} and w {tuple(w_t.shape)} do not match "
                                    f"the plan's K = {plan.k}")
    if a_t.is_floating_point() or w_t.is_floating_point():
        raise AccumulatorWidthError("contract takes integer operands")
    plan.check_operand(_amax(a_t), flag)
    if plan.source == "static":       # the weight side is declared too: check it per call
        plan.check_operand(_amax(w_t), flag, "weight", plan.weight_max)
    if plan.width == "int32":
        return (a_t.to(torch.int32) @ w_t.to(torch.int32).t()).to(torch.int64)
    if plan.width == "int64":
        return a_t.to(torch.int64) @ w_t.to(torch.int64).t()
    a32, w32 = a_t.to(torch.int32), w_t.to(torch.int32)
    out = torch.zeros((a_t.shape[0], w_t.shape[0]), dtype=torch.int64)
    for k0 in range(0, plan.k, plan.chunk):
        k1 = min(plan.k, k0 + plan.chunk)
        out += (a32[:, k0:k1] @ w32[:, k0:k1].t()).to(torch.int64)
    return out


def contract_reference(a, w):
    """The exact product in Python integers (object arrays): the test oracle."""
    a = np.asarray(a).astype(object)
    w = np.asarray(w).astype(object)
    return a @ w.T
