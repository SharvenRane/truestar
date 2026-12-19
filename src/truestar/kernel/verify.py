"""Built in verification: compare a compiled kernel's outputs with the float64 reference.

The error measure is per element: |out_i - ref_i| divided by max(|ref_i|, floor), where the floor is
a fraction of the output's rms (never above its largest magnitude, never below 1e-6), and the check
fails when the worst element is over the tolerance. The fraction is FLOOR_ELEMENTWISE for a kernel
with no reduction (each element is judged on its own magnitude down to 1/8 of the rms) and
FLOOR_REDUCE for one with a reduction (a sum that cancels to near zero carries the rounding of its
terms, on the scale of the output's rms). Checks that do not know the kernel (the compiled
executor's region and end to end checks) use FLOOR_DEFAULT. Before 2026-11-24 every element was
divided by the largest magnitude, so a small element could be completely wrong and pass. NaN and
infinity must appear at exactly the same places. The rms behind the floor is taken over the
elements whose reference the output's stored dtype can hold (below its overflow bar): an element
past it is an infinity in the output, judged by the overflow rule, and counted in the rms a float16
exp of 9.7e11 set the floor of every other element to about 1e10 (05-39: a 5% wrong output passed).

A kernel with a sum reduction whose element fails that measure is measured once more with each
element's denominator raised to the magnitude its sums carry to it (``magnitude_kernel``): the
rounding error of a float32 sum is bounded by its length times the unit roundoff times the sum of
the absolute terms, so a sum whose terms cancel (a bias gradient summed over the batch, zero in
exact math behind batch norm) is judged by the size of what it added, element by element, while
an element whose terms are small is still judged on its own magnitude (2026-11-24, found by
training steps of docs/OPTIM.md). Ops above a sum carry that magnitude through their own interval
bound (0.4: exp of a sum is judged by exp(sum) times the sum's terms, not by exp of the terms).

The tolerance depends on the kernel's compute
precision (the lowest precision among its inputs and outputs, and TF32 when allowed) and grows
slowly with the length of the longest single reduction (log2 of its size, divided by 4).

The floors were measured on the 5455 passing checks of the kernel, compiler and executor tests
(docs/KERNEL_IR.md, Verification): the largest fraction a correct kernel needed was 0.011 without a
reduction, 0.52 with one and 1.29 in region checks.

Besides the size of the errors, their sign is tested (``truestar.bias``, docs/BIAS.md): after every
output passes the size check, an output whose errors lean one way beyond what unbiased round to
nearest allows (cluster robust t test over the groupings from ``error_groupings``, p below 1e-6,
and a mean lean above 1/64 of the tolerance) raises ``KernelBiasError`` (TS960).
``TRUESTAR_VERIFY_BIAS``: ``on`` (default) raises, ``warn`` warns, ``off`` skips the test;
``TRUESTAR_BIAS_LOG`` names a file that gets one JSON line per tested output (the false positive
survey of docs/BIAS.md reads it).
"""

from __future__ import annotations

import re
import threading
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import ir

BASE_TOL = {"float64": 1e-9, "float32": 2e-5, "float16": 2e-3, "bfloat16": 1.6e-2}
TF32_TOL = 2e-3
SCALE_FLOOR = 1e-6
# Element floor as a fraction of rms(ref), see the module docstring.
FLOOR_ELEMENTWISE = 0.125
FLOOR_REDUCE = 2.0
FLOOR_DEFAULT = 4.0


class KernelMismatchError(AssertionError):
    """A compiled kernel disagrees with the float64 reference. Never silently ignored.

    Args:
        message: the report of the outputs that disagree, a str.
    """

    code = "TS200"


class KernelBiasError(KernelMismatchError):
    """A compiled kernel's errors are within the size tolerance but lean one way (TS960).

    Args:
        message: the report of the bias, a str.
    """

    code = "TS960"

    code = "TS960"


class KernelBiasWarning(UserWarning):
    """TRUESTAR_VERIFY_BIAS=warn: the TS960 finding as a warning instead of an error."""


class OsumCancellationWarning(UserWarning):
    """TS212: an order free sum output passed its first call check only through the osum's proven
    bound (``osum_bounds``): its error is over the fixed relative tolerance because its row cancels
    below the osum's grid. The result is returned, within that bound; raised once per kernel."""

    code = "TS212"


@dataclass
class OutputCheck:
    """The check of one kernel output against its reference: the error, the tolerance, a detail when
    the check could not compare (shape, non finite) and the worst element's index.
    """
    name: str
    error: float
    tol: float
    detail: str = ""
    at: str = ""  # the worst element's index, for example "[3, 17]"

    @property
    def ok(self) -> bool:
        """True when there is no detail and the error is within the tolerance."""
        return not self.detail and self.error <= self.tol


def rounded_dtypes(k: ir.Kernel) -> List[str]:
    """The 16 bit dtypes kernel k rounds a value to inside an expression (ir.ROUND_OPS): such a
    kernel is judged like one that reads or writes a buffer of that dtype."""
    memo = k.__dict__.get("_rounded_dtypes")
    if memo is None:
        memo = k.__dict__["_rounded_dtypes"] = sorted({ir.ROUND_OPS[n.op] for o in k.outputs for n in ir.walk(o.expr)
                                                       if isinstance(n, ir.Unary) and n.op in ir.ROUND_OPS})
    return list(memo)


def tolerance(k: ir.Kernel, env: Optional[Dict[str, int]] = None,
              allow_tf32: bool = False) -> float:
    """Tolerance for k given bound sizes env (symbols without a value count as 1024).

    The base tolerance of the lowest precision dtype among inputs, outputs and inline roundings
    (BASE_TOL; TF32_TOL for float32 with allow_tf32), times max(1, log2(longest reduction) / 4).

    Args:
        k: the Kernel.
        env: symbol name -> size, default None (every symbol counts as 1024).
        allow_tf32: use the TF32 base tolerance for a float32 kernel, default False.

    Returns:
        the tolerance, a float.
    """
    dtypes = [b.dtype for b in k.inputs] + [o.dtype for o in k.outputs] + rounded_dtypes(k)
    prec = ir.lowest_precision(dtypes)
    base = BASE_TOL[prec]
    if allow_tf32 and prec == "float32":
        base = TF32_TOL
    env = env or {}
    length = 1
    for r in k.reduces():
        s = r.axis.size
        length = max(length, s if isinstance(s, int) else env.get(s.name, 1024))
    growth = max(1.0, math.log2(length) / 4.0)
    return base * growth


def _sizes_of(new: ir.Kernel, k: ir.Kernel) -> ir.Kernel:
    """``new``, a kernel built from ``k``'s nodes, with the derived sizes of ``k`` that it uses (and the
    derived sizes those are computed from). A size no input dim carries (dfloor_..., the output height
    of a strided window over a symbolic height) is bound only by its rule, so a kernel rebuilt
    without it failed to bind its sizes (ShapeError: not the size of any input dim)."""
    rules = getattr(k, "derived", None) or {}
    todo = [s.name for s in new.symbols()]
    while todo:
        nm = todo.pop()
        if nm in rules and nm not in new.derived:
            new.derive_size(nm, rules[nm])
            todo.append(rules[nm].src)
    return new


def output_kernels(k: ir.Kernel) -> Dict[str, ir.Kernel]:
    """{output name: the kernel that computes that output alone}. A one output kernel is itself.
    Each output of a kernel with several outputs is judged as its own kernel would be: by the
    precision of the buffers it reads and of what it stores, and by its own reductions, never by
    a sibling output's (a sibling's long sum or 16 bit store must not widen its bound)."""
    if len(k.outputs) == 1:
        return {k.outputs[0].name: k}
    memo = k.__dict__.get("_output_kernels")
    if memo is None:
        memo = k.__dict__["_output_kernels"] = {o.name: _sizes_of(ir.Kernel(k.name, [o]), k)
                                                     for o in k.outputs}
    return memo


def output_tolerances(k: ir.Kernel, env: Optional[Dict[str, int]] = None,
                      allow_tf32: bool = False) -> Dict[str, float]:
    """{output name: tolerance}: ``tolerance`` of each output's own kernel (``output_kernels``)."""
    return {n: tolerance(sub, env, allow_tf32) for n, sub in output_kernels(k).items()}


def element_floor(k: ir.Kernel) -> float:
    """The element floor fraction for k: FLOOR_REDUCE when it reduces, else FLOOR_ELEMENTWISE."""
    return FLOOR_REDUCE if list(k.reduces()) else FLOOR_ELEMENTWISE


def _where(i: int, shape) -> str:
    idx = []
    for size in reversed(tuple(shape)):
        idx.append(i % size)
        i //= size
    return "[" + ", ".join(str(x) for x in reversed(idx)) + "]"


def compare(name: str, out, ref, tol: float, floor: float = FLOOR_DEFAULT, mag=None, _keep=None,
            stored=None) -> OutputCheck:
    """Compare one output with its reference. Torch tensors on one device are compared there
    (compare_torch, the same rules); anything else goes through NumPy on the CPU. `floor` is the
    element floor as a fraction of rms(ref) (module docstring). `mag`, when given, has the output's
    shape and holds each element's sum of term magnitudes; it raises that element's denominator.
    `stored`: the dtype the output was stored in, when ``out`` was widened before the call (default
    the dtype of ``out``); an infinity that is the reference correctly rounded to it passes."""
    stored = out if stored is None else stored
    if _both_device_tensors(out, ref):
        return compare_torch(name, out, ref, tol, floor, mag, _keep, stored=stored)
    if _numel(out) > 2 * CHUNK_ELEMENTS:     # host memory: chunks of float64, not six whole copies
        return compare_chunked(name, out, ref, tol, floor, chunk=CHUNK_ELEMENTS, mag=mag, stored=stored)
    return compare_numpy(name, out, ref, tol, floor, mag, _keep, stored=stored)


def _compare_finite(name: str, o, r, tol: float, floor: float, mag, keep, bar=None) -> Optional[OutputCheck]:
    """The size check when every value is finite, or None (then the caller masks element by
    element). ``o`` and ``r``: torch tensors of one shape on one device, ``r`` float64. The errors
    are ``truestar.bias.normalized_errors`` (the same ``|out - ref| / den``, signed); the worst
    element is the larger of the largest and of minus the smallest error, at its first index (the
    first index of the largest ``|w|``, as argmax of the general path). ``keep``: a dict that gets
    ``w``, ``ref`` and ``n`` for the lean test of the same output (check_outputs). ``bar``: the stored
    dtype's overflow bar (``_in_range``)."""
    import torch
    from .. import bias as B
    got = B.normalized_errors(o, r, floor, mag, bar)
    if got is None:
        return None
    w, n = got
    flat = w.reshape(-1)
    hi, ihi = torch.max(flat, 0)
    lo, ilo = torch.min(flat, 0)
    e_hi, e_lo = torch.stack([hi, lo]).tolist()
    i_hi, i_lo = torch.stack([ihi, ilo]).tolist()
    if e_hi > -e_lo or (e_hi == -e_lo and i_hi < i_lo):
        err, i = abs(e_hi), i_hi
    else:
        err, i = abs(e_lo), i_lo
    if keep is not None:
        keep.update(w=w, ref=r, n=n)
    return OutputCheck(name, err, tol, at=_where(i, w.shape))


def _numel(x) -> int:
    n = getattr(x, "numel", None)
    if callable(n):
        return int(n())
    return int(np.size(x))


# Unary ops through which the magnitude carries over unchanged (Lipschitz 1, or the identity in the
# float64 reference), and the monotone ones whose image of an interval is its endpoints' images.
_MAG_SAME = ("neg", "abs", "round32", "rnd_bfloat16", "rnd_float16", "sin", "cos")
_MAG_MONOTONE = ("exp", "expm1", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "erf")
_MAG_SUMS = ("sum", "osum", "bsum")
MAGNITUDE_TOL = 1e-3     # the deviation scale when the caller gives no tolerance


class _NoMagnitude(Exception):
    """A sum reaches the output through a comparison or a selection: no magnitude bounds it."""


def magnitude_kernel(k: ir.Kernel, tol=None, tf32: bool = False) -> Optional[ir.Kernel]:
    """The magnitudes the rescue of check_outputs measures against, as a kernel; None when k has no
    sum. Each output element holds M with |error| <= tol * M wherever every sum below it is off by
    at most tol times the sum of its terms' magnitudes: a sum's M is the sum of its terms' sizes
    (plus their own M when they hold sums), and every op above carries M through its own interval
    bound (add: Ma + Mb; mul: |a| Mb + |b| Ma + tol Ma Mb; div; maximum; a monotone unary f:
    max |f(a +- tol Ma) - f(a)| / tol). A part of the expression that holds no sum has M = |value|.

    Until 0.4 the kernel was ``k`` with every sum's body replaced by its absolute value and every op
    above kept: exp(sum x) then had M = exp(sum |x|), so an exp(sum) output three times wrong passed
    (DUET-510). An output whose sums feed a comparison or the condition of a select is not rescued
    (M = |value|). ``tol``: one number or {output name: tolerance}, as check_outputs takes it.

    Two limits keep that bound from lifting what the 0.3 rescue refused (DUET-510 follow up: a split
    KV decode whose exp was 3% wrong passed). Every output's M is at most the 0.3 magnitude
    (``_terms_magnitude_of``), so the interval bound only ever lowers it: the bound adds the size of
    a value beside a sum at every op, so a softmax weighted sum counted each term about three times,
    and more through the interval of exp. And in a kernel whose tolerance is wider than its sums'
    float32 accumulation (a 16 bit kernel), M is also at most the bound whose sums carry into a
    monotone unary or a product of two sums the deviation of that accumulation
    (``_accumulation_ratio`` times tol), not the output's tolerance: a float16 tolerance of 5e-3 on
    the scores of an attention let exp move every weight by about 6%.
    ``tf32``: the kernel's float32 contractions may round their operands to TF32."""
    if not any(isinstance(n, ir.Reduce) and n.op == "sum" for o in k.outputs for n in _walk(o.expr)):
        return None
    outs, leans = [], []
    kernels = output_kernels(k)
    for o in k.outputs:
        t = float(_tol_of(tol, o.name)) if tol is not None else MAGNITUDE_TOL
        t = t if t > 0 else MAGNITUDE_TOL
        sized = None
        try:
            m = _magnitude_of(o.expr, t)
            rho = _accumulation_ratio(kernels[o.name], tf32)
            if m is not None and rho < 1.0:
                m = ir.Binary("minimum", m, _magnitude_of(o.expr, t, t * rho))
                if any(isinstance(n, ir.Reduce) and n.op in _MAG_SUMS and _unrounded_terms(n.body, tf32)
                       for n in _walk(o.expr)):
                    sized = _magnitude_of(o.expr, t, sum_scale=_own_sum_scale(t, t * rho, tf32),
                                          sum_size=_grid_sum_size(t, tf32))
                    # an output that is its sum: the grid bound once plus its store, not ACC_MARGIN times it
                    direct = _stored_sum_size(o, t, tf32)
                    if direct is not None:
                        sized = direct if sized is None else ir.Binary("minimum", sized, direct)
        except _NoMagnitude:
            m = None
        if m is not None:
            m = ir.Binary("minimum", m, ir.Unary("abs", _terms_magnitude_of(o.expr)))
        m = m if m is not None else ir.Unary("abs", o.expr)
        if sized is not None:
            # the size check gets the tighter bound; the lean test keeps m (module docstring of bias.py:
            # a truncating matrix unit leans by about K u relative to the terms, well inside m's units)
            leans.append(ir.Output(LEAN_PREFIX + o.name, o.axes, m, o.dtype))
            m = ir.Binary("minimum", m, sized)
        outs.append(ir.Output(o.name, o.axes, m, o.dtype))
    return _sizes_of(ir.Kernel(f"{k.name}.magnitude", outs + leans), k)


# A magnitude kernel output named LEAN_PREFIX + name holds the magnitude the lean test of output
# ``name`` measures against, when it differs from the size check's (``magnitude_kernel``).
LEAN_PREFIX = "lean_magnitude_of_"
# Worst case of a float32 sum of K exact terms in any order, by any accumulator at least as wide as
# float32 with truncating adds (a matrix unit's groups cut to 23 or more fraction bits below the
# group's largest exponent, truestar.devsim.tensorcore): K 2^-23 times the sum of the terms' sizes,
# doubled (ACC_MARGIN) so the output's own 16 bit rounding fits beside it.
ACC_ULP = 2.0 ** -23
ACC_MARGIN = 2.0


def _own_sum_scale(t: float, acc: float, tf32: bool):
    """For ``_magnitude_of(..., sum_scale=)``: the factor that turns a sum's ``sum |terms|`` into its
    M when the sum's terms are exact (``_unrounded_terms``), else None. The sum is then off by at
    most ACC_MARGIN max(acc, K ACC_ULP) sum |terms| (K its length; ``acc`` the float32 accumulation
    tolerance of the kernel, ``_accumulation_ratio`` times ``t``), so its M is that over ``t``,
    never above 1 (the plain sum |terms|)."""
    def scale(n: ir.Reduce):
        if not _unrounded_terms(n.body, tf32):
            return None
        per = ir.Binary("maximum", ir.Const(float(acc)), ir.Dim(n.axis.size) * ACC_ULP)
        return ir.Binary("minimum", per * (ACC_MARGIN / t), 1.0)
    return scale


# The grid bound of a sum of 16 bit terms (DUET-146), a second bound beside _own_sum_scale's; the smaller
# one sizes the sum. Let S = sum |t|, K the length and 2^F the power of two at or above
# S (1 + K 2^-22) (1 + 2^-20) (GRID_SLACK), Q = 2^(F - 24) (GRID_BITS 24: float32's significand).
# Every term t rounded down (c-) and up (c+) to a multiple of Q gives a sum whose every partial sum is
# a multiple of Q below 2^F in size, so float32 holds each one exactly and those two sums are exact in
# any order, by any tree of adds. Every add of a float32 accumulator (round to nearest, toward zero,
# an FMA) is monotone in its operands, so the computed sum of the terms lies between them, as does
# the exact sum: |error| <= max(A, n Q - A), n the terms off the grid and A = sum (c+ - t). It needs
# no order and no data assumption, only exact terms on a 16 bit grid. The matrix units of
# truestar.devsim.tensorcore (groups aligned to their largest exponent and truncated) are not proved
# monotone by this argument; scripts/checker_sum_sweep.py --parts gridprobe measures them against it.
GRID_BITS = 24
GRID_SLACK = 2.0 ** -20
GRID_DTYPES = ("float16", "bfloat16")
GRID_RANGE = 2.0 ** 900        # S outside (1 / GRID_RANGE, GRID_RANGE) keeps the other bound


def _grid_terms(body, tf32: bool = False) -> bool:
    """True when the grid bound holds for a sum's terms: ``_unrounded_terms``, every load of a 16 bit
    dtype (a product of two such loads is exact in float32), and every constant on that dtype's grid
    (a selection between a load and a constant: the term is one of them)."""
    if not _unrounded_terms(body, tf32):
        return False
    # a boolean mask read as its bytes (uint8: 0 or 1, on every grid) only selects, as its float copy did
    loads = [n for n in ir.walk(body) if isinstance(n, ir.Load) and n.buffer.dtype != "uint8"]
    dts = {n.buffer.dtype for n in loads}
    if not loads or len(dts) != 1 or not dts <= set(GRID_DTYPES):
        return False
    from .reference import round_to_16
    dt = next(iter(dts))
    for n in ir.walk(body):
        if isinstance(n, ir.Const):
            v = float(n.value)
            if math.isfinite(v) and float(round_to_16(np.float64(v), dt)) != v:
                return False
    return True


def _grid_sum_size(t: float, tf32: bool):
    """For ``_magnitude_of(..., sum_size=)``: given a sum node and the M another bound gave it, the
    smaller of that M and the grid bound's (module comment at GRID_BITS) times ACC_MARGIN / ``t``,
    for a sum whose terms qualify (``_grid_terms``); None otherwise (M kept)."""
    def size(n: ir.Reduce, m):
        if not _grid_terms(n.body, tf32):
            return None
        bound, ok, _ = _grid_bound(n)
        return ir.Where(ok, ir.Binary("minimum", m, bound * (ACC_MARGIN / t)), m)
    return size


# Half an ulp of a store to the output's dtype: at most _STORE_U[0] times the stored value's size for a
# normal value, and half the smallest spacing (_STORE_U[1]) for a subnormal one; the sum of the two bounds both.
_STORE_U = {"float16": (2.0 ** -11, 2.0 ** -25), "bfloat16": (2.0 ** -8, 2.0 ** -134),
           "float32": (2.0 ** -24, 2.0 ** -150)}


def _stored_sum_size(o: ir.Output, t: float, tf32: bool):
    """M for an output that is one sum stored as it is (its expression is the sum, of terms that qualify for
    the grid bound, ``_grid_terms``), or None. The computed float32 sum v is within B, the grid bound, of the
    exact sum s, and the store rounds v by at most _STORE_U[0] |v| + _STORE_U[1], |v| at most |s| + B. So the
    output is off by at most B + _STORE_U[0] (|s| + B) + _STORE_U[1], and M is that over ``t``: the grid bound
    once plus the store, where the sized M of ``_grid_sum_size`` has ACC_MARGIN (2) times the grid bound for
    any sum inside an expression. Outside the grid bound's range M is the sum of the terms' sizes, which
    lowers nothing."""
    n = o.expr
    if not (isinstance(n, ir.Reduce) and n.op == "sum") or o.dtype not in _STORE_U or not _grid_terms(n.body, tf32):
        return None
    bound, ok, s = _grid_bound(n)
    u, h = _STORE_U[o.dtype]
    bar = bound + (ir.Unary("abs", n) + bound) * u + h
    return ir.Where(ok, bar * (1.0 / t), s)


def _grid_bound(n: ir.Reduce):
    """(B, ok, S) of a sum whose terms qualify (``_grid_terms``): B the grid bound of its error (module comment
    at GRID_BITS), ok where S, the sum of its terms' sizes, is inside the bound's range."""
    rq = ir.axis(n.axis.name + "_grid", n.axis.size)
    s = ir.Reduce("sum", rq, ir.Unary("abs", ir.substitute(n.body, {n.axis: rq})))
    k = ir.Dim(n.axis.size)
    p = s * ((k * 2.0 ** -22 + 1.0) * (1.0 + GRID_SLACK))
    # the power of two at or above p: |(q + p) - q| with q = 2^53 p (Rump, Ogita and Oishi's
    # NextPowerTwo, exact in float64 round to nearest); p itself when that is 0 (p a power of two)
    q = p * 2.0 ** 53
    lo = ir.Unary("abs", (q + p) - q)
    top = ir.Where(ir.Binary("eq", lo, 0.0), p, lo)
    grid = top * 2.0 ** -GRID_BITS
    c = grid * (3.0 * 2.0 ** 51)          # its spacing is grid: (t + c) - c is t on the grid, nearest
    d = (n.body + c) - c - n.body
    off = ir.Binary("ne", d, 0.0)
    up = ir.Where(off, ir.Where(ir.Binary("ge", d, 0.0), d, d + grid), 0.0)
    a = ir.Reduce("sum", n.axis, up)
    cnt = ir.Reduce("sum", n.axis, ir.Where(off, 1.0, 0.0))
    bound = ir.Binary("maximum", a, cnt * grid - a)
    ok = ir.Binary("and", ir.Binary("lt", s, GRID_RANGE), ir.Binary("gt", s, 1.0 / GRID_RANGE))
    return bound, ok, s


def _unrounded_terms(body, tf32: bool = False) -> bool:
    """True when no backend rounds a sum's term below float32 before adding it: the term is a load or
    a product of two loads (``_exact_terms``), of one float dtype, no reduction inside, and no float32
    operand a TF32 contraction would round (``tf32``). A computed factor is left out: a backend may
    round it to 16 bit before a matrix unit (the probabilities of an attention before the product
    with V), which the kernel's 16 bit tolerance covers."""
    if any(isinstance(n, ir.Reduce) for n in ir.walk(body)) or not _exact_terms(body):
        return False
    dts = {n.buffer.dtype for n in ir.walk(body) if isinstance(n, ir.Load) and n.buffer.dtype in BASE_TOL}
    if len(dts) > 1 or "float64" in dts:
        return False
    return not (tf32 and "float32" in dts)


def _accumulation_ratio(k: ir.Kernel, tf32: bool = False) -> float:
    """The base tolerance of a float32 sum (TF32_TOL when ``tf32`` and ``k`` reads a float32 buffer;
    the base of a 16 bit dtype ``k`` rounds a value to inside, when wider) over the base tolerance
    of ``k`` (``tolerance``), at most 1. Every backend sums in float32 or wider (a 16 bit input is
    widened exactly on load), so in a 16 bit kernel a sum is off by about its float32 rounding,
    a hundred or more times less than the kernel's tolerance, which covers its 16 bit stores."""
    dtypes = [b.dtype for b in k.inputs] + [o.dtype for o in k.outputs] + rounded_dtypes(k)
    prec = ir.lowest_precision(dtypes)
    base = TF32_TOL if tf32 and prec == "float32" else BASE_TOL[prec]
    acc = TF32_TOL if tf32 and any(b.dtype == "float32" for b in k.inputs) else BASE_TOL["float32"]
    acc = max([acc] + [BASE_TOL[d] for d in rounded_dtypes(k)])
    return min(1.0, acc / base) if base > 0 else 1.0


def _terms_magnitude_of(e):
    """The 0.3 magnitude of ``e``: ``e`` with the body of every sum replaced by its absolute value
    and every op above kept."""
    memo: Dict = {}

    def go(n):
        if n in memo:
            return memo[n]
        if isinstance(n, ir.Reduce):
            body = go(n.body)
            r = ir.Reduce(n.op, n.axis, ir.Unary("abs", body) if n.op in _MAG_SUMS else body)
        elif isinstance(n, ir.Unary):
            r = ir.Unary(n.op, go(n.x))
        elif isinstance(n, ir.Binary):
            r = ir.Binary(n.op, go(n.a), go(n.b))
        elif isinstance(n, ir.Where):
            r = ir.Where(go(n.cond), go(n.a), go(n.b))
        else:
            r = n
        memo[n] = r
        return r

    return go(e)


def _walk(e):
    stack, seen = [e], set()
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        yield n
        stack.extend(n.children())


def _magnitude_of(e, tol: float, dev: Optional[float] = None, sum_scale=None, sum_size=None):
    """M of ``e`` (magnitude_kernel) as an expression, or None when ``e`` holds no sum. ``dev``
    (default ``tol``, at most ``tol``): the deviation scale of the M that enters a monotone unary or
    the product of two sums. The division keeps ``tol``: a smaller deviation there would rescue an
    element whose divisor the full one reaches. ``sum_scale``: a callable that gives, for a sum
    node, an expression its own ``sum |terms|`` is multiplied by (``_own_sum_scale``) or None (kept);
    every op above then carries that smaller M as it carries any other. ``sum_size``: a callable that
    gives, for such a scaled sum node and its M, a smaller M or None (``_grid_sum_size``)."""
    memo: Dict = {}
    t = ir.Const(tol)
    dv = None if dev is None or dev >= tol else ir.Const(float(dev))

    def size(n):
        return ir.Unary("abs", n)

    def go(n):
        if n in memo:
            return memo[n]
        r = None
        if isinstance(n, ir.Reduce):
            mb = go(n.body)
            sc = sum_scale(n) if sum_scale is not None and n.op in _MAG_SUMS and mb is None else None
            if sc is not None:
                r = ir.Reduce("sum", n.axis, size(n.body)) * sc
                g = sum_size(n, r) if sum_size is not None else None
                r = r if g is None else g
            elif n.op in _MAG_SUMS:
                r = ir.Reduce("sum", n.axis, size(n.body) if mb is None else size(n.body) + mb)
            elif mb is not None:
                r = ir.Reduce("max", n.axis, mb)
        elif isinstance(n, ir.Unary):
            ma = go(n.x)
            if ma is None:
                r = None
            elif n.op in _MAG_SAME:
                r = ma
            elif n.op in _MAG_MONOTONE:
                d = (t if dv is None else dv) * ma
                f0 = ir.Unary(n.op, n.x)
                up = size(ir.Unary(n.op, n.x + d) - f0)
                down = size(ir.Unary(n.op, n.x - d) - f0)
                r = ir.Binary("maximum", up, down) / t
            else:
                raise _NoMagnitude(n.op)
        elif isinstance(n, ir.Binary):
            ma, mb = go(n.a), go(n.b)
            if ma is None and mb is None:
                r = None
            elif n.op in ir.COMPARE_OPS or n.op in ir.LOGIC_OPS:
                raise _NoMagnitude(n.op)
            else:
                ma = size(n.a) if ma is None else ma
                mb = size(n.b) if mb is None else mb
                if n.op in ("add", "sub"):
                    r = ma + mb
                elif n.op in ("maximum", "minimum"):
                    r = ir.Binary("maximum", ma, mb)
                elif n.op == "mul":
                    r = size(n.a) * mb + size(n.b) * ma + (t * ma * mb if dv is None else dv * ma * (dv * mb) / t)
                elif n.op == "div":
                    # |(a + da) / (b + db) - a / b| <= (|b| Da + |a| Db) / (|b| (|b| - Db)) while |b| > Db
                    db = t * mb
                    gap = size(n.b) - db
                    r = ir.Where(ir.Binary("gt", gap, 0.0),
                                 (size(n.b) * ma + size(n.a) * mb) / (size(n.b) * gap), 0.0)
                else:
                    raise _NoMagnitude(n.op)
        elif isinstance(n, ir.Where):
            if go(n.cond) is not None:
                raise _NoMagnitude("where")
            ma, mb = go(n.a), go(n.b)
            if ma is None and mb is None:
                r = None
            else:
                r = ir.Where(n.cond, size(n.a) if ma is None else ma, size(n.b) if mb is None else mb)
        memo[n] = r
        return r

    return go(e)


def _both_device_tensors(out, ref) -> bool:
    try:
        import torch
    except ImportError:
        return False
    return (isinstance(out, torch.Tensor) and isinstance(ref, torch.Tensor)
            and out.device == ref.device and out.device.type != "cpu")


_STORED_MAX = {"float32": 3.4028234663852886e38, "float16": 65504.0, "bfloat16": 3.3895313892515355e38}


def _overflow_bar(stored) -> Optional[float]:
    """Where round to nearest of a float64 value to the dtype ``stored`` gives an infinity: half an
    ulp past its largest finite value (the tie rounds away, the largest value's significand being
    odd). ``stored``: a dtype name, a torch dtype, a NumPy dtype, or an array or tensor whose dtype is
    taken; None (or float64 and integer dtypes) gives None."""
    if stored is None:
        return None
    dt = getattr(stored, "dtype", stored)
    name = str(dt).replace("torch.", "")
    fmax = _STORED_MAX.get(name)
    if fmax is None:
        return None
    top = 2.0 ** math.frexp(fmax)[1]
    return (fmax + top) / 2


def _rounded_overflow(o, r, bar, tol, xp):
    """Where ``o`` (widened to float64) is an infinity that is ``r`` correctly rounded: ``r`` finite,
    of the infinity's sign and within ``tol`` of the bar past which rounding overflows. docs/TOLERANCE.md
    and docs/VERIFY.md: such an output passes (BUG-ELEM-2, BUG-RED-4)."""
    return xp.isinf(o) & xp.isfinite(r) & (xp.abs(r) * (1 + tol) >= bar) & ((o > 0) == (r > 0))


def _in_range(fin, a, bar):
    """The elements that set the floor rms(ref): finite (``fin``, a mask, or None for all) and, for
    a stored dtype with an overflow ``bar``, with ``|ref|`` (``a``, already absolute) below it. An
    element past the bar is an infinity in the output, judged by the overflow rule; counted in the
    rms it set the floor of every other element (a float16 exp of 9.7e11 beside values of size 1
    let a 5% wrong output pass, 05-39)."""
    if bar is None:
        return fin if fin is not None else (a == a)
    m = a < bar
    return m if fin is None else (fin & m)


def compare_torch(name: str, out, ref, tol: float, floor: float = FLOOR_DEFAULT, mag=None,
                  _keep=None, stored=None) -> OutputCheck:
    """compare_numpy on torch tensors, step for step, in float64 on their device. An output of more
    than two chunks is compared a chunk at a time on the same device (compare_chunked): the same
    verdict with a working set of a few chunks instead of about eight float64 copies of it (the
    lean test of the same output then slices too, without the kept errors)."""
    import torch
    if out.numel() > 2 * CHUNK_ELEMENTS:
        return compare_chunked(name, out, ref, tol, floor, chunk=CHUNK_ELEMENTS, mag=mag, device=ref.device,
                               stored=out if stored is None else stored)
    if tuple(out.shape) != tuple(ref.shape):
        return OutputCheck(name, math.inf, tol,
                           f"shape {tuple(out.shape)} != reference {tuple(ref.shape)}")
    ref = ref.detach().to(torch.float64)
    bar = _overflow_bar(out if stored is None else stored)
    fast = _compare_finite(name, out.detach(), ref, tol, floor, mag, _keep, bar)
    if fast is not None:
        return fast
    out = out.detach().to(torch.float64)
    if bar is not None:
        ovf = _rounded_overflow(out, ref, bar, tol, torch)
        if bool(ovf.any().item()):
            out = torch.where(ovf, ref, out)
    nan_o, nan_r = torch.isnan(out), torch.isnan(ref)
    n = int((nan_o != nan_r).sum().item())
    if n:
        return OutputCheck(name, math.inf, tol, f"NaN at {n} places that differ from the reference")
    inf_o, inf_r = torch.isinf(out), torch.isinf(ref)
    if bool((inf_o != inf_r).any().item()) or bool((out[inf_r] != ref[inf_r]).any().item()):
        return OutputCheck(name, math.inf, tol, "infinities differ from the reference")
    fin = ~(nan_r | inf_r)
    if not bool(fin.any().item()):
        return OutputCheck(name, 0.0, tol)
    r = torch.abs(torch.where(fin, ref, 0.0))
    diff = torch.abs(torch.where(fin, out - ref, 0.0))
    big = float(r.max().item())
    inr = _in_range(fin, r, bar)
    cnt = int(inr.sum().item())
    rms = math.sqrt(float(torch.where(inr, r * r, 0.0).sum().item()) / cnt) if cnt else 0.0
    lo = max(min(floor * rms, big), SCALE_FLOOR)
    den = torch.clamp(r, min=lo)
    if mag is not None:
        den = torch.maximum(den, torch.abs(torch.as_tensor(mag, dtype=torch.float64, device=den.device))
                            .reshape(den.shape))
    e = diff / den
    i = int(torch.argmax(e).item())
    return OutputCheck(name, float(e.reshape(-1)[i].item()), tol, at=_where(i, e.shape))


CHUNK_ELEMENTS = 1 << 22    # compare_chunked: elements widened to float64 at a time (32 MB)


def _flat_tensor(x):
    """A NumPy array or torch tensor as a flat torch tensor of its own dtype and device, without a
    copy where the layout allows (MPS is read on the CPU, see to_host_f64)."""
    import torch
    if isinstance(x, torch.Tensor):
        t = x.detach()
        if t.device.type == "mps":
            t = t.cpu()
        return t.reshape(-1)
    return torch.from_numpy(np.ascontiguousarray(np.asarray(x))).reshape(-1)


def compare_chunked(name: str, out, ref, tol: float, floor: float = FLOOR_DEFAULT,
                    chunk: int = CHUNK_ELEMENTS, mag=None, device=None, stored=None) -> OutputCheck:
    """compare_numpy for a large output, ``chunk`` elements at a time: the same rules, the same
    verdict, the same worst element (the first of equal ones), holding about four chunks of float64
    instead of six float64 copies of the whole output. A KV pool of 680 MB in float64 took about
    4 GB of host memory to compare whole; the logits of a GPT 2 small step (4096 x 50304) took about
    eight float64 copies of 1.5 GiB on a 15 GiB T4 in compare_torch. The rms over the elements is
    summed by chunk, so it can differ from one whole sum in its last bits (it only sets the floor
    of the denominator). ``mag``: as in compare_numpy. ``device``: where the float64 chunks are
    made (default the CPU); compare_torch passes the tensors' own GPU."""
    import torch
    dev = torch.device("cpu") if device is None else torch.device(device)
    if tuple(out.shape) != tuple(ref.shape):
        return OutputCheck(name, math.inf, tol, f"shape {tuple(out.shape)} != reference {tuple(ref.shape)}")
    shape = tuple(out.shape)
    o_all = _flat_tensor(out)
    r_all = ref if hasattr(ref, "flat_chunk") else _flat_tensor(ref)    # a RowPatch: read by chunk
    m_all = None if mag is None else _flat_tensor(mag)
    n = o_all.numel()
    bar = _overflow_bar(o_all if stored is None else stored)

    def piece(t, lo):
        if hasattr(t, "flat_chunk"):
            return t.flat_chunk(lo, min(chunk, n - lo)).to(dev, torch.float64)
        return t[lo:lo + chunk].to(dev, torch.float64)
    nan_bad = inf_bad = count = 0
    big = sumsq = 0.0
    seen = False         # some finite reference element
    for lo in range(0, n, chunk):
        o, r = piece(o_all, lo), piece(r_all, lo)
        if bar is not None:
            o = torch.where(_rounded_overflow(o, r, bar, tol, torch), r, o)
        nan_bad += int((o.isnan() != r.isnan()).sum())
        if nan_bad or inf_bad:
            continue        # NaN differences are counted over the whole output, as compare_numpy does
        inf_r = r.isinf()
        if bool((o.isinf() != inf_r).any()) or bool((o[inf_r] != r[inf_r]).any()):
            inf_bad = 1
            continue
        fin = ~(r.isnan() | inf_r)
        a = r[fin].abs()
        if a.numel():
            big = max(big, float(a.max()))
            a = a[_in_range(None, a, bar)]
            sumsq += float((a * a).sum())
            count += a.numel()
            seen = True
    if nan_bad:
        return OutputCheck(name, math.inf, tol, f"NaN at {nan_bad} places that differ from the reference")
    if inf_bad:
        return OutputCheck(name, math.inf, tol, "infinities differ from the reference")
    if not seen:
        return OutputCheck(name, 0.0, tol)
    rms = math.sqrt(sumsq / count) if count else 0.0
    low = max(min(floor * rms, big), SCALE_FLOOR)
    worst, at = -1.0, 0
    for lo in range(0, n, chunk):
        o, r = piece(o_all, lo), piece(r_all, lo)
        if bar is not None:
            o = torch.where(_rounded_overflow(o, r, bar, tol, torch), r, o)
        fin = ~(r.isnan() | r.isinf())
        r0 = torch.where(fin, r, torch.zeros_like(r))
        diff = torch.where(fin, o - r0, torch.zeros_like(r)).abs()
        den = torch.clamp(r0.abs(), min=low)
        if m_all is not None:
            den = torch.maximum(den, piece(m_all, lo).abs())
        e = diff / den
        i = int(torch.argmax(e))
        if float(e[i]) > worst:
            worst, at = float(e[i]), lo + i
    return OutputCheck(name, worst, tol, at=_where(at, shape))


def _f64_array(x) -> np.ndarray:
    """``x`` as a float64 NumPy array. A torch tensor is widened in torch first (exact): NumPy has no
    bfloat16, and a bfloat16 output whose check left the GPU for room reached NumPy as it was
    (2026-12-01, a causal attention capped at 1.2x eager's peak, tests/test_memory_rows.py)."""
    if _have_torch():
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().to(torch.float64).numpy()     # copied, then widened on the host
    return np.asarray(x, dtype=np.float64)


def compare_numpy(name: str, out: np.ndarray, ref: np.ndarray, tol: float,
                  floor: float = FLOOR_DEFAULT, mag=None, _keep=None, stored=None) -> OutputCheck:
    """Compare a kernel output with its float64 reference.

    Rounded overflows (an output that is inf where the reference passes the format's largest value
    by less than the tolerance) count as matching. Torch runs the comparison when it is installed.

    Args:
        name: the output name.
        out: the kernel output.
        ref: the reference.
        tol: the tolerance.
        floor: the magnitude floor of the relative error.
        mag: the per element magnitudes the error is relative to; None uses the reference.
        stored: the output as stored, for its format's overflow bar; None uses ``out``.

    Returns:
        The ``OutputCheck``; a shape mismatch gives an infinite error with a detail.
    """
    bar = _overflow_bar(out if stored is None else stored)
    out = _f64_array(out)
    ref = _f64_array(ref)
    if bar is not None and out.shape == ref.shape:
        ovf = _rounded_overflow(out, ref, bar, tol, np)
        if ovf.any():
            out = np.where(ovf, ref, out)
    if out.shape != ref.shape:
        return OutputCheck(name, math.inf, tol, f"shape {out.shape} != reference {ref.shape}")
    # torch on the CPU: the same element math in fewer passes and on several threads (the NumPy
    # code below stays the path without torch, the kernel layer's torch free tier)
    if _have_torch():
        fast = _compare_finite(name, _cpu_tensor(out), _cpu_tensor(ref), tol, floor, mag, _keep, bar)
        if fast is not None:
            return fast
    nan_o, nan_r = np.isnan(out), np.isnan(ref)
    if (nan_o != nan_r).any():
        n = int((nan_o != nan_r).sum())
        return OutputCheck(name, math.inf, tol, f"NaN at {n} places that differ from the reference")
    inf_o, inf_r = np.isinf(out), np.isinf(ref)
    if (inf_o != inf_r).any() or (out[inf_r] != ref[inf_r]).any():
        return OutputCheck(name, math.inf, tol, "infinities differ from the reference")
    fin = ~(nan_r | inf_r)
    if not fin.any():
        return OutputCheck(name, 0.0, tol)
    r = np.abs(np.where(fin, ref, 0.0))
    diff = np.abs(np.subtract(out, ref, out=np.zeros_like(ref), where=fin))   # never inf - inf
    big = float(r.max())
    inr = _in_range(fin, r, bar)
    cnt = int(inr.sum())
    rms = math.sqrt(float(np.where(inr, r * r, 0.0).sum()) / cnt) if cnt else 0.0
    lo = max(min(floor * rms, big), SCALE_FLOOR)
    den = np.maximum(r, lo)
    if mag is not None:
        den = np.maximum(den, np.abs(np.asarray(mag, dtype=np.float64)).reshape(den.shape))
    e = diff / den
    i = int(np.argmax(e))
    return OutputCheck(name, float(e.reshape(-1)[i]), tol, at=_where(i, e.shape))


_TORCH_OK: list = []


def _have_torch() -> bool:
    if not _TORCH_OK:
        try:
            import torch  # noqa: F401
            _TORCH_OK.append(True)
        except ImportError:
            _TORCH_OK.append(False)
    return _TORCH_OK[0]


def _as_tensor(a):
    """A torch tensor for an output or reference that may be a NumPy array (for diverge's scan)."""
    import torch
    return a if isinstance(a, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(a))


def _cpu_tensor(a: np.ndarray):
    """A float64 NumPy array as a CPU tensor sharing its memory (a copy only when it is read only)."""
    import torch
    if not a.flags.writeable:
        a = a.copy()
    return torch.from_numpy(a)


def check_outputs(k: ir.Kernel, backend: str, outs: Dict, refs: Dict, tol: float, magnitude=None,
                  tf32: bool = False, rounded=None, sumsq=None, lengths=None, ebound=None, obound=None):
    """Raise KernelMismatchError naming every output over ``tol``; else return the output closest to
    its bar ({"error", "tolerance", "value", "ratio"}, or None). ``magnitude``: a callable that
    returns the outputs of ``magnitude_kernel(k)`` on the same inputs; it is called only when an
    output fails without a NaN, infinity or shape difference, and that output is measured again
    against the magnitude of its sums' terms. ``rounded``: a callable returning the rounded run
    (reference.RoundedEvaluator) as NumPy arrays; for a kernel that computes in float32, an output over
    ``tol`` (no NaN, infinity or shape difference) that is within ``tol`` of the rounded run passes:
    the kernel computes the formula as a correct float32 kernel does, and the formula cancels.

    ``sumsq``, ``lengths``: for a float32 output that is one sum (``sum_bound_outputs``), a callable that
    returns the outputs of ``sumsq_kernel(k)`` (the sum of the squares of the terms) and {output name:
    number of terms}: that output is then judged element by element against ``sum_bound`` (a probabilistic
    rounding bound from its own terms and the order of its accumulation) instead of the fixed tolerance. A float32
    sum of computed terms (``computed_sum_outputs``) is judged by the fixed tolerance as before AND by that bound
    plus the sum of its terms' own error bounds (``term_error_expr``), which no rescue lifts.

    ``ebound``: a callable returning the outputs of ``elementwise_bound_kernel(k)``; on a backend of
    ``ELEMENTWISE_BOUND_BACKENDS`` every ``elementwise_bound_outputs`` output must then also be within that worst
    case bound element by element, which no rescue lifts.

    ``obound``: a callable returning ``osum_bounds(k, ...)``; every ``osum_bound_outputs`` output (one float32
    order free sum) is then judged by that proven bound alone instead of the fixed tolerance, after the
    rescues, which never lift it (a cancelling row is judged by the size of its terms, not of its result).
    An output that passes only through that bound (over the fixed tolerance) raises OsumCancellationWarning
    (TS212) once per kernel: never silent.

    ``tol``: one number for every output, or {output name: tolerance} (``output_tolerances``: each
    output of a kernel with several outputs against its own bound). The element floor is each
    output's own too (``output_kernels``)."""
    bad = []
    worst = None      # returned: the output closest to its bar (truestar profile's error column)
    seen: Dict[str, OutputCheck] = {}
    keep = {} if bias_mode() != "off" and not getattr(k, "directed_rounding", False) else None
    for o in k.outputs:
        kp = keep.setdefault(o.name, {}) if keep is not None and o.dtype in _FLOAT_OUT else None
        c = compare(o.name, outs[o.name], refs[o.name], _tol_of(tol, o.name), _floor_of(k, o.name), _keep=kp,
                    stored=o.dtype)
        seen[o.name] = c
        if not c.ok:
            bad.append(c)
        elif c.error == c.error:
            ratio = 0.0 if c.error == 0 else (c.error / c.tol if c.tol > 0 else math.inf)
            if worst is None or ratio > worst["ratio"]:
                worst = {"error": c.error, "tolerance": c.tol, "value": o.name, "ratio": ratio}
    f32_math = not any(o.dtype == "float64" for o in k.outputs)
    own, also = [], []
    if sumsq is not None and lengths:
        # a float32 sum is judged by its own rounding bound alone: the fixed tolerance is a hundred or more
        # times the rounding of a sum, and the rescues below (derived run, magnitude of the terms) are looser
        def judged(outputs):
            return [o for o in outputs if o.name in lengths and not seen[o.name].detail
                    and _numel(refs[o.name]) <= SUM_BOUND_MAX_ELEMENTS]
        own, comp = judged(sum_bound_outputs(k)), judged(computed_sum_outputs(k))
        sq = sumsq() if own or comp else None
        if own:
            bad = [c for c in bad if c.name not in {o.name for o in own}]
            bad += _outside_sum_bound(own, outs, refs, seen, sq, lengths)
        if comp:
            # a sum of computed terms: the fixed tolerance and its rescues judge it as before, and its derived
            # bound (additions plus each term's own error) judges it too, after the rescues (which never lift it)
            also = _outside_sum_bound(comp, outs, refs, seen, sq, lengths, computed=True)
    osum_bad, osum_notes = [], []
    if obound is not None:
        # one order free sum: its own proven bound decides (osum_bounds), in both directions, and no rescue
        # below lifts it
        oo = [o for o in osum_bound_outputs(k) if not seen[o.name].detail]
        bnds = obound() if oo else None
        if bnds:
            oo = [o for o in oo if o.name in bnds]
            names = {o.name for o in oo}
            bad = [c for c in bad if c.name not in names]
            osum_bad = _outside_osum_bound(oo, outs, refs, seen, bnds, osum_notes)
    if bad and rounded is not None and f32_math and not any(c.detail for c in bad):
        derived = rounded()            # (rounded run, sigma) per output, docs/TOLERANCE.md
        if derived is not None:
            still = []         # not ``keep``: that one holds the lean check's errors (check_lean below)
            for c in bad:
                dt = next(o.dtype for o in k.outputs if o.name == c.name)
                if not _within_derived(outs[c.name], refs[c.name], *derived[c.name], dtype=dt):
                    still.append(c)
            bad = still
    if bad and magnitude is not None and not any(c.detail for c in bad):
        mags = _finite_magnitudes(magnitude())
        if mags is not None:
            again = []
            for c in bad:
                c2 = compare(c.name, outs[c.name], refs[c.name], _tol_of(tol, c.name), _floor_of(k, c.name),
                             mags[c.name], stored=next((o.dtype for o in k.outputs if o.name == c.name), None))
                if not c2.ok:
                    again.append(OutputCheck(c.name, c.error, c.tol,
                                             f"relative error {c.error:.3g} at element {c.at} > tolerance "
                                             f"{c.tol:.3g}, and {c2.error:.3g} at element {c2.at} against the "
                                             f"magnitude of its sums' terms", c.at))
            bad = again
    if also:
        bad += [c for c in also if c.name not in {b.name for b in bad}]
    bad += osum_bad
    if ebound is not None and backend in ELEMENTWISE_BOUND_BACKENDS:
        # a float32 elementwise output: within the worst case error of its own arithmetic, whatever the fixed
        # tolerance and the derived run allow (they let a bug of 10x the rounding through, docs/KERNEL_CHECK.md)
        eo = [o for o in elementwise_bound_outputs(k) if not seen[o.name].detail
              and o.name not in {b.name for b in bad}]
        if eo:
            bnds = ebound()
            if bnds is not None:
                bad += _outside_elementwise_bound(k, outs, refs, seen, bnds)
    if bad:
        _refuse(k, backend, bad, outs, refs)
    _warn_osum_cancellation(k, osum_notes)
    check_lean(k, backend, outs, refs, tol, magnitude, tf32, _errors=keep)
    if rounded is not None and f32_math:
        # last: a lean (TS960) names its cause better than a size bound does
        late = _outside_derived(k, outs, refs, seen, rounded)
        if late:
            _refuse(k, backend, late, outs, refs)
    return worst


def _refuse(k: ir.Kernel, backend: str, bad: List[OutputCheck], outs: Dict, refs: Dict):
    from . import diverge
    parts, where, info = [], [], None
    for c in bad:
        why = c.detail or (f"relative error {c.error:.3g} at element {c.at} > tolerance "
                           f"{c.tol:.3g}")
        parts.append(f"output {c.name}: {why}")
        try:          # shape, dtype and the first divergent element, with both numbers
            info = diverge.first_divergence(_as_tensor(outs[c.name]), _as_tensor(refs[c.name]), c.tol)
        except Exception:  # noqa: BLE001 (detail only: the mismatch is raised anyway)
            info = None
        if info:     # the check compares float64 copies: name the dtype the kernel stores
            info["dtype"] = next((o.dtype for o in k.outputs if o.name == c.name and o.dtype), info["dtype"])
            where.append("\n  where: " + diverge.describe(c.name, info))
    hint = diverge.fix_hint("kernel", info if len(bad) == 1 else None, k.name)
    raise KernelMismatchError(
        f"kernel {k.name!r} on {backend} does not match the float64 reference: "
        + "; ".join(parts) + "." + "".join(where)
        + f"\n{k.to_text()}\n  {hint}\nThis is a bug in the Truestar code generator; the result was "
          f"not used. Set TRUESTAR_VERIFY=0 only to debug.")


def split_product_epilogue(k: ir.Kernel):
    """(product kernel, epilogue kernel, product output, stored product buffer) of a contraction
    kernel whose other outputs are epilogues of its one product (the optimizer update in the weight
    gradient kernel, compiler/lower.py _wgrad_groups), or None.

    The fused kernel is checked as the separate kernels are: the product against its own float64
    sum, and the epilogue against a float64 reference that reads the product the kernel stored
    (the separate update kernel loads that same stored value). Checked as one formula, the
    reference recomputes the product in float64 and the epilogue amplifies its rounding: AdamW
    divides by the square root of the second moment, so the product's relative error (bounded by
    its sums' terms) becomes an error of the update that no bound of the update covers (a GPT step
    on an RTX 5060: 1.6e-4 against 5e-5, with bits equal to the separate kernels)."""
    reds = []
    top = max(len(o.axes) for o in k.outputs)
    for o in k.outputs:
        e = o.expr
        while isinstance(e, ir.Unary):
            e = e.x
        if isinstance(e, ir.Reduce):
            reds.append((o, e))
    if len(k.outputs) < 2:
        return None
    # a row sum of the product's left factor stored by the same kernel (triton_backend._plan_rowsums,
    # over fewer axes than the product, reading no other sum) is a sum of its own: it stays with the
    # product, checked against its own float64 sum. A row reduction of an expression of the product
    # (triton_backend._plan_rowfold) holds the product inside and is an epilogue (stored, below).
    rows = [x for x, e in reds if len(x.axes) < top and x.expr == e and not ir.contains_reduce(e.body)]
    main = [(o, e) for o, e in reds if len(o.axes) == top]
    if not main:
        # no output is the product: a fused update that stores no gradient (monitor=False, or the
        # monitor's row sums and flags folded into the kernel, triton_backend._plan_rowfold). The
        # product is found among the outputs of its own rank: a folded row output reduces an
        # expression of it over N (a sum or max of its own at the top), an epilogue (stored, below)
        prod = _unstored_product([x for x in k.outputs if len(x.axes) == top and not any(x is r for r in rows)])
        if prod is None:
            return None
        o, red = prod
    elif len(main) == 1:
        o, red = main[0]
    else:
        return None
    buf = ir.Buffer(f"{o.name}__stored", tuple(a.size for a in o.axes), o.dtype)
    load = buf[tuple(o.axes)]
    nax = o.axes[-1]

    def stored(r):
        """The product as the stored buffer; a row reduction over N of an expression of the product
        (triton_backend._plan_rowfold) reads the stored buffer along its own axis."""
        if r == red:
            return load
        if len(o.axes) == 2 and r.axis.size == nax.size and r.axis != nax:
            body = ir.substitute_reduces(ir.substitute(r.body, {r.axis: nax}), lambda x: load if x == red else x)
            if not ir.contains_reduce(body):
                return ir.Reduce(r.op, r.axis, ir.substitute(body, {nax: r.axis}))
        return r

    rest = []
    for x in k.outputs:
        if x is o or any(x is r for r in rows):
            continue
        e = ir.substitute_reduces(x.expr, stored)
        if any(isinstance(n, ir.Reduce) and (ir.contains_reduce(n.body) or not any(
                isinstance(m, ir.Load) and m.buffer == buf for m in ir.walk(n.body))) for n in ir.walk(e)):
            return None                  # a reduction of its own: not an epilogue of the product
        rest.append(ir.Output(x.name, x.axes, e, x.dtype))
    if not rest:
        return None
    return (_sizes_of(ir.Kernel(f"{k.name}:product", [o] + rows), k), _sizes_of(ir.Kernel(f"{k.name}:epilogue", rest), k),
            o.name, buf.name)


UNSTORED_PRODUCT = "__product"      # the name of a product the kernel does not store (split_product_epilogue)


def _unstored_product(outputs):
    """(output, reduction) for the one product a fused update kernel computes but does not store, or
    None. A weight gradient read by its update alone (no gradient norm, no non finite check, no
    program output: a step with monitor=False) is not an output of the kernel, so no output is the
    product itself; every output reads the same one product, and that product becomes an output of
    the product half, named ``UNSTORED_PRODUCT``, over the axes of an output of its shape. Its
    values are the accumulator of a witness launch (kernel/compiler.py, _witness_product). ``outputs``:
    the kernel's outputs less the row sums that stay with the product (split_product_epilogue)."""
    tops = []
    for x in outputs:
        for r in ir.top_reduces(x.expr):
            if r not in tops:
                tops.append(r)
    if len(tops) != 1:
        return None
    red = tops[0]
    for x in outputs:
        if red in ir.top_reduces(x.expr) and set(ir.free_axes(red)) <= set(x.axes):
            return ir.Output(UNSTORED_PRODUCT, x.axes, red, "float32"), red
    return None


def _finite_magnitudes(mags):
    """``mags`` with every value that is not finite set to 0 (no rescue at that element). An
    infinite magnitude made the element's error 0, so any value passed there (DUET-510)."""
    if mags is None:
        return None
    out = {}
    for name, m in mags.items():
        if hasattr(m, "is_floating_point"):
            import torch
            out[name] = torch.where(torch.isfinite(m), m, torch.zeros_like(m)) if m.is_floating_point() else m
        else:
            a = np.asarray(m)
            out[name] = np.where(np.isfinite(a), a, 0.0) if np.issubdtype(a.dtype, np.floating) else m
    return out


def _tol_of(tol, name: str) -> float:
    return tol[name] if isinstance(tol, dict) else tol


def _tol_text(tol) -> str:
    if isinstance(tol, dict):
        return ", ".join(f"{n}: {t:.3g}" for n, t in tol.items())
    return f"{tol:.3g}"


def _floor_of(k: ir.Kernel, name: str) -> float:
    return element_floor(output_kernels(k)[name])


def _within_derived(out, ref, rounded, sigma, dtype: str = "float32") -> bool:
    """The verdict of docs/TOLERANCE.md for one output: every element within lambda sigma + |rounded - ref|
    + 1 ulp (+ 1e-3 u rms(ref)), and the RMS error within 2 times the RMS of sigma + ulp/2 +
    |rounded - ref|. NaN and infinity must match float64 exactly.

    The ulp is that of float32, or of the output's ``dtype`` when it is 16 bits: the rounded run
    stops at the float32 value, and storing it to a 16 bit output rounds once more. That rounding
    is what the fixed bar of a 16 bit kernel allows for; the derived bound must allow it too once
    the kernel rounds inside (``rnd``, ``rounded_dtypes``) and the formula cancels after it: a
    rotary backward ``rnd(dy * cos) + cat(...)`` whose terms nearly cancel is off from the float64
    formula by the inner rounding (in ``|rounded - ref|``) and by the store's (this ulp)."""
    o = to_host_f64(out).numpy() if hasattr(out, "detach") else np.asarray(out, dtype=np.float64)
    r = to_host_f64(ref).numpy() if hasattr(ref, "detach") else np.asarray(ref, dtype=np.float64)
    if o.shape != r.shape:
        return False
    fin = np.isfinite(r)
    if not np.array_equal(np.isfinite(o), fin) or not np.array_equal(np.isnan(o), np.isnan(r)):
        return False
    u = 2.0 ** -24
    a = np.abs(np.where(fin, r, 0.0))
    ulp = np.where(a > 0, np.spacing(a.astype(np.float32)).astype(np.float64), 2.0 ** -149)
    if dtype in ("bfloat16", "float16"):
        big = np.maximum(a, np.abs(np.where(fin, o, 0.0))).astype(np.float32)
        if dtype == "float16":
            with np.errstate(over="ignore"):
                u16 = np.nan_to_num(np.spacing(big.astype(np.float16)).astype(np.float64), nan=0.0, posinf=0.0)
        else:       # bfloat16 keeps float32's exponent and 16 fewer significand bits
            u16 = np.where(big > 0, np.spacing(big).astype(np.float64) * 2.0 ** 16, 2.0 ** -133)
        ulp = np.maximum(ulp, u16)
    rms_ref = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0
    dr = np.abs(np.where(fin, rounded - r, 0.0))
    err = np.abs(np.where(fin, o - r, 0.0))
    from ..tolerance import element_lambda          # sigma from 8 runs: Student t, docs/TOLERANCE.md
    bound = element_lambda(8, int(fin.sum())) * sigma + dr + ulp + 1e-3 * u * rms_ref
    if np.any(err > bound):
        return False
    if err.size == 0:
        return True
    lim = 2.0 * float(np.sqrt(np.mean((sigma + ulp / 2 + dr) ** 2)))
    return float(np.sqrt(np.mean(err ** 2))) <= lim


SUM_BOUND_MAX_ELEMENTS = 1 << 24    # larger outputs keep the fixed tolerance (the bound is made in NumPy)
SUM_FAMILY_ALPHA = 1e-6             # chance that a correct sum anywhere in the output exceeds its bound


_TRUNCATING = ("float16", "bfloat16")


def _reads_16bit(e: ir.Expr) -> bool:
    return any(isinstance(n, ir.Load) and n.buffer.dtype in _TRUNCATING for n in ir.walk(e))


def sum_bound_outputs(k: ir.Kernel) -> List[ir.Output]:
    """Outputs of k that are exactly one float32 sum over one axis (a product, a plain reduction) of float32 terms.

    A sum whose terms read a float16 or bfloat16 buffer is left out (it keeps the fixed tolerance): the tensor
    cores add 16 bit products into float32 by truncation (round toward zero), not round to nearest, so with terms
    of one sign the error grows linearly in K instead of as sqrt(K), outside ``sum_bound``'s mean zero model
    (on the G14 four correct one sign fp16/bf16 products at K 1024 to 16384 were refused, up to 4.5x
    over the bound).

    A sum whose terms are computed (more than one multiply of loads, for example an LSTM projection's sum over
    sigmoid(a) * tanh(c) * w) is left out too: the bound models the roundings of the additions only, not the
    terms' own (a correct fused projection was 1.26x over it on the PC, shapes03b at m196). Such a sum keeps the
    fixed tolerance and the derived run that rounds every node (``_within_derived``), and when its term error is
    modelled (``computed_sum_outputs``) it is also held to the sum bound plus that error."""
    return [o for o in k.outputs if o.dtype == "float32" and isinstance(o.expr, ir.Reduce) and o.expr.op == "sum"
            and not _reads_16bit(o.expr) and _exact_terms(o.expr.body)]


_EXACT_UNARY = ("neg", "abs", "not", "round32")


def _exact_terms(body) -> bool:
    """True when a sum's term rounds at most once, in one multiply (fused into the accumulating add): a load,
    a product of two loads, either under selections (where, comparisons, max and min, which are exact)."""
    rounds = [n for n in set(ir.walk(body))
              if (isinstance(n, ir.Binary) and n.op in ("add", "sub", "mul", "div"))
              or (isinstance(n, ir.Unary) and n.op not in _EXACT_UNARY)]
    return len(rounds) == 0 or (len(rounds) == 1 and isinstance(rounds[0], ir.Binary) and rounds[0].op == "mul")


def computed_sum_outputs(k: ir.Kernel) -> List[ir.Output]:
    """Outputs of k that are one float32 sum over one axis of COMPUTED float32 terms (not ``_exact_terms``: a
    projection fused with an LSTM cell, sigmoid(a) * tanh(c) * w) whose term error ``term_error_expr`` models.
    Besides the fixed tolerance (and its rescues), such an output is held to the derived bound of its sum: the
    rounding bound of the additions (``sum_bound_chunks``) plus the sum over its terms of each term's own
    error bound (``_outside_sum_bound``)."""
    return [o for o in k.outputs if o.dtype == "float32" and isinstance(o.expr, ir.Reduce) and o.expr.op == "sum"
            and not _reads_16bit(o.expr) and not _exact_terms(o.expr.body)
            and term_error_expr(o.expr.body) is not None]


def bounded_sum_outputs(k: ir.Kernel) -> List[ir.Output]:
    """``sum_bound_outputs`` (judged by the sum bound alone) then ``computed_sum_outputs`` (judged by the sum bound
    plus their terms' own error, on top of the fixed tolerance)."""
    return sum_bound_outputs(k) + computed_sum_outputs(k)


# Per op error of a correct float32 kernel, relative to the result (docs/TOLERANCE.md, Method; the op model of
# reference.ErrorModelEvaluator and tolerance.TRANSCENDENTAL_ULPS): IEEE add, sub, mul, div (div_rn on Triton)
# and sqrt round to nearest, at most u = 2^-24. A transcendental function is at most TRANSCENDENTAL_ULPS (4) ulps
# off, and one ulp is up to 2 u (opbounds.bound_elementwise), so 8 u. Two more terms follow from how the GPU
# evaluates them: exp(x) is ex2(x log2 e), and the rounding of x log2 e moves the result by |x| u relative
# (sigmoid(x) = 1 / (1 + exp(-x)) carries it times 1 - sigmoid(x)); log(x) is lg2(x) ln 2 with an absolute
# error, so its bound is 8 u (|log x| + 1).
# Two more, (a probe at x log2 e just above 64 found tl.exp and tl.sigmoid 1.05x over the bound without
# them): log2 e rounded to float32 is off by _LOG2E_REL relative, which moves ex2(x L) by |x| _LOG2E_REL one way
# (exp keeps it for any backend that multiplies by the float32 constant; Triton's own exp no longer does, CODEGEN 22,
# and tl.sigmoid still does), and tl.sigmoid divides with Triton's approximate float32 division, up to 2 ulps (4 u).
# sigmoid's bound is built from those parts: (1 - sigmoid(x)) times exp's bound, plus the add's u and the division's.
_TERM_MONOTONE = ("exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "erf", "expm1")
_LOG2E_REL = abs(float(np.float32(math.log2(math.e))) - math.log2(math.e)) / math.log2(math.e)
_DIV_APPROX = 4.0 * 2.0 ** -24
_TERM_PERIODIC = ("cos", "sin")


class _NotModelled(Exception):
    pass


def term_error_expr(body: ir.Expr) -> Optional[ir.Expr]:
    """An IR expression, evaluated in float64 by the reference, that bounds |t_hat - t| for each term of a float32
    sum whose term is ``body``: t its float64 value, t_hat what a correct float32 kernel computes. A worst case, no
    independence assumed (a transcendental whose errors lean one way is covered): each node's bound is its
    operands' bounds carried through it (exactly for a monotone function: the larger of |f(x + e) - f(x)| and
    |f(x - e) - f(x)|; |a| e_b + |b| e_a + e_a e_b for a product; (e_a + |a / b| e_b) / (|b| - e_b) for a
    quotient), plus the node's own rounding (the per op table above) of its result grown by that bound. Loads of
    float32 buffers, indices and float32 constants are exact.

    None when the body holds what the model does not cover (a nested reduction, a selection or comparison on a
    rounded value, which one rounding can flip, a 16 bit read): such a sum keeps the fixed tolerance and the derived
    run alone. Elements whose bound is not finite (a divisor its error can reach, a log or square root at zero) are
    judged by those alone too."""
    try:
        e = _TermError().err(body)
    except _NotModelled:
        return None
    return ir.Const(0.0) if e is None else e


class _TermError:
    def __init__(self):
        self.memo: Dict[ir.Expr, Optional[ir.Expr]] = {}

    def err(self, n: ir.Expr) -> Optional[ir.Expr]:
        """The error bound expression of node n, or None when n is exact."""
        if n not in self.memo:
            self.memo[n] = self._err(n)
        return self.memo[n]

    def _exact(self, n: ir.Expr) -> None:
        if self.err(n) is not None:
            raise _NotModelled(n)

    def _err(self, n: ir.Expr) -> Optional[ir.Expr]:
        if isinstance(n, ir.Const):
            if isinstance(n.value, bool) or not math.isfinite(n.value):
                return None
            d = abs(float(np.float32(n.value)) - n.value)
            return None if d == 0 else ir.Const(d)
        if isinstance(n, (ir.Index, ir.Dim)):
            return None
        if isinstance(n, ir.Load):
            if n.buffer.dtype in _TRUNCATING:
                raise _NotModelled(n)
            if n.buffer.dtype == "float64":          # read into a float32 kernel: one rounding
                return _sum(_mul(_U, ir.Unary("abs", n)), ir.Const(_TINY))
            return None
        if isinstance(n, ir.Where):
            self._exact(n.cond)
            ea, eb = self.err(n.a), self.err(n.b)
            return None if ea is None and eb is None else ir.Where(n.cond, _z(ea), _z(eb))
        if isinstance(n, ir.Unary):
            return self._unary(n)
        if isinstance(n, ir.Binary):
            return self._binary(n)
        raise _NotModelled(n)                        # a nested Reduce, a Placeholder

    def _unary(self, n: ir.Unary) -> Optional[ir.Expr]:
        from ..tolerance import TRANSCENDENTAL_ULPS
        x, ex = n.x, self.err(n.x)
        ct = 2.0 * TRANSCENDENTAL_ULPS * _U
        if n.op in ("neg", "abs", "round32"):        # exact (round32 is the identity in a float32 kernel)
            return ex
        if n.op == "not":
            self._exact(x)
            return None
        if n.op in ir.ROUND_OPS:
            from .reference import U16
            tiny = 2.0 ** -14 if ir.ROUND_OPS[n.op] == "float16" else _TINY
            return _sum(ex, _mul(U16[ir.ROUND_OPS[n.op]], _sum(ir.Unary("abs", n), ex)), ir.Const(tiny))
        if n.op in ir.EXACT_ROUND_OPS:
            # the reference rounds too (reference.round_to_f8e4m3): exact on an exact operand; an operand
            # off by ex can land on the next float8 value, one spacing (2**-3 relative, 2**-9 subnormal)
            if ex is None:
                return None
            return _sum(ex, _mul(2.0 ** -3, _sum(ir.Unary("abs", n), ex)), ir.Const(2.0 ** -9))
        if n.op in _TERM_MONOTONE:
            prop = None
            if ex is not None:
                up = ir.Unary("abs", ir.Binary("sub", ir.Unary(n.op, ir.Binary("add", x, ex)), n))
                dn = ir.Unary("abs", ir.Binary("sub", ir.Unary(n.op, ir.Binary("sub", x, ex)), n))
                prop = ir.Binary("maximum", up, dn)
            size = _sum(ir.Unary("abs", n), prop)
            own = _sum(_mul(_U if n.op == "sqrt" else ct, _sum(size, ir.Const(1.0)) if n.op == "log" else size),
                       ir.Const(_TINY))
            if n.op == "exp":
                own = _sum(own, _mul(_U + _LOG2E_REL, ir.Binary("mul", ir.Unary("abs", x), size)))
            elif n.op == "sigmoid":
                # 1 / (1 + exp(-x)): exp's relative error times 1 - sigmoid(x), the add's u, the division's 2 ulps
                rest = ir.Unary("sigmoid", ir.Unary("neg", x))          # 1 - sigmoid(x)
                e_exp = _sum(ir.Const(ct), _mul(_U + _LOG2E_REL, ir.Unary("abs", x)))
                own = _sum(ir.Binary("mul", ir.Binary("add", ir.Binary("mul", rest, e_exp), ir.Const(_U + _DIV_APPROX)),
                                     size), ir.Const(_TINY))
            return _sum(prop, own)
        if n.op in _TERM_PERIODIC:
            prop = None if ex is None else ir.Binary("minimum", ex, ir.Const(2.0))
            return _sum(prop, _mul(ct, _sum(ir.Unary("abs", n), prop)), ir.Const(_TINY))
        raise _NotModelled(n)

    def _binary(self, n: ir.Binary) -> Optional[ir.Expr]:
        if n.op in ir.COMPARE_OPS or n.op in ir.LOGIC_OPS:
            self._exact(n.a)
            self._exact(n.b)
            return None
        ea, eb = self.err(n.a), self.err(n.b)
        if n.op in ("maximum", "minimum"):           # exact: moves by at most the larger operand error
            return None if ea is None and eb is None else ir.Binary("maximum", _z(ea), _z(eb))
        A, B = ir.Unary("abs", n.a), ir.Unary("abs", n.b)
        if n.op in ("add", "sub"):
            prop = _sum(ea, eb)
        elif n.op == "mul":
            prop = _sum(_times(B, ea), _times(A, eb), _times(ea, eb))
        elif n.op == "div":
            prop = None
            if ea is not None or eb is not None:
                num = _sum(ea, _times(ir.Unary("abs", n), eb))
                if eb is None:
                    prop = ir.Binary("div", num, B)
                else:
                    gap = ir.Binary("sub", B, eb)
                    prop = ir.Where(ir.Binary("gt", gap, ir.Const(0.0)), ir.Binary("div", num, gap),
                                    ir.Const(math.inf))
        else:
            raise _NotModelled(n)
        return _sum(prop, _mul(_U, _sum(ir.Unary("abs", n), prop)), ir.Const(_TINY))


_U = 2.0 ** -24
# Underflow: a result below the smallest normal float32 (2^-126) has an absolute error up to 2^-126 where the GPU
# flushes subnormals to zero (and up to 2^-150 where it does not), which no relative bound covers: each rounding adds
# it (a float32 sigmoid(-200) is 0, a relative error of 1).
_TINY = 2.0 ** -126


def _z(e: Optional[ir.Expr]) -> ir.Expr:
    return ir.Const(0.0) if e is None else e


def _sum(*parts: Optional[ir.Expr]) -> Optional[ir.Expr]:
    got = [p for p in parts if p is not None]
    if not got:
        return None
    out = got[0]
    for p in got[1:]:
        out = ir.Binary("add", out, p)
    return out


def _times(a: Optional[ir.Expr], b: Optional[ir.Expr]) -> Optional[ir.Expr]:
    return None if a is None or b is None else ir.Binary("mul", a, b)


def _mul(c: float, e: Optional[ir.Expr]) -> Optional[ir.Expr]:
    return None if e is None else ir.Binary("mul", ir.Const(c), e)


def sumsq_kernel(k: ir.Kernel) -> Optional[ir.Kernel]:
    """k with each ``sum_bound_outputs`` body squared: its outputs are the sums of the squares of the terms."""
    outs = [ir.Output(o.name, o.axes, ir.Reduce("sum", o.expr.axis, ir.Binary("mul", o.expr.body, o.expr.body)), o.dtype)
            for o in sum_bound_outputs(k)]
    return _sizes_of(ir.Kernel(f"{k.name}.sumsq", outs), k) if outs else None


def _walk_squares(m, r, q):
    """E sum_{j=1..m} S_j^2 for the partial sums S_j of m terms with sum r and squares q, each term drawn as in the
    random walk model (mean r / m, variance q / m - (r / m)^2): the drift part r^2 (m + 1)(2m + 1) / (6m) plus the
    walk part (m + 1)(q - r^2 / m) / 2. Exact for every m. Until 2026-12-02 only the leading terms
    m r^2 / 3 + m q / 2 - r^2 / 2 were kept, which is m r^2 / 3 = r^2 / 3 for a one term chunk (an odd K: chunk_size
    1) instead of r^2: a cancelling 7 term sum (attention P V at T = 7, qwen3_next prefill on transformers 5) had its
    largest partial sum's step clamped to 0 and a correct kernel, bitwise the sequential float32 FMA sum, was
    refused at 1.08x. The full expression is never below the old one."""
    return r * r * (m + 1.0) * (2.0 * m + 1.0) / (6.0 * m) + np.maximum(0.5 * (m + 1.0) * (q - r * r / m), 0.0)


def sum_bound(ref: np.ndarray, sq: np.ndarray, n_terms: int, split: int = 1, u: float = 2.0 ** -24) -> np.ndarray:
    """Per element bound on the rounding error of a float32 sum of ``n_terms`` terms, from the float64 sum ``ref`` and
    ``sq`` = the sum of the squares of its terms (a probabilistic running error bound, docs/KERNEL_CHECK.md
    "Rounding bound of a sum"). ``split``: the SPLIT_K of the launch, the number of chunks of K that are each summed in
    order and then added in order (1: one serial sum).

    Added one after the other the sum makes the error  sum_k d_k s_k  (s_k the partial sums, d_k the roundings,
    |d_k| <= u, independent, mean zero, variance at most u^2 / 3). Its standard deviation is
    (u / sqrt 3) sqrt(sum_k s_k^2), and for n exchangeable terms with sum r and squares q,
    E sum_k s_k^2 = n r^2 / 3 + max(n q / 2 - r^2 / 2, 0)  (the drift r / n per term plus the random walk of the
    rest). A chunked sum adds the variances of its chunks (each with n / split terms, sum r / split, squares
    q / split) and of the serial sum of the chunk sums (split terms, squares r^2 / split + q - r^2 / n). The bound
    is lambda standard deviations, lambda = sqrt(2 ln(2 N / alpha)) for N elements and a family wise alpha. With
    one chunk and cancellation (r small against sqrt q) it is lambda u sqrt(n q / 6): c u sqrt(K) sqrt(sum (a b)^2);
    with no cancellation it follows the size of the sum. One ulp of the result is added for the store."""
    n = max(1, int(ref.size))
    lam = math.sqrt(2.0 * math.log(2.0 * n / SUM_FAMILY_ALPHA))
    s_ = max(1, min(int(split), int(n_terms)))
    kc = n_terms / s_

    def walk(m, r, q):          # E sum of the squared partial sums of m exchangeable terms with sum r, squares q
        return _walk_squares(m, r, q)
    qtot = s_ * walk(kc, ref / s_, sq / s_)
    if s_ > 1:
        qtot = qtot + walk(float(s_), ref, ref * ref / s_ + sq - ref * ref / n_terms)
    ulp = np.spacing(np.abs(ref).astype(np.float32)).astype(np.float64)
    return lam * (u / math.sqrt(3.0)) * np.sqrt(qtot) + ulp


CHUNK_TERMS = 32          # the chunk sum bound reads the true running sum every CHUNK_TERMS terms (at most)


def chunk_size(n_terms: int, split: int) -> int:
    """Terms per checkpoint of a sum of n_terms in split ordered parts: a power of two up to CHUNK_TERMS that
    divides each part, so checkpoints fall on the part boundaries; 0 when the parts are not equal."""
    if split < 1 or n_terms < 1 or n_terms % split:
        return 0
    return math.gcd(n_terms // split, CHUNK_TERMS)


CHUNK_MAX_VALUES = 1 << 24   # output elements times chunks one sum's chunk kernel may hold (two float64 arrays)


def chunk_lengths_within(lengths: Dict[str, tuple], numel: Dict[str, int]) -> Dict[str, tuple]:
    """``lengths`` without the sums whose chunk sums would exceed CHUNK_MAX_VALUES values: those keep the fixed
    tolerance."""
    out = {}
    for name, (nk, split) in (lengths or {}).items():
        c_ = chunk_size(int(nk), int(split))
        if c_ and numel.get(name, 0) * (int(nk) // c_) <= CHUNK_MAX_VALUES:
            out[name] = (nk, split)
    return out


def chunked_sumsq_kernel(k: ir.Kernel, lengths: Dict[str, tuple]) -> Optional[ir.Kernel]:
    """For each ``sum_bound_outputs`` sum in ``lengths`` ({name: (terms, split)}): its partial sums over the
    consecutive chunks of ``chunk_size`` terms (output ``name``, one more axis) and the sums of the squared terms
    of each chunk (``name + "__sq"``), so the bound can follow the true running sum (``sum_bound_chunks``); for a
    ``computed_sum_outputs`` sum also the chunk sums of its terms' error bounds (``name + "__te"``,
    ``term_error_expr``). A sum whose terms index the reduction axis other than as a plain axis (a strided read,
    an Index node) is left out and keeps the fixed tolerance."""
    outs = []
    computed = {o.name for o in computed_sum_outputs(k)}
    for o in bounded_sum_outputs(k):
        if not lengths or o.name not in lengths:
            continue
        nk, split = lengths[o.name]
        c_ = chunk_size(int(nk), int(split))
        if not c_:
            continue
        r, body = o.expr.axis, o.expr.body
        nodes = list(ir.walk(body))
        loads = [n for n in nodes if isinstance(n, ir.Load)]
        if any(isinstance(n, ir.Index) and n.axis == r for n in nodes) or any(
                isinstance(a, ir.Strided) and any(t.axis == r for t in a.terms) for n in loads for a in n.index):
            continue
        b, c = ir.Axis(f"{r.name}__chunk", int(nk) // c_), ir.Axis(f"{r.name}__term", c_)
        at = ir.strided([(b, c_), (c, 1)])
        mapping = {n: ir.Load(n.buffer, tuple(at if a == r else a for a in n.index), 0.0)
                   for n in loads if r in n.index}
        nb = ir.substitute(body, mapping)
        axes = tuple(o.axes) + (b,)
        outs.append(ir.Output(o.name, axes, ir.Reduce("sum", c, nb), o.dtype))
        outs.append(ir.Output(o.name + "__sq", axes, ir.Reduce("sum", c, ir.Binary("mul", nb, nb)), o.dtype))
        if o.name in computed:
            outs.append(ir.Output(o.name + "__te", axes, ir.Reduce("sum", c, term_error_expr(nb)), o.dtype))
    return _sizes_of(ir.Kernel(f"{k.name}.chunks", outs), k) if outs else None


def sum_bound_chunks(cb: np.ndarray, qb: np.ndarray, split: int, chunk: int, n_elements: Optional[int] = None,
                     u: float = 2.0 ** -24) -> np.ndarray:
    """Per element bound on the rounding error of a float32 sum from its chunk sums ``cb`` and chunk sums of
    squared terms ``qb`` (last axis: the chunks in order; ``split`` equal parts each summed in order, then the
    part sums added in order). As ``sum_bound`` (lambda standard deviations of sum_k d_k s_k, variance u^2/3 per
    step), with E sum_k s_k^2 taken chunk by chunk from the TRUE running sum s0 entering each chunk:
    w s0^2 + s0 c (w + 1) + w c^2 / 3 + max(w q / 2 - c^2 / 2, 0) for a chunk of w terms with sum c and squares q
    (only the order inside a chunk is modelled). ``sum_bound``'s whole sum model assumes the K terms come in a
    random order; a GPT weight gradient (terms over tokens) broke it: a correct first call was 1.35x over that
    bound, with the update fused or not."""
    nb = cb.shape[-1]
    lead = cb.shape[:-1]
    w = float(chunk)
    c = cb.reshape(lead + (split, nb // split))
    q = qb.reshape(lead + (split, nb // split))
    s0 = np.cumsum(c, -1) - c
    cc = c * c
    t = np.maximum(w * s0 * s0 + s0 * c * (w + 1.0) + _walk_squares(w, c, q), 0.0)
    tot = t.sum(axis=(-1, -2))
    if split > 1:
        tot = tot + (np.cumsum(c.sum(-1), -1) ** 2).sum(-1)
    ref = cb.sum(-1)
    n = max(1, int(n_elements if n_elements is not None else ref.size))
    lam = math.sqrt(2.0 * math.log(2.0 * n / SUM_FAMILY_ALPHA))
    ulp = np.spacing(np.abs(ref).astype(np.float32)).astype(np.float64)
    return lam * (u / math.sqrt(3.0)) * np.sqrt(tot) + ulp


def _host64(v) -> np.ndarray:
    return to_host_f64(v).numpy() if hasattr(v, "detach") else np.asarray(v, np.float64)


def derived_sum_bound(name: str, ref, sq: Dict, lengths: Dict[str, tuple], computed: bool = False) -> np.ndarray:
    """Per element bound on |float32 sum - float64 sum| of output ``name`` (``ref``: its float64 value; ``sq``: the
    outputs of ``chunked_sumsq_kernel``; ``lengths``: {name: (terms, split)}): ``sum_bound_chunks`` for the
    roundings of the additions, plus, when ``computed``, the sum of the terms' own error bounds
    (``term_error_expr``, chunk sums in ``name + "__te"``). An element whose term bound is not finite, negative or
    NaN (a divisor its error can reach, a log at zero) gets an infinite bound: the fixed tolerance alone judges it."""
    ref = _host64(ref)
    cb, qb = _host64(sq[name]), _host64(sq[name + "__sq"])
    nk, split = lengths[name]
    ok = np.isfinite(ref)[..., None] & np.isfinite(cb) & np.isfinite(qb)
    bound = sum_bound_chunks(np.where(ok, cb, 0.0), np.where(ok, qb, 0.0), int(split),
                             chunk_size(int(nk), int(split)), ref.size)
    if computed:
        te = _host64(sq[name + "__te"])
        with np.errstate(invalid="ignore"):
            bound = bound + np.where(np.isfinite(te) & (te >= 0), te, np.inf).sum(-1)
    return bound


def _outside_sum_bound(own, outs, refs, seen, sq, lengths, computed: bool = False) -> List[OutputCheck]:
    """The outputs of ``own`` with an element farther from the float64 sum than ``sum_bound_chunks`` (``sq``: the
    outputs of ``chunked_sumsq_kernel``). ``computed``: ``own`` are ``computed_sum_outputs``, whose bound adds the
    sum of their terms' error bounds (``name + "__te"``), and which the fixed tolerance judges as well: one not in
    ``sq`` is left to it here."""
    bad = []
    for o in own:
        if sq is None or o.name not in sq:      # not judged by the bound: the fixed tolerance decides
            if not computed and not seen[o.name].ok:
                bad.append(seen[o.name])
            continue
        got, ref = _host64(outs[o.name]), _host64(refs[o.name])
        fin = np.isfinite(ref)
        nk, split = lengths[o.name]
        bound = derived_sum_bound(o.name, ref, sq, lengths, computed)
        what = "rounding bound (its additions and its computed terms' own error)" if computed else "rounding bound"
        err = np.abs(np.where(fin, got - ref, 0.0))
        ratio = err / bound
        i = int(np.argmax(ratio))
        if ratio.reshape(-1)[i] > 1.0:
            c = seen[o.name]
            at = _where(i, ref.shape)
            bad.append(OutputCheck(o.name, float(ratio.reshape(-1)[i]), 1.0,
                                   f"error {err.reshape(-1)[i]:.3g} at element {at} is over the {what} of its "
                                   f"{nk} term sum ({split} chunks), {bound.reshape(-1)[i]:.3g} (relative error "
                                   f"{c.error:.3g}, fixed tolerance {c.tol:.3g})", at))
    return bad


# ---------------------------------------------------------------------------------------------
# The bar of an order free sum (osum) output: its own proven error bound, not the fixed tolerance.
#
# An osum (kernel/ordersum.py, docs/SEMANTICS.md SEM-OSUM-1) puts every float32 term t on the grid
# 2^L of its row, L = emax - 126 - PRECISION_BITS (emax: the largest biased exponent field among the
# row's finite terms, at least 1), adds the grid integers exactly and rounds the total to float32
# once. So for the exact sum S of the float32 terms
#     |osum - S| <= n 2^(L-1) + half an ulp of the result (+ 2^-150 for a subnormal result).
# The check compares with R, the float64 reference: a float64 sum of the same terms in some order,
# off from S by at most gamma_(n-1) sum |t| (gamma_m = m 2^-53 / (1 - m 2^-53), any order), and the
# float64 sum |t| the check reads is itself at most that far below the true one. A body with one
# multiply is rounded to float32 before it is put on the grid: at most 2^-24 |t| more per term (and
# 2^-150 for a subnormal product). Hence the bar, per element:
#     |out - R| <= n 2^(L-1) + ulp32(max(|out|, |R|)) / 2 + 2^-149
#                  + gamma_(n-1) A / (1 - gamma_(n-1)) [+ 2^-24 A + n 2^-150 with a multiply]
# with A the float64 sum |t|. It scales with the row's top term and length, never with the result:
# a row whose terms cancel to 1e-6 is judged by the size of what it added, and a row with a term
# dropped, counted twice or put on a coarser grid is refused. The relative bar of the fixed
# tolerance refused a correct osum of a cancelling layer norm row sum (width 4096: error 3.4e-10,
# relative 3.4e-4 > 6e-5, docs/KERNEL_CHECK.md "Order free sums") while that error is 0.02 of the
# bound above. An osum output is judged by this bar alone, after the rescues: neither the derived
# run nor the magnitude of its terms lifts it.
_U64 = 2.0 ** -53


def osum_bound_outputs(k: ir.Kernel) -> List[ir.Output]:
    """Outputs of k that are exactly one float32 order free sum (``osum``) over one axis whose term
    rounds at most once, in one multiply (``_exact_terms``): judged by ``osum_bounds``."""
    return [o for o in k.outputs if o.dtype == "float32" and isinstance(o.expr, ir.Reduce) and o.expr.op == "osum"
            and _exact_terms(o.expr.body)]


def _has_multiply(body) -> bool:
    return any(isinstance(n, ir.Binary) and n.op == "mul" for n in ir.walk(body))


def osum_bound_kernel(k: ir.Kernel) -> Optional[ir.Kernel]:
    """For each ``osum_bound_outputs`` output ``name``: the row's largest term size (``name +
    "__amax"``, a max of |t|) and its sum of term sizes (``name + "__abs"``), evaluated in float64 by
    the reference. None when k has no such output."""
    outs = []
    for o in osum_bound_outputs(k):
        r = o.expr
        outs.append(ir.Output(o.name + "__amax", o.axes, ir.Reduce("max", r.axis, ir.Unary("abs", r.body)), o.dtype))
        outs.append(ir.Output(o.name + "__abs", o.axes, ir.Reduce("sum", r.axis, ir.Unary("abs", r.body)), o.dtype))
    return _sizes_of(ir.Kernel(f"{k.name}.osumbound", outs), k) if outs else None


def osum_bounds(k: ir.Kernel, env: Dict[str, int], run) -> Optional[Dict[str, np.ndarray]]:
    """{output name: per element bound on |out - float64 reference| without the result's half ulp}
    for the ``osum_bound_outputs`` of k (see the comment above ``osum_bound_outputs`` for the
    derivation). ``run``: a callable that evaluates a kernel on the check's inputs in float64 and
    returns {output name: array}. An element whose largest term is not finite gets an infinite bound
    (its NaN or infinity is judged by ``compare``). None when k has no such output."""
    from .ordersum import PRECISION_BITS
    bk = osum_bound_kernel(k)
    if bk is None:
        return None
    got = run(bk)
    res = {}
    for o in osum_bound_outputs(k):
        size = o.expr.axis.size
        n = size if isinstance(size, int) else env.get(size.name)
        if not n:
            continue
        amax, absum = _host64(got[o.name + "__amax"]), _host64(got[o.name + "__abs"])
        fin = np.isfinite(amax) & np.isfinite(absum)
        with np.errstate(over="ignore", invalid="ignore"):
            a32 = np.where(fin, amax, 0.0).astype(np.float32)
        fin &= np.isfinite(a32)
        _, ex = np.frexp(np.where(fin, a32, 0.0).astype(np.float64))
        normal = np.where(fin, a32, 0.0) >= np.float32(2.0 ** -126)
        emax = np.where(normal, ex.astype(np.int64) + 126, 1)         # the biased exponent field, at least 1
        grid = float(n) * np.ldexp(1.0, (emax - 126 - PRECISION_BITS - 1).astype(np.int64))
        g = (n - 1) * _U64
        g = g / (1.0 - g)
        a = np.where(fin, absum, 0.0)
        b = grid + g * a / (1.0 - g)
        if _has_multiply(o.expr.body):
            b = b + 2.0 ** -24 * a + n * 2.0 ** -150
        res[o.name] = np.where(fin, b, np.inf)
        res[o.name + "__abs"] = np.where(fin, absum, np.nan)      # for the TS212 note (condition number)
    return res


def _outside_osum_bound(own, outs, refs, seen, bounds, notes=None) -> List[OutputCheck]:
    """The outputs of ``own`` (``osum_bound_outputs``) with a finite element farther from the float64
    reference than its ``osum_bounds`` bar plus half an ulp of the result and 2^-149. A NaN, an
    infinity or a shape difference is ``compare``'s (``seen``) verdict, kept as it was. ``notes``: a
    list that gets, for each output within the bar that the fixed tolerance refused, its worst element
    by that tolerance with its error, bar and condition number (the TS212 warning)."""
    bad = []
    for o in own:
        c = seen[o.name]
        if c.detail or o.name not in bounds:
            if not c.ok:
                bad.append(c)
            continue
        got, ref = _host64(outs[o.name]), _host64(refs[o.name])
        fin = np.isfinite(ref) & np.isfinite(got) & (np.abs(ref) <= float(np.finfo(np.float32).max))
        big = np.where(fin, np.maximum(np.abs(got), np.abs(ref)), 0.0).astype(np.float32)
        bound = bounds[o.name] + np.spacing(big).astype(np.float64) / 2.0 + 2.0 ** -149
        err = np.where(fin, np.abs(got - ref), 0.0)
        ratio = err / bound
        i = int(np.argmax(ratio)) if ratio.size else 0
        if ratio.size and ratio.reshape(-1)[i] > 1.0:
            at = _where(i, ref.shape)
            bad.append(OutputCheck(o.name, float(ratio.reshape(-1)[i]), 1.0,
                                   f"error {err.reshape(-1)[i]:.3g} at element {at} is over the proven bound of its "
                                   f"order free sum, {bound.reshape(-1)[i]:.3g} (relative error {c.error:.3g}, "
                                   f"fixed tolerance {c.tol:.3g})", at))
        elif not c.ok and not fin.all():
            # an element the bar does not judge (past float32, or not finite in one of them) that
            # compare refused without a detail keeps that verdict
            bad.append(c)
        elif not c.ok and notes is not None:
            # passed only through the proven bound: the row cancels below its grid (TS212)
            idx = [int(t) for t in re.findall(r"-?\d+", c.at)]
            j = int(np.ravel_multi_index(tuple(idx), ref.shape)) if ref.ndim and len(idx) == ref.ndim else i
            a = bounds.get(o.name + "__abs")
            av = float(a.reshape(-1)[j]) if a is not None else float("nan")
            r = abs(float(ref.reshape(-1)[j]))
            notes.append({"output": o.name, "at": _where(j, ref.shape), "error": float(err.reshape(-1)[j]),
                          "bound": float(bound.reshape(-1)[j]), "relative": c.error, "tol": c.tol,
                          "cond": av / r if r > 0 else float("inf")})
    return bad


_OSUM_WARNED: set = set()


def _warn_osum_cancellation(k: ir.Kernel, notes) -> None:
    """Raise OsumCancellationWarning (TS212) once per kernel for the outputs in ``notes``."""
    key = k.to_text()
    if not notes or key in _OSUM_WARNED:
        return
    _OSUM_WARNED.add(key)
    import warnings
    parts = [f"output {n['output']} row {n['at']}: error {n['error']:.3g} (relative {n['relative']:.3g}, over the "
             f"fixed tolerance {n['tol']:.3g}) is within the osum's proven bound {n['bound']:.3g}; condition number "
             f"sum|t| / |sum| = {n['cond']:.3g}" for n in notes]
    warnings.warn(
        f"[TS212] kernel {k.name!r}: an order free sum cancels below its grid and is returned within its proven "
        f"bound, not to the fixed tolerance: " + "; ".join(parts) + ". The terms are kept to 39 bits below the "
        "row's largest one (docs/SEMANTICS.md SEM-OSUM-1). For the exact sum rounded once, still the same bits "
        "in any order, compile with order_free=\"binned\" (bsum, docs/ORDER_FREE_SUM.md); a plain sum is not "
        "order free and is no more exact.", OsumCancellationWarning, stacklevel=4)


# Backends whose generated float32 arithmetic is what term_error_expr models: IEEE add, sub and mul, division
# and square root rounded to nearest (tl.math.div_rn, tl.math.sqrt_rn), no reassociation. The NumPy and
# Metal backends keep the fixed tolerance and the derived run alone.
ELEMENTWISE_BOUND_BACKENDS = ("triton",)
# float64 evaluation of the bound itself: a few roundings of float64, relative
_BOUND_SLACK = 2.0 ** -40


def _value_operands(e: ir.Expr):
    """The operands of e that are used as numbers (not as a condition)."""
    if isinstance(e, ir.Where):
        return (e.a, e.b)
    if isinstance(e, ir.Binary):
        return () if e.op in ir.COMPARE_OPS or e.op in ir.LOGIC_OPS else (e.a, e.b)
    if isinstance(e, ir.Unary):
        return () if e.op == "not" else (e.x,)
    return ()


def _integer_number(e: ir.Expr) -> bool:
    return isinstance(e, (ir.Index, ir.Dim)) or (
        isinstance(e, ir.Load) and e.buffer.dtype not in ("float32", "float64", "float16", "bfloat16"))


def elementwise_bound_outputs(k: ir.Kernel) -> List[ir.Output]:
    """float32 outputs of k with no reduction whose worst case error ``term_error_expr`` models: every rounding of
    a correct float32 kernel carried through to the output, no independence assumed. An output that uses an index,
    a size or an integer buffer as a number is left out (above 2^24 its conversion to float32 rounds, which the
    model takes as exact)."""
    out = []
    for o in k.outputs:
        if o.dtype != "float32" or any(isinstance(n, ir.Reduce) for n in ir.walk(o.expr)):
            continue
        nodes = list(ir.walk(o.expr))
        if _integer_number(o.expr) or any(_integer_number(a) for n in nodes for a in _value_operands(n)):
            continue
        if term_error_expr(o.expr) is None:
            continue
        out.append(o)
    return out


def elementwise_bound_kernel(k: ir.Kernel) -> Optional[ir.Kernel]:
    """k with each ``elementwise_bound_outputs`` output replaced by its worst case error bound (output
    ``name + "__eb"``), evaluated in float64 by the reference."""
    outs = [ir.Output(o.name + "__eb", o.axes, term_error_expr(o.expr), "float32")
            for o in elementwise_bound_outputs(k)]
    return _sizes_of(ir.Kernel(f"{k.name}.ebound", outs), k) if outs else None


def _outside_elementwise_bound(k: ir.Kernel, outs: Dict, refs: Dict, seen: Dict[str, OutputCheck],
                               bounds: Dict) -> List[OutputCheck]:
    """Outputs of ``elementwise_bound_outputs`` with an element farther from float64 than its worst case error
    bound (``bounds``: the outputs of ``elementwise_bound_kernel``). Elements whose reference or bound is not
    finite are left to the other checks."""
    bad = []
    for o in elementwise_bound_outputs(k):
        if o.name + "__eb" not in bounds:
            continue
        got, ref = _host64(outs[o.name]), _host64(refs[o.name])
        eb = np.broadcast_to(_host64(bounds[o.name + "__eb"]), ref.shape)
        ok = np.isfinite(ref) & np.isfinite(got) & np.isfinite(eb) & (eb >= 0)
        err = np.abs(np.where(ok, got - ref, 0.0))
        lim = np.where(ok, eb * (1.0 + _BOUND_SLACK), np.inf)
        over = err > lim
        if not over.any():
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(over, err / np.maximum(lim, 1e-300), 0.0)
        i = int(np.argmax(ratio))
        c = seen[o.name]
        at = _where(i, ref.shape)
        bad.append(OutputCheck(o.name, float(ratio.reshape(-1)[i]), 1.0,
                               f"error {err.reshape(-1)[i]:.3g} at element {at} is over the worst case error of its "
                               f"float32 arithmetic, {eb.reshape(-1)[i]:.3g} (every rounding carried through; "
                               f"{int(over.sum())} elements over; relative error {c.error:.3g}, fixed tolerance "
                               f"{c.tol:.3g})", at))
    return bad


def _arith_nodes(expr) -> int:
    """Distinct arithmetic nodes (each rounds its result once) in an output's expression."""
    return sum(1 for n in set(ir.walk(expr)) if isinstance(n, (ir.Binary, ir.Unary, ir.Where)))


def elementwise_screen(o: ir.Output) -> float:
    """Relative error up to which a float32 elementwise output needs no derived bound: every node of its
    expression rounds once (u = 2^-24 each) and the result is rounded again, 4 u per node as a margin for
    a fused multiply add and a transcendental's few ulps. Beyond it the output must also be within the
    bound derived for this kernel (``_within_derived``): a tolerance 100x the measured rounding never
    refused a bug of 10x it (docs/KERNEL_CHECK.md)."""
    return 4.0 * 2.0 ** -24 * (1 + _arith_nodes(o.expr))


def _outside_derived(k: ir.Kernel, outs: Dict, refs: Dict, seen: Dict[str, OutputCheck], rounded) -> List[OutputCheck]:
    """Outputs of a float32 kernel that passed the tolerance but are outside the derived bound: only a
    kernel without a reduction is held to it (a sum's error depends on an order the model does not
    know), and only an output whose error is over ``elementwise_screen``."""
    subs = output_kernels(k)
    todo = [o for o in k.outputs if o.dtype == "float32" and not list(subs[o.name].reduces())
            and seen[o.name].error > elementwise_screen(o)]
    if not todo:
        return []
    derived = rounded()
    if derived is None:
        return []
    out = []
    for o in todo:
        if not _within_derived(outs[o.name], refs[o.name], *derived[o.name], dtype=o.dtype):
            c = seen[o.name]
            out.append(OutputCheck(o.name, c.error, c.tol, f"relative error {c.error:.3g} at element {c.at} is within "
                                   f"the tolerance {c.tol:.3g} but outside the bound derived for this kernel "
                                   f"(its rounding model, docs/TOLERANCE.md)", c.at))
    return out


_FLOAT_OUT = ("float64", "float32", "float16", "bfloat16")


def bias_mode() -> str:
    """'on' (default): a biased kernel raises KernelBiasError. 'warn': it warns. 'off': no test."""
    v = os.environ.get("TRUESTAR_VERIFY_BIAS", "on").strip().lower()
    if v in ("0", "off", "false", "no"):
        return "off"
    if v in ("warn", "warning"):
        return "warn"
    return "on"


def error_groupings(k: ir.Kernel, o: ir.Output) -> List[Tuple[int, ...]]:
    """The output dims each rounding of ``o`` is shared along, as sets of dims held fixed.

    Every node of the expression that rounds (an arithmetic op, a reduction, a load of a float64
    buffer into a lower precision kernel) depends on some of the output's axes; output elements that
    agree on those axes read the same rounded value, so their errors may be correlated. The lean
    test treats each such set as a grouping (docs/BIAS.md). Pure constant arithmetic (Const and Dim
    only) is left out: its single rounding is shared by every element and is what the effect floor
    allows for. A non constant node that depends on no output axis (a global sum broadcast to every
    element) gives the empty set: one group, so that output is never called biased."""
    prec = ir.lowest_precision([b.dtype for b in k.inputs] + [x.dtype for x in k.outputs] + rounded_dtypes(k))
    pos = {a: i for i, a in enumerate(o.axes)}
    data: Dict = {}

    def has_data(n) -> bool:
        if n not in data:
            if isinstance(n, (ir.Load, ir.Index, ir.Placeholder)):
                data[n] = True
            else:
                data[n] = any(has_data(c) for c in n.children())
        return data[n]

    out = {tuple(range(len(o.axes)))}
    for n in ir.walk(o.expr):
        if isinstance(n, (ir.Const, ir.Dim, ir.Index, ir.Placeholder)):
            continue
        if isinstance(n, ir.Load):
            if not (n.buffer.dtype == "float64" and prec != "float64"):
                continue    # a load in the kernel's precision (or a widening one) is exact
        elif isinstance(n, ir.Where) or (isinstance(n, ir.Unary) and n.op in ("neg", "abs", "not")):
            continue        # selects or flips a sign: no rounding of its own
        elif not has_data(n):
            continue        # constant arithmetic: covered by the effect floor
        out.add(tuple(sorted(pos[a] for a in ir.free_axes(n) if a in pos)))
    return sorted(out)


def _is_rounded_copy(out, ref, dtype: str, frac: float = 0.0) -> bool:
    """Every element of ``out`` (all but a fraction ``frac``: the float32 math before the rounding can
    cross a midpoint) equals its float64 reference rounded to nearest even in ``dtype``. A rounding
    that truncates or leans differs on about half of the elements."""
    import torch
    o = torch.as_tensor(out).detach().cpu().to(torch.float64)
    r = torch.as_tensor(ref).detach().cpu().to(torch.float64)
    if o.shape != r.shape:
        return False
    rr = r.to(getattr(torch, dtype)).to(torch.float64)
    same = (o == rr) | (torch.isnan(o) & torch.isnan(rr))
    return bool(same.all()) if frac == 0.0 else float((~same).float().mean()) <= frac


def check_lean(k: ir.Kernel, backend: str, outs: Dict, refs: Dict, tol: float, magnitude=None,
               tf32: bool = False, _errors=None) -> list:
    """The lean test (truestar.bias) on every float output of ``k``; raise KernelBiasError (or warn,
    by ``bias_mode``) naming every output whose errors lean. Returns the LeanResults.

    An output that leans is measured once more with each element's denominator raised to the
    magnitude of its sums' terms (``magnitude``, as in check_outputs): rounding in a sum scales with
    what it added, so a sum whose terms cancel (crafted inputs such as the order probe's, or a bias
    gradient behind batch norm) is judged in those units, and only a lean there is refused.

    ``tf32``: the kernel was compiled with allow_tf32. TF32 tensor cores on the GPUs measured here
    truncate float32 operands to 10 bits instead of rounding them, so a TF32 contraction leans
    toward zero by itself (docs/BIAS.md, measured 6.2e-4 on a positive 1024 long matmul). That is
    the precision the caller chose, not a code generator bug: it is reported once per kernel as a
    KernelBiasWarning with code TS966 and the kernel is not refused.

    ``_errors``: {output name: {w, ref, n}} from the size checks of check_outputs (the normalized
    errors of an output whose values are all finite); the lean test then starts from them instead
    of computing them again."""
    mode = bias_mode()
    if mode == "off" or getattr(k, "directed_rounding", False):
        # directed_rounding: the kernel holds a cast the program marked as leaning on purpose (the
        # neighbour search of truestar.train stochastic rounding); its size check above still runs
        return []
    from .. import bias as B
    results, memo = [], []
    for o in k.outputs:
        if o.dtype not in _FLOAT_OUT:
            continue
        pre = (_errors or {}).get(o.name) or {}
        if "w" in pre:
            r = B.lean_from_errors(o.name, pre["w"], pre["ref"], pre["n"], _tol_of(tol, o.name) * B.BIAS_FRACTION,
                                   error_groupings(k, o))
        else:
            r = B.lean_test(o.name, outs[o.name], refs[o.name], _tol_of(tol, o.name) * B.BIAS_FRACTION,
                            _floor_of(k, o.name), error_groupings(k, o))
        if r.biased and magnitude is not None:
            if not memo:
                memo.append(_finite_magnitudes(magnitude()))
            mags = memo[0]
            if mags is not None and o.name in mags:
                r = B.lean_test(o.name, outs[o.name], refs[o.name], _tol_of(tol, o.name) * B.BIAS_FRACTION,
                                _floor_of(k, o.name), error_groupings(k, o),
                                mag=mags.get(LEAN_PREFIX + o.name, mags[o.name]))
                r.note = "measured against the magnitude of its sums' terms"
        if r.biased and o.dtype in ("float16", "bfloat16") and _is_rounded_copy(
                outs[o.name], refs[o.name], o.dtype, 0.0 if isinstance(o.expr, ir.Load) else 1e-3):
            # every element (a pure cast) or all but 0.1% (float32 math before the rounding can cross
            # a midpoint) is the round to nearest even of its float64 reference: the rounding is
            # correct and the lean is the data's (values just under midpoints, such as sums of two
            # bfloat16 numbers scaled by a batch norm's 1 / sqrt(1 + eps)). A truncating rounding
            # differs on about half of the elements and stays refused.
            r.note = ("lean of the data, not the rounding: the output is the round to nearest even of its "
                      "reference (" + r.describe() + ")")
            r.leans = []
        results.append(r)
    log = os.environ.get("TRUESTAR_BIAS_LOG", "").strip()
    if log:
        import json
        with open(log, "a", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps({"kernel": k.name, "backend": backend, "tol": tol, **r.as_dict()}) + "\n")
    bad = [r for r in results if r.biased]
    if bad:
        msg = (f"kernel {k.name!r} on {backend}: errors against the float64 reference are within the "
               f"size tolerance {_tol_text(tol)} but lean one way (TS960): " + "; ".join(r.describe() for r in bad)
               + f".\n{k.to_text()}\nUnbiased round to nearest gives a mean error of zero up to the "
               f"stated noise; a lean adds up over training steps. The result was not used. "
               f"TRUESTAR_VERIFY_BIAS=warn reports it without refusing (docs/BIAS.md).")
        if tf32:
            if k.name not in _tf32_warned:
                _tf32_warned.add(k.name)
                import warnings
                warnings.warn(f"kernel {k.name!r} on {backend} (TS966, TF32): " + "; ".join(r.describe() for r in bad)
                              + ". TF32 operands are truncated to 10 bits on this GPU, so TF32 contractions lean "
                                "toward zero; compile without allow_tf32 where that matters (training). Not "
                                "refused (docs/BIAS.md).", KernelBiasWarning, stacklevel=3)
        elif mode == "warn":
            import warnings
            warnings.warn(msg, KernelBiasWarning, stacklevel=3)
        else:
            raise KernelBiasError(msg)
    return results


_tf32_warned: set = set()


def verify_mode() -> str:
    """'first' (default): check each compiled kernel on its first call per shape signature.
    'all': check every call. 'off': never (debugging only). ``first+project`` is 'first' here: the
    compiled executor adds its projection checks on top (compiler/project.py)."""
    v = os.environ.get("TRUESTAR_VERIFY", "first").strip().lower()
    if v in ("0", "off", "false", "no"):
        return "off"
    if v in ("all", "always", "2"):
        return "all"
    return "first"


_ROOM = threading.local()


def set_gpu_room(fn):
    """Install the rule that says whether a check of so many bytes fits on a GPU beside the program
    running there (``fn(nbytes, device) -> bool``, or None for no rule). The compiler installs its
    ``runtime.gpu_room`` around a call, so a kernel's first launch check follows the same headroom
    as the region and end to end checks. Returns the rule that was installed before."""
    prev = getattr(_ROOM, "fn", None)
    _ROOM.fn = fn
    return prev


def fits_gpu(nbytes: int, device) -> bool:
    """Whether a check of ``nbytes`` fits on the GPU, by the rule ``set_gpu_room`` installed (True with none).

    Args:
        nbytes: the bytes the check needs.
        device: the device.
    """
    fn = getattr(_ROOM, "fn", None)
    return True if fn is None else bool(fn(nbytes, device))


def verify_device() -> str:
    """Where the float64 reference of a GPU kernel runs. 'auto' (default): on the kernel's own
    CUDA device when the check is big enough to gain from it (reference.GPU_MIN_WORK), else the
    NumPy interpreter on the CPU. 'gpu': on the device for every CUDA kernel. 'cpu': always the
    NumPy interpreter, as before 2026-11-24. On the device, an op torch lacks in float64 falls back
    to the CPU for that op only. Either way the math, the tolerances and the schedule are the same."""
    v = os.environ.get("TRUESTAR_VERIFY_DEVICE", "auto").strip().lower()
    if v in ("cpu", "numpy", "host"):
        return "cpu"
    if v in ("gpu", "cuda", "device"):
        return "gpu"
    return "auto"


# ----------------------------------------------------------------------------- Windows commit guard
#
# On Windows the CPU allocator of torch 2.11 (c10.dll) does not always report that the system is out
# of commit memory: for blocks of about 16 to 200 MB its segment commit fails and it writes to the
# segment anyway, so the process dies with an access violation (0xC0000005 at c10.dll+0x8EC04, the
# fault of the 94M Llama step and of the SmolLM2-360M serve warm up on a 16 GB laptop; smaller and
# larger blocks raise RuntimeError as they should). Reproduced with nothing but torch under a job
# object memory limit (tests/test_commit_guard.py). Verification is what allocates such blocks by
# the hundred (float64 copies of weights and activations on the host), so it asks first.

COMMIT_RESERVE_MB = 768     # TRUESTAR_VERIFY_COMMIT_RESERVE_MB: commit left free; above the faulting sizes
COMMIT_MIN_BYTES = 1 << 22  # smaller allocations are not asked about
_job_limit = None           # this process's job object commit limit in bytes (0: none), read once


def commit_available():
    """Bytes this process can still commit on Windows: what the system has left (RAM plus page file)
    and what the job object of the process allows. Elsewhere what a cgroup v2 memory limit leaves
    (a job under a hard cap is killed by the kernel at the cap, 2026-11-30), None without one."""
    global _job_limit
    import sys
    if sys.platform != "win32":
        from ..tolerance import _cgroup_left
        return _cgroup_left()
    import ctypes
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32")
    try:
        class Status(ctypes.Structure):
            _fields_ = [("length", w.DWORD), ("load", w.DWORD)] + [
                (n, ctypes.c_uint64) for n in ("phys", "phys_free", "commit", "commit_free", "virt", "virt_free",
                                               "ext")]
        st = Status()
        st.length = ctypes.sizeof(st)
        if not k.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        free = int(st.commit_free)
        if _job_limit is None:
            class Limits(ctypes.Structure):
                _fields_ = [("t", ctypes.c_int64 * 2), ("flags", w.DWORD), ("ws", ctypes.c_size_t * 2),
                            ("active", w.DWORD), ("affinity", ctypes.c_size_t), ("cls", w.DWORD * 2),
                            ("io", ctypes.c_uint64 * 6), ("process", ctypes.c_size_t), ("job", ctypes.c_size_t),
                            ("peaks", ctypes.c_size_t * 2)]
            lim = Limits()
            k.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD,
                                                    ctypes.c_void_p]
            ok = k.QueryInformationJobObject(None, 9, ctypes.byref(lim), ctypes.sizeof(lim), None)
            _job_limit = int(lim.process) if ok and lim.flags & 0x100 else 0
        if _job_limit:
            class Counters(ctypes.Structure):
                _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), ("sizes", ctypes.c_size_t * 8)]
            c = Counters()
            c.cb = ctypes.sizeof(c)
            k.GetCurrentProcess.restype = w.HANDLE
            k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]
            if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
                free = min(free, max(0, _job_limit - int(c.sizes[6])))      # PagefileUsage: committed bytes
        return free
    except Exception:  # noqa: BLE001 (no answer: no guard)
        return None


def commit_guard(nbytes: int) -> None:
    """Raise VerifyMemoryError ([TS1650]) when a host allocation of ``nbytes`` for a float64 check would
    leave less than the commit reserve (Windows only, see above). The allocator commits up to 1.4 times
    what is asked (measured), counted here as 1.5."""
    if nbytes < COMMIT_MIN_BYTES:
        return
    free = commit_available()
    if free is None:
        return
    import os
    try:
        reserve = int(float(os.environ.get("TRUESTAR_VERIFY_COMMIT_RESERVE_MB", COMMIT_RESERVE_MB)) * 2 ** 20)
    except ValueError:
        reserve = COMMIT_RESERVE_MB * 2 ** 20
    if reserve and free - nbytes * 3 // 2 < reserve:
        from ..tolerance import _MEMORY_HELP, VerifyMemoryError
        raise VerifyMemoryError(
            f"float64 verification stopped before the process runs out of memory it may commit (Windows: RAM "
            f"plus page file; Linux: its cgroup memory limit): "
            f"{free / 2 ** 30:.2f} GB left to commit, {nbytes / 2 ** 30:.2f} GB more needed, reserve "
            f"{reserve / 2 ** 30:.2f} GB (TRUESTAR_VERIFY_COMMIT_RESERVE_MB). Past this point the CPU "
            f"allocator faults instead of raising. A larger page file also helps. {_MEMORY_HELP}", nbytes, free)


def to_host_f64(t):
    """A tensor as float64 on the CPU, for the reference and the comparison. An MPS tensor is copied
    to the CPU first and widened there: on torch 2.14.1 the combined device and dtype copy
    ``t.to("cpu", torch.float64)`` from MPS gave values no float32 can hold (docs/METAL.md). A CUDA
    tensor is also copied in its own dtype and widened on the host: the combined copy widens on the
    GPU first, a float64 temporary twice a float32 tensor's size on the device the check keeps free
    (2026-11-30: an MLP's first call capped at 1.2x eager's steady peak ran out of GPU memory here,
    tests/test_memory_rows.py). Every other device that is not the CPU (an Intel XPU, ROCm through
    its own type, a backend added later) takes the same copy then widen: before a review finding such a
    tensor came back float64 on its own device, so the reference ran there or failed on mixed devices.
    Widening is exact, so the values are the same."""
    import torch
    t = t.detach()
    if t.device.type != "cpu":
        if t.dtype != torch.float64:
            commit_guard(t.numel() * (8 + t.element_size()))
        return t.cpu().to(torch.float64)
    if t.dtype != torch.float64:
        commit_guard(t.numel() * 8)
    return t.to(torch.float64)


def to_device(t, device, dtype=None):
    """``t.to(device, dtype)``, in two steps when MPS is on either side (the cast on the CPU side
    of the copy), never one combined device and dtype copy; see to_host_f64."""
    import torch
    dev = torch.device(device)
    if dev.type != "mps" and t.device.type != "mps":
        return t.to(dev, dtype) if dtype is not None else t.to(dev)
    if dtype is None or t.dtype == dtype:
        return t.to(dev)
    if t.device.type == "mps":
        return t.to(dtype).to(dev) if dev.type == "mps" else t.to(dev).to(dtype)
    return t.to(dtype).to(dev)


# ----------------------------------------------------------------------------- streamed check (G19)

STREAM_PASSES = 3   # the float64 reference is computed this many times, a block at a time
# A stream of more blocks than this (over all outputs and passes) is not run: each block is a few
# milliseconds of fixed cost, and a training step's room (64 MiB or 15% of its peak) cut resnet18's
# weight gradient convolutions into tens of thousands of blocks (169 s of kernel checks in a b32
# AdamW first call, 2026-11-30, PROVISIONAL: one profiled cold process, reports/compile_memory_0.3.md). The whole check then runs in torch on the host (CompiledKernel.check).
STREAM_MAX_BLOCKS = 192


def _out_of_memory(e: BaseException) -> bool:
    import torch
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    acc = getattr(torch, "AcceleratorError", None)
    return (acc is not None and isinstance(e, acc) or isinstance(e, RuntimeError)) and "out of memory" in str(e).lower()


def check_streamed_within_memory(k: ir.Kernel, outs: Dict, inputs: Dict, device, tol, max_elements: int) -> bool:
    """check_streamed, and when the device runs out of memory in it (the block estimate counts the
    block's own arrays, not every index array torch makes beside them) the same stream again at a
    quarter of the block size, while the stream stays within STREAM_MAX_BLOCKS; else False, so the
    caller runs the whole check on the host. A pass is still only check_streamed's pass."""
    n = int(max_elements)
    while n >= 1 << 16:
        try:
            return check_streamed(k, outs, inputs, device, tol, n)
        except Exception as e:  # noqa: BLE001 (only an out of memory is retried; anything else raises)
            if not _out_of_memory(e):
                raise
            import torch
            torch.cuda.empty_cache()
        n //= 4
        if n < 1 << 16 or stream_blocks(k, inputs, n) > STREAM_MAX_BLOCKS:
            return False
    return False


def stream_blocks(k: ir.Kernel, inputs: Dict, max_elements: int) -> int:
    """Blocks a streamed check of ``k`` at ``max_elements`` evaluates: every output's blocks, times
    STREAM_PASSES."""
    from . import reference
    env = reference.bind_sizes(k, {n: tuple(v.shape) for n, v in inputs.items()})
    return STREAM_PASSES * sum(reference.block_count(o, env, max_elements) for o in k.outputs)


def stream_block_elements(k: ir.Kernel, inputs: Dict, device) -> int:
    """The largest reference block (peak elements, a power of two from reference.GPU_CHUNK_ELEMENTS
    down to 2**16) whose streamed check fits beside the program on ``device`` (``fits_gpu``), or 0.
    The working set: the non floating inputs in float64 (floating ones stay in their dtype) and
    about 12 float64 values of the block's peak size (the block's intermediates, the reference
    block, the output block widened, masks, errors)."""
    from . import reference
    fixed = 0
    for v in inputs.values():
        if hasattr(v, "is_floating_point") and not v.is_floating_point():
            fixed += 8 * int(v.numel())
    n = reference.GPU_CHUNK_ELEMENTS
    while n >= 1 << 16:
        if fits_gpu(fixed + 12 * 8 * n, device):
            return n
        n //= 2
    return 0


def check_streamed(k: ir.Kernel, outs: Dict, inputs: Dict, device, tol, max_elements: int,
                   lean: bool = True) -> bool:
    """The size check and the lean test of every output of ``k`` with its float64 reference made a
    block at a time on ``device`` (reference.reference_blocks, floating inputs widened per loaded
    window) and never held whole: one pass gives the rms, the largest reference and the NaN and
    infinity agreement, one the worst relative error, the mean error and the group sums of the
    groupings whose groups span blocks, one the residuals of the groupings each block holds whole.

    True: every output passes both, by the rules of compare_numpy and bias.lean_test (sums added
    block by block, so a floor or a variance can differ in its last bits). False: an output fails
    or the test cannot decide (a NaN or infinity difference, an error over its tolerance, a lean, a
    grouping too large to hold); the caller then runs the whole check, whose magnitude, derived and
    rounding rules decide. A pass here is never a looser verdict than the whole check's."""
    import torch
    from . import reference
    from .. import bias as B
    env = reference.bind_sizes(k, {n: tuple(v.shape) for n, v in inputs.items()})
    ev = reference.device_inputs(inputs, device, lazy=True)
    do_lean = lean and bias_mode() != "off" and not getattr(k, "directed_rounding", False)
    for o in k.outputs:
        out = outs[o.name]
        tol_o, floor_o = _tol_of(tol, o.name), _floor_of(k, o.name)

        def blocks():
            for sl, r in reference.reference_blocks(o, ev, env, device, max_elements, lazy=True):
                ob = out if sl is None else out[sl]
                yield sl, ob.detach().to(device, torch.float64), r
        shape = tuple(out.shape)
        if shape != tuple(reference.size_of(a.size, env) for a in o.axes):
            return False
        nd = len(shape)
        # pass 1: NaN and infinity agreement, the rms and largest |ref| of each test
        cnt = n_l = 0
        sumsq = sumsq_l = big = big_l = 0.0
        for _, ob, r in blocks():
            if bool((ob.isnan() != r.isnan()).any()):
                return False
            inf_r = r.isinf()
            if bool((ob.isinf() != inf_r).any()) or bool((ob[inf_r] != r[inf_r]).any()):
                return False
            a = r[~(r.isnan() | inf_r)].abs()
            if a.numel():
                cnt += a.numel()
                sumsq += float((a * a).sum())
                big = max(big, float(a.max()))
            fin = torch.isfinite(r) & torch.isfinite(ob)
            al = torch.abs(torch.where(fin, r, 0.0))
            n_l += int(fin.sum())
            sumsq_l += float((al * al).sum())
            big_l = max(big_l, float(al.max())) if al.numel() else big_l
        if not cnt:
            continue
        low = max(min(floor_o * math.sqrt(sumsq / cnt), big), SCALE_FLOOR)
        lean_o = do_lean and o.dtype in _FLOAT_OUT and n_l >= 2 and nd > 0
        if lean_o:
            lo_den = max(min(floor_o * math.sqrt(sumsq_l / n_l), big_l), B.DEN_FLOOR)
            gl = sorted({tuple(sorted(set(int(d) for d in g))) for g in error_groupings(k, o)} | {tuple(range(nd))})
            lead = set()
            whole_block = True

        def vm(ob, r):
            fin = torch.isfinite(r) & torch.isfinite(ob)
            den = torch.clamp(torch.abs(torch.where(fin, r, 0.0)), min=lo_den)
            w = torch.where(fin, ob - r, 0.0) / den
            return torch.stack([w, w * torch.sign(r.nan_to_num(0.0, 0.0, 0.0))]), fin.to(torch.float64)
        # pass 2: the worst relative error; the lean test's mean and spanning group sums
        worst = 0.0
        tot = torch.zeros(2, dtype=torch.float64, device=device)
        acc = {}
        for sl, ob, r in blocks():
            fin = ~(r.isnan() | r.isinf())
            r0 = torch.where(fin, r, torch.zeros_like(r))
            e = torch.where(fin, ob - r0, torch.zeros_like(r)).abs() / torch.clamp(r0.abs(), min=low)
            worst = max(worst, float(e.max()))
            if worst > tol_o:
                return False
            if not lean_o:
                continue
            if sl is not None and whole_block:
                whole_block = False
                lead = set(range(len(sl)))
            v, m = vm(ob, r)
            tot += v.reshape(2, -1).sum(dim=1)
            for dims in gl:
                if not dims or lead <= set(dims):
                    continue        # one group, or groups each block holds whole: pass 3
                others = tuple(d for d in range(nd) if d not in dims)
                S = v.sum(dim=tuple(d + 1 for d in others), keepdim=True)
                ng = m.sum(dim=others, keepdim=True)
                if dims not in acc:
                    size = 1
                    for d in dims:
                        size *= shape[d]
                    if 2 * size > (1 << 25):
                        return False                # a grouping too large to hold: the whole check
                    gshape = tuple(shape[d] if d in dims else 1 for d in range(nd))
                    acc[dims] = [torch.zeros((2,) + gshape, dtype=torch.float64, device=device),
                                 torch.zeros(gshape, dtype=torch.float64, device=device)]
                idx = tuple((sl[d] if (sl is not None and d < len(sl)) else slice(None)) if d in dims
                            else slice(None) for d in range(nd))
                acc[dims][0][(slice(None),) + idx] += S
                acc[dims][1][idx] += ng
        if not lean_o:
            continue
        b = tot / n_l
        part = {}

        def add(dims, S, ng):
            S, ng = S.reshape(2, -1), ng.reshape(-1)
            keep = ng > 0
            S, ng = S[:, keep], ng[keep]
            resid = S - b.reshape(2, 1) * ng.reshape(1, -1)
            g, rss = part.get(dims, (0, 0.0))
            part[dims] = (g + int(keep.sum()), rss + (resid * resid).sum(dim=1))
        for dims, (S, ng) in acc.items():
            add(dims, S, ng)
        within = [g for g in gl if g and g not in acc]
        if within:          # pass 3
            for _, ob, r in blocks():
                v, m = vm(ob, r)
                for dims in within:
                    others = tuple(d for d in range(nd) if d not in dims)
                    add(dims, v.sum(dim=tuple(d + 1 for d in others)) if others else v,
                        m.sum(dim=others) if others else m)
        floor_eff = tol_o * B.BIAS_FRACTION
        for k2 in range(2):
            if abs(float(b[k2])) <= floor_eff:
                continue
            for dims in gl:
                G, rss = part.get(dims, (1, None))
                p = 1.0 if G < 2 else B._t_stats(b, rss, G, n_l)[k2][1]
                if p >= B.ALPHA:
                    break           # the deciding grouping (largest p) does not fire
            else:
                return False        # every grouping significant and the effect over the floor: a lean
    return True
