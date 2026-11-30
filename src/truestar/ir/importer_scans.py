"""Running extremes, log cumulative sums, histograms, max unpooling and eval mode rrelu (cover4, 2026-11-28).

The last elementwise and reduction gaps of the 217 common torch functions
(``truestar.testing_functions``). Each is lowered onto existing IR ops, so the float64 reference,
the reverse, forward and batching rules and the kernels are those of the existing ops. Written from
the documented meaning of each op and checked against PyTorch on the edge values:

* ``cummax``, ``cummin``: a scan in log2(n) steps. Two prefixes combine as "the later one wins when
  it is NaN or at least (at most) the earlier one", which is associative, so the result is the
  sequential one: among equal values the later index (signed zeros compare equal, so the later
  zero's sign is kept), and from the first NaN on NaN with the index of the latest NaN.
* ``logcumsumexp``: the same scan of ``logaddexp(a, b) = hi + log1p(exp(lo - hi))`` (``hi`` the
  larger, picked with a ``where`` so a tie gives each side half the gradient; two equal infinities
  give themselves).
* ``histc``: the bin of ``x`` is ``floor((x - min) * bins / (max - min))`` in the input's dtype and
  the top edge belongs to the last bin; values outside ``[min, max]`` and NaN are not counted. This
  is the bin torch gives on both sides of every edge in float32 and float64 (measured; dividing
  first gives other bins). ``min == max`` takes the data's range, widened by one on each side when
  that is a single value, and a range that is not finite stops the program (``require``), as torch
  raises. The counts carry no gradient (torch has no derivative for histc).
* ``max_unpool2d``: the values written to their flat indices in a zero image, each index checked
  at run time to be inside the output (torch raises), the last write winning on a repeat.
* ``rrelu`` in eval mode: ``leaky_relu`` with the slope ``(lower + upper) / 2``. In training mode it
  draws a slope per element and is refused.
"""

from __future__ import annotations

import math

import torch

from .core import Value
from .importer import aten
from .importer_current import _checked_index, _static, _writes
from .importer_extra import _f, _log1p, _op, _reshape, _t, _unsupported


def _scan(c, parts, d: int, n: int, combine):
    """Inclusive scan of the tuple of values ``parts`` along d (size n) in ceil(log2 n) steps:
    element i combines with element i - step for step = 1, 2, 4, ...; ``combine(earlier, later)``."""
    step = 1
    while step < n:
        head = [_op(c, "slice", v, dim=d, start=0, end=step, step=1) for v in parts]
        early = [_op(c, "slice", v, dim=d, start=0, end=n - step, step=1) for v in parts]
        late = [_op(c, "slice", v, dim=d, start=step, end=n, step=1) for v in parts]
        both = combine(early, late)
        parts = [_op(c, "cat", h, b, dim=d) for h, b in zip(head, both)]
        step *= 2
    return parts


def _positions(c, x: Value, d: int, n: int) -> Value:
    view = [1] * x.type.rank
    view[d] = n
    pos = _reshape(c, _t(c, "scan_positions", torch.arange(n, dtype=torch.int64), torch.int64), view)
    return _op(c, "expand", pos, shape=list(x.type.shape))


def _running_extreme(kind: str):
    cmp = "ge" if kind == "max" else "le"

    def handler(c, a):
        x = c.tensor(a["self"])
        if x.type.rank == 0:
            return x, _op(c, "full_like", x, value=0, dtype=torch.int64)
        d = a["dim"] % x.type.rank
        n = _static(c, x, d, f"cum{kind}")
        if n == 0:
            return x, _op(c, "full_like", x, value=0, dtype=torch.int64)

        def combine(early, late):
            (av, ai), (bv, bi) = early, late
            take = _op(c, cmp, bv, av)
            if bv.type.dtype.is_floating_point:
                take = _op(c, "logical_or", take, _op(c, "ne", bv, bv))
            return [_op(c, "where", take, bv, av), _op(c, "where", take, bi, ai)]

        v, i = _scan(c, [x, _positions(c, x, d, n)], d, n, combine)
        return v, i
    return handler


aten("aten.cummax.default")(_running_extreme("max"))
aten("aten.cummin.default")(_running_extreme("min"))


def logaddexp_value(c, a: Value, b: Value) -> Value:
    """log(exp(a) + exp(b)) without overflow (module docstring)."""
    first = _op(c, "ge", a, b)
    hi = _op(c, "where", first, a, b)
    lo = _op(c, "where", first, b, a)
    both_inf = _op(c, "logical_and", _op(c, "eq", lo, hi), _op(c, "eq", _op(c, "abs", hi), _f(c, math.inf, hi)))
    gap = _op(c, "where", both_inf, _f(c, 0.0, hi), _op(c, "sub", lo, hi))      # <= 0, or NaN
    return _op(c, "add", hi, _log1p(c, _op(c, "exp", gap)))


@aten("aten.logcumsumexp.default")
def _logcumsumexp(c, a):
    x = c.tensor(a["self"])
    if not x.type.dtype.is_floating_point:
        _unsupported(c, f"logcumsumexp of a {x.type.dtype} tensor")
    if x.type.rank == 0:
        return x
    d = a["dim"] % x.type.rank
    n = _static(c, x, d, "logcumsumexp")
    if n == 0:
        return x
    return _scan(c, [x], d, n, lambda e, l: [logaddexp_value(c, e[0], l[0])])[0]


@aten("aten.histc.default")
def _histc(c, a):
    from .require import OP as REQUIRE

    x = c.tensor(a["self"])
    if not x.type.dtype.is_floating_point:
        _unsupported(c, f"histc of a {x.type.dtype} tensor (torch takes floats only)")
    bins, lo, hi = int(a.get("bins", 100)), float(a.get("min", 0)), float(a.get("max", 0))
    if bins <= 0:
        _unsupported(c, f"histc with {bins} bins")
    if lo > hi:
        _unsupported(c, f"histc with min {lo} above max {hi} (torch raises)")
    if not (math.isfinite(lo) and math.isfinite(hi)):
        _unsupported(c, f"histc over the range [{lo}, {hi}], which is not finite (torch raises)")
    n = 1
    for k in range(x.type.rank):
        n *= _static(c, x, k, "histc")
    flat = _reshape(c, x, [n])
    if lo == hi:        # the data's range; one value is widened by one on each side
        if n == 0:
            lo, hi = lo - 1.0, hi + 1.0
            left, right = _f(c, lo, x), _f(c, hi, x)
        else:
            dmin = _op(c, "amin", flat, dims=[0], keepdim=False)
            dmax = _op(c, "amax", flat, dims=[0], keepdim=False)
            ok = _op(c, "logical_and", *[_op(c, "lt", _op(c, "abs", v), _f(c, math.inf, v)) for v in (dmin, dmax)])
            ok = _op(c, REQUIRE, ok, message="torch.histc: the range of the input is not finite")
            one = _op(c, "where", _op(c, "logical_and", ok, _op(c, "eq", dmin, dmax)), _f(c, 1.0, x), _f(c, 0.0, x))
            left, right = _op(c, "sub", dmin, one), _op(c, "add", dmax, one)
    else:
        left, right = _f(c, lo, x), _f(c, hi, x)
    width = _op(c, "sub", right, left)
    if n == 0:
        return _op(c, "frozen", _t(c, "histc_empty", torch.zeros(bins, dtype=torch.float64), x.type.dtype))
    pos = _op(c, "div", _op(c, "mul", _op(c, "sub", flat, left), _f(c, float(bins), x)), width)
    inside = _op(c, "logical_and", _op(c, "ge", flat, left), _op(c, "le", flat, right))
    # pos is in [0, bins] inside the range (truncation is the floor there); bins itself is the top edge
    safe = _op(c, "where", inside, pos, _f(c, 0.0, x))
    bi = _op(c, "cast", safe, dtype=torch.int64)
    b = _op(c, "minimum", bi, c.const(bins - 1, bi))
    slots = _t(c, "histc_bins", torch.arange(bins, dtype=torch.int64), torch.int64)
    hit = _op(c, "logical_and", _op(c, "eq", _reshape(c, b, [n, 1]), slots), _reshape(c, inside, [n, 1]))
    counts = _op(c, "sum", _op(c, "cast", hit, dtype=x.type.dtype), dims=[0], keepdim=False)
    return _op(c, "frozen", counts)


@aten("aten.max_unpool2d.default")
def _max_unpool2d(c, a):
    x, idx = c.tensor(a["self"]), c.tensor(a["indices"])
    size = [int(s) for s in c.val(a["output_size"])]
    if x.type.rank not in (3, 4) or idx.type.shape != x.type.shape or len(size) != 2:
        _unsupported(c, f"max_unpool2d of {x.type} at indices {idx.type} to {size}")
    lead = list(x.type.shape[:-2])
    h, w = _static(c, x, x.type.rank - 2, "max_unpool2d"), _static(c, x, x.type.rank - 1, "max_unpool2d")
    m, n = h * w, size[0] * size[1]
    src = _reshape(c, x, lead + [m])
    index = _reshape(c, idx, lead + [m])
    zeros = _op(c, "full", shape=lead + [n], value=0.0, dtype=x.type.dtype)
    if m == 0 or n == 0:
        return _reshape(c, zeros, lead + size)
    d = len(lead)
    index = _checked_index(c, zeros, index, d)
    _, _, _, hit, written, _, _, _ = _writes(c, zeros, index, src, d)
    return _reshape(c, _op(c, "where", hit, written, zeros), lead + size)


@aten("aten.rrelu.default", "aten.rrelu_.default")
def _rrelu(c, a):
    x = c.tensor(a["self"])
    if a.get("training", False):
        _unsupported(c, "rrelu in training mode draws a random slope per element; in eval mode it is lowered")
    slope = (float(a.get("lower", 1.0 / 8)) + float(a.get("upper", 1.0 / 3))) / 2
    return _op(c, "where", _op(c, "gt", x, _f(c, 0.0, x)), x, _op(c, "mul", x, _f(c, slope, x)))


def max_pool2d_indices(c, x: Value, out: Value, kernel, stride, padding, dilation) -> Value:
    """The indices output of max_pool2d: for each window the flat ``h * W + w`` input position of
    its first largest element, or of its last NaN (torch's rule, measured), padding never chosen; a
    window of -inf only names its first element inside the input. Built from a constant table of
    every window's positions (fixed H and W), so it is exact and costs one gather of the windows."""
    if x.type.rank not in (3, 4):
        _unsupported(c, f"the indices of max_pool2d of {x.type}")
    r = x.type.rank
    H, W = _static(c, x, r - 2, "max_pool2d indices"), _static(c, x, r - 1, "max_pool2d indices")
    oh, ow = out.type.shape[-2], out.type.shape[-1]
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = [list(v) * 2 if len(v) == 1 else list(v)
                                              for v in (kernel, stride or kernel, padding, dilation)]
    i = torch.arange(oh).reshape(oh, 1, 1, 1) * sh - ph + torch.arange(kh).reshape(1, 1, kh, 1) * dh
    j = torch.arange(ow).reshape(1, ow, 1, 1) * sw - pw + torch.arange(kw).reshape(1, 1, 1, kw) * dw
    i, j = torch.broadcast_tensors(i, j)
    valid = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    K = kh * kw
    pos = torch.where(valid, i * W + j, torch.full_like(i, H * W)).reshape(oh * ow * K)
    lead = list(x.type.shape[:-2])
    flat = _reshape(c, x, lead + [H * W])
    pad = _op(c, "full", shape=lead + [1], value=-math.inf, dtype=x.type.dtype)
    table = _t(c, "pool_positions", pos, torch.int64)
    win = _reshape(c, _op(c, "index_select", _op(c, "cat", flat, pad, dim=len(lead)), table, dim=len(lead)),
                   lead + [oh, ow, K])
    inb = _t(c, "pool_valid", valid.reshape(oh, ow, K), torch.bool)
    k = _t(c, "pool_k", torch.arange(K, dtype=torch.int64), torch.int64)
    big = c.const(K, k)
    top = _op(c, "amax", win, dims=[len(lead) + 2], keepdim=True)
    first = _op(c, "amin", _op(c, "where", _op(c, "logical_and", _op(c, "eq", win, top), inb), k, big),
                dims=[len(lead) + 2], keepdim=True)
    isnan = _op(c, "ne", win, win)
    last_nan = _op(c, "amax", _op(c, "where", isnan, k, c.const(-1, k)), dims=[len(lead) + 2], keepdim=True)
    pick = _op(c, "where", _op(c, "ge", last_nan, c.const(0, k)), last_nan, first)
    where_in = _t(c, "pool_flat", torch.where(valid, i * W + j, torch.zeros_like(i)).reshape(oh, ow, K), torch.int64)
    full = _op(c, "expand", _reshape(c, where_in, [1] * len(lead) + [oh, ow, K]), shape=lead + [oh, ow, K])
    return _reshape(c, _op(c, "gather", full, pick, dim=len(lead) + 2), lead + [oh, ow])
