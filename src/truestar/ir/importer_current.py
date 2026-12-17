"""ATen ops of the 2025 to 2026 model families (coverage refresh, 2026-11-24, docs/MODEL_COVERAGE.md).

Measured first: the op coverage sweep on transformers 5.24 (``scripts/op_coverage.py``) listed the
ATen ops the new families and the new transformers masking code produce that the importer did not
take. Each one here is lowered onto existing IR ops, so it gets the float64 reference, the reverse,
forward and batching rules and the compiler's kernels of those ops with no new rule. Each lowering
is written from the op's documented meaning, not from PyTorch's source:

* ``diff``: the input with ``prepend`` and ``append`` joined along the dim, then ``x[1:] - x[:-1]``
  ``n`` times (``ne`` for booleans, as torch). transformers 5 calls it on the position ids of every
  decoder to find packed sequences, so without it no current decoder imports.
* ``square``: ``x * x``. ``floor``: truncation through int64, minus one where that is above ``x``,
  below 2^52 (above it every float is an integer; inf and nan pass through); ``frozen``, so its
  gradient is 0 as torch's. Ministral 3 floors the positions of its Llama 4 style query scale.
* ``bitwise_not``: ``logical_not`` on booleans, ``-x - 1`` on integers.
* ``meshgrid`` and ``tile``: reshapes and expands (no arithmetic).
* ``bucketize``: the count of boundaries below each value (``right=True``: at or below), an integer.
* ``erfinv`` of a value computed from constants only (Gemma 3n's Gaussian top k cut, ``Normal(0,
  1).icdf(0.95)`` evaluated in the forward): the constant subgraph is run by the float64 reference
  interpreter at import and ``torch.special.erfinv`` is applied to the result in float64. Of a value
  that depends on an input it is refused (TS860): no composite of the IR's ops keeps the float64
  bar in the tails, where ``erf`` is flat.
* ``std`` and ``var`` (``unbiased`` or ``correction``): ``sum((x - mean)^2) / (N - correction)``, the
  square root for ``std``; ``multiply`` is ``mul``; ``detach_`` is the identity (no gradient flows
  into a constant); ``_is_all_true`` (torch.distributions' argument validation) is ``all``.
* ``_assert_async`` (torch 2.15 exports that validation as a run time assertion): checked at import
  when its condition is computed from constants, refused (TS860) when it depends on an input.
* String convolution padding (``"valid"``, ``"same"``): resolved to explicit padding, with an
  explicit pad op first when ``"same"`` needs one more element on the right.

An op or setting that cannot be lowered exactly raises with the reason; nothing is approximated.
"""

from __future__ import annotations

import math
from decimal import Context, Decimal

import torch

from .core import Value, norm_dim
from .importer import aten
from .importer_extra import _f, _op, _reshape, _t, _unsupported


def _join(c, x: Value, a, d: int) -> Value:
    parts = []
    for key in ("prepend", "append"):
        v = a.get(key)
        if v is not None:
            v = c.tensor(v)
            if v.type.rank != x.type.rank:
                _unsupported(c, f"diff {key} of rank {v.type.rank} for an input of rank {x.type.rank}")
            parts.append((key, v))
    pre = [v for k, v in parts if k == "prepend"]
    post = [v for k, v in parts if k == "append"]
    return x if not parts else _op(c, "cat", *(pre + [x] + post), dim=d)


@aten("aten.diff.default")
def _diff(c, a):
    x = c.tensor(a["self"])
    d = a.get("dim", -1) % x.type.rank
    x = _join(c, x, a, d)
    for _ in range(int(a.get("n", 1))):
        n = x.type.shape[d]
        if isinstance(n, int):
            hi = _op(c, "slice", x, dim=d, start=1, end=None, step=1)
            lo = _op(c, "slice", x, dim=d, start=0, end=n - 1, step=1)
        else:
            # a symbolic length (the position ids of a decoder exported with a symbolic T): the
            # IR slice op takes no symbolic end, so both halves are reads of n - 1 entries by index
            at = _op(c, "arange", start=0, end=norm_dim(n - 1), step=1, dtype=torch.int64)
            lo = _op(c, "index_select", x, at, dim=d)
            hi = _op(c, "index_select", x, _op(c, "add", at, c.const(1, at)), dim=d)
        x = _op(c, "ne", hi, lo) if x.type.dtype == torch.bool else _op(c, "sub", hi, lo)
    return x


@aten("aten.broadcast_to.default")
def _broadcast_to(c, a):
    """``broadcast_to`` is ``expand`` (WavLM's relative position bias calls it; hf_top_coverage)."""
    return _op(c, "expand", c.tensor(a["self"]), shape=c.dims(a["size"]))


@aten("aten.square.default")
def _square(c, a):
    x = c.tensor(a["self"])
    return _op(c, "mul", x, x)


@aten("aten.floor.default")
def _floor(c, a):
    return floor_value(c, c.tensor(a["self"]))


def floor_value(c, x):
    """floor of an IR value (see the module docstring)."""
    if not x.type.dtype.is_floating_point:
        return x
    # truncate through int64 (exact below 2^52, where a float can have a fraction), one less where
    # that is above x; from 2^52 on every float is an integer (inf and nan too) and stays as it is
    t = _op(c, "cast", _op(c, "cast", x, dtype=torch.int64), dtype=x.type.dtype)
    down = _op(c, "sub", t, _op(c, "cast", _op(c, "gt", t, x), dtype=x.type.dtype))
    # x itself from 2^52 on, and at zero (the int64 path would turn -0.0 into +0.0)
    small = _op(c, "logical_and", _op(c, "lt", _op(c, "abs", x), _f(c, 2.0 ** 52, x)), _op(c, "ne", x, _f(c, 0.0, x)))
    return _op(c, "frozen", _op(c, "where", small, down, x))     # derivative 0, as torch's


@aten("aten.bitwise_not.default")
def _bitwise_not(c, a):
    x = c.tensor(a["self"])
    if x.type.dtype == torch.bool:
        return _op(c, "logical_not", x)
    if x.type.dtype.is_floating_point:
        _unsupported(c, "bitwise_not of a float tensor")
    return _op(c, "sub", _op(c, "neg", x), c.const(1, x))


@aten("aten.meshgrid.default", "aten.meshgrid.indexing")
def _meshgrid(c, a):
    ts = [c.tensor(t) for t in a["tensors"]]
    if any(t.type.rank > 1 for t in ts):
        _unsupported(c, "meshgrid of tensors of rank above 1")
    ts = [_reshape(c, t, [1]) if t.type.rank == 0 else t for t in ts]
    sizes = [t.type.shape[0] for t in ts]
    xy = a.get("indexing", "ij") == "xy" and len(ts) >= 2
    order = list(range(len(ts)))
    if xy:   # the first two inputs swap places in the output shape
        order[0], order[1] = 1, 0
    shape = [sizes[i] for i in order]
    outs = []
    for i, t in enumerate(ts):
        axis = order.index(i)
        view = [1] * len(ts)
        view[axis] = sizes[i]
        outs.append(_op(c, "expand", _reshape(c, t, view), shape=shape))
    return tuple(outs)


@aten("aten.tile.default")
def _tile(c, a):
    x = c.tensor(a["self"])
    reps = [int(r) for r in a["dims"]]
    rank = max(len(reps), x.type.rank)
    reps = [1] * (rank - len(reps)) + reps
    if x.type.rank < rank:
        x = _reshape(c, x, [1] * (rank - x.type.rank) + list(x.type.shape))
    for d, r in enumerate(reps):
        if r == 1:
            continue
        shape = list(x.type.shape)
        lead = shape[:d] + [1] + shape[d:]
        x = _op(c, "expand", _reshape(c, x, lead), shape=shape[:d] + [r] + shape[d:])
        x = _reshape(c, x, shape[:d] + [r * shape[d]] + shape[d + 1:])
    return x


@aten("aten.bucketize.Tensor")
def _bucketize(c, a):
    x, b = c.tensor(a["self"]), c.tensor(a["boundaries"])
    if b.type.rank != 1:
        _unsupported(c, "bucketize with boundaries of rank other than 1")
    out = torch.int32 if a.get("out_int32") else torch.int64
    xs = _reshape(c, x, list(x.type.shape) + [1])
    bs = _reshape(c, b, [1] * x.type.rank + [b.type.shape[0]])
    below = _op(c, "ge" if a.get("right") else "gt", xs, bs)      # boundary below (or at) the value
    n = _op(c, "sum", _op(c, "cast", below, dtype=torch.int64), dims=[x.type.rank], keepdim=False)
    return n if out == torch.int64 else _op(c, "cast", n, dtype=out)


def constant_value(c, x: Value):
    """The float64 value of ``x`` when it depends on params and constants only (no program input),
    computed by the reference interpreter over the nodes emitted so far; else None."""
    from .core import Program
    from .reference import run

    if x.kind == "param":
        return c.param_data[x.name]
    producer = {id(n.output): n for n in c.nodes}
    need, seen, stack = [], set(), [x]
    while stack:
        v = stack.pop()
        if v is None or id(v) in seen:
            continue
        seen.add(id(v))
        if v.kind == "param":
            continue
        n = producer.get(id(v))
        if n is None or v.kind == "input" or n.extra_outputs:
            return None
        need.append(n)
        stack.extend(n.inputs)
    if any(not isinstance(d, int) for d in x.type.shape):
        return None
    order = [n for n in c.nodes if any(n is m for m in need)]
    used = {i.name for n in order for i in n.inputs if i is not None and i.kind == "param"}
    params = [p for p in c.params if p.name in used]
    prog = Program("constant", [], params, {k: c.param_data[k] for k in used}, order, [x])
    out = run(prog)
    return out[0] if isinstance(out, (list, tuple)) else out


@aten("aten.erfinv.default", "aten.special_erfinv.default")
def _erfinv(c, a):
    x = c.tensor(a["self"])
    if not x.type.dtype.is_floating_point:
        _unsupported(c, "erfinv of an integer tensor")
    data = constant_value(c, x)
    if data is None:
        _unsupported(c, "erfinv of a value that depends on an input (only a value computed from constants is "
                        "supported: it is folded at import in float64)")
    flat = data.to(torch.float64).reshape(-1).tolist()
    folded = torch.tensor([erfinv64(v) for v in flat], dtype=torch.float64).reshape(data.shape)
    return _t(c, "erfinv", folded, x.type.dtype)


_ERFINV_DIGITS = 110


def _pi_decimal(ctx: Context) -> Decimal:
    """pi by Machin's formula, 16 atan(1/5) - 4 atan(1/239), each atan by its series, in ``ctx``."""
    def atan_inv(n: int) -> Decimal:
        x = ctx.divide(Decimal(1), Decimal(n))
        x2, term, total, k = ctx.multiply(x, x), x, x, 1
        eps = Decimal(10) ** -(ctx.prec + 2)
        while abs(term) > eps:
            term = ctx.minus(ctx.multiply(term, x2))
            k += 2
            total = ctx.add(total, ctx.divide(term, Decimal(k)))
        return total
    return ctx.subtract(ctx.multiply(Decimal(16), atan_inv(5)), ctx.multiply(Decimal(4), atan_inv(239)))


def _erf_decimal(x: Decimal, ctx: Context, two_over_sqrt_pi: Decimal) -> Decimal:
    """erf(x) by its Maclaurin series, sum (-1)^n x^(2n+1) / (n! (2n+1)), in ``ctx`` (whose precision
    covers the series' largest term, about exp(x^2), for |x| up to 6)."""
    x2 = ctx.multiply(x, x)
    power, total, n = x, x, 0
    eps = Decimal(10) ** -(ctx.prec + 2)
    while True:
        n += 1
        power = ctx.divide(ctx.minus(ctx.multiply(power, x2)), Decimal(n))
        term = ctx.divide(power, Decimal(2 * n + 1))
        total = ctx.add(total, term)
        if abs(term) < eps and n > 2:
            break
    return ctx.multiply(two_over_sqrt_pi, total)


def erfinv64(y: float) -> float:
    """erfinv of a float64 ``y``, the same double on every machine: Newton's method on erf in decimal
    arithmetic at _ERFINV_DIGITS digits (the decimal module is correctly rounded on every platform),
    started from torch's float64 erfinv, then one correctly rounded conversion to float64. torch's own
    float64 erfinv goes through the C library and gave other last bits on x86_64 and arm64
    (1.1630870719457722 and 1.163087071945772 for erfinv(0.9), Gemma 3n's cut), so a program that
    folds it had other kernel constants on another CPU. +-1 give +-inf, |y| > 1 and NaN give NaN,
    and a zero keeps its sign."""
    y = float(y)
    if y != y or abs(y) > 1.0:
        return math.nan
    if abs(y) == 1.0:
        return math.copysign(math.inf, y)
    if y == 0.0:
        return y
    ctx = Context(prec=_ERFINV_DIGITS)
    two_over_sqrt_pi = ctx.divide(Decimal(2), _pi_decimal(ctx).sqrt(ctx))
    yd = Decimal(y)
    x = Decimal(float(torch.special.erfinv(torch.tensor(y, dtype=torch.float64))))
    for _ in range(64):
        step = ctx.divide(ctx.subtract(_erf_decimal(x, ctx, two_over_sqrt_pi), yd),
                          ctx.multiply(two_over_sqrt_pi, ctx.exp(ctx.minus(ctx.multiply(x, x)))))
        x = ctx.subtract(x, step)
        if step == 0 or abs(step) <= abs(x).scaleb(-(_ERFINV_DIGITS - 10)):
            break
    return float(x)


def _var(c, a, root: bool):
    x = c.tensor(a["self"])
    dim = a.get("dim")
    dims = list(range(x.type.rank)) if dim is None else ([dim] if isinstance(dim, int) else list(dim))
    dims = [d % x.type.rank for d in dims]
    if "correction" in a and a["correction"] is not None:
        corr = float(a["correction"])
    elif "unbiased" in a:
        corr = 1.0 if a["unbiased"] in (None, True) else 0.0
    else:
        corr = 1.0
    sizes = [x.type.shape[d] for d in dims]
    if not all(isinstance(s_, int) for s_ in sizes):
        _unsupported(c, "std or var over a symbolic dim", "TS861")
    n = math.prod(sizes)
    keep = bool(a.get("keepdim", False))
    mu = _op(c, "mean", x, dims=dims, keepdim=True)
    dev = _op(c, "sub", x, mu)
    ss = _op(c, "sum", _op(c, "mul", dev, dev), dims=dims, keepdim=keep)
    v = _op(c, "div", ss, _f(c, max(n - corr, 0.0), x))   # N - correction <= 0 gives inf or nan, as torch
    return _op(c, "sqrt", v) if root else v


for _ov in ("dim", "correction", "default"):
    aten(f"aten.std.{_ov}")(lambda c, a: _var(c, a, True))
    aten(f"aten.var.{_ov}")(lambda c, a: _var(c, a, False))


@aten("aten.multiply.Tensor")
def _multiply(c, a):
    x = c.tensor(a["self"])
    return _op(c, "mul", x, c.operand(a["other"], x))


@aten("aten.detach_.default")
def _detach_(c, a):
    return c.tensor(a["self"])


@aten("aten._is_all_true.default")
def _is_all_true(c, a):
    x = c.tensor(a["self"])
    if x.type.dtype != torch.bool:
        x = _op(c, "ne", x, c.const(0, x))
    return _op(c, "logical_not", _op(c, "any", _op(c, "logical_not", x), dims=None, keepdim=False))


@aten("aten._assert_async.default", "aten._assert_async.msg")
def _assert_async(c, a):
    """A run time assertion that a one element tensor is nonzero. torch 2.15's export emits it for
    torch.distributions' argument validation (``Normal(0, 1).icdf(...)`` in the forward), where
    torch 2.11 left a dead comparison. Its condition is computed from constants there, so it is
    checked at import by the float64 reference interpreter and nothing is emitted; a false one is
    the error the model raises in PyTorch. On a value that depends on an input it is refused: the
    IR has no assertion op, and dropping the check would silently accept inputs torch rejects."""
    from .core import IRError
    from .importer import _describe

    cond = c.tensor(a["self"])
    data = constant_value(c, cond)
    if data is None:
        _unsupported(c, "a run time assertion on a value that depends on an input (only an assertion on "
                        "constants is supported: it is checked at import)")
    if data.numel() != 1:
        raise IRError(f"{_describe(c.node)}: asserts a tensor of {data.numel()} elements; it takes one",
                      code="TS2171")
    if not bool(data.reshape(()) != 0):
        msg = a.get("assert_msg") or "assertion failed"
        raise IRError(f"{_describe(c.node)}: the model's assertion fails on its constants: {msg}",
                      code="TS2250")
    return None


@aten("aten.conv2d.padding")
def _conv2d_padding(c, a):
    from .importer_extra import _conv_nd
    return _conv_nd(c, c.tensor(a["input"]), c.tensor(a["weight"]), c.tensor(a["bias"]), a["stride"], a["padding"],
                    a["dilation"], a["groups"], 2)


def resolve_string_padding(c, x: Value, w: Value, padding: str, stride, dilation, nd: int):
    """(x, padding ints) for torch's string padding of an ``nd`` D convolution: ``valid`` is no
    padding; ``same`` pads ``dilation * (k - 1)`` in total per dim, the extra element of an odd total
    on the right (as torch), which needs an explicit pad op since convolution padding is symmetric."""
    if padding == "valid":
        return x, [0] * nd
    if padding != "same":
        _unsupported(c, f"convolution padding={padding!r}")
    strides = [stride] * nd if isinstance(stride, int) else list(stride) * (nd if len(stride) == 1 else 1)
    dils = [dilation] * nd if isinstance(dilation, int) else list(dilation) * (nd if len(dilation) == 1 else 1)
    if any(s != 1 for s in strides):
        _unsupported(c, "padding='same' with a stride above 1 (torch refuses it too)")
    ks = list(w.type.shape[2:])
    totals = [d * (k - 1) for d, k in zip(dils, ks)]
    sym = [t // 2 for t in totals]
    if all(t % 2 == 0 for t in totals):
        return x, sym
    pads = []
    for t in reversed(totals):            # pad lists the last dim first
        pads += [0, t % 2]
    return _op(c, "pad", x, pads=pads, value=0.0), sym


from . import importer_text  # noqa: E402,F401  (text, retrieval, speech and vision language sweep)


# ----------------------------------------------------------------------------- core ATen ops (coverage 2, 2026-11-28)
#
# The function level scan of docs/MODEL_COVERAGE.md ("Core ATen ops") exported 217 common torch
# functions one by one: 79 imported. torch's own decompositions of the ops without a handler
# (importer._decompose_unknown) brought most of the rest onto known ops; what they end in, and
# what has no decomposition, is lowered here onto existing IR ops, each from its mathematical
# definition:
#
# * ``atan``: |x| above 1 is pi/2 - atan(1/|x|); one half angle step z -> z / (1 + sqrt(1 + z^2))
#   brings the argument below tan(pi/8) = 0.414, where 22 terms of the odd series leave less than
#   1e-18 relative; times 2. ``asin`` is atan(x / sqrt((1 - x)(1 + x))), ``acos`` is
#   2 atan(sqrt((1 - x) / (1 + x))) (no cancellation near 1), ``atan2`` is atan(|y| / |x|) placed
#   in its quadrant by the signs, signed zeros and the infinite corners included.
# * ``sinh`` is (expm1(x) - expm1(-x)) / 2 (no cancellation near 0), ``cosh`` (exp(x) + exp(-x)) / 2;
#   above 700 both are (e^(|x|/2) / 2) e^(|x|/2), which overflows where the function does and not before.
#   ``tan`` is sin / cos. ``asinh`` is log1p(a + a^2 / (1 + sqrt(1 + a^2))) of a = |x| with the
#   sign of x, ``acosh`` log1p(t + sqrt(t) sqrt(t + 2)) of t = x - 1, both log(2a) above 1e8 (the
#   squares would overflow); ``atanh`` is log1p(2a / (1 - a)) / 2 with the sign of x.
# * ``log2``, ``log10``: log(x) divided by the constant; ``exp2`` is ``pow`` of base 2 (exp(x ln 2)
#   would miss the overflow at 1024 and the underflow at -1075 by the rounding of the product).
# * ``round`` (half to even), ``trunc``: from ``floor``, exact, signed zeros kept, gradient 0.
# * ``isnan``, ``isinf``, ``isposinf``, ``isneginf``, ``isfinite``, ``logical_xor``, ``clamp`` with
#   tensor bounds, ``hypot``, ``copysign``, ``fmax``, ``fmin``, ``xlogy``, ``nanmean``.
# * ``prod`` over everything and ``cumprod``: sequential products along a fixed size.
# * ``diagonal``: the two dims flattened and a strided slice (a view in torch, a slice here).
# * ``scatter_add``; ``scatter`` with a source tensor: the last write along the dim wins, which is
#   what torch's CPU kernel does and one of the results torch allows for repeated indices;
#   ``scatter_reduce`` (sum, mean, amax, amin).
# * ``argsort``, ``msort``, ``kthvalue``, ``median``: through the stable ``sort``; ``searchsorted``:
#   the count of sequence elements below each value.
# * layout: ``mT``, ``mH`` and ``adjoint`` of real tensors, ``narrow``, ``ravel``, ``unfold``,
#   ``tensor_split``, ``atleast_1d/2d/3d``.
# * constants: ``eye``, ``linspace``, ``logspace``, ``tril_indices``, ``triu_indices`` and the
#   window functions with fixed arguments are computed once by torch at import and stored in
#   torch's dtype, so they are the bits the model sees in PyTorch.
# * ``cdist`` and ``pdist`` (p of 1, 2 or inf): norms of the differences, pair by pair.

_LN2 = float(Context(prec=40).ln(Decimal(2)))   # not the C library: the same constant everywhere
_BIG = 1.0e8          # above it sqrt(1 + a^2) is a in float64 and log(2a) is the function
_EXP_SAFE = 700.0     # exp(700) is finite in float64


def _floatv(c, x: Value) -> Value:
    """torch computes these functions of an integer tensor in the default float dtype."""
    return x if x.type.dtype.is_floating_point else _op(c, "cast", x, dtype=torch.get_default_dtype())


def _signed(c, x: Value, mag: Value) -> Value:
    """An odd function with slope 1 at zero from its value at |x|: zero (of either sign) is x itself.
    The magnitude is read once (times -1 or 1): the kernel backends inline shared subexpressions."""
    zero = _f(c, 0.0, x)
    r = _op(c, "mul", mag, _op(c, "where", _op(c, "lt", x, zero), _f(c, -1.0, x), _f(c, 1.0, x)))
    return _op(c, "where", _op(c, "eq", x, zero), x, r)


def _stored(c, v: Value) -> Value:
    """v as a sum over a new axis of size 1: the same value (one term, exact), but a reduction, which
    the compiler computes once and stores. A series reads its argument once per term, and the kernel
    backends inline an elementwise value into every reader (the 45 copies of the half angle step
    made a kernel numba could not compile)."""
    return _op(c, "sum", _reshape(c, v, list(v.type.shape) + [1]), dims=[v.type.rank], keepdim=False)


_ATAN_TERMS = 22      # (tan(pi/8))^2 = 0.1716; 0.1716^22 / 45 is below 1e-18


def _atan_unit(c, r: Value) -> Value:
    """atan of r in [0, 1]: one half angle step z = r / (1 + sqrt(1 + r^2)) <= tan(pi/8), the odd
    series in z, times 2. r is read three times and the series reads z^2 once per term, which keeps
    the fused kernel expression small."""
    one = _f(c, 1.0, r)
    z = _stored(c, _op(c, "div", r, _op(c, "add", one, _op(c, "sqrt", _op(c, "add", one, _op(c, "mul", r, r))))))
    z2 = _op(c, "mul", z, z)
    acc = None
    for k in range(_ATAN_TERMS - 1, -1, -1):
        coef = _f(c, (-1.0) ** k / (2 * k + 1), r)
        acc = coef if acc is None else _op(c, "add", coef, _op(c, "mul", z2, acc))
    return _op(c, "mul", _op(c, "mul", z, acc), _f(c, 2.0, r))


def _atan_pos(c, ax: Value) -> Value:
    """atan of a value that is not negative (inf gives pi/2, nan stays nan): above 1 it is
    pi/2 - atan(1 / ax). min(1 / ax, ax) is the argument in [0, 1] (0 for 0 and for inf; at 1 the
    second operand, ax, is taken, so the slope there is the one of the lower branch)."""
    one = _f(c, 1.0, ax)
    big = _op(c, "gt", ax, one)
    t = _atan_unit(c, _op(c, "minimum", _op(c, "div", one, ax), ax))
    sign = _op(c, "where", big, _f(c, -1.0, ax), one)
    return _op(c, "add", _op(c, "where", big, _f(c, math.pi / 2, ax), _f(c, 0.0, ax)), _op(c, "mul", t, sign))


def atan_value(c, x: Value) -> Value:
    """atan of a value in IR ops: the odd extension of atan on the non negative half.

    Args:
        c: the import context.
        x: the value (converted to float first).

    Returns:
        The value.
    """
    x = _floatv(c, x)
    return _signed(c, x, _atan_pos(c, _op(c, "abs", x)))


@aten("aten.atan.default", "aten.arctan.default")
def _atan(c, a):
    return atan_value(c, c.tensor(a["self"]))


@aten("aten.asin.default", "aten.arcsin.default")
def _asin(c, a):
    x = _floatv(c, c.tensor(a["self"]))
    one = _f(c, 1.0, x)
    root = _op(c, "sqrt", _op(c, "mul", _op(c, "sub", one, x), _op(c, "add", one, x)))
    return atan_value(c, _op(c, "div", x, root))


@aten("aten.acos.default", "aten.arccos.default")
def _acos(c, a):
    x = _floatv(c, c.tensor(a["self"]))
    one = _f(c, 1.0, x)
    root = _op(c, "sqrt", _op(c, "div", _op(c, "sub", one, x), _op(c, "add", one, x)))
    return _op(c, "mul", _atan_pos(c, root), _f(c, 2.0, x))


def _negative(c, v: Value) -> Value:
    """True where v is below zero or is -0.0 (whose reciprocal is -inf)."""
    zero = _f(c, 0.0, v)
    minus_zero = _op(c, "logical_and", _op(c, "eq", v, zero), _op(c, "lt", _op(c, "div", _f(c, 1.0, v), v), zero))
    return _op(c, "logical_or", _op(c, "lt", v, zero), minus_zero)


@aten("aten.atan2.default", "aten.arctan2.default")
def _atan2(c, a):
    y = _floatv(c, c.tensor(a["self"]))
    x = _floatv(c, c.tensor(a["other"]))
    if x.type.dtype != y.type.dtype:
        dt = torch.promote_types(x.type.dtype, y.type.dtype)
        x, y = _op(c, "cast", x, dtype=dt), _op(c, "cast", y, dtype=dt)
    one, zero, inf = _f(c, 1.0, y), _f(c, 0.0, y), _f(c, math.inf, y)
    ay, ax = _op(c, "abs", y), _op(c, "abs", x)
    both_inf = _op(c, "logical_and", _op(c, "eq", ay, inf), _op(c, "eq", ax, inf))      # the corners: pi/4
    both_zero = _op(c, "logical_and", _op(c, "eq", ay, zero), _op(c, "eq", ax, zero))   # 0 / 0: angle 0
    # the plain quotient is nan at 0 / 0 and inf / inf; those two angles are set after the series,
    # so the series reads the quotient only
    q = _atan_pos(c, _op(c, "div", ay, ax))
    q = _op(c, "where", both_zero, zero, _op(c, "where", both_inf, _f(c, math.pi / 4, y), q))
    left = _negative(c, x)
    r = _op(c, "add", _op(c, "where", left, _f(c, math.pi, y), zero),
            _op(c, "mul", q, _op(c, "where", left, _f(c, -1.0, y), one)))
    return _op(c, "mul", r, _op(c, "where", _negative(c, y), _f(c, -1.0, y), one))


def _hyperbolic(c, a, odd: bool) -> Value:
    x = _floatv(c, c.tensor(a["self"]))
    ax = _op(c, "abs", x)
    half = _f(c, 0.5, x)
    small = _op(c, "clamp", x, min=-_EXP_SAFE, max=_EXP_SAFE)
    if odd:
        core = _op(c, "mul", _op(c, "sub", _op(c, "expm1", small), _op(c, "expm1", _op(c, "neg", small))), half)
    else:
        core = _op(c, "mul", _op(c, "add", _op(c, "exp", small), _op(c, "exp", _op(c, "neg", small))), half)
    # e^|x| / 2 as (e^(|x|/2) / 2) e^(|x|/2): halving is exact, and the product overflows where the
    # function does (e^-|x| is far below half an ulp of it)
    root = _op(c, "exp", _op(c, "mul", ax, half))
    tail = _op(c, "mul", _op(c, "mul", root, half), root)
    if odd:
        tail = _op(c, "where", _op(c, "lt", x, _f(c, 0.0, x)), _op(c, "neg", tail), tail)
    return _op(c, "where", _op(c, "gt", ax, _f(c, _EXP_SAFE, x)), tail, core)


@aten("aten.sinh.default")
def _sinh(c, a):
    return _hyperbolic(c, a, True)


@aten("aten.cosh.default")
def _cosh(c, a):
    return _hyperbolic(c, a, False)


@aten("aten.tan.default")
def _tan(c, a):
    x = _floatv(c, c.tensor(a["self"]))
    return _op(c, "div", _op(c, "sin", x), _op(c, "cos", x))


def _log_2a(c, v: Value, big) -> Value:
    """log(2 v) where ``big``, read as log(2) elsewhere (finite, and no gradient through the where)."""
    return _op(c, "add", _op(c, "log", _op(c, "where", big, v, _f(c, 1.0, v))), _f(c, _LN2, v))


@aten("aten.asinh.default", "aten.arcsinh.default")
def _asinh(c, a):
    from .importer_extra import _log1p
    x = _floatv(c, c.tensor(a["self"]))
    ax = _op(c, "abs", x)
    one = _f(c, 1.0, x)
    s = _op(c, "clamp", ax, min=None, max=_BIG)
    s2 = _op(c, "mul", s, s)
    core = _log1p(c, _op(c, "add", s, _op(c, "div", s2, _op(c, "add", one, _op(c, "sqrt", _op(c, "add", one, s2))))))
    big = _op(c, "gt", ax, _f(c, _BIG, x))
    return _signed(c, x, _op(c, "where", big, _log_2a(c, ax, big), core))


@aten("aten.acosh.default", "aten.arccosh.default")
def _acosh(c, a):
    from .importer_extra import _log1p
    x = _floatv(c, c.tensor(a["self"]))
    t = _op(c, "clamp", _op(c, "sub", x, _f(c, 1.0, x)), min=None, max=_BIG)
    # sqrt(t) is nan for every x below 1, as the function
    core = _log1p(c, _op(c, "add", t, _op(c, "mul", _op(c, "sqrt", t), _op(c, "sqrt", _op(c, "add", t, _f(c, 2.0, x))))))
    big = _op(c, "gt", x, _f(c, _BIG, x))
    return _op(c, "where", big, _log_2a(c, x, big), core)


@aten("aten.atanh.default", "aten.arctanh.default")
def _atanh(c, a):
    from .importer_extra import _log1p
    x = _floatv(c, c.tensor(a["self"]))
    ax = _op(c, "abs", x)
    ratio = _op(c, "div", _op(c, "mul", ax, _f(c, 2.0, x)), _op(c, "sub", _f(c, 1.0, x), ax))
    return _signed(c, x, _op(c, "mul", _log1p(c, ratio), _f(c, 0.5, x)))


def _log_base(base: float):
    def fn(c, a):
        x = _floatv(c, c.tensor(a["self"]))
        return _op(c, "div", _op(c, "log", x), _f(c, float(Context(prec=40).ln(Decimal(base))), x))
    return fn


aten("aten.log2.default")(_log_base(2.0))
aten("aten.log10.default")(_log_base(10.0))


@aten("aten.exp2.default")
def _exp2(c, a):
    from .importer import HANDLERS
    return HANDLERS["aten.pow.Scalar"](c, {"self": 2.0, "exponent": _floatv(c, c.tensor(a["self"]))})


def round_value(c, x: Value) -> Value:
    """Round half to even. floor(x) and x - floor(x) are exact, so the tie test is too."""
    if not x.type.dtype.is_floating_point:
        return x
    f = floor_value(c, x)
    d = _op(c, "sub", x, f)
    half = _f(c, 0.5, x)
    h = _op(c, "mul", f, half)
    odd = _op(c, "ne", floor_value(c, h), h)
    up = _op(c, "logical_or", _op(c, "gt", d, half), _op(c, "logical_and", _op(c, "eq", d, half), odd))
    r = _op(c, "add", f, _op(c, "cast", up, dtype=x.type.dtype))
    # a zero result has the sign of x (round(-0.2) is -0.0); x * 0 is that zero
    zero = _f(c, 0.0, x)
    return _op(c, "frozen", _op(c, "where", _op(c, "eq", r, zero), _op(c, "mul", x, zero), r))


@aten("aten.round.default", "aten.round.decimals")
def _round(c, a):
    if a.get("decimals", 0) not in (0, None):
        _unsupported(c, f"round to {a['decimals']} decimals (10^n times x is not exact in binary, so the ties of "
                        "torch's result cannot be reproduced from the IR's ops)")
    return round_value(c, c.tensor(a["self"]))


def trunc_value(c, x: Value) -> Value:
    """Rounding toward zero in IR ops; integer values are returned as is.

    Args:
        c: the import context.
        x: the value.

    Returns:
        ``-floor(-x)`` below 0 (so -0.0 is kept), ``floor(x)`` elsewhere.
    """
    if not x.type.dtype.is_floating_point:
        return x
    below = _op(c, "neg", floor_value(c, _op(c, "neg", x)))      # -floor(-x): toward zero, -0.0 kept
    return _op(c, "where", _op(c, "lt", x, _f(c, 0.0, x)), below, floor_value(c, x))


@aten("aten.trunc.default", "aten.fix.default")
def _trunc(c, a):
    return trunc_value(c, c.tensor(a["self"]))


def _false_like(c, x: Value) -> Value:
    return _op(c, "full_like", x, value=False, dtype=torch.bool)


def _is(kind: str):
    def fn(c, a):
        x = c.tensor(a["self"])
        if not x.type.dtype.is_floating_point:
            return _op(c, "logical_not", _false_like(c, x)) if kind == "finite" else _false_like(c, x)
        if kind == "nan":
            return _op(c, "ne", x, x)
        inf = _f(c, math.inf, x)
        if kind == "inf":
            return _op(c, "eq", _op(c, "abs", x), inf)
        if kind == "posinf":
            return _op(c, "eq", x, inf)
        if kind == "neginf":
            return _op(c, "eq", x, _f(c, -math.inf, x))
        return _op(c, "lt", _op(c, "abs", x), inf)       # finite: false for nan too
    return fn


for _kind in ("nan", "inf", "posinf", "neginf", "finite"):
    aten(f"aten.is{_kind}.default")(_is(_kind))


def _as_bool(c, x: Value) -> Value:
    return x if x.type.dtype == torch.bool else _op(c, "ne", x, c.const(0, x))


@aten("aten.logical_xor.default")
def _logical_xor(c, a):
    return _op(c, "ne", _as_bool(c, c.tensor(a["self"])), _as_bool(c, c.tensor(a["other"])))


@aten("aten.__xor__.Tensor", "aten.bitwise_xor.Tensor", "aten.__xor__.Scalar", "aten.bitwise_xor.Scalar")
def _bitwise_xor(c, a):
    x = c.tensor(a["self"])
    y = c.operand(a["other"], x)
    if x.type.dtype != torch.bool or y.type.dtype != torch.bool:
        from .importer import _int_bitwise
        return _int_bitwise(c, "bitwise_xor", x, y)
    return _op(c, "ne", x, y)


@aten("aten.clamp.Tensor", "aten.clip.Tensor")
def _clamp_tensor(c, a):
    from .importer import clamp_by_tensor
    x = c.tensor(a["self"])
    if a.get("min") is not None:
        x = clamp_by_tensor(c, x, c.tensor(a["min"]), True, "clamp")
    if a.get("max") is not None:
        x = clamp_by_tensor(c, x, c.tensor(a["max"]), False, "clamp")
    return x


@aten("aten.hypot.default")
def _hypot(c, a):
    x = c.tensor(a["self"])
    ax, ay = _op(c, "abs", x), _op(c, "abs", c.tensor(a["other"]))
    hi, lo = _op(c, "maximum", ax, ay), _op(c, "minimum", ax, ay)
    zero, one = _f(c, 0.0, x), _f(c, 1.0, x)
    # hi sqrt(1 + (lo / hi)^2): no overflow of the squares; 0 at the origin, inf when either is inf
    flat = _op(c, "logical_or", _op(c, "eq", hi, zero), _op(c, "eq", hi, _f(c, math.inf, x)))
    ratio = _op(c, "div", _op(c, "where", flat, zero, lo), _op(c, "where", flat, one, hi))
    return _op(c, "mul", hi, _op(c, "sqrt", _op(c, "add", one, _op(c, "mul", ratio, ratio))))


@aten("aten.copysign.Tensor", "aten.copysign.Scalar")
def _copysign(c, a):
    x = _floatv(c, c.tensor(a["self"]))
    s = c.operand(a["other"], x)
    s = _floatv(c, s) if s.type.rank else s
    mag = _op(c, "abs", x)
    return _op(c, "where", _negative(c, s), _op(c, "neg", mag), mag)


def _nan_skipping(op: str):
    def fn(c, a):
        x, y = c.tensor(a["self"]), c.tensor(a["other"])
        best = _op(c, op, x, y)
        if not x.type.dtype.is_floating_point:
            return best
        # a nan operand gives the other one (nan only when both are)
        return _op(c, "where", _op(c, "ne", x, x), y, _op(c, "where", _op(c, "ne", y, y), x, best))
    return fn


aten("aten.fmax.default")(_nan_skipping("maximum"))
aten("aten.fmin.default")(_nan_skipping("minimum"))


@aten("aten.xlogy.Tensor", "aten.xlogy.Scalar_Other")
def _xlogy(c, a):
    x = _floatv(c, c.tensor(a["self"]))
    y = c.operand(a["other"], x)
    y = _floatv(c, y) if y.type.rank else y
    # x log(y); where x is 0 the log reads 1, so the product is 0 even for y of 0 or inf; nan for a nan y
    val = _op(c, "mul", x, _op(c, "log", _op(c, "where", _op(c, "eq", x, _f(c, 0.0, x)), _f(c, 1.0, x), y)))
    return _op(c, "where", _op(c, "ne", y, y), y, val)


@aten("aten.nanmean.default")
def _nanmean(c, a):
    x = c.tensor(a["self"])
    if a.get("dtype") is not None and a["dtype"] != x.type.dtype:
        x = _op(c, "cast", x, dtype=a["dtype"])
    dim = a.get("dim")
    r = max(x.type.rank, 1)
    dims = None if dim is None or dim == [] else ([dim % r] if isinstance(dim, int) else [d % r for d in dim])
    keep = bool(a.get("keepdim", False))
    real = _op(c, "eq", x, x)
    total = _op(c, "sum", _op(c, "where", real, x, _f(c, 0.0, x)), dims=dims, keepdim=keep)
    count = _op(c, "sum", _op(c, "cast", real, dtype=x.type.dtype), dims=dims, keepdim=keep)
    return _op(c, "div", total, count)


def _static(c, x: Value, d: int, what: str) -> int:
    n = x.type.shape[d]
    if not isinstance(n, int):
        _unsupported(c, f"{what} along a symbolic dim ({n})", "TS861")
    return n


def _sequential_products(c, x: Value, d: int, n: int):
    out = [_op(c, "slice", x, dim=d, start=0, end=1, step=1)]
    for i in range(1, n):
        out.append(_op(c, "mul", out[-1], _op(c, "slice", x, dim=d, start=i, end=i + 1, step=1)))
    return out


def _int_promoted(c, x: Value, dtype) -> Value:
    if dtype is not None and dtype != x.type.dtype:
        return _op(c, "cast", x, dtype=dtype)
    if not x.type.dtype.is_floating_point and x.type.dtype != torch.int64:
        return _op(c, "cast", x, dtype=torch.int64)      # torch multiplies bool and small ints as int64
    return x


@aten("aten.prod.default")
def _prod_all(c, a):
    x = _int_promoted(c, c.tensor(a["self"]), a.get("dtype"))
    n = 1
    for d in range(x.type.rank):
        n *= _static(c, x, d, "prod")
    if n == 0:
        return _op(c, "full", shape=[], value=1, dtype=x.type.dtype)
    return _reshape(c, _sequential_products(c, _reshape(c, x, [n]), 0, n)[-1], [])


@aten("aten.cumprod.default")
def _cumprod(c, a):
    x = _int_promoted(c, c.tensor(a["self"]), a.get("dtype"))
    if x.type.rank == 0:
        return x
    d = a["dim"] % x.type.rank
    n = _static(c, x, d, "cumprod")
    return x if n == 0 else _op(c, "cat", *_sequential_products(c, x, d, n), dim=d)


@aten("aten.diagonal.default")
def _diagonal(c, a):
    x = c.tensor(a["self"])
    r = x.type.rank
    if r < 2:
        _unsupported(c, f"diagonal of a tensor of rank {r}")
    offset, d1, d2 = int(a.get("offset", 0)), a.get("dim1", 0) % r, a.get("dim2", 1) % r
    if d1 == d2:
        _unsupported(c, "diagonal with dim1 equal to dim2")
    n, m = _static(c, x, d1, "diagonal"), _static(c, x, d2, "diagonal")
    rest = [k for k in range(r) if k not in (d1, d2)]
    lead = [x.type.shape[k] for k in rest]
    length = max(min(n, m - offset), 0) if offset >= 0 else max(min(n + offset, m), 0)
    flat = _reshape(c, _op(c, "permute", x, dims=rest + [d1, d2]), lead + [n * m])
    if length == 0:
        return _op(c, "slice", flat, dim=len(lead), start=0, end=0, step=1)
    start = offset if offset >= 0 else -offset * m
    return _op(c, "slice", flat, dim=len(lead), start=start, end=start + (length - 1) * (m + 1) + 1, step=m + 1)


@aten("aten.mT.default", "aten.mH.default", "aten.adjoint.default")
def _matrix_transpose(c, a):
    x = c.tensor(a["self"])
    r = x.type.rank
    if r < 2 or x.type.dtype.is_complex:
        _unsupported(c, f"the matrix transpose of {x.type}")
    return _op(c, "permute", x, dims=list(range(r - 2)) + [r - 1, r - 2])


@aten("aten.narrow.default")
def _narrow(c, a):
    x = c.tensor(a["self"])
    start, length = c.val(a["start"]), c.val(a["length"])
    if not isinstance(start, int) or not isinstance(length, int):
        _unsupported(c, f"narrow with a start or length that is not a fixed integer ({start}, {length})", "TS861")
    d = a["dim"] % x.type.rank
    if start < 0:
        start += _static(c, x, d, "narrow from the end")
    return _op(c, "slice", x, dim=d, start=start, end=start + length, step=1)


@aten("aten.ravel.default")
def _ravel(c, a):
    x = c.tensor(a["self"])
    n = 1
    for d in range(x.type.rank):
        n *= _static(c, x, d, "ravel")
    return _reshape(c, x, [n])


# Tensor.unfold: importer_complex.py (the dim may be symbolic)


def _split_at(c, x: Value, d: int, cuts):
    n = _static(c, x, d, "tensor_split")
    cuts = [min(max(k + n if k < 0 else k, 0), n) for k in cuts]
    lo, out = 0, []
    for hi in list(cuts) + [n]:
        hi = max(hi, lo)
        out.append(_op(c, "slice", x, dim=d, start=lo, end=hi, step=1))
        lo = hi
    return tuple(out)


@aten("aten.tensor_split.sections")
def _tensor_split_sections(c, a):
    x = c.tensor(a["self"])
    d, k = a.get("dim", 0) % x.type.rank, int(a["sections"])
    n = _static(c, x, d, "tensor_split")
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    return _split_at(c, x, d, [sum(sizes[:i + 1]) for i in range(k - 1)])


@aten("aten.tensor_split.indices")
def _tensor_split_indices(c, a):
    x = c.tensor(a["self"])
    d = a.get("dim", 0) % x.type.rank
    cuts = [c.dim(i) for i in a["indices"]]
    if all(isinstance(k, int) for k in cuts) and isinstance(x.type.shape[d], int):
        return _split_at(c, x, d, cuts)
    return _split_symbolic(c, x, d, cuts)


def _split_symbolic(c, x: Value, d: int, cuts):
    """tensor_split along a symbolic dim at cuts proven to be 0 or the whole dim: transformers 5.25's
    linear attention layers split off the last k tokens for the cache's intermediate states with
    ``tensor_split(x, [T - k])``, and k is 0 without such a cache (one piece is the whole input, the
    others are empty). Any other symbolic cut is refused, never guessed."""
    from .core import dims_equal
    n = x.type.shape[d]
    out, at_end = [], False
    for k in list(cuts) + [n]:
        if isinstance(k, int) and k == 0 or at_end:
            none = c.emit("arange", [], start=0, end=0, step=1, dtype=torch.int64)   # empty: no index read
            out.append(c.emit("index_select", [x, none], dim=d))
        elif dims_equal(k, n):
            out.append(_op(c, "slice", x, dim=d, start=0, end=None, step=1))  # the whole dim
            at_end = True
        else:
            _unsupported(c, f"tensor_split along a symbolic dim ({n}) at {k}, which is neither 0 nor the whole dim",
                         "TS861")
    return tuple(out)


def _atleast(rank: int):
    def fn(c, a):
        x = c.tensor(a["self"])
        s = list(x.type.shape)
        if len(s) >= rank:
            return x
        # torch: 0 dim -> [1, 1, 1]; [n] -> [1, n] or [1, n, 1]; [n, m] -> [n, m, 1]
        if rank == 3:
            s = {0: [1, 1, 1], 1: [1] + s + [1], 2: s + [1]}[len(s)]
        else:
            s = [1] * (rank - len(s)) + s
        return _reshape(c, x, s)
    return fn


for _rank in (1, 2, 3):
    aten(f"aten.atleast_{_rank}d.default")(_atleast(_rank))


_CONSTANT_CREATION = ("eye.default", "eye.m", "linspace.default", "logspace.default", "tril_indices.default",
                      "triu_indices.default", "hann_window.default", "hann_window.periodic",
                      "hamming_window.default", "hamming_window.periodic", "blackman_window.default",
                      "blackman_window.periodic", "bartlett_window.default", "bartlett_window.periodic",
                      "kaiser_window.default", "kaiser_window.periodic", "kaiser_window.beta")


def _constant_creation(c, a):
    """A table whose every argument is fixed: computed once by torch's own op and stored in the
    dtype torch gave it, so the program reads the bits the PyTorch model reads."""
    kw = {}
    for k, v in a.items():
        v = c.val(v)
        if k in ("device", "layout", "pin_memory"):
            continue
        if isinstance(v, Value) or not (v is None or isinstance(v, (bool, int, float, torch.dtype))):
            _unsupported(c, f"argument {k} is not a fixed number ({v!r})", "TS861")
        kw[k] = v
    data = c.node.target(**kw)
    name = str(c.node.target).split(".")[1]
    return _t(c, name, data.to(torch.float64) if data.dtype.is_floating_point else data, data.dtype)


for _name in _CONSTANT_CREATION:
    aten(f"aten.{_name}")(_constant_creation)


# scatter -------------------------------------------------------------------------


def _scatter_parts(c, a):
    """(x, index, src, d) with src cut to the index's shape. The index must cover x on every other
    dim (the usual case); a smaller index writes a corner only and is refused."""
    x, index, src = c.tensor(a["self"]), c.tensor(a["index"]), c.tensor(a["src"])
    d = a["dim"] % max(x.type.rank, 1)
    if x.type.rank == 0 or index.type.rank != x.type.rank or src.type.rank != x.type.rank:
        _unsupported(c, f"scatter of {src.type} at an index {index.type} into {x.type}")
    for k in range(x.type.rank):
        if k != d and index.type.shape[k] != x.type.shape[k]:
            _unsupported(c, f"scatter with an index of shape {index.type} that does not cover dim {k} of {x.type}")
    if src.type.dtype != x.type.dtype:
        _unsupported(c, f"scatter of a {src.type.dtype} source into a {x.type.dtype} tensor")
    for k in range(x.type.rank):
        if src.type.shape[k] != index.type.shape[k]:
            n = index.type.shape[k]
            if not isinstance(n, int):
                _unsupported(c, f"scatter with a source larger than its index along a symbolic dim ({n})", "TS861")
            src = _op(c, "slice", src, dim=k, start=0, end=n, step=1)
    return x, index, src, d


def _wrapless(c, index: Value, n) -> Value:
    """index with every negative entry turned into n, one past the end: torch's scatter refuses a
    negative index where the IR index ops would wrap it, and n is refused by their bounds check."""
    if not isinstance(n, int):
        return index
    i64 = _op(c, "cast", index, dtype=torch.int64)
    return _op(c, "where", _op(c, "lt", i64, c.const(0, i64)), c.const(n, i64), i64)


def _checked_index(c, x: Value, index: Value, d: int) -> Value:
    """index unchanged when every entry is in [0, n) (n the size of x along d), else an error at run
    time as torch raises: a one hot write would otherwise silently drop an entry that matches no
    slot. The check is a gather from a table of the slot numbers, read by the rest of the lowering,
    so no pass can drop it."""
    n = x.type.shape[d]
    if not isinstance(n, int):
        return index
    shape = list(index.type.shape)
    shape[d] = n
    view = [1] * len(shape)
    view[d] = n
    slots = _t(c, "scatter_valid", torch.arange(n, dtype=torch.int64), torch.int64)
    table = _op(c, "expand", _reshape(c, slots, view), shape=shape)
    return _op(c, "gather", table, _wrapless(c, index, n), dim=d)


@aten("aten.scatter_add.default", "aten.scatter_add_.default")
def _scatter_add(c, a):
    x, index, src, d = _scatter_parts(c, a)
    return _op(c, "scatter_add", x, _wrapless(c, index, x.type.shape[d]), src, dim=d)


def _last_dim(c, v: Value, d: int) -> Value:
    r = v.type.rank
    return v if d == r - 1 else _op(c, "permute", v, dims=[k for k in range(r) if k != d] + [d])


def _from_last(c, v: Value, d: int) -> Value:
    r = v.type.rank
    return v if d == r - 1 else _op(c, "permute", v, dims=list(range(d)) + [r - 1] + list(range(d, r - 1)))


def _writes(c, x: Value, index: Value, src: Value, d: int):
    """With dim d moved last: (x, src, onehot [.., m, n] of the slot each source element writes,
    hit [.., n], the value of the last write to each slot, the leading shape, n, m)."""
    n, m = _static(c, x, d, "scatter"), _static(c, index, d, "scatter")
    xl, il, sl = _last_dim(c, x, d), _last_dim(c, index, d), _last_dim(c, src, d)
    lead = list(il.type.shape[:-1])
    slots = _t(c, "scatter_slots", torch.arange(n), torch.int64)
    onehot = _op(c, "eq", _reshape(c, il, lead + [m, 1]), slots)
    order = _t(c, "scatter_order", torch.arange(1, m + 1).reshape(m, 1), torch.int64)
    last = _op(c, "amax", _op(c, "mul", _op(c, "cast", onehot, dtype=torch.int64), order),
               dims=[len(lead)], keepdim=False)                       # 0: never written
    hit = _op(c, "gt", last, c.const(0, last))
    pick = _op(c, "maximum", _op(c, "sub", last, c.const(1, last)), c.const(0, last))
    return xl, sl, onehot, hit, _op(c, "gather", sl, pick, dim=len(lead)), lead, n, m


@aten("aten.scatter.src", "aten.scatter_.src")
def _scatter_src(c, a):
    x, index, src, d = _scatter_parts(c, a)
    if 0 in (x.type.shape[d], index.type.shape[d]):
        return x
    index = _checked_index(c, x, index, d)
    xl, _, _, hit, written, _, _, _ = _writes(c, x, index, src, d)
    return _from_last(c, _op(c, "where", hit, written, xl), d)


@aten("aten.scatter_reduce.two", "aten.scatter_reduce_.two")
def _scatter_reduce(c, a):
    x, index, src, d = _scatter_parts(c, a)
    how, include = a["reduce"], bool(a.get("include_self", True))
    if how not in ("sum", "mean", "amax", "amin"):
        _unsupported(c, f"scatter_reduce with reduce={how!r} (sum, mean, amax and amin are lowered)")
    if 0 in (x.type.shape[d], index.type.shape[d]):
        return x
    index = _checked_index(c, x, index, d)
    if how in ("sum", "mean"):
        if how == "mean" and not x.type.dtype.is_floating_point:
            _unsupported(c, "scatter_reduce mean of an integer tensor (torch floors the quotient)")
        zeros = _op(c, "full_like", x, value=0, dtype=None)
        total = _op(c, "scatter_add", x if include else zeros, index, src, dim=d)
        count = _op(c, "scatter_add", zeros, index, _op(c, "full_like", src, value=1, dtype=None), dim=d)
        hit = _op(c, "gt", count, c.const(0, count))
        if how == "sum":
            return total if include else _op(c, "where", hit, total, x)
        one = c.const(1.0, count)
        if include:
            return _op(c, "div", total, _op(c, "add", count, one))
        return _op(c, "where", hit, _op(c, "div", total, _op(c, "maximum", count, one)), x)
    xl, sl, onehot, hit, written, lead, n, m = _writes(c, x, index, src, d)
    # every source element next to every slot: its value where it writes there, else one of the
    # values written to that slot, which cannot change the extreme; then the slot's own value
    best = _op(c, how, _op(c, "where", onehot, _reshape(c, sl, lead + [m, 1]), _reshape(c, written, lead + [1, n])),
               dims=[len(lead)], keepdim=False)
    if include:
        best = _op(c, "maximum" if how == "amax" else "minimum", best, xl)
    return _from_last(c, _op(c, "where", hit, best, xl), d)


# order statistics ----------------------------------------------------------------


def _sorted(c, x: Value, d: int, descending: bool = False):
    from .importer import _emit_multi
    return _emit_multi(c, "sort", [x], dim=d, descending=descending, stable=True)


@aten("aten.argsort.default", "aten.argsort.stable")
def _argsort(c, a):
    x = c.tensor(a["self"])
    return _sorted(c, x, a.get("dim", -1) % max(x.type.rank, 1), bool(a.get("descending", False)))[1]


@aten("aten.msort.default")
def _msort(c, a):
    return _sorted(c, c.tensor(a["self"]), 0)[0]


def _kth(c, x: Value, k: int, d: int, keep: bool):
    """(value, index) of the k-th smallest along d (k from 1), by the stable sort; among equal
    values the index is the first in the input, where torch names no rule."""
    n = _static(c, x, d, "kthvalue")
    if not 1 <= k <= n:
        _unsupported(c, f"the {k}-th value of {n}")
    vals, idx = _sorted(c, x, d)
    out = [_op(c, "slice", v, dim=d, start=k - 1, end=k, step=1) for v in (vals, idx)]
    if not keep:
        shape = [s for j, s in enumerate(x.type.shape) if j != d]
        out = [_reshape(c, v, shape) for v in out]
    return tuple(out)


@aten("aten.kthvalue.default")
def _kthvalue(c, a):
    x = c.tensor(a["self"])
    if x.type.rank == 0:
        _unsupported(c, "kthvalue of a 0 dim tensor")
    return _kth(c, x, int(a["k"]), a.get("dim", -1) % x.type.rank, bool(a.get("keepdim", False)))


@aten("aten.median.dim")
def _median_dim(c, a):
    x = c.tensor(a["self"])
    if x.type.rank == 0:
        _unsupported(c, "median along a dim of a 0 dim tensor")
    d = a["dim"] % x.type.rank
    return _kth(c, x, (_static(c, x, d, "median") - 1) // 2 + 1, d, bool(a.get("keepdim", False)))


@aten("aten.median.default")
def _median_all(c, a):
    x = c.tensor(a["self"])
    n = 1
    for d in range(x.type.rank):
        n *= _static(c, x, d, "median")
    return _kth(c, _reshape(c, x, [n]), (n - 1) // 2 + 1, 0, False)[0]


@aten("aten.searchsorted.Tensor")
def _searchsorted(c, a):
    seq, v = c.tensor(a["sorted_sequence"]), c.tensor(a["self"])
    if a.get("sorter") is not None:
        _unsupported(c, "searchsorted with a sorter")
    right = bool(a.get("right", False)) or a.get("side") == "right"
    if seq.type.rank != 1 and seq.type.rank != v.type.rank:
        _unsupported(c, f"searchsorted of values {v.type} in a sequence {seq.type}")
    if seq.type.dtype != v.type.dtype:
        dt = torch.promote_types(seq.type.dtype, v.type.dtype)
        seq, v = _op(c, "cast", seq, dtype=dt), _op(c, "cast", v, dtype=dt)
    n = seq.type.shape[-1]
    s = _reshape(c, seq, list(seq.type.shape[:-1]) + [1, n])
    q = _reshape(c, v, list(v.type.shape) + [1])
    below = _op(c, "le" if right else "lt", s, q)            # sequence elements before each value
    count = _op(c, "sum", _op(c, "cast", below, dtype=torch.int64), dims=[v.type.rank], keepdim=False)
    return _op(c, "cast", count, dtype=torch.int32) if a.get("out_int32") else count


# distances -----------------------------------------------------------------------


def _pair_norm(c, diff: Value, p: float, dim: int) -> Value:
    if p not in (1.0, 2.0, math.inf):
        _unsupported(c, f"a pairwise distance with p={p} (1, 2 and inf are lowered)")
    return _op(c, "vector_norm", diff, ord=p, dims=[dim], keepdim=False)


@aten("aten.cdist.default", "aten._cdist_forward.default")
def _cdist(c, a):
    """[.., P, M] and [.., R, M] to [.., P, R]: the norm of every difference, pair by pair (torch's
    matrix product form for large inputs differs from it by its cancellation, not the other way)."""
    x1, x2 = c.tensor(a["x1"]), c.tensor(a["x2"])
    r = x1.type.rank
    if r < 2 or x2.type.rank != r:
        _unsupported(c, f"cdist of {x1.type} and {x2.type}")
    s1, s2 = list(x1.type.shape), list(x2.type.shape)
    diff = _op(c, "sub", _reshape(c, x1, s1[:-1] + [1, s1[-1]]), _reshape(c, x2, s2[:-2] + [1] + s2[-2:]))
    return _pair_norm(c, diff, float(a.get("p", 2.0)), r)


@aten("aten.pdist.default")
def _pdist(c, a):
    x = c.tensor(a["self"])
    if x.type.rank != 2:
        _unsupported(c, f"pdist of {x.type}")
    n = _static(c, x, 0, "pdist")
    i, j = torch.triu_indices(n, n, 1)
    rows = _op(c, "index_select", x, _t(c, "pdist_i", i, torch.int64), dim=0)
    cols = _op(c, "index_select", x, _t(c, "pdist_j", j, torch.int64), dim=0)
    return _pair_norm(c, _op(c, "sub", rows, cols), float(a.get("p", 2.0)), 1)


@aten("aten.nan_to_num.default")
def _nan_to_num(c, a):
    """NaN, +inf and -inf replaced by the given numbers (import03, 2026-11-30; GLM 5 next): defaults 0,
    the largest and the lowest finite value of the dtype, as torch. Exact: three selects."""
    x = c.tensor(a["self"])
    if not x.type.dtype.is_floating_point:
        return x
    fi = torch.finfo(x.type.dtype)
    nan = a.get("nan")
    pos, neg = a.get("posinf"), a.get("neginf")
    y = c.emit("where", [c.emit("ne", [x, x]), c.const(0.0 if nan is None else float(nan), x), x])
    y = c.emit("where", [c.emit("eq", [x, c.const(float("inf"), x)]), c.const(fi.max if pos is None else float(pos), x), y])
    return c.emit("where", [c.emit("eq", [x, c.const(float("-inf"), x)]), c.const(fi.min if neg is None else float(neg), x), y])
