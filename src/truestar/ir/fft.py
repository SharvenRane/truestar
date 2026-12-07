"""Complex numbers, the discrete Fourier transform and the short time Fourier transform in the IR.

THE PAIR LAYOUT. The IR has no complex dtype. A complex tensor of logical shape ``S`` and dtype
complex64 (complex128) is a real float32 (float64) tensor of shape ``S + (2,)``: real part at index 0
of the last dim, imaginary part at index 1. That is exactly ``torch.view_as_real``, so a complex
program input is passed as ``torch.view_as_real(z)`` and a complex output is read back with
``torch.view_as_complex``. Every complex operation is written with real IR ops on the two parts, so
autodiff, forward mode, batching, the compiler and the exporter see only real tensors and need nothing
new, and a real loss differentiated through complex values gets the gradient PyTorch gives
(``d loss / d re + i d loss / d im``).

FOUR OPS are added to the IR here, through the registries ``shapes.py`` and ``reference.py`` use:

* ``fft(x, inverse)``: the unnormalized discrete Fourier transform of a pair layout tensor
  ``[..., n, 2]`` along dim -2, ``X[k] = sum_j x[j] exp(-+ 2 pi i j k / n)`` (minus sign forward,
  plus sign when ``inverse``). Its vector Jacobian product is the same op with ``inverse`` flipped
  (the adjoint of the DFT matrix is its conjugate), its tangent is the op on the tangent.
* ``rfft(x)``: the first ``n // 2 + 1`` bins of the transform of a real ``[..., n]``, as
  ``[..., n // 2 + 1, 2]``. The imaginary parts of bin 0 and (even n) bin n / 2 are exactly +0.
* ``irfft(z) n=int``: its unnormalized inverse, ``[..., n // 2 + 1, 2]`` read as half of a Hermitian
  spectrum to the real ``[..., n]``; those two imaginary parts are ignored, as PyTorch does.
  The two are ops of their own because a compiled real transform does a quarter (one matmul) or
  half (packed) of the work of the complex one.
* ``atan2(y, x)``: the elementwise angle, needed for ``torch.angle``.

THE REFERENCE ALGORITHM (``_dft``) is a mixed radix Cooley Tukey transform written here from the
textbook decomposition, in float64, with one fixed order of every sum: ``n = p * m`` with ``p`` the
smallest prime factor of ``n``, the ``p`` interleaved subsequences transformed recursively, a
twiddle multiply, then a length ``p`` DFT whose terms are added in index order. A prime length is a
direct DFT summed in index order. Nothing depends on threads, data or the machine, so two runs give
bitwise equal results. Twiddles are ``cos`` and ``sin`` of ``2 pi e / n`` with ``e`` reduced to the
first half turn, so the quarter and half turns are exact.

Everything else (rfft, irfft, n dimensional transforms, norms, stft, istft, complex multiply, abs,
angle, exp) is built from ``fft`` and ordinary IR ops by the functions below, which the importer
(``importer_complex.py``) and Builder users share. See docs/IR.md, section "Complex numbers and
the FFT".
"""

from __future__ import annotations

import functools
import math
from typing import Any, Callable, List, Optional, Sequence, Tuple

from .._sympy import sympy
import torch

from . import reference, shapes
from .core import Builder, ShapeError, TensorType, UnsupportedOpError, Value, declared_data, norm_dim

__all__ = ["Ops", "builder_ops", "real_dtype_of", "complex_dtype_of", "parts", "join", "to_pair",
           "cmul", "cdiv", "conj", "cabs", "angle", "cexp", "polar", "fft", "ifft", "rfft", "irfft",
           "fftn", "ifftn", "rfftn", "irfftn", "c2c", "r2c", "c2r", "stft", "istft", "hann_window"]


# ----------------------------------------------------------------------------- the two IR ops


@shapes.rule("fft")
def _fft_rule(types, attrs):
    """A pair layout tensor [..., n, 2] in, the same type out; n may be symbolic."""
    (t,) = types
    if not t.dtype.is_floating_point:
        raise ShapeError("fft", "input must be a float pair layout tensor (complex as [..., 2])", [("x", t)])
    if t.rank < 2 or t.shape[-1] != 2:
        raise ShapeError("fft", "input must have rank 2 or more with a last dim of 2 (real, imaginary)",
                         [("x", t)])
    if isinstance(t.shape[-2], int) and t.shape[-2] < 1:
        raise ShapeError("fft", "the transformed dim (-2) must hold at least one point", [("x", t)])
    if not isinstance(attrs.get("inverse"), bool):
        raise ShapeError("fft", f"inverse must be a bool, got {attrs.get('inverse')!r}", [("x", t)])
    return t


shapes.RULES["atan2"] = shapes._binary("atan2")


@shapes.rule("rfft")
def _rfft_rule(types, attrs):
    """A real [..., n] in, the pair layout [..., n // 2 + 1, 2] out; n may be symbolic."""
    (t,) = types
    if not t.dtype.is_floating_point or t.rank < 1:
        raise ShapeError("rfft", "input must be a float tensor of rank 1 or more", [("x", t)])
    n = t.shape[-1]
    if isinstance(n, int) and n < 1:
        raise ShapeError("rfft", "the transformed dim (-1) must hold at least one point", [("x", t)])
    return TensorType(t.dtype, t.shape[:-1] + (norm_dim(shapes._floor_div(n, 2) + 1), 2))


@shapes.rule("irfft")
def _irfft_rule(types, attrs):
    """The pair layout [..., n // 2 + 1, 2] in, a real [..., n] out; ``n`` is a fixed int."""
    (t,) = types
    n = attrs.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ShapeError("irfft", f"n must be a positive int, got {n!r}", [("z", t)])
    if not t.dtype.is_floating_point or t.rank < 2 or t.shape[-1] != 2 or t.shape[-2] != n // 2 + 1:
        raise ShapeError("irfft", f"input must be a float pair layout tensor [..., {n // 2 + 1}, 2]", [("z", t)])
    return TensorType(t.dtype, t.shape[:-2] + (n,))


def _first_factor(n: int) -> int:
    if n % 2 == 0:
        return 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return f
        f += 2
    return n


def _cos_sin(e: torch.Tensor, n: int, inverse: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of the angle sign * 2 pi e / n for each exponent e (any int, reduced mod n),
    float64, with e folded into [0, n/2] first and the quarter and half turns exact."""
    e = e % n
    flip = e * 2 > n                       # the second half turn: angle -> 2 pi - angle, sin changes sign
    h = torch.where(flip, n - e, e)
    ang = (2.0 * math.pi / n) * h.to(torch.float64)
    c = torch.cos(ang)
    s = torch.sin(ang)
    quarter = h * 4 == n
    half = h * 2 == n
    c = torch.where(quarter, torch.zeros_like(c), torch.where(half, -torch.ones_like(c), c))
    s = torch.where(quarter, torch.ones_like(s), torch.where(half | (h == 0), torch.zeros_like(s), s))
    s = torch.where(flip, -s, s)
    if not inverse:
        s = -s
    return c, s


@functools.lru_cache(maxsize=128)
def _square_table(n: int, inverse: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """w_n^(j k) for j, k in [0, n): the direct DFT matrix, [j, k]. On the CPU whatever the default
    device is: the cache outlives the caller, and every device then reads the same bits."""
    j = torch.arange(n, device="cpu")
    return _cos_sin(j.reshape(-1, 1) * j.reshape(1, -1), n, inverse)


@functools.lru_cache(maxsize=128)
def _twiddle_table(n: int, p: int, inverse: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """w_n^(r k1) for r in [0, p), k1 in [0, n / p). On the CPU, as _square_table."""
    return _cos_sin(torch.arange(p, device="cpu").reshape(-1, 1) * torch.arange(n // p, device="cpu").reshape(1, -1),
                    n, inverse)


def _dft(re: torch.Tensor, im: torch.Tensor, inverse: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """DFT along the last dim of (re, im), float64, fixed order (see the module docstring)."""
    n = re.shape[-1]
    if n == 1:
        return re.clone(), im.clone()
    p = _first_factor(n)
    if p == n:
        c, s = (t.to(re.device) for t in _square_table(n, inverse))      # [j, k]
        acc_r = torch.zeros_like(re)
        acc_i = torch.zeros_like(im)
        for t in range(n):                                               # terms in index order
            xr, xi = re[..., t:t + 1], im[..., t:t + 1]
            acc_r = acc_r + (xr * c[t] - xi * s[t])
            acc_i = acc_i + (xr * s[t] + xi * c[t])
        return acc_r, acc_i
    m = n // p
    lead = re.shape[:-1]
    # x[p q + r] -> sub[r, q]: the p interleaved subsequences, each of length m
    sr = re.reshape(*lead, m, p).transpose(-1, -2)
    si = im.reshape(*lead, m, p).transpose(-1, -2)
    yr, yi = _dft(sr.contiguous(), si.contiguous(), inverse)            # [..., p (r), m (k1)]
    c, s = (t.to(re.device) for t in _twiddle_table(n, p, inverse))      # twiddle w_n^(r k1)
    tr = yr * c - yi * s
    ti = yr * s + yi * c
    cp, sp = (t.to(re.device) for t in _square_table(p, inverse))        # [r, k2]: w_p^(r k2)
    acc_r = torch.zeros(*lead, p, m, dtype=re.dtype, device=re.device)
    acc_i = torch.zeros(*lead, p, m, dtype=re.dtype, device=re.device)
    for t in range(p):                                                   # terms in index order
        xr, xi = tr[..., t:t + 1, :], ti[..., t:t + 1, :]
        cc, ss = cp[t].reshape(-1, 1), sp[t].reshape(-1, 1)
        acc_r = acc_r + (xr * cc - xi * ss)
        acc_i = acc_i + (xr * ss + xi * cc)
    # out[k1 + m k2] = acc[k2, k1]
    return acc_r.reshape(*lead, n), acc_i.reshape(*lead, n)


@reference.impl("fft")
def _fft_impl(attrs, args, shape):
    x = args[0].to(torch.float64)
    re, im = _dft(x[..., 0], x[..., 1], bool(attrs["inverse"]))
    return torch.stack([re, im], dim=-1)


@reference.impl("rfft")
def _rfft_impl(attrs, args, shape):
    x = args[0].to(torch.float64)
    n = x.shape[-1]
    re, im = _dft(x, torch.zeros_like(x), False)
    out = torch.stack([re[..., :n // 2 + 1], im[..., :n // 2 + 1]], dim=-1)
    out[..., 0, 1] = 0.0
    if n % 2 == 0:
        out[..., n // 2, 1] = 0.0
    return out


@reference.impl("irfft")
def _irfft_impl(attrs, args, shape):
    z = args[0].to(torch.float64)
    n = attrs["n"]
    re, im = z[..., 0], z[..., 1].clone()
    im[..., 0] = 0.0
    if n % 2 == 0:
        im[..., n // 2] = 0.0
    tail = n - n // 2 - 1
    re = torch.cat([re, re[..., 1:1 + tail].flip(-1)], dim=-1)
    im = torch.cat([im, -im[..., 1:1 + tail].flip(-1)], dim=-1)
    return _dft(re, im, True)[0]


def real_bin_weights(n: int) -> torch.Tensor:
    """[n // 2 + 1, 2]: how often bin k of a one sided spectrum occurs in the full one (1 for bin 0
    and, even n, bin n / 2, else 2), and 0 for the two imaginary parts that do not exist. The
    adjoint of ``rfft`` is ``irfft`` of the cotangent divided by it, the adjoint of ``irfft`` is
    ``rfft`` times it."""
    w = torch.full((n // 2 + 1, 2), 2.0, dtype=torch.float64)
    for k in [0] + ([n // 2] if n % 2 == 0 else []):
        w[k, 0], w[k, 1] = 1.0, 0.0
    return w


reference.IMPLS["atan2"] = reference._binary(lambda a, b: torch.atan2(a.to(torch.float64), b.to(torch.float64)))


def reference_dft(z: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """The reference transform of a torch complex tensor along its last dim (float64 result), for
    tests and for checking a backend: the same arithmetic the ``fft`` op runs in ``ir.run``."""
    z = z.to(torch.complex128)
    re, im = _dft(z.real.contiguous(), z.imag.contiguous(), inverse)
    return torch.complex(re, im)


# ----------------------------------------------------------------------------- emitting ops


class Ops:
    """What the builders below need from their caller: ``op(name, *inputs, **attrs)``,
    ``const(number, like)`` (a 0 dim operand typed like ``like``, the exact value kept),
    ``table(name, data, dtype)`` (a constant tensor of declared ``dtype``) and ``known(value)`` (the
    data of a param, None for a value only a run knows)."""

    def __init__(self, op: Callable[..., Value], const: Callable[[Any, Value], Value],
                 table: Callable[[str, torch.Tensor, torch.dtype], Value],
                 known: Callable[[Value], Optional[torch.Tensor]] = lambda v: None):
        self.op = op
        self.const = const
        self.table = table
        self.known = known


def builder_ops(b: Builder) -> Ops:
    """The ``Ops`` of a ``Builder``: constants become params of the program."""
    def const(value, like):
        dtype = like.type.dtype
        if not dtype.is_floating_point:
            dtype = torch.get_default_dtype() if isinstance(value, float) else dtype
        v = Value(b._fresh("const"), TensorType(dtype, ()), "param")
        b.params.append(v)
        b.param_data[v.name] = torch.tensor(value, dtype=torch.float64 if dtype.is_floating_point else dtype)
        return v

    def table(name, data, dtype):
        v = Value(b._fresh(name), TensorType(dtype, tuple(data.shape)), "param")
        b.params.append(v)
        b.param_data[v.name] = declared_data(data, dtype)
        return v

    return Ops(lambda name, *ins, **attrs: b.op(name, *ins, **attrs), const, table,
               lambda v: b.param_data.get(v.name) if v.kind == "param" else None)


_REAL_OF = {torch.complex64: torch.float32, torch.complex128: torch.float64}
_COMPLEX_OF = {v: k for k, v in _REAL_OF.items()}
if hasattr(torch, "complex32"):
    _REAL_OF[torch.complex32] = torch.float16
    _COMPLEX_OF[torch.float16] = torch.complex32


def real_dtype_of(dtype: torch.dtype) -> torch.dtype:
    """The dtype of each part of a complex dtype (complex64 -> float32)."""
    if dtype not in _REAL_OF:
        raise UnsupportedOpError(f"complex dtype {dtype} has no pair layout (complex64 and complex128 do)",
                                 code="TS860")
    return _REAL_OF[dtype]


def complex_dtype_of(dtype: torch.dtype) -> torch.dtype:
    """The complex dtype whose parts have ``dtype``.

    Args:
        dtype: the real dtype.

    Returns:
        The complex dtype.

    Raises:
        UnsupportedOpError: TS860 when no complex dtype has such parts.
    """
    if dtype not in _COMPLEX_OF:
        raise UnsupportedOpError(f"no complex dtype has {dtype} parts", code="TS860")
    return _COMPLEX_OF[dtype]


def _lrank(z: Value) -> int:
    """Logical rank of a pair layout value."""
    return z.type.rank - 1


def _check_pair(z: Value, what: str) -> None:
    if z.type.rank < 1 or z.type.shape[-1] != 2 or not z.type.dtype.is_floating_point:
        raise ShapeError(what, "expects a pair layout complex value (a float tensor [..., 2])", [("z", z.type)])


def parts(E: Ops, z: Value) -> Tuple[Value, Value]:
    """(real, imaginary) of a pair layout value."""
    _check_pair(z, "complex parts")
    return E.op("select", z, dim=-1, index=0), E.op("select", z, dim=-1, index=1)


def _unsq_last(E: Ops, x: Value) -> Value:
    return E.op("reshape", x, shape=list(x.type.shape) + [1])


def join(E: Ops, re: Value, im: Value) -> Value:
    """The pair layout value re + i im (shapes must match)."""
    return E.op("cat", _unsq_last(E, re), _unsq_last(E, im), dim=-1)


def to_pair(E: Ops, x: Value) -> Value:
    """A real tensor as a complex one with zero imaginary part."""
    return join(E, x, E.op("full_like", x, value=0.0))


def conj(E: Ops, z: Value) -> Value:
    """The complex conjugate of a pair value.

    Args:
        E: the op emitter.
        z: the pair value.

    Returns:
        The pair value with the imaginary part negated.
    """
    re, im = parts(E, z)
    return join(E, re, E.op("neg", im))


def cmul(E: Ops, a: Value, b: Value) -> Value:
    """(ar + i ai)(br + i bi), both pair layout, broadcasting over the logical shape."""
    ar, ai = parts(E, a)
    br, bi = parts(E, b)
    re = E.op("sub", E.op("mul", ar, br), E.op("mul", ai, bi))
    im = E.op("add", E.op("mul", ar, bi), E.op("mul", ai, br))
    return join(E, re, im)


def cdiv(E: Ops, a: Value, b: Value) -> Value:
    """a / b with the textbook formula (a conj(b)) / |b|^2."""
    ar, ai = parts(E, a)
    br, bi = parts(E, b)
    den = E.op("add", E.op("mul", br, br), E.op("mul", bi, bi))
    re = E.op("add", E.op("mul", ar, br), E.op("mul", ai, bi))
    im = E.op("sub", E.op("mul", ai, br), E.op("mul", ar, bi))
    return join(E, E.op("div", re, den), E.op("div", im, den))


def cabs(E: Ops, z: Value) -> Value:
    """|z| = m sqrt(1 + (s / m)^2) with m = max(|re|, |im|), s = min: no overflow or underflow of
    re^2 + im^2, exact for a zero part, 0 at z == 0 with gradient 0 there (as PyTorch), inf when a
    part is inf (even if the other is nan, as hypot), nan when a part is nan and none is inf."""
    re, im = parts(E, z)
    a, b = E.op("abs", re), E.op("abs", im)
    m = E.op("maximum", a, b)
    s = E.op("minimum", a, b)
    zero = E.op("eq", m, E.const(0.0, m))
    safe = E.op("where", zero, E.op("full_like", m, value=1.0), m)
    q = E.op("div", s, safe)       # in [0, 1]; nan for inf / inf, which the inf case below replaces
    r = E.op("mul", m, E.op("sqrt", E.op("add", E.const(1.0, q), E.op("mul", q, q))))
    inf = E.op("logical_or", E.op("eq", a, E.const(math.inf, a)), E.op("eq", b, E.const(math.inf, b)))
    return E.op("where", inf, E.op("full_like", r, value=math.inf), r)


def angle(E: Ops, z: Value) -> Value:
    """atan2(im, re), signed zeros included (angle(-0 + 0i) = pi, as PyTorch); at z == 0 the
    gradient is 0 (PyTorch's angle backward): the value there comes through ``frozen``, the
    gradient through atan2 of a safe point (1, 0)."""
    re, im = parts(E, z)
    zero = E.op("logical_and", E.op("eq", re, E.const(0.0, re)), E.op("eq", im, E.const(0.0, im)))
    one = E.op("full_like", re, value=1.0)
    nil = E.op("full_like", re, value=0.0)
    safe = E.op("atan2", E.op("where", zero, nil, im), E.op("where", zero, one, re))
    return E.op("where", zero, E.op("frozen", E.op("atan2", im, re)), safe)


def cexp(E: Ops, z: Value) -> Value:
    """exp(re) (cos im + i sin im)."""
    re, im = parts(E, z)
    r = E.op("exp", re)
    return join(E, E.op("mul", r, E.op("cos", im)), E.op("mul", r, E.op("sin", im)))


def polar(E: Ops, mag: Value, ang: Value) -> Value:
    """mag (cos ang + i sin ang)."""
    return join(E, E.op("mul", mag, E.op("cos", ang)), E.op("mul", mag, E.op("sin", ang)))


# ----------------------------------------------------------------------------- transforms


def _axis(z: Value, axis: int, what: str) -> int:
    r = _lrank(z)
    if not -r <= axis < r:
        raise ShapeError(what, f"dim {axis} out of range for a complex value of rank {r}", [("z", z.type)])
    return axis % r


def _size(z: Value, axis: int, what: str) -> int:
    n = z.type.shape[axis]
    if not isinstance(n, int):
        raise UnsupportedOpError(f"{what} along a symbolic dim ({n}) needs a fixed size here", code="TS861")
    return n


def _fft_along(E: Ops, z: Value, axis: int, inverse: bool) -> Value:
    """The unnormalized transform of pair value ``z`` along logical ``axis``."""
    r = _lrank(z)
    if axis == r - 1:
        return E.op("fft", z, inverse=inverse)
    perm = [d for d in range(r) if d != axis] + [axis, r]
    back = [0] * (r + 1)
    for i, d in enumerate(perm):
        back[d] = i
    y = E.op("fft", E.op("permute", z, dims=perm), inverse=inverse)
    return E.op("permute", y, dims=back)


def _resize(E: Ops, z: Value, axis: int, n: int, what: str) -> Value:
    """Trim or zero pad the logical ``axis`` of a pair value to ``n`` (the ``n`` of torch.fft)."""
    have = _size(z, axis, what)
    if n == have:
        return z
    if n < have:
        return E.op("slice", z, dim=axis, start=0, end=n, step=1)
    pads = [0, 0] * (_lrank(z) - axis) + [0, n - have]   # (before, after) from the last dim
    return E.op("pad", z, pads=pads, value=0.0)


def _scale(E: Ops, z: Value, factor: float) -> Value:
    return z if factor == 1.0 else E.op("mul", z, E.const(factor, z))


_NORMS = (None, "backward", "ortho", "forward")


def _norm_factor(norm: Optional[str], n: int, inverse: bool, what: str) -> float:
    if norm not in _NORMS:
        raise UnsupportedOpError(f"{what}: norm={norm!r} is not one of 'backward', 'ortho', 'forward'", code="TS860")
    if norm == "ortho":
        return 1.0 / math.sqrt(n)
    if (norm in (None, "backward")) == inverse:
        return 1.0 / n
    return 1.0


def c2c(E: Ops, z: Value, axes: Sequence[int], inverse: bool) -> Value:
    """Unnormalized complex transform along each logical axis, in the order given."""
    for a in axes:
        a = _axis(z, a, "fft")
        _size(z, a, "fft")
        z = _fft_along(E, z, a, inverse)
    return z


def r2c(E: Ops, x: Value, axes: Sequence[int], onesided: bool = True) -> Value:
    """Unnormalized real to complex transform: the last axis is transformed first and kept to
    n // 2 + 1 bins when ``onesided`` (as torch.fft.rfftn), then the other axes."""
    r = x.type.rank
    for a in axes:
        if not -r <= a < r:
            raise ShapeError("rfft", f"dim {a} out of range for a value of rank {r}", [("x", x.type)])
    axes = [a % r for a in axes]
    last = axes[-1]
    if not isinstance(x.type.shape[last], int):
        raise UnsupportedOpError(f"rfft along a symbolic dim ({x.type.shape[last]}) needs a fixed size here",
                                 code="TS861")
    if not onesided:
        return c2c(E, to_pair(E, x), [last] + axes[:-1], False)
    if last == r - 1:
        z = E.op("rfft", x)
    else:
        perm = [d for d in range(r) if d != last] + [last]
        z = E.op("rfft", E.op("permute", x, dims=perm))          # [others..., bins, 2]
        back = [0] * r
        for i, d in enumerate(perm):
            back[d] = i
        z = E.op("permute", z, dims=back + [r])
    return c2c(E, z, axes[:-1], False)


def c2r(E: Ops, z: Value, axes: Sequence[int], last_n: int) -> Value:
    """Unnormalized complex to real transform (torch.fft.irfftn): inverse complex transforms of all
    axes but the last, then the last axis read as the first n // 2 + 1 bins of a Hermitian spectrum
    of length ``last_n`` (missing bins are zero, extra bins ignored). The imaginary parts that a
    Hermitian spectrum cannot have (bin 0 and, for even n, bin n / 2) are ignored, as PyTorch does."""
    axes = [_axis(z, a, "irfft") for a in axes]
    z = c2c(E, z, axes[:-1], True)
    a = axes[-1]
    n = last_n
    if n < 1:
        raise UnsupportedOpError(f"irfft: invalid output length {n}", code="TS860")
    half = _resize(E, z, a, n // 2 + 1, "irfft")
    r = _lrank(half)
    if a == r - 1:
        return E.op("irfft", half, n=n)
    perm = [d for d in range(r) if d != a] + [a]
    back = [0] * r
    for i, d in enumerate(perm):
        back[d] = i
    y = E.op("irfft", E.op("permute", half, dims=perm + [r]), n=n)
    return E.op("permute", y, dims=back)


def _ns(z: Value, axes: Sequence[int], s: Optional[Sequence[int]]) -> List[int]:
    return [_size(z, a, "fft") for a in axes] if s is None else [int(v) for v in s]


def _default_axes(rank: int, dim, s, what: str) -> List[int]:
    if dim is None:
        if s is None:
            return list(range(rank))
        return list(range(rank - len(s), rank))
    if isinstance(dim, int):
        return [dim]
    if len(dim) == 0:
        raise UnsupportedOpError(f"{what}: an empty dim list is not supported", code="TS860")
    return [int(d) for d in dim]


def fftn(E: Ops, z: Value, s=None, dim=None, norm=None, inverse: bool = False) -> Value:
    """torch.fft.fftn (and fft, fft2 with one or two dims) of a pair value; ``inverse`` for ifftn."""
    axes = [_axis(z, a, "fft") for a in _default_axes(_lrank(z), dim, s, "fft")]
    if s is not None:
        for a, n in zip(axes, s):
            if n != -1:
                z = _resize(E, z, a, int(n), "fft")
    total = 1
    for a in axes:
        total *= _size(z, a, "fft")
    return _scale(E, c2c(E, z, axes, inverse), _norm_factor(norm, total, inverse, "fft"))


def ifftn(E: Ops, z: Value, s=None, dim=None, norm=None) -> Value:
    """torch.fft.ifftn of a pair value.

    Args:
        E: the op emitter.
        z: the pair value.
        s: the lengths of the transformed axes; None keeps them.
        dim: the axes; None takes the last ``len(s)`` or all.
        norm: the normalization, as torch.fft.

    Returns:
        The pair value.
    """
    return fftn(E, z, s, dim, norm, inverse=True)


def fft(E: Ops, z: Value, n=None, dim: int = -1, norm=None) -> Value:
    """torch.fft.fft of a pair value along one axis.

    Args:
        E: the op emitter.
        z: the pair value.
        n: the length of the transformed axis (cropped or zero padded); None keeps it.
        dim: the axis.
        norm: ``"backward"`` (default), ``"forward"`` or ``"ortho"``, as torch.fft.

    Returns:
        The pair value.
    """
    return fftn(E, z, None if n is None else [n], [dim], norm)


def ifft(E: Ops, z: Value, n=None, dim: int = -1, norm=None) -> Value:
    """torch.fft.ifft of a pair value along one axis.

    Args:
        E: the op emitter.
        z: the pair value.
        n: the length of the transformed axis (cropped or zero padded); None keeps it.
        dim: the axis.
        norm: ``"backward"`` (default), ``"forward"`` or ``"ortho"``, as torch.fft.

    Returns:
        The pair value.
    """
    return fftn(E, z, None if n is None else [n], [dim], norm, inverse=True)


def rfftn(E: Ops, x: Value, s=None, dim=None, norm=None) -> Value:
    """torch.fft.rfftn of a real value: a pair value with n // 2 + 1 bins on the last axis."""
    rank = x.type.rank
    axes = [d % rank for d in _default_axes(rank, dim, s, "rfft")]
    if s is not None:
        for a, n in zip(axes, s):
            if n != -1:
                x = parts(E, _resize(E, to_pair(E, x), a, int(n), "rfft"))[0]
    total = 1
    for a in axes:
        n = x.type.shape[a]
        if not isinstance(n, int):
            raise UnsupportedOpError(f"rfft along a symbolic dim ({n}) needs a fixed size here", code="TS861")
        total *= n
    return _scale(E, r2c(E, x, axes), _norm_factor(norm, total, False, "rfft"))


def rfft(E: Ops, x: Value, n=None, dim: int = -1, norm=None) -> Value:
    """torch.fft.rfft of a real value along one axis.

    Args:
        E: the op emitter.
        x: the real value.
        n: the length of the transformed axis (cropped or zero padded); None keeps it.
        dim: the axis.
        norm: ``"backward"`` (default), ``"forward"`` or ``"ortho"``, as torch.fft.

    Returns:
        The pair value with ``n // 2 + 1`` bins.
    """
    return rfftn(E, x, None if n is None else [n], [dim], norm)


def irfftn(E: Ops, z: Value, s=None, dim=None, norm=None) -> Value:
    """torch.fft.irfftn: real output; the last axis has length s[-1], default 2 (bins - 1)."""
    axes = [_axis(z, a, "irfft") for a in _default_axes(_lrank(z), dim, s, "irfft")]
    if s is not None:
        for a, n in zip(axes[:-1], s[:-1]):
            if n != -1:
                z = _resize(E, z, a, int(n), "irfft")
    last = 2 * (_size(z, axes[-1], "irfft") - 1) if s is None or s[-1] == -1 else int(s[-1])
    total = last
    for a in axes[:-1]:
        total *= _size(z, a, "irfft")
    return _scale(E, c2r(E, z, axes, last), _norm_factor(norm, total, True, "irfft"))


def irfft(E: Ops, z: Value, n=None, dim: int = -1, norm=None) -> Value:
    """torch.fft.irfft of a pair value along one axis.

    Args:
        E: the op emitter.
        z: the pair value.
        n: the length of the transformed axis (cropped or zero padded); None keeps it.
        dim: the axis.
        norm: ``"backward"`` (default), ``"forward"`` or ``"ortho"``, as torch.fft.

    Returns:
        The real value; its length is ``n``, by default ``2 * (bins - 1)``.
    """
    return irfftn(E, z, None if n is None else [n], [dim], norm)


# ----------------------------------------------------------------------------- windows, stft, istft


def hann_window(n: int, periodic: bool = True) -> torch.Tensor:
    """0.5 - 0.5 cos(2 pi k / N), N = n (periodic) or n - 1, in float64."""
    if n == 0:
        return torch.zeros(0, dtype=torch.float64)
    if n == 1:
        return torch.ones(1, dtype=torch.float64)
    big = n if periodic else n - 1
    k = torch.arange(n, dtype=torch.float64)
    return 0.5 - 0.5 * torch.cos(2.0 * math.pi * k / big)


def _window(E: Ops, window: Optional[Value], win_length: int, n_fft: int, like: Value, what: str) -> Value:
    """The window as a length n_fft vector: ones when absent, zero padded on both sides (the left
    gets (n_fft - win_length) // 2) when shorter, as torch.stft."""
    if window is None:
        w = E.table("window", torch.ones(win_length, dtype=torch.float64), like.type.dtype)
    else:
        w = window
        if w.type.rank != 1 or w.type.shape[0] != win_length:
            raise ShapeError(what, f"window must be 1D of length win_length={win_length}", [("window", w.type)])
    if win_length > n_fft or win_length < 1:
        raise UnsupportedOpError(f"{what}: win_length {win_length} must be in [1, n_fft={n_fft}]", code="TS860")
    left = (n_fft - win_length) // 2
    if win_length < n_fft:
        w = E.op("pad", w, pads=[left, n_fft - win_length - left], value=0.0)
    return w


def _pad_index(L: int, pad: int, mode: str) -> Optional[torch.Tensor]:
    """Source index of each sample of x padded by ``pad`` on both sides (None for constant mode)."""
    i = torch.arange(-pad, L + pad)
    if mode == "reflect":
        if pad >= L:
            raise UnsupportedOpError(f"stft: reflect padding {pad} must be smaller than the signal length {L}",
                                     code="TS860")
        period = 2 * (L - 1) if L > 1 else 1
        i = i.abs() % period
        return torch.where(i >= L, period - i, i)
    if mode == "replicate":
        return i.clamp(0, L - 1)
    if mode == "circular":
        if pad > L:
            raise UnsupportedOpError(f"stft: circular padding {pad} must not exceed the signal length {L}",
                                     code="TS860")
        return i % L
    if mode == "constant":
        return None
    raise UnsupportedOpError(f"stft: pad_mode={mode!r} is not supported", code="TS860")


def _i64(E: Ops, value: int) -> Value:
    return E.const(int(value), Value("_", TensorType(torch.int64, ()), "param"))


def _dim_value(E: Ops, d) -> Value:
    """A (symbolic) size as an int64 scalar of the program."""
    d = norm_dim(d)
    return _i64(E, d) if isinstance(d, int) else E.op("dim_scalar", expr=d, dtype=torch.int64)


def frame_index(E: Ops, count, hop: int, size: int, offset: int = 0) -> Value:
    """int64 [count, size]: entry [t, j] = t hop + j + offset. ``count`` may be symbolic."""
    t = E.op("arange", start=0, end=count, step=1, dtype=torch.int64)
    t = E.op("reshape", E.op("mul", t, _i64(E, hop)), shape=[count, 1])
    return E.op("add", t, E.table("frame_offsets", torch.arange(size) + offset, torch.int64))


def padded_source(E: Ops, i: Value, L, lo: int, hi: int, mode: str) -> Value:
    """For positions ``i`` in [-lo, L + hi) of a dim of symbolic size ``L`` padded in ``mode``: the
    position each one reads in [0, L). A run whose L is too short for the padding (PyTorch raises)
    gets the index L, which every backend reports as out of range."""
    size = _dim_value(E, L)
    last = _dim_value(E, sympy.sympify(L) - 1)
    need = 1
    if mode == "reflect":     # last - |last - |i||
        src = E.op("sub", last, E.op("abs", E.op("sub", last, E.op("abs", i))))
        need = max(lo, hi) + 1
    elif mode == "replicate":
        src = E.op("minimum", E.op("maximum", i, _i64(E, 0)), last)
    elif mode == "circular":
        src = E.op("remainder", i, size)
        need = max(lo, hi)
    else:
        raise UnsupportedOpError(f"pad mode {mode!r} is not supported on a symbolic dim", code="TS861")
    if need <= 1:
        return src
    return E.op("where", E.op("ge", size, _i64(E, need)), src, size)


def sym_pad(E: Ops, x: Value, axis: int, lo: int, hi: int, mode: str) -> Value:
    """reflect, replicate or circular padding of a dim of symbolic size."""
    L = x.type.shape[axis]
    i = E.op("arange", start=-lo, end=norm_dim(sympy.sympify(L) + hi), step=1, dtype=torch.int64)
    return E.op("index_select", x, padded_source(E, i, L, lo, hi, mode), dim=axis)


def _symbolic_frames(E: Ops, x: Value, t_axis: int, n_fft: int, hop: int, pad: int, pad_mode: str):
    """The frames of a signal of symbolic length: (x, flat index, frame count)."""
    L = x.type.shape[t_axis]
    frames = norm_dim(shapes._floor_div(norm_dim(sympy.sympify(L) + 2 * pad - n_fft), hop) + 1)
    if pad and pad_mode == "constant":
        x = E.op("pad", x, pads=[0, 0] * (x.type.rank - 1 - t_axis) + [pad, pad], value=0.0)
        idx = frame_index(E, frames, hop, n_fft)
    else:
        idx = frame_index(E, frames, hop, n_fft, -pad)
        if pad:
            idx = padded_source(E, idx, L, pad, pad, pad_mode)
    return x, E.op("reshape", idx, shape=[norm_dim(sympy.sympify(frames) * n_fft)]), frames


def stft(E: Ops, x: Value, n_fft: int, hop_length: Optional[int] = None, win_length: Optional[int] = None,
         window: Optional[Value] = None, center: bool = False, pad_mode: str = "reflect",
         normalized: bool = False, onesided: Optional[bool] = None, complex_input: bool = False) -> Value:
    """torch.stft with return_complex=True: x [..., L] real (or a pair value [..., L, 2] with
    ``complex_input``) to the pair value [..., bins, frames, 2]. Framing is one ``index_select`` with
    a constant index table (the center padding folded into it), then window, then the transform
    along the frame axis. A symbolic length computes the same index table at run time."""
    hop = hop_length if hop_length is not None else n_fft // 4
    win = win_length if win_length is not None else n_fft
    if hop < 1:
        raise UnsupportedOpError(f"stft: hop_length must be positive, got {hop}", code="TS860")
    t_axis = x.type.rank - (2 if complex_input else 1)
    L = x.type.shape[t_axis]
    pad = n_fft // 2 if center else 0
    if not isinstance(L, int):
        x, table, frames = _symbolic_frames(E, x, t_axis, n_fft, hop, pad, pad_mode)
    else:
        src = None
        if center:
            src = _pad_index(L, pad, pad_mode)
            if src is None:   # constant: zeros on both sides
                pads = [0, 0] * (x.type.rank - 1 - t_axis) + [pad, pad]
                x = E.op("pad", x, pads=pads, value=0.0)
        Lp = L + 2 * pad
        if Lp < n_fft:
            raise UnsupportedOpError(f"stft: n_fft={n_fft} is longer than the (padded) signal, {Lp} samples",
                                     code="TS860")
        frames = 1 + (Lp - n_fft) // hop
        idx = (torch.arange(frames) * hop).reshape(-1, 1) + torch.arange(n_fft).reshape(1, -1)
        if src is not None:
            idx = src[idx]
        table = E.table("stft_index", idx.reshape(-1).to(torch.int64), torch.int64)
    f = E.op("index_select", x, table, dim=t_axis)
    shape = list(x.type.shape[:t_axis]) + [frames, n_fft] + list(x.type.shape[t_axis + 1:])
    f = E.op("reshape", f, shape=shape)                          # [..., frames, n_fft(, 2)]
    w = _window(E, window, win, n_fft, x, "stft")
    if complex_input:
        z = E.op("mul", f, _unsq_last(E, w))
        z = c2c(E, z, [-1], False)
    else:
        f = E.op("mul", f, w)
        if onesided is None or onesided:
            z = r2c(E, f, [-1], onesided=True)
        else:
            z = c2c(E, to_pair(E, f), [-1], False)
    if normalized:
        z = _scale(E, z, 1.0 / math.sqrt(n_fft))
    r = _lrank(z)
    perm = list(range(r - 2)) + [r - 1, r - 2, r]               # [..., frames, bins] -> [..., bins, frames]
    return E.op("permute", z, dims=perm)


def _overlap_add(E: Ops, frames: Value, hop: int) -> Value:
    """sum over frames t of frame t placed at sample t * hop: frames [..., T, n] to [..., (T + R - 1) hop]
    with R = ceil(n / hop), as R shifted copies added in a fixed order (deterministic, no scatter)."""
    n = frames.type.shape[-1]
    T = frames.type.shape[-2]
    R = -(-n // hop)
    lead = list(frames.type.shape[:-2])
    if R * hop != n:
        frames = E.op("pad", frames, pads=[0, R * hop - n], value=0.0)
    if not isinstance(T, int):
        # output block b is the sum over r of piece r of frame b - r: one gather of the pieces, zeros
        # where that frame does not exist, one sum (no padding of a symbolic dim)
        count = norm_dim(T + R - 1)
        pieces = E.op("reshape", frames, shape=lead + [norm_dim(T * R), hop])
        t = E.op("sub", E.op("reshape", E.op("arange", start=0, end=count, step=1, dtype=torch.int64),
                             shape=[count, 1]), E.table("piece", torch.arange(R), torch.int64))     # b - r
        last = _dim_value(E, T - 1)
        inside = E.op("logical_and", E.op("ge", t, _i64(E, 0)), E.op("le", t, last))
        at = E.op("minimum", E.op("maximum", t, _i64(E, 0)), last)
        at = E.op("add", E.op("mul", at, _i64(E, R)), E.table("piece", torch.arange(R), torch.int64))
        got = E.op("index_select", pieces, E.op("reshape", at, shape=[norm_dim(count * R)]), dim=len(lead))
        got = E.op("reshape", got, shape=lead + [count, R, hop])
        got = E.op("where", E.op("reshape", inside, shape=[count, R, 1]), got, E.op("full_like", got, value=0.0))
        acc = E.op("sum", got, dims=[len(lead) + 1], keepdim=False)
        return E.op("reshape", acc, shape=lead + [norm_dim(count * hop)])
    blocks = E.op("reshape", frames, shape=lead + [T, R, hop])
    acc = None
    for r in range(R):
        part = E.op("select", blocks, dim=-2, index=r)            # [..., T, hop]
        part = E.op("pad", part, pads=[0, 0, r, R - 1 - r], value=0.0)
        acc = part if acc is None else E.op("add", acc, part)
    return E.op("reshape", acc, shape=lead + [norm_dim((T + R - 1) * hop)])


def _check_nola(data: Optional[torch.Tensor], win: int, n_fft: int, hop: int, T: int, start: int, stop: int) -> None:
    """torch.istft raises when the overlap added squared window is (near) zero at a kept sample, where
    the division has no answer. Same bar (1e-11), checked here whenever the window's data is known."""
    w = torch.ones(win, dtype=torch.float64) if data is None else data.detach().cpu().to(torch.float64)
    full = torch.zeros(n_fft, dtype=torch.float64)
    left = (n_fft - win) // 2
    full[left:left + win] = w
    env = torch.zeros(n_fft + hop * (T - 1), dtype=torch.float64)
    for t in range(T):
        env[t * hop:t * hop + n_fft] += full * full
    low = env[start:stop].abs().min().item()
    if not low > 1e-11:
        raise UnsupportedOpError(f"istft: the overlap added squared window is {low:.3g} at a kept sample, so the "
                                 "signal cannot be recovered there (torch.istft raises too); use center=True or "
                                 "a window and hop that overlap everywhere", code="TS860")


def _symbolic_trim(E: Ops, y: Value, env: Value, window, win: int, n_fft: int, hop: int, T, start: int,
                   center: bool, length) -> Value:
    """The end of istft when the frame count or ``length`` is symbolic. The overlap added squared
    window has three parts (its start, a period of ``hop`` in the middle, its end), all seen once T
    reaches 2 R + 1 with R = ceil(n_fft / hop), so checking every T up to 2 R + 2 checks every T.
    With a symbolic ``length`` the samples torch.istft keeps without one are checked."""
    R = -(-n_fft // hop)
    if window is None or E.known(window) is not None:
        data = None if window is None else E.known(window)
        for t in range(1, 2 * R + 3) if not isinstance(T, int) else [T]:
            total = n_fft + hop * (t - 1)
            stop = total - n_fft // 2 if center else total
            if isinstance(length, int):
                stop = min(total, start + length)
            if stop > start:
                _check_nola(data, win, n_fft, hop, t, start, stop)
    total = sympy.sympify(T) * hop + n_fft - hop                     # samples the frames give
    if length is None:
        at = E.op("arange", start=start, end=norm_dim(total - (n_fft // 2 if center else 0)), step=1,
                  dtype=torch.int64)
        return E.op("div", E.op("index_select", y, at, dim=y.type.rank - 1), E.op("index_select", env, at, dim=0))
    n = _dim_value(E, total - start)
    i = E.op("arange", start=0, end=length, step=1, dtype=torch.int64)
    inside = E.op("lt", i, n)
    at = E.op("add", E.op("minimum", i, E.op("sub", n, _i64(E, 1))), _i64(E, start))
    num = E.op("index_select", y, at, dim=y.type.rank - 1)
    den = E.op("index_select", env, at, dim=0)
    den = E.op("where", inside, den, E.op("full_like", den, value=1.0))
    out = E.op("div", num, den)
    return E.op("where", inside, out, E.op("full_like", out, value=0.0))


def istft(E: Ops, z: Value, n_fft: int, hop_length: Optional[int] = None, win_length: Optional[int] = None,
          window: Optional[Value] = None, center: bool = True, normalized: bool = False,
          onesided: Optional[bool] = None, length: Optional[int] = None) -> Value:
    """torch.istft with a real result: pair value [..., bins, frames, 2] (bins = n_fft // 2 + 1) to
    [..., samples]. Inverse real transform of each frame, window, overlap add (``_overlap_add``),
    divided by the overlap added squared window, trimmed by n_fft // 2 when ``center``."""
    hop = hop_length if hop_length is not None else n_fft // 4
    win = win_length if win_length is not None else n_fft
    if hop < 1:
        raise UnsupportedOpError(f"istft: hop_length must be positive, got {hop}", code="TS860")
    if onesided is False:
        raise UnsupportedOpError("istft with onesided=False (a two sided spectrum) is not supported yet", code="TS860")
    r = _lrank(z)
    if r < 2:
        raise ShapeError("istft", "input must be [..., bins, frames] complex", [("z", z.type)])
    bins, T = z.type.shape[r - 2], z.type.shape[r - 1]
    if bins != n_fft // 2 + 1:
        raise ShapeError("istft", f"a one sided spectrum of n_fft={n_fft} has {n_fft // 2 + 1} bins, got {bins}",
                         [("z", z.type)])
    perm = list(range(r - 2)) + [r - 1, r - 2, r]
    zt = E.op("permute", z, dims=perm)                           # [..., frames, bins, 2]
    frames = c2r(E, zt, [-1], n_fft)                              # [..., frames, n_fft], unnormalized
    factor = (1.0 / math.sqrt(n_fft)) if normalized else (1.0 / n_fft)
    frames = _scale(E, frames, factor)
    w = _window(E, window, win, n_fft, frames, "istft")
    y = _overlap_add(E, E.op("mul", frames, w), hop)
    wsq = E.op("expand", E.op("reshape", E.op("mul", w, w), shape=[1, n_fft]), shape=[T, n_fft])
    env = _overlap_add(E, wsq, hop)
    expected = n_fft + hop * (T - 1)
    start = n_fft // 2 if center else 0
    if not isinstance(T, int) or not (length is None or isinstance(length, int)):
        return _symbolic_trim(E, y, env, window, win, n_fft, hop, T, start, center, length)
    if length is not None:
        end = start + length
    else:
        end = expected - n_fft // 2 if center else expected
    stop = min(end, expected)
    if stop <= start:
        raise UnsupportedOpError(f"istft: no samples left after trimming (start {start}, end {stop})", code="TS860")
    if window is None or E.known(window) is not None:
        _check_nola(None if window is None else E.known(window), win, n_fft, hop, T, start, stop)
    y = E.op("slice", y, dim=-1, start=start, end=stop, step=1)
    env = E.op("slice", env, dim=-1, start=start, end=stop, step=1)
    y = E.op("div", y, env)
    if end > stop:
        y = E.op("pad", y, pads=[0, end - stop], value=0.0)
    return y


# ----------------------------------------------------------------------------- the compiled lowering
#
# The compiler (compiler/coverage_rules.py, lower_composites) writes each ``fft`` node of a fixed
# length as stages of ordinary IR ops, so it runs on Truestar's own matmul kernels instead of the
# float64 fallback. Same decomposition as ``_dft`` with a larger radix: n = p m with p the product of
# the smallest prime factors while it stays at most RADIX_MAX; the p subsequences are transformed
# recursively, then one batched matmul per stage applies the twiddles and the length p DFT together
# (for each k1 a real [2p, 2p] matrix of the coefficients w_n^(r (k1 + m k2))). A length of at most
# DIRECT_MAX is one matmul with the [2n, 2n] DFT matrix. Every sum has the fixed order of the
# matmul kernel, so a compiled transform is deterministic run to run.

RADIX_MAX = 16
DIRECT_MAX = 64


def _radix(n: int) -> int:
    p = 1
    rest = n
    while rest > 1:
        f = _first_factor(rest)
        if p > 1 and p * f > RADIX_MAX:
            break
        p *= f
        rest //= f
        if p >= RADIX_MAX:
            break
    return p


def _block_matrix(c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """[..., P, Q] complex coefficients (c + i s) as the real [..., 2P, 2Q] matrix M with
    (re, im) rows of the input and (re, im) columns of the output: out = in @ M."""
    P, Q = c.shape[-2], c.shape[-1]
    M = torch.zeros(*c.shape[:-2], 2 * P, 2 * Q, dtype=torch.float64)
    M[..., 0::2, 0::2] = c
    M[..., 1::2, 0::2] = -s
    M[..., 0::2, 1::2] = s
    M[..., 1::2, 1::2] = c
    return M


def _stage_table(e, name: str, data: torch.Tensor, dtype: torch.dtype) -> Value:
    v = Value(e.fresh(f"{e.prefix}{name}"), TensorType(dtype, tuple(data.shape)), "param")
    e.params.append(v)
    e.param_data[v.name] = declared_data(data, dtype)
    return v


def _stages(e, z: Value, n: int, inverse: bool) -> Value:
    lead = list(z.type.shape[:-2])
    L = len(lead)
    dtype = z.type.dtype
    if n == 1:
        return z
    p = n if n <= DIRECT_MAX else _radix(n)
    if p == n:
        c, s = _square_table(n, inverse)
        W = _stage_table(e, f"dft{n}", _block_matrix(c, s), dtype)
        y = e.op("matmul", e.op("reshape", z, shape=lead + [1, 2 * n]), W)
        return e.op("reshape", y, shape=lead + [n, 2])
    m = n // p
    swap = list(range(L)) + [L + 1, L, L + 2]
    sub = e.op("permute", e.op("reshape", z, shape=lead + [m, p, 2]), dims=swap)     # [..., p, m, 2]
    y = _stages(e, sub, m, inverse)                                                  # along m
    y = e.op("reshape", e.op("permute", y, dims=swap), shape=lead + [m, 1, 2 * p])   # [..., m, 1, 2p]
    r = torch.arange(p).reshape(1, -1, 1)
    k = torch.arange(m).reshape(-1, 1, 1) + m * torch.arange(p).reshape(1, 1, -1)    # k1 + m k2
    c, s = _cos_sin(r * k, n, inverse)                                               # [m, p (r), p (k2)]
    M = _stage_table(e, f"stage{n}", _block_matrix(c, s), dtype)                     # [m, 2p, 2p]
    y = e.op("reshape", e.op("matmul", y, M), shape=lead + [m, p, 2])                # [..., k1, k2, 2]
    return e.op("reshape", e.op("permute", y, dims=swap), shape=lead + [n, 2])       # k = k2 m + k1


def _edge_mask(n: int) -> torch.Tensor:
    """bool [n // 2 + 1, 2]: True at the imaginary parts a real transform does not have."""
    return real_bin_weights(n) == 0


def _clear_edges(e, z: Value, n: int) -> Value:
    """+0 at those imaginary parts. A matmul column of zeros would leave 0 * inf = nan there, or -0
    for a negative signal, and ``angle`` of (negative, -0) is -pi where the reference says +pi."""
    mask = _stage_table(e, f"edges{n}", _edge_mask(n), torch.bool)
    return e.op("where", mask, e.op("full_like", z, value=0.0), z)


def _re_im(e, z: Value) -> Tuple[Value, Value]:
    return e.op("select", z, dim=-1, index=0), e.op("select", z, dim=-1, index=1)


def _pair_of(e, re: Value, im: Value) -> Value:
    s = list(re.type.shape) + [1]
    return e.op("cat", e.op("reshape", re, shape=s), e.op("reshape", im, shape=s), dim=-1)


def _rfft_stages(e, x: Value, n: int) -> Value:
    """rfft of a real [..., n]. Up to DIRECT_MAX: one matmul with the real [n, 2 bins] matrix, a
    quarter of the complex form's. Even n above: the n / 2 complex points z[j] = x[2 j] + i x[2 j + 1]
    (a reshape in the pair layout) are transformed and split, X[k] = E[k] + w^k O[k] with
    E = (Z[k] + conj Z[m - k]) / 2 and O = (Z[k] - conj Z[m - k]) / 2i. Odd n above: the complex form."""
    lead = list(x.type.shape[:-1])
    dtype = x.type.dtype
    bins = n // 2 + 1
    if n <= DIRECT_MAX:
        c, s = _cos_sin(torch.arange(n).reshape(-1, 1) * torch.arange(bins).reshape(1, -1), n, False)
        W = _stage_table(e, f"rdft{n}", torch.stack([c, s], dim=-1).reshape(n, 2 * bins), dtype)
        y = e.op("matmul", e.op("reshape", x, shape=lead + [1, n]), W)
        return _clear_edges(e, e.op("reshape", y, shape=lead + [bins, 2]), n)
    if n % 2:
        z = _stages(e, _pair_of(e, x, e.op("full_like", x, value=0.0)), n, False)
        return _clear_edges(e, e.op("slice", z, dim=len(lead), start=0, end=bins, step=1), n)
    m = n // 2
    Z = _stages(e, e.op("reshape", x, shape=lead + [m, 2]), m, False)
    k = torch.arange(bins)
    d = len(lead)
    first = e.op("slice", Z, dim=d, start=0, end=1, step=1)
    ar, ai = _re_im(e, e.op("cat", Z, first, dim=d))                                 # Z[k mod m]
    br, bi = _re_im(e, e.op("cat", first, e.op("flip", Z, dims=[d]), dim=d))         # Z[(m - k) mod m]
    c, s = _cos_sin(k, n, False)
    c, s = _stage_table(e, f"rfft_cos{n}", c / 2, dtype), _stage_table(e, f"rfft_sin{n}", s / 2, dtype)
    half = _stage_table(e, "half", torch.tensor(0.5, dtype=torch.float64), dtype)
    o_r, o_i = e.op("add", ai, bi), e.op("sub", br, ar)                 # 2 O
    re = e.op("add", e.op("mul", e.op("add", ar, br), half),
              e.op("sub", e.op("mul", c, o_r), e.op("mul", s, o_i)))
    im = e.op("add", e.op("mul", e.op("sub", ai, bi), half),
              e.op("add", e.op("mul", c, o_i), e.op("mul", s, o_r)))
    return _clear_edges(e, _pair_of(e, re, im), n)


def _irfft_stages(e, z: Value, n: int) -> Value:
    """The unnormalized irfft of [..., n // 2 + 1, 2], the same three forms as ``_rfft_stages``: even n
    above DIRECT_MAX transforms Z[k] = (X[k] + conj X[m - k]) + i w^-k (X[k] - conj X[m - k]), whose
    n / 2 complex results are the output samples in pairs."""
    lead = list(z.type.shape[:-2])
    dtype = z.type.dtype
    bins = n // 2 + 1
    z = _clear_edges(e, z, n)
    if n <= DIRECT_MAX:
        c, s = _cos_sin(torch.arange(bins).reshape(-1, 1) * torch.arange(n).reshape(1, -1), n, True)
        w = real_bin_weights(n)[:, :1]
        W = _stage_table(e, f"irdft{n}", torch.stack([w * c, -w * s], dim=1).reshape(2 * bins, n), dtype)
        y = e.op("matmul", e.op("reshape", z, shape=lead + [1, 2 * bins]), W)
        return e.op("reshape", y, shape=lead + [n])
    if n % 2:
        tail = e.op("slice", z, dim=len(lead), start=1, end=n - n // 2, step=1)
        tr, ti = _re_im(e, e.op("flip", tail, dims=[len(lead)]))
        full = e.op("cat", z, _pair_of(e, tr, e.op("neg", ti)), dim=len(lead))
        return _re_im(e, _stages(e, full, n, True))[0]
    m = n // 2
    k = torch.arange(m)
    d = len(lead)
    ar, ai = _re_im(e, e.op("slice", z, dim=d, start=0, end=m, step=1))
    br, bi = _re_im(e, e.op("flip", e.op("slice", z, dim=d, start=1, end=bins, step=1), dims=[d]))   # X[m - k]
    c, s = _cos_sin(k, n, True)
    c, s = _stage_table(e, f"irfft_cos{n}", c, dtype), _stage_table(e, f"irfft_sin{n}", s, dtype)
    d_r, d_i = e.op("sub", ar, br), e.op("add", ai, bi)                 # X[k] - conj X[m - k]
    re = e.op("sub", e.op("add", ar, br), e.op("add", e.op("mul", c, d_i), e.op("mul", s, d_r)))
    im = e.op("add", e.op("sub", ai, bi), e.op("sub", e.op("mul", c, d_r), e.op("mul", s, d_i)))
    return e.op("reshape", _stages(e, _pair_of(e, re, im), m, True), shape=lead + [n])


def stage_radices(n: int) -> List[int]:
    """The radix of each matmul stage ``_stages`` writes for a complex transform of length n."""
    out = []
    while n > 1:
        p = n if n <= DIRECT_MAX else _radix(n)
        out.append(p)
        n //= p
    return out


def error_bound(op: str, n: int, dtype: torch.dtype = torch.float32, tables_only: bool = False) -> float:
    """A first order worst case bound on ``|computed - exact|_2 / |exact|_2`` of the compiled ``op``
    ("fft", "rfft", "irfft") of length n, whose stage tables and arithmetic are ``dtype`` with unit
    roundoff u. ``tables_only``: the part that comes from storing the tables in ``dtype`` (exact
    arithmetic on rounded tables).

    One radix p stage multiplies by real [2p, 2p] blocks M that are sqrt(p) times orthogonal, with
    Frobenius norm p sqrt(2). Rounding the entries moves M by at most u |M|_F, and a dot product of
    2p terms in any order is off by at most 2p u |M| |x|, so the stage adds sqrt(2p) u (tables) and
    sqrt(2p) 2p u (arithmetic) relative to its output; stages add up because each keeps relative 2
    norms. The direct real matrices ([n, 2 bins] and [2 bins, n]) and the split of the packed forms
    are bounded the same way (docs/IR.md)."""
    u = torch.finfo(dtype).eps / 2
    arith = 0.0 if tables_only else 1.0

    def complex_stages(m: int) -> float:
        return sum(math.sqrt(2 * p) * (1 + arith * 2 * p) for p in stage_radices(m))

    bins = n // 2 + 1
    if op == "fft":
        total = complex_stages(n)
    elif n <= DIRECT_MAX:
        total = math.sqrt(2 * bins) * (1 + arith * n) if op == "rfft" else \
            2 * math.sqrt(bins) * (1 + arith * 2 * bins)
    elif n % 2:
        total = math.sqrt(2) * complex_stages(n)
    elif op == "rfft":     # sqrt 2: from a full norm to the one sided one; the split: 5 roundings, 1 from the table
        total = math.sqrt(2) * complex_stages(n // 2) + 4 * math.sqrt(2) * (1 + arith * 4)
    else:
        total = complex_stages(n // 2) + 4 * (1 + arith * 4)
    return total * u


def lower_rfft(e, node) -> None:
    (x,) = node.inputs
    n = x.type.shape[-1]
    if not isinstance(n, int):
        raise UnsupportedOpError(f"rfft of a symbolic length ({n}) keeps the fallback", code="TS2170")
    e.op("reshape", _rfft_stages(e, x, n), shape=list(node.output.type.shape), out=node.output)


def lower_irfft(e, node) -> None:
    e.op("reshape", _irfft_stages(e, node.inputs[0], node.attrs["n"]), shape=list(node.output.type.shape),
         out=node.output)


def lower_fft(e, node) -> None:
    """Write one ``fft`` node as matmul stages (see above); the node's output value is kept."""
    (x,) = node.inputs
    n = x.type.shape[-2]
    if not isinstance(n, int):
        raise UnsupportedOpError(f"fft of a symbolic length ({n}) keeps the fallback", code="TS2170")
    y = _stages(e, x, n, bool(node.attrs["inverse"]))
    e.op("reshape", y, shape=list(node.output.type.shape), out=node.output)
