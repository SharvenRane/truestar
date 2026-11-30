"""Importer handlers for complex values, torch.fft, torch.stft and torch.istft (ir/fft.py).

A node that reads or produces a complex tensor is converted by ``COMPLEX_HANDLERS`` (importer.py
routes it here), never by a real handler: a complex value is a pair layout value ``[..., 2]``,
one rank more than PyTorch's. Three kinds of handler:

* ops written for complex values (multiply, divide, abs, angle, exp, conj, the casts, every
  ``aten.fft_*`` op, the primitive ``_fft_c2c``, ``_fft_r2c``, ``_fft_c2r``, stft, istft);
* ops linear in their float operands (views, slices, cat, sums, add, sub, neg, ...): the real
  handler runs once on the real parts and once on the imaginary parts, and the results are joined.
  A real float operand next to a complex one is first made complex (zero imaginary part);
  integer and bool operands (indices, masks) are passed to both runs unchanged;
* anything else on a complex value is refused by name before any work, like every unknown op.
"""

from __future__ import annotations

import math
from numbers import Number
from typing import Any, Dict, List

import sympy
import torch

from . import fft as F
from .core import TensorType, UnsupportedOpError, Value, declared_data, norm_dim
from .shapes import _floor_div
from .importer import COMPLEX_HANDLERS, HANDLERS, _Ctx, _describe, _is_complex, _unsupported


def _ops(c: _Ctx) -> F.Ops:
    def table(name, data, dtype):
        v = Value(c.fresh(name), TensorType(dtype, tuple(data.shape)), "param")
        c.params.append(v)
        c.param_data[v.name] = declared_data(data, dtype)
        return v
    return F.Ops(lambda name, *ins, **attrs: c.emit(name, list(ins), **attrs), c.const, table,
                 lambda v: c.param_data.get(v.name) if v.kind == "param" else None)


def cx(*names: str):
    def deco(fn):
        for n in names:
            COMPLEX_HANDLERS[n] = fn
        return fn
    return deco


def _arg_complex(c: _Ctx, x: Any) -> bool:
    return isinstance(x, torch.fx.Node) and _is_complex(x)


def _pair(c: _Ctx, x: Any) -> Value:
    """Operand ``x`` as a pair layout value (a real tensor gets a zero imaginary part)."""
    v = c.tensor(x)
    return v if _arg_complex(c, x) else F.to_pair(_ops(c), v)


def _out_real_dtype(c: _Ctx) -> torch.dtype:
    return F.real_dtype_of(c.node.meta["val"].dtype)


# ----------------------------------------------------------------------------- linear ops, per part


def _componentwise(tname: str):
    def fn(c: _Ctx, a: Dict[str, Any]):
        node = c.node
        E = _ops(c)
        floats = [n for n in node.all_input_nodes
                  if isinstance(n.meta.get("val"), torch.Tensor) and
                  (n.meta["val"].dtype.is_complex or n.meta["val"].dtype.is_floating_point)]
        saved = {n.name: c.env[n.name] for n in floats}
        pairs = {n.name: (saved[n.name] if _is_complex(n) else F.to_pair(E, saved[n.name])) for n in floats}
        # the real handler sees real values and real metadata (a handler may read the dtype torch
        # recorded, a cat casts to it): each complex fake tensor is replaced by its real part
        metas = {n: n.meta["val"] for n in [node] + floats if _is_complex(n)}
        results = []
        try:
            for n, v in metas.items():
                n.meta["val"] = v.real
            for k in (0, 1):
                for n in floats:
                    c.env[n.name] = c.emit("select", [pairs[n.name]], dim=-1, index=k)
                results.append(HANDLERS[tname](c, a))
        finally:
            c.env.update(saved)
            for n, v in metas.items():
                n.meta["val"] = v
        re, im = results
        if isinstance(re, (list, tuple)):
            return type(re)(F.join(E, r, i) if isinstance(r, Value) else r for r, i in zip(re, im))
        return F.join(E, re, im)
    return fn


_COMPONENTWISE = (
    "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default", "aten.permute.default",
    "aten.transpose.int", "aten.t.default", "aten.unsqueeze.default", "aten.squeeze.dim", "aten.squeeze.dims",
    "aten.squeeze.default", "aten.slice.Tensor", "aten.select.int", "aten.clone.default",
    "aten.contiguous.default", "aten.alias.default", "aten.detach.default", "aten.lift_fresh_copy.default",
    "aten.expand.default", "aten.flip.default", "aten.cat.default", "aten.stack.default",
    "aten.sum.dim_IntList", "aten.sum.default", "aten.mean.dim", "aten.mean.default", "aten.pad.default",
    "aten.constant_pad_nd.default", "aten.index_select.default", "aten.index.Tensor", "aten.roll.default",
    "aten.narrow.default", "aten.repeat.default", "aten.flatten.using_ints", "aten.unflatten.int",
    "aten.split.Tensor", "aten.split_with_sizes.default", "aten.unbind.int", "aten.chunk.default",
    "aten.neg.default", "aten.where.self", "aten.zeros_like.default", "aten.unfold.default",
    "aten.index_put.default", "aten.movedim.int", "aten.swapaxes.default",
)


def _register_componentwise():
    for name in _COMPONENTWISE:
        if name in HANDLERS and HANDLERS[name] is not None:
            COMPLEX_HANDLERS.setdefault(name, _componentwise(name))


_register_componentwise()


# ----------------------------------------------------------------------------- arithmetic


def _scalar_parts(v: Number):
    z = complex(v)
    return z.real, z.imag


def _with_scalar(c: _Ctx, x: Value, x_complex: bool, s: Number, op: str) -> Value:
    """x (op) s for a Python number s, x real or complex."""
    E = _ops(c)
    sr, si = _scalar_parts(s)
    if not x_complex:
        x = F.to_pair(E, x)
    xr, xi = F.parts(E, x)
    if op in ("add", "sub"):
        re = E.op(op, xr, E.const(sr, xr))
        im = xi if si == 0.0 else E.op(op, xi, E.const(si, xi))
        return F.join(E, re, im)
    if op == "mul":
        if si == 0.0:
            return F.join(E, E.op("mul", xr, E.const(sr, xr)), E.op("mul", xi, E.const(sr, xi)))
        re = E.op("sub", E.op("mul", xr, E.const(sr, xr)), E.op("mul", xi, E.const(si, xi)))
        im = E.op("add", E.op("mul", xr, E.const(si, xr)), E.op("mul", xi, E.const(sr, xi)))
        return F.join(E, re, im)
    if op == "div":
        if si == 0.0:
            return F.join(E, E.op("div", xr, E.const(sr, xr)), E.op("div", xi, E.const(sr, xi)))
        inv = 1.0 / complex(sr, si)
        return _with_scalar(c, x, True, inv, "mul")
    raise AssertionError(op)


@cx("aten.mul.Tensor", "aten.mul.Scalar")
def _mul(c, a):
    E = _ops(c)
    x, y = a["self"], a["other"]
    if not isinstance(y, torch.fx.Node):
        return _with_scalar(c, c.tensor(x), _arg_complex(c, x), y, "mul")
    if not isinstance(x, torch.fx.Node):
        return _with_scalar(c, c.tensor(y), _arg_complex(c, y), x, "mul")
    xc, yc = _arg_complex(c, x), _arg_complex(c, y)
    if xc and yc:
        return F.cmul(E, c.tensor(x), c.tensor(y))
    z, r = (c.tensor(x), c.tensor(y)) if xc else (c.tensor(y), c.tensor(x))
    zr, zi = F.parts(E, z)
    return F.join(E, E.op("mul", zr, r), E.op("mul", zi, r))


@cx("aten.div.Tensor", "aten.div.Scalar")
def _div(c, a):
    E = _ops(c)
    x, y = a["self"], a["other"]
    if not isinstance(y, torch.fx.Node):
        return _with_scalar(c, c.tensor(x), _arg_complex(c, x), y, "div")
    if not _arg_complex(c, y):
        zr, zi = F.parts(E, c.tensor(x))
        r = c.tensor(y)
        return F.join(E, E.op("div", zr, r), E.op("div", zi, r))
    return F.cdiv(E, _pair(c, x), c.tensor(y))


def _addsub(op: str):
    def fn(c, a):
        x, y = a["self"], a["other"]
        alpha = a.get("alpha", 1)
        if not isinstance(y, torch.fx.Node):
            return _with_scalar(c, c.tensor(x), _arg_complex(c, x), y * alpha, op)
        E = _ops(c)
        px, py = _pair(c, x), _pair(c, y)
        if alpha != 1:
            py = _with_scalar(c, py, True, alpha, "mul")
        xr, xi = F.parts(E, px)
        yr, yi = F.parts(E, py)
        return F.join(E, E.op(op, xr, yr), E.op(op, xi, yi))
    return fn


COMPLEX_HANDLERS["aten.add.Tensor"] = COMPLEX_HANDLERS["aten.add.Scalar"] = _addsub("add")
COMPLEX_HANDLERS["aten.sub.Tensor"] = COMPLEX_HANDLERS["aten.sub.Scalar"] = _addsub("sub")


@cx("aten.abs.default")
def _abs(c, a):
    return F.cabs(_ops(c), c.tensor(a["self"]))


@cx("aten.angle.default")
def _angle(c, a):
    return F.angle(_ops(c), c.tensor(a["self"]))


@cx("aten.exp.default")
def _exp(c, a):
    return F.cexp(_ops(c), c.tensor(a["self"]))


@cx("aten.polar.default")
def _polar(c, a):
    E = _ops(c)
    mag, ang = c.tensor(a["abs"]), c.tensor(a["angle"])
    return F.polar(E, mag, ang)


@cx("aten.complex.default")
def _complex(c, a):
    E = _ops(c)
    re, im = c.tensor(a["real"]), c.tensor(a["imag"])
    if not re.type.same_as(im.type):   # broadcast both to the result shape
        shape = list(c.meta_type(c.node.meta["val"]).shape[:-1])
        re = E.op("add", re, E.op("full", shape=shape, value=0.0, dtype=re.type.dtype))
        im = E.op("add", im, E.op("full", shape=shape, value=0.0, dtype=im.type.dtype))
    return F.join(E, re, im)


@cx("aten.conj.default", "aten._conj.default", "aten.conj_physical.default")
def _conj(c, a):
    return F.conj(_ops(c), c.tensor(a["self"]))


@cx("aten.resolve_conj.default", "aten.resolve_neg.default", "aten.view_as_real.default",
    "aten.view_as_complex.default", "aten.view_as_real_copy.default", "aten.view_as_complex_copy.default")
def _same(c, a):
    """The pair layout is torch.view_as_real, so these change nothing."""
    return c.tensor(a["self"])


@cx("aten.real.default")
def _real(c, a):
    return F.parts(_ops(c), c.tensor(a["self"]))[0]


@cx("aten.imag.default")
def _imag(c, a):
    return F.parts(_ops(c), c.tensor(a["self"]))[1]


@cx("aten._to_copy.default", "aten.to.dtype", "aten.to.dtype_layout", "aten.to.device")
def _to(c, a):
    E = _ops(c)
    x = c.tensor(a["self"])
    out = c.node.meta["val"].dtype
    if _arg_complex(c, a["self"]):
        if out.is_complex:
            rd = F.real_dtype_of(out)
            return x if x.type.dtype == rd else c.emit("cast", [x], dtype=rd)
        re = F.parts(E, x)[0]   # complex to real keeps the real part, as PyTorch (it warns)
        return re if re.type.dtype == out else c.emit("cast", [re], dtype=out)
    rd = F.real_dtype_of(out)
    if x.type.dtype != rd:
        x = c.emit("cast", [x], dtype=rd)
    return F.to_pair(E, x)


@cx("aten._assert_tensor_metadata.default")
def _assert_meta(c, a):
    x = c.tensor(a["a"])
    want = a.get("dtype")
    if want is not None and want.is_complex and F.real_dtype_of(want) != x.type.dtype:
        raise UnsupportedOpError(f"internal error: {_describe(c.node)} asserts dtype {want} but the IR has {x.type}")
    return None


# ----------------------------------------------------------------------------- torch.fft


def _norm_scale(E, z, normalization: int, total: int):
    if normalization == 0:
        return z
    if normalization == 1:
        return E.op("mul", z, E.const(1.0 / math.sqrt(total), z))
    if normalization == 2:
        return E.op("mul", z, E.const(1.0 / total, z))
    raise UnsupportedOpError(f"unknown FFT normalization {normalization}")


def _sizes(shape, dims):
    total = 1
    for d in dims:
        n = shape[d]
        if not isinstance(n, int):
            raise UnsupportedOpError(f"FFT along a symbolic dim ({n}) needs a fixed size")
        total *= n
    return total


@cx("aten._fft_c2c.default")
def _fft_c2c(c, a):
    E = _ops(c)
    z = c.tensor(a["self"])
    dims = list(a["dim"])
    y = F.c2c(E, z, dims, inverse=not a["forward"])
    return _norm_scale(E, y, a["normalization"], _sizes(z.type.shape, [d % (z.type.rank - 1) for d in dims]))


@cx("aten._fft_r2c.default")
def _fft_r2c(c, a):
    E = _ops(c)
    x = c.tensor(a["self"])
    dims = [d % x.type.rank for d in a["dim"]]
    y = F.r2c(E, x, dims, onesided=a["onesided"])
    return _norm_scale(E, y, a["normalization"], _sizes(x.type.shape, dims))


@cx("aten._fft_c2r.default")
def _fft_c2r(c, a):
    E = _ops(c)
    z = c.tensor(a["self"])
    r = z.type.rank - 1
    dims = [d % r for d in a["dim"]]
    n = int(a["last_dim_size"])
    y = F.c2r(E, z, dims, n)
    total = n * _sizes(z.type.shape, dims[:-1])
    return _norm_scale(E, y, a["normalization"], total)


def _complex_in(c, a, key="self"):
    return _pair(c, a[key])


@cx("aten.fft_fft.default", "aten.fft_ifft.default")
def _fft1(c, a):
    E = _ops(c)
    inverse = str(c.node.target) == "aten.fft_ifft.default"
    n = a.get("n")
    return F.fftn(E, _complex_in(c, a), None if n is None else [n], [a["dim"]], a.get("norm"), inverse)


@cx("aten.fft_fft2.default", "aten.fft_ifft2.default", "aten.fft_fftn.default", "aten.fft_ifftn.default")
def _fftn(c, a):
    E = _ops(c)
    inverse = "ifft" in str(c.node.target)
    return F.fftn(E, _complex_in(c, a), a.get("s"), a.get("dim"), a.get("norm"), inverse)


@cx("aten.fft_rfft.default")
def _rfft(c, a):
    n = a.get("n")
    return F.rfftn(_ops(c), c.tensor(a["self"]), None if n is None else [n], [a["dim"]], a.get("norm"))


@cx("aten.fft_rfft2.default", "aten.fft_rfftn.default")
def _rfftn(c, a):
    return F.rfftn(_ops(c), c.tensor(a["self"]), a.get("s"), a.get("dim"), a.get("norm"))


@cx("aten.fft_irfft.default")
def _irfft(c, a):
    n = a.get("n")
    return F.irfftn(_ops(c), _complex_in(c, a), None if n is None else [n], [a["dim"]], a.get("norm"))


@cx("aten.fft_irfft2.default", "aten.fft_irfftn.default")
def _irfftn(c, a):
    return F.irfftn(_ops(c), _complex_in(c, a), a.get("s"), a.get("dim"), a.get("norm"))


# ----------------------------------------------------------------------------- stft, istft, windows


def _stft(c, a):
    if a.get("align_to_window"):
        _unsupported(c, "stft with align_to_window=True is not supported yet")
    E = _ops(c)
    complex_input = _arg_complex(c, a["self"])
    x = c.tensor(a["self"])
    window = c.tensor(a["window"]) if a.get("window") is not None else None
    try:
        return F.stft(E, x, a["n_fft"], a.get("hop_length"), a.get("win_length"), window,
                      center=bool(a.get("center", False)), pad_mode=a.get("pad_mode", "reflect"),
                      normalized=bool(a["normalized"]), onesided=a.get("onesided"), complex_input=complex_input)
    except UnsupportedOpError as e:
        _unsupported(c, str(e))


def _istft(c, a):
    if a.get("return_complex"):
        _unsupported(c, "istft with return_complex=True is not supported yet")
    E = _ops(c)
    window = c.tensor(a["window"]) if a.get("window") is not None else None
    try:
        return F.istft(E, c.tensor(a["self"]), a["n_fft"], a.get("hop_length"), a.get("win_length"), window,
                       center=bool(a["center"]), normalized=bool(a["normalized"]), onesided=a.get("onesided"),
                       length=None if a.get("length") is None else c.dim(a["length"]))
    except UnsupportedOpError as e:
        _unsupported(c, str(e))


for _n in ("aten.stft.default", "aten.stft.center"):
    COMPLEX_HANDLERS[_n] = HANDLERS[_n] = _stft   # return_complex=False gives a real [..., 2] result
COMPLEX_HANDLERS["aten.istft.default"] = _istft


# ----------------------------------------------------------------------------- real ops added with these


def _angle_real(c, a):
    """torch.angle of a real tensor: pi where x < 0, else 0, nan where x is nan."""
    E = _ops(c)
    x = c.tensor(a["self"])
    if not x.type.dtype.is_floating_point:
        x = c.emit("cast", [x], dtype=torch.get_default_dtype())
    pi = E.op("full_like", x, value=math.pi)
    nil = E.op("full_like", x, value=0.0)
    r = E.op("where", E.op("lt", x, E.const(0.0, x)), pi, nil)
    return E.op("where", E.op("ne", x, x), x, r)


# torch.atan2 and torch.hann_window of real tensors: importer_current.py (no float64 fallback when
# compiled; torch's own table bits)
HANDLERS["aten.angle.default"] = _angle_real


def _unfold(c, a):
    """x.unfold(dim, size, step): windows of ``size`` every ``step`` along dim, as a new last dim
    (one index_select, then a permute); the dim may be symbolic."""
    x = c.tensor(a["self"])
    r = x.type.rank
    d = a["dimension"] % max(r, 1)
    size, step = int(a["size"]), int(a["step"])
    L = x.type.shape[d] if r else 1
    if step < 1 or (isinstance(L, int) and size > L):
        _unsupported(c, f"unfold size {size}, step {step} does not fit a dim of {L}")
    E = _ops(c)
    count = norm_dim(_floor_div(norm_dim(sympy.sympify(L) - size), step) + 1)
    if isinstance(L, int):
        idx = ((torch.arange(count) * step).reshape(-1, 1) + torch.arange(size).reshape(1, -1)).reshape(-1)
        at = E.table("unfold_index", idx.to(torch.int64), torch.int64)
    else:
        at = E.op("reshape", F.frame_index(E, count, step, size), shape=[norm_dim(count * size)])
    y = c.emit("index_select", [x, at], dim=d)
    shape = list(x.type.shape[:d]) + [count, size] + list(x.type.shape[d + 1:])
    y = c.emit("reshape", [y], shape=shape)
    perm = list(range(d + 1)) + list(range(d + 2, r + 1)) + [d + 1]
    return y if perm == list(range(r + 1)) else c.emit("permute", [y], dims=perm)


HANDLERS["aten.unfold.default"] = _unfold
COMPLEX_HANDLERS.setdefault("aten.unfold.default", _componentwise("aten.unfold.default"))
