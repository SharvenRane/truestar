"""Reference interpreter: slow, obviously correct, float64.

Every floating point value is computed in float64 on CPU. Torch is used only for basic arithmetic
(elementwise math, sums, matmul, indexing). Composite ops are written from their textbook formulas
instead of calling the fused PyTorch op, so this reference does not share a bug with PyTorch's
fused kernels:

* conv2d is a sum over kernel taps of strided slices times weights, not ``F.conv2d``;
* batch norm, layer norm, softmax, gelu, hardswish, silu, attention and pooling are written out.

After every node the interpreter checks the produced tensor's shape and dtype against the type the
IR declared, so a wrong shape rule or a wrong kernel can never pass silently.
"""

from __future__ import annotations

import math
import platform
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .._sympy import sympy, is_a  # noqa: F401 (imported on first use)
import torch

from .core import IRError, Node, Program, ShapeError, TensorType, eval_dim, symbol
from .rowpatch import RowPatch, dense as _dense, patchable as _patchable
from . import rowpatch as _rp

Impl = Callable[[Dict[str, Any], List[Optional[torch.Tensor]], Tuple[int, ...]], torch.Tensor]
IMPLS: Dict[str, Impl] = {}

# The dtype the interpreter computes in: float64 (the checks' reference) unless a caller asks for an
# independent float32 evaluation. It is per thread: two first call checks running at once in one
# process (thread ranks, a server checking two programs) each keep their own; a process wide value let
# one thread's float32 evaluation turn another's float64 reference into float32 mid run (2026-12-01).
_compute = threading.local()


def compute_dtype() -> torch.dtype:
    """The dtype this thread's reference runs compute floating values in (float64 by default)."""
    return getattr(_compute, "dtype", torch.float64)


def set_compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """Set this thread's compute dtype and return the previous one (restore it with another call).
    Other threads are not affected."""
    prev = compute_dtype()
    _compute.dtype = dtype
    return prev


def _no_compute_dtype_assignment(dtype) -> None:
    raise AttributeError(
        f"reference.COMPUTE_DTYPE is read only (per thread since 0.3): to evaluate in {dtype}, call "
        f"prev = reference.set_compute_dtype({dtype}) and restore with reference.set_compute_dtype(prev)")




def impl(*names: str):
    """A decorator that registers a function in ``IMPLS`` under one or more names.

    Args:
        *names: the names.

    Returns:
        The decorator; it returns the function unchanged.

    Example:
        The float64 reference of an op is registered with ``@impl("my_op")``.
    """
    def deco(fn):
        for n in names:
            IMPLS[n] = fn
        return fn
    return deco


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    return compute_dtype() if dtype.is_floating_point else dtype


# ----------------------------------------------------------------------------- elementwise


def _sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))


def _clamp(x, lo, hi):
    """minimum(maximum(x, lo), hi) under the signed zero order -0 < +0 (SEM-CLAMP-3); an integer x
    with a float bound is computed as a float (SEM-CLAMP-4); NaN stays NaN."""
    if not x.is_floating_point() and x.dtype != torch.bool and any(isinstance(b, float) for b in (lo, hi)):
        x = x.to(compute_dtype())
    if lo is not None:
        b = torch.full_like(x, lo)
        x = zero_tie_max(x, b, torch.where(x < b, b, x))
    if hi is not None:
        b = torch.full_like(x, hi)
        x = zero_tie_min(x, b, torch.where(x > b, b, x))
    return x


_UNARY = {
    "neg": lambda x, a: -x,
    "exp": lambda x, a: torch.exp(x),
    "sqrt": lambda x, a: torch.sqrt(x),
    "rsqrt": lambda x, a: 1.0 / torch.sqrt(x),
    "tanh": lambda x, a: torch.tanh(x),
    "relu": lambda x, a: torch.where(x <= 0, torch.zeros_like(x), x),   # max(x, +0): relu(-0) = +0 (docs/IR.md)
    "sigmoid": lambda x, a: _sigmoid(x),
    "silu": lambda x, a: x * _sigmoid(x),
    "hardsigmoid": lambda x, a: _clamp(x + 3.0, 0.0, 6.0) / 6.0,
    "hardswish": lambda x, a: x * _clamp(x + 3.0, 0.0, 6.0) / 6.0,
    "clamp": lambda x, a: _clamp(x, a.get("min"), a.get("max")),
    "logical_not": lambda x, a: ~x,
}


def _gelu(x, a):
    if a.get("approximate", "none") == "tanh":
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


_UNARY["gelu"] = _gelu

# exp, sqrt, rsqrt, tanh, sigmoid, silu and gelu of an integer or bool tensor: computed in float64
# (their result is float, ir/shapes.py FLOAT_RESULT_UNARY)
_FLOAT_RESULT = ("exp", "sqrt", "rsqrt", "tanh", "sigmoid", "silu", "gelu")


def _float_arg(x):
    return x if x.is_floating_point() else x.to(compute_dtype())


for _name, _fn in _UNARY.items():
    if _name in _FLOAT_RESULT:
        IMPLS[_name] = (lambda fn: lambda attrs, args, shape: fn(_float_arg(args[0]), attrs))(_fn)
    else:
        IMPLS[_name] = (lambda fn: lambda attrs, args, shape: fn(args[0], attrs))(_fn)


def _binary(fn):
    def run(attrs, args, shape):
        a, b = args
        if a.dtype != b.dtype and (a.dtype.is_floating_point or b.dtype.is_floating_point):
            a, b = a.to(compute_dtype()), b.to(compute_dtype())
        return fn(a, b)
    return run


IMPLS["add"] = _binary(lambda a, b: a + b)
IMPLS["sub"] = _binary(lambda a, b: a - b)
IMPLS["mul"] = _binary(lambda a, b: a * b)
IMPLS["div"] = _binary(lambda a, b: a.to(compute_dtype()) / b.to(compute_dtype()))
IMPLS["eq"] = _binary(lambda a, b: a == b)
IMPLS["ne"] = _binary(lambda a, b: a != b)
IMPLS["lt"] = _binary(lambda a, b: a < b)
IMPLS["le"] = _binary(lambda a, b: a <= b)
IMPLS["gt"] = _binary(lambda a, b: a > b)
IMPLS["ge"] = _binary(lambda a, b: a >= b)
IMPLS["logical_and"] = _binary(lambda a, b: (a != 0) & (b != 0))
IMPLS["logical_or"] = _binary(lambda a, b: (a != 0) | (b != 0))


@impl("full")
def _full(attrs, args, shape):
    return torch.full(shape, attrs["value"], dtype=_compute_dtype(attrs["dtype"]))


@impl("arange")
def _arange(attrs, args, shape):
    if any(is_a(attrs[k], "Basic") for k in ("start", "end", "step")):
        # symbolic end: the length is already solved into ``shape``; value i is start + i * step
        return attrs["start"] + attrs["step"] * _iota(shape[0], _compute_dtype(attrs["dtype"]))
    return torch.arange(attrs["start"], attrs["end"], attrs["step"], dtype=_compute_dtype(attrs["dtype"]))


@impl("where")
def _where(attrs, args, shape):
    c, a, b = args
    if a.dtype != b.dtype:
        a, b = a.to(compute_dtype()), b.to(compute_dtype())
    return torch.where(c, a, b)


@impl("full_like")
def _full_like(attrs, args, shape):
    dtype = _compute_dtype(attrs.get("dtype") or args[0].dtype)
    return torch.full(shape, attrs["value"], dtype=dtype)


# ----------------------------------------------------------------------------- reductions


def _dims(attrs, x):
    dims = attrs.get("dims")
    return list(range(x.dim())) if dims is None or len(dims) == 0 else [d % max(x.dim(), 1) for d in dims]


@impl("sum")
def _sum(attrs, args, shape):
    x = args[0]
    return x.sum(dim=_dims(attrs, x), keepdim=attrs.get("keepdim", False))


@impl("mean")
def _mean(attrs, args, shape):
    x = args[0]
    dims = _dims(attrs, x)
    count = 1
    for d in dims:
        count *= x.shape[d]
    return x.sum(dim=dims, keepdim=attrs.get("keepdim", False)) / count


@impl("any")
def _any(attrs, args, shape):
    x = args[0]
    out = x
    for d in sorted(_dims(attrs, x), reverse=True):
        out = out.any(dim=d, keepdim=attrs.get("keepdim", False))
    return out


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Softmax along ``dim`` with the max subtracted first.

    Args:
        x: the tensor.
        dim: the dim.

    Returns:
        The tensor.
    """
    shifted = x - x.amax(dim=dim, keepdim=True)
    e = torch.exp(shifted)
    return e / e.sum(dim=dim, keepdim=True)


@impl("softmax")
def _softmax(attrs, args, shape):
    return softmax(args[0], attrs["dim"])


# ----------------------------------------------------------------------------- linear algebra


def _contract(spec: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """torch.einsum(spec, a, b) in float64. On a CUDA device with TRUESTAR_VERIFY_F64=crt (or sliced)
    a large contraction of a plain run (the end to end reference, the reference run of a derivation)
    goes through the integer tensor core float64 matmul (kernel/ozaki2.py, kernel/f64emu.py), whose
    every entry is proven at least as accurate as native float64. Under an error model or rounding
    mode (truestar.tolerance) the einsum stays an aten op, so the mode sees one matmul."""
    if a.is_cuda and a.dtype == torch.float64 and b.dtype == torch.float64:
        from torch.utils._python_dispatch import is_in_torch_dispatch_mode
        if not is_in_torch_dispatch_mode():
            from ..kernel.reference import einsum64
            return einsum64(spec, a, b)
    return torch.einsum(spec, a, b)


@impl("matmul")
def _matmul(attrs, args, shape):
    a, b = args
    if a.is_cuda and a.dim() == 2 and b.dim() == 2:
        return _contract("ik,kj->ij", a, b)
    return torch.matmul(a, b)


@impl("linear")
def _linear(attrs, args, shape):
    x, w, b = args
    y = _contract("ik,jk->ij", x, w) if x.is_cuda and x.dim() == 2 else torch.matmul(x, w.transpose(0, 1))
    return y if b is None else y + b


@impl("conv2d")
def _conv2d(attrs, args, shape):
    """out[n, o, i, j] = b[o] + sum over c, u, v of x[n, c, i*s + u*d, j*s + v*d] * w[o, c, u, v]."""
    x, w, b = args
    sh, sw = _pair(attrs.get("stride", 1))
    ph, pw = _pair(attrs.get("padding", 0))
    dh, dw = _pair(attrs.get("dilation", 1))
    g = attrs.get("groups", 1)
    n, c, h, wd = x.shape
    o, cg, kh, kw = w.shape
    _, _, oh, ow = shape
    xp = torch.zeros((n, c, h + 2 * ph, wd + 2 * pw), dtype=x.dtype, device=x.device)
    xp[:, :, ph:ph + h, pw:pw + wd] = x
    xg = xp.reshape(n, g, cg, h + 2 * ph, wd + 2 * pw)
    wg = w.reshape(g, o // g, cg, kh, kw)
    out = torch.zeros((n, g, o // g, oh, ow), dtype=x.dtype, device=x.device)
    for u in range(kh):
        for v in range(kw):
            r0, c0 = u * dh, v * dw
            patch = xg[:, :, :, r0:r0 + sh * (oh - 1) + 1:sh, c0:c0 + sw * (ow - 1) + 1:sw]
            out = out + _contract("ngchw,goc->ngohw", patch, wg[:, :, :, u, v])
    out = out.reshape(n, o, oh, ow)
    if b is not None:
        out = out + b.reshape(1, o, 1, 1)
    return out


def _pair(v):
    if isinstance(v, int):
        return v, v
    v = list(v)
    return (v[0], v[0]) if len(v) == 1 else (v[0], v[1])


# ----------------------------------------------------------------------------- normalization


@impl("batch_norm")
def _batch_norm(attrs, args, shape):
    """y = (x - running_mean) / sqrt(running_var + eps) * weight + bias, per channel."""
    x, w, b, mean, var = args
    view = (1, -1) + (1,) * (x.dim() - 2)
    y = (x - mean.reshape(view)) / torch.sqrt(var.reshape(view) + attrs["eps"])
    if w is not None:
        y = y * w.reshape(view)
    if b is not None:
        y = y + b.reshape(view)
    return y


@impl("layer_norm")
def _layer_norm(attrs, args, shape):
    """y = (x - mean) / sqrt(biased variance + eps) * weight + bias over the trailing dims."""
    x, w, b = args
    dims = list(range(x.dim() - len(attrs["normalized_shape"]), x.dim()))
    count = 1
    for d in dims:
        count *= x.shape[d]
    mu = x.sum(dim=dims, keepdim=True) / count
    var = ((x - mu) * (x - mu)).sum(dim=dims, keepdim=True) / count
    y = (x - mu) / torch.sqrt(var + attrs["eps"])
    if w is not None:
        y = y * w
    if b is not None:
        y = y + b
    return y


def attention_probs(scores: torch.Tensor, attrs=None) -> torch.Tensor:
    """softmax over the keys (the last dim). With ``attrs`` given, only an attention node whose
    ``masked_rows`` attribute is "zero" (torch's scaled_dot_product_attention, set by the importer)
    gives zeros for a row whose every score is -inf, as torch's math attention does (DUET-508: a
    left padded batch's fully masked rows made every correct kernel fail); Truestar's own
    ``ops.attention`` keeps NaN there (SEMANTICS.md SEM-ATTENTION-5). A NaN score keeps its row NaN."""
    if attrs is not None and attrs.get("masked_rows") != "zero":
        return softmax(scores, -1)
    dead = (scores == -math.inf).all(dim=-1, keepdim=True)
    if not bool(dead.any()):
        return softmax(scores, -1)
    zero = torch.zeros((), dtype=scores.dtype, device=scores.device)
    return torch.where(dead, zero, softmax(torch.where(dead, zero, scores), -1))


@impl("attention")
def _attention(attrs, args, shape):
    """softmax(q k^T * scale + mask) v, with scale = 1 / sqrt(head dim) unless given."""
    q, k, v, mask = args
    scale = attrs.get("scale")
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    L, S = q.shape[-2], k.shape[-2]
    if attrs.get("is_causal", False):
        keep = torch.ones((L, S), dtype=torch.bool, device=scores.device).tril()
        scores = torch.where(keep, scores, torch.full_like(scores, -math.inf))
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = torch.where(mask, scores, torch.full_like(scores, -math.inf))
        else:
            scores = scores + mask
    return torch.matmul(attention_probs(scores, attrs), v)


# ----------------------------------------------------------------------------- pooling


@impl("max_pool2d")
def _max_pool2d(attrs, args, shape):
    x = args[0]
    kh, kw = _pair(attrs["kernel_size"])
    sh, sw = _pair(attrs.get("stride") or attrs["kernel_size"])
    ph, pw = _pair(attrs.get("padding", 0))
    dh, dw = _pair(attrs.get("dilation", 1))
    n, c, h, w = x.shape
    _, _, oh, ow = shape
    # pad with -inf on every side, enough for the last window (ceil mode may need extra on the right)
    H = max(h + 2 * ph, (oh - 1) * sh + dh * (kh - 1) + 1)
    W = max(w + 2 * pw, (ow - 1) * sw + dw * (kw - 1) + 1)
    xp = torch.full((n, c, H, W), -math.inf, dtype=x.dtype, device=x.device)
    xp[:, :, ph:ph + h, pw:pw + w] = x
    out = torch.full((n, c, oh, ow), -math.inf, dtype=x.dtype, device=x.device)
    for u in range(kh):
        for v in range(kw):
            r0, c0 = u * dh, v * dw
            tap = xp[:, :, r0:r0 + sh * (oh - 1) + 1:sh, c0:c0 + sw * (ow - 1) + 1:sw]
            out = zero_tie_max(out, tap, torch.maximum(out, tap))      # -0 < +0 (docs/IR.md), in any order
    return out


@impl("adaptive_avg_pool2d")
def _adaptive_avg_pool2d(attrs, args, shape):
    """Output cell i averages input rows floor(i*H/out) to ceil((i+1)*H/out), same for columns."""
    x = args[0]
    h, w = x.shape[-2:]
    oh, ow = shape[-2:]
    if oh == 0 or ow == 0:            # no cell: an empty result, as torch gives
        return x.new_empty(tuple(x.shape[:-2]) + (oh, ow))
    rows = []
    for i in range(oh):
        r0, r1 = (i * h) // oh, -(-((i + 1) * h) // oh)
        cols = []
        for j in range(ow):
            c0, c1 = (j * w) // ow, -(-((j + 1) * w) // ow)
            cell = x[..., r0:r1, c0:c1]
            cols.append(cell.sum(dim=(-2, -1)) / ((r1 - r0) * (c1 - c0)))
        rows.append(torch.stack(cols, dim=-1))
    return torch.stack(rows, dim=-2)


# ----------------------------------------------------------------------------- shape ops


@impl("reshape")
def _reshape(attrs, args, shape):
    return args[0].reshape(shape)        # a RowPatch keeps itself when the last dim stays (ir/rowpatch.py)


@impl("permute")
def _permute(attrs, args, shape):
    return args[0].permute(*attrs["dims"])


@impl("expand")
def _expand(attrs, args, shape):
    return args[0].expand(*shape)


@impl("select")
def _select(attrs, args, shape):
    return args[0].select(attrs["dim"], attrs["index"])


@impl("slice")
def _slice(attrs, args, shape):
    x = args[0]
    d = attrs["dim"] % x.dim()
    idx = [slice(None)] * x.dim()
    idx[d] = slice(attrs.get("start"), attrs.get("end"), attrs.get("step", 1))
    return x[tuple(idx)]


@impl("cat")
def _cat(attrs, args, shape):
    dtype = args[0].dtype
    for t in args[1:]:
        dtype = torch.promote_types(dtype, t.dtype)
    return torch.cat([t.to(dtype) for t in args], dim=attrs["dim"])


# ----------------------------------------------------------------------------- interpreter


# ----------------------------------------------------------------------------- dynamic index, dims,
# control flow. These impls also receive the symbol bindings of the running program.

BINDING_OPS = {"dim_scalar", "cond", "loop"}


@impl("select_dynamic")
def _select_dynamic(attrs, args, shape):
    x, i = args
    d = attrs["dim"] % x.dim()
    idx = int(i.item())
    if not -x.shape[d] <= idx < x.shape[d]:
        raise IRError(f"select_dynamic index {idx} is out of range for dim {d} of size {x.shape[d]}", code="TS504")
    return x.select(d, idx)


@impl("dim_scalar")
def _dim_scalar(attrs, args, shape, bindings=None):
    return torch.tensor(eval_dim(attrs["expr"], bindings or {}), dtype=_compute_dtype(attrs["dtype"]))


# Called as trace(attrs, taken, operands, bindings) at every cond this thread's interpreter runs, when
# set. The exporter uses it to report which branches its checks exercised and to verify the other one.
# Per thread, like the compute dtype: two exports checking at once each see only their own conds.
_cond_hook = threading.local()


def cond_trace() -> Optional[Callable]:
    """This thread's cond hook (None when unset)."""
    return getattr(_cond_hook, "trace", None)


def set_cond_trace(fn: Optional[Callable]) -> Optional[Callable]:
    """Set this thread's cond hook and return the previous one; other threads are not affected."""
    prev = cond_trace()
    _cond_hook.trace = fn
    return prev


@impl("cond")
def _cond(attrs, args, shapes, bindings=None):
    pred, operands = args[0], args[1:]
    taken = bool(pred.item())
    trace = cond_trace()
    if trace is not None:
        trace(attrs, taken, operands, bindings)
    region = attrs["then_branch"] if taken else attrs["else_branch"]
    return _run(region, operands, bindings, device=_active_device())


@impl("loop")
def _loop(attrs, args, shapes, bindings=None):
    n = attrs["n_carried"]
    carried, captures = list(args[:n]), list(args[n:])
    body, cond = attrs["body"], attrs.get("cond")
    limit = attrs.get("max_iterations")
    if cond is None:
        trips = max(0, eval_dim(attrs["trip_count"], bindings or {}))
        for k in range(trips):
            carried = _run(body, [torch.tensor(k, dtype=torch.int64)] + carried + captures, bindings,
                           device=_active_device())
        return carried
    k = 0
    while bool(_run(cond, carried + captures, bindings, device=_active_device())[0].item()):
        if limit is not None and k >= limit:
            raise IRError(f"loop ran more than max_iterations={limit} times", code="TS2179")
        carried = _run(body, [torch.tensor(k, dtype=torch.int64)] + carried + captures, bindings,
                       device=_active_device())
        k += 1
    return carried


# ----------------------------------------------------------------------------- interpreter


def bind_symbols(prog: Program, inputs: Sequence[torch.Tensor],
                 known: Optional[Dict[sympy.Symbol, int]] = None) -> Dict[sympy.Symbol, int]:
    """Match concrete input shapes against the declared input types and solve for every symbol.

    ``known`` seeds the bindings (a region inherits the symbols of the program that runs it)."""
    if len(inputs) != len(prog.inputs):
        raise IRError(f"program {prog.name} takes {len(prog.inputs)} inputs, got {len(inputs)}", code="TS023")
    bindings: Dict[sympy.Symbol, int] = dict(known or {})
    for v, t in zip(prog.inputs, inputs):
        if not isinstance(t, torch.Tensor):
            raise IRError(f"input %{v.name} must be a tensor, got {type(t).__name__}", code="TS023")
        if t.dim() != v.type.rank:
            raise ShapeError("input", f"%{v.name} has rank {t.dim()}, declared rank {v.type.rank}",
                             [(f"%{v.name} declared", v.type), ("given", list(t.shape))])
        for i, (d, n) in enumerate(zip(v.type.shape, t.shape)):
            if is_a(d, "Symbol"):
                if d in bindings and bindings[d] != n:
                    raise ShapeError("input", f"symbol {d} is {bindings[d]} elsewhere but {n} in %{v.name} dim {i}",
                                     [(f"%{v.name} declared", v.type), ("given", list(t.shape))])
                lo, hi = prog.symbols.get(str(d), (1, None))
                if n < lo or (hi is not None and n > hi):
                    raise ShapeError("input", f"symbol {d} = {n} is outside its range [{lo}, {hi}]",
                                     [(f"%{v.name} declared", v.type), ("given", list(t.shape))])
                bindings[d] = int(n)
    # Derived dims (2*T, T + 1): solve each for its one still unknown symbol (added 2026-11-24).
    for v, t in zip(prog.inputs, inputs):
        for i, (d, n) in enumerate(zip(v.type.shape, t.shape)):
            if is_a(d, "Basic") and not is_a(d, "Symbol"):
                free = [s for s in d.free_symbols if s not in bindings]
                if len(free) != 1:
                    continue
                sols = [r for r in sympy.solve(sympy.Eq(d.subs(bindings), int(n)), free[0])
                        if r.is_Integer and r > 0]
                if len(sols) != 1:
                    raise ShapeError("input", f"%{v.name} dim {i} is {n}, which {d} cannot equal for a positive "
                                              f"integer {free[0]}",
                                     [(f"%{v.name} declared", v.type), ("given", list(t.shape))])
                lo, hi = prog.symbols.get(str(free[0]), (1, None))
                val = int(sols[0])
                if val < lo or (hi is not None and val > hi):
                    raise ShapeError("input", f"symbol {free[0]} = {val} is outside its range [{lo}, {hi}]",
                                     [(f"%{v.name} declared", v.type), ("given", list(t.shape))])
                bindings[free[0]] = val
    for v, t in zip(prog.inputs, inputs):
        want = [eval_dim(d, bindings) for d in v.type.shape]
        if want != list(t.shape):
            raise ShapeError("input", f"%{v.name} shape does not match its declared type",
                             [(f"%{v.name} declared", v.type), ("given", list(t.shape))])
    return bindings


def _patch_inputs(prog, return_all: bool, keep_patches: bool) -> set:
    """Values that may be held as a RowPatch in this run (ir/rowpatch.py); none with return_all."""
    if return_all:
        return set()
    return _patchable(prog, keep_patches)


def _as_patch(t: torch.Tensor, ok: bool, device):
    """A large float input whose readers all take a RowPatch is held as the caller's tensor."""
    if (ok and t.is_floating_point() and t.dim() and t.numel() * 8 >= _rp.MIN_BYTES
            and _compute_dtype(t.dtype) == torch.float64):        # a float32 evaluation copies as before
        return RowPatch(t, t.shape, device=device)
    return None


def _call_args(node, args):
    """Arguments of ``node``: a RowPatch only where the op takes one, else its dense float64 value."""
    takes = _rp.OPS.get(node.op, ())
    return [_dense(a) if isinstance(a, RowPatch) and j not in takes else a for j, a in enumerate(args)]


def _run(prog: Program, inputs: Sequence[torch.Tensor], known=None, return_all: bool = False, device=None,
         overrides: Optional[Dict[int, torch.Tensor]] = None, capture: Optional[Dict[int, Any]] = None,
         keep_patches: bool = False, keep=None):
    dev = torch.device("cpu") if device is None else torch.device(device)
    if dev.type == "meta" and (overrides or capture):
        raise ValueError("[TS023] overrides and capture need a real device")
    if dev.type != "cpu":
        return _run_on_device(prog, inputs, known, return_all, dev, overrides=overrides, capture=capture,
                              keep_patches=keep_patches, keep=keep)
    keep = None if keep is None else frozenset(keep)
    bindings = bind_symbols(prog, inputs, known)
    env: Dict[int, torch.Tensor] = {}
    patch = _patch_inputs(prog, return_all, keep_patches)
    # a parameter is widened when its first reader runs and freed after its last one, so a model's
    # float64 copy never exists whole next to the activations; so is an input (2026-11-30: a training
    # step's weights and moments are inputs, 2.3 GB in float64 at 94M parameters, and its moments are
    # read only by their update at the end). Widening is exact: the same values as widening first.
    lazy = _lazy_params(prog)
    for v, t in zip(prog.inputs, inputs):
        t = t.detach()
        if t.device.type == "mps":   # copy first, widen on the CPU (kernel.verify.to_host_f64)
            t = t.cpu()
        p = _as_patch(t, id(v) in patch, "cpu")
        if p is not None:
            env[id(v)] = p
        elif return_all:
            env[id(v)] = _to_host(t)
        else:
            lazy[id(v)] = t
    named: Dict[str, torch.Tensor] = {}
    # a value is freed after its last reader, as on a device: a resnet18 training step at batch 32
    # held about 9 GB of float64 intermediates here before (docs/VERIFY_COST.md)
    last = {} if return_all else _last_use(prog)
    for i, node in enumerate(prog.nodes):
        fn = IMPLS.get(node.op)
        if fn is None:
            raise IRError(f"the reference interpreter has no implementation of {node.op}", code="TS2179")
        for x in node.inputs:
            if x is not None and id(x) in lazy:
                env[id(x)] = _to_host(lazy.pop(id(x)))
        args = _call_args(node, [None if x is None else env[id(x)] for x in node.inputs])
        outs_decl = node.outputs
        if node.op in _RESULT_TYPED and not outs_decl[0].type.dtype.is_floating_point:
            args = _in_result_dtype(node.op, args, outs_decl[0].type.dtype)
        shapes = [tuple(eval_dim(d, bindings) for d in o.type.shape) for o in outs_decl]
        # a view has no memory of its own and a block above 256 MB fails cleanly: ask for the rest
        _commit_guard(min(8 * sum(math.prod(s) for s in shapes), 1 << 28))
        if node.op in BINDING_OPS:
            result = fn(node.attrs, args, shapes[0] if len(shapes) == 1 else shapes, bindings=bindings)
        else:
            result = fn(node.attrs, args, shapes[0] if len(shapes) == 1 else shapes)
        results = list(result) if isinstance(result, (list, tuple)) else [result]
        if len(results) != len(outs_decl):
            raise IRError(f"internal error: reference {node.op}"
                          f" produced {len(results)} values, the node defines {len(outs_decl)}")
        for out, o, shape in zip(results, outs_decl, shapes):
            want_dtype = _compute_dtype(o.type.dtype)
            if tuple(out.shape) != shape or out.dtype != want_dtype:
                raise IRError(f"internal error: reference {node.op}"
                              f" produced {out.dtype} {list(out.shape)} but %{o.name} "
                              f"is declared {o.type} = {want_dtype} {list(shape)} ({node.source})")
            if capture is not None or overrides is not None:   # what the node computed, then any override
                out = _decision_hooks(node, args, o, out, overrides, capture, "cpu")
            env[id(o)] = out
            if return_all or (keep is not None and o.name in keep):
                named[o.name] = out
        del args, result, results
        if not return_all:
            for x in list(node.inputs) + list(outs_decl):
                if x is not None and last.get(id(x), -1) <= i:
                    env.pop(id(x), None)
    outs = [env[id(v)] if id(v) in env else _to_host(lazy[id(v)]) for v in prog.outputs]
    if not keep_patches:
        outs = [_dense(o) for o in outs]
    if keep is not None and not return_all:
        return outs, {k: _dense(t) for k, t in named.items()}
    return (outs, named) if return_all else outs


def _lazy_params(prog: Program) -> Dict[int, torch.Tensor]:
    """{id(parameter): its tensor}, not yet converted."""
    return {id(p): prog.param_data[p.name] for p in prog.params}


def _commit_guard(nbytes: int) -> None:
    from ..kernel.verify import commit_guard
    commit_guard(nbytes)


def _to_host(t: torch.Tensor) -> torch.Tensor:
    """``t`` on the CPU in the dtype the interpreter computes in; a copy asks for its memory first."""
    want = _compute_dtype(t.dtype)
    if t.device.type != "cpu" or t.dtype != want:
        _commit_guard(t.numel() * torch.empty((), dtype=want).element_size())
    return t.detach().to("cpu", want)


def run(prog: Program, *inputs: torch.Tensor, return_all: bool = False, device=None,
        overrides: Optional[Dict[int, torch.Tensor]] = None, capture: Optional[Dict[int, Any]] = None,
        keep_patches: bool = False, keep=None):
    """Execute ``prog`` in float64. Returns a list of outputs (or every value with return_all).

    Args:
        prog: the program (or a ProgramChain).
        *inputs: one tensor per program input.
        return_all: return every value, not only the outputs.
        device: where the float64 math runs (default: the CPU); see ``_run_on_device``.
        overrides: see below.
        capture: see below.
        keep_patches: see below.
        keep: names of node results to return as well, as ``(outputs, {name: value})``; every other
            value is still freed after its last reader, so the run holds its usual peak plus the kept
            values only (``kept_peak_bytes``), where return_all holds every value at once.

    ``overrides``: ``id(value)`` of top level values to the tensor to use instead of
    what their node computes, after the node's shape and dtype check. The compiler replays a
    program with the branch decisions a compiled run took (runtime ``_branch_flips``, the
    noise verdict). ``capture``: a dict whose keys are ``id(value)`` of top level values; each
    is set to the tensor its node computed (before an override replaces it), kept although the
    value is freed after its last reader. For a ``max_pool2d_grad`` value both hold the window
    winners (``max_pool2d_taps``), the decision that op takes inside, not its output.
    ``keep_patches``: an output that is a large input with rows written into it (a KV pool after the
    step's index_copy) may come back as an ``ir.rowpatch.RowPatch`` instead of a dense float64 tensor
    (compiler.runtime._compare reads one by chunks). Inside the run such inputs are never copied whole
    whatever this flag says (ir/rowpatch.py).
    Example:
        import torch
        from truestar import ir

        b = ir.Builder("square")
        x = b.input("x", torch.float64, ("N",))
        prog = b.build([b.op("mul", x, x)])
        (y,) = ir.run(prog, torch.tensor([1.0, 2.0, 3.0]))
        assert y.dtype == torch.float64
        assert torch.equal(y, torch.tensor([1.0, 4.0, 9.0], dtype=torch.float64))
        print(y)
    """
    if not isinstance(prog, Program) and hasattr(prog, "stages"):    # a ProgramChain (ir/split_import.py)
        return prog.run(*inputs, device=device)
    return _run(prog, inputs, None, return_all, device=device, overrides=overrides, capture=capture,
                keep_patches=keep_patches, keep=keep)


# ----------------------------------------------------------------------------- the same math on a GPU
# Added 2026-11-24 for the compiler's region and end to end checks (docs/COMPILER.md). The node
# implementations above are plain torch float64 code, so they run unchanged on a CUDA device: the
# interpreter only puts its tensors there and runs each node under ``torch.device(dev)``, so the
# tensors an implementation creates (zeros, full, arange, loop counters) land there too. Results
# differ from the CPU run only by float64 rounding (summation order, libm last place).
#
# Three things differ from the CPU loop, none of them in the math:
# * a value is freed after its last reader (unless return_all), so a whole program fits;
# * attention whose score matrix exceeds DEVICE_CHUNK_ELEMENTS runs in blocks of query rows, each
#   row with exactly the formula of ``_attention`` (rows never interact);
# * an op torch cannot run on the device in float64 runs on the CPU for that node only and is named
#   in ``device_cpu_fallbacks``. On torch 2.11 with CUDA 12.8 no op needed it.

DEVICE_CHUNK_ELEMENTS = 1 << 24          # 128 MB of float64 per score block on the device
device_cpu_fallbacks: set = set()

_state = threading.local()


def _active_device():
    return getattr(_state, "device", None)


def _attention_rows(attrs, args, shape):
    """``_attention`` evaluated in blocks of query rows when the score matrix is large."""
    q, k, v, mask = args
    L, S = q.shape[-2], k.shape[-2]
    lead = 1
    for d in torch.broadcast_shapes(q.shape[:-2], k.shape[:-2]):
        lead *= d
    rows = max(1, DEVICE_CHUNK_ELEMENTS // max(1, lead * S))
    if rows >= L:
        return _attention(attrs, args, shape)
    scale = attrs.get("scale")
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    causal = attrs.get("is_causal", False)
    mask_rows = mask is not None and mask.dim() >= 2 and mask.shape[-2] == L
    out = torch.empty(shape, dtype=torch.promote_types(q.dtype, v.dtype), device=q.device)
    cols = torch.arange(S, device=q.device)
    for lo in range(0, L, rows):
        hi = min(L, lo + rows)
        scores = torch.matmul(q[..., lo:hi, :], k.transpose(-2, -1)) * scale
        if causal:            # tril of ones(L, S): keep column j of row i when j <= i
            keep = cols[None, :] <= torch.arange(lo, hi, device=q.device)[:, None]
            scores = torch.where(keep, scores, torch.full_like(scores, -math.inf))
        if mask is not None:
            m = mask[..., lo:hi, :] if mask_rows else mask
            if m.dtype == torch.bool:
                scores = torch.where(m, scores, torch.full_like(scores, -math.inf))
            else:
                scores = scores + m
        out[..., lo:hi, :] = torch.matmul(attention_probs(scores, attrs), v)
        del scores
    return out


DEVICE_IMPLS: Dict[str, Impl] = {"attention": _attention_rows}
# The CPU takes the same blocks of query rows: the whole score matrix in float64 at B 4, H 16, S 4096
# is 8 GiB, and the unblocked rule held about 4.5 of them at once (a first call check of one
# attention reached 74 GB of host memory on a 31 GB machine, 2026-11-28). Each row's sums are the
# same; only the rows evaluated together change.
IMPLS["attention"] = _attention_rows


def _device_unsupported(e: BaseException) -> bool:
    if isinstance(e, NotImplementedError):
        return True
    return isinstance(e, RuntimeError) and "not implemented for" in str(e)


def call_on_device(op: str, attrs, args, shape, dev: torch.device, bindings=None):
    """One node's reference implementation on ``dev`` (float64 tensors there), with the CPU as the
    fallback for an op torch lacks on the device in float64."""
    fn = DEVICE_IMPLS.get(op) or IMPLS[op]
    prev = _active_device()
    _state.device = dev
    try:
        with torch.device(dev):
            return fn(attrs, args, shape, bindings=bindings) if op in BINDING_OPS else fn(attrs, args, shape)
    except Exception as e:  # noqa: BLE001
        if not _device_unsupported(e):
            raise
    finally:
        _state.device = prev
    device_cpu_fallbacks.add(op)
    cpu_args = [None if a is None else a.cpu() for a in args]
    fn = IMPLS[op]
    res = fn(attrs, cpu_args, shape, bindings=bindings) if op in BINDING_OPS else fn(attrs, cpu_args, shape)
    if isinstance(res, (list, tuple)):
        return [r.to(dev) for r in res]
    return res.to(dev)


def _last_use(prog: Program) -> Dict[int, int]:
    """Index of the last node reading each value (program outputs are never freed)."""
    last: Dict[int, int] = {}
    for i, node in enumerate(prog.nodes):
        for x in node.inputs:
            if x is not None:
                last[id(x)] = i
    for v in prog.outputs:
        last[id(v)] = len(prog.nodes)
    return last


def device_peak_bytes(prog: Program, inputs, known=None) -> int:
    """An estimate of the bytes ``run(prog, *inputs, device=...)`` holds at its peak: the values live
    at each node by the same liveness as ``_run_on_device`` (floats as float64), plus twice the
    node's largest result for the temporaries inside one implementation. The compiler uses it to
    decide whether a whole program check fits beside the program on its GPU (runtime.gpu_room)."""
    return _live_peak(prog, inputs, known, frozenset())


def kept_peak_bytes(prog: Program, inputs, keep, known=None) -> int:
    """``device_peak_bytes`` for ``run(prog, *inputs, keep=keep)``: the same liveness, except that a
    kept node result is never freed. The branch flip diagnosis of the end to end check (runtime
    ``_branch_flips``) asks it before its run that keeps the decisions and their operands."""
    return _live_peak(prog, inputs, known, frozenset(keep))


def _live_peak(prog: Program, inputs, known, keep: frozenset) -> int:
    bindings = bind_symbols(prog, inputs, known)

    def size(v) -> int:
        n = 1
        for d in v.type.shape:
            n *= int(eval_dim(d, bindings))
        return n * (8 if v.type.dtype.is_floating_point else max(1, torch.empty((), dtype=v.type.dtype).element_size()))

    live = {id(v): size(v) for v in list(prog.inputs) + list(prog.params)}
    cur = sum(live.values())
    peak = cur
    last = _last_use(prog)
    for i, node in enumerate(prog.nodes):
        outs = [size(o) for o in node.outputs]
        for o, b in zip(node.outputs, outs):
            live[id(o)] = b
            cur += b
        peak = max(peak, cur + 2 * max(outs, default=0))
        for x in list(node.inputs) + list(node.outputs):
            if (x is not None and last.get(id(x), -1) <= i and id(x) in live
                    and not (x.kind == "op" and x.name in keep)):
                cur -= live.pop(id(x))
    return peak


def all_values_bytes(prog: Program, inputs, known=None) -> int:
    """The bytes ``run(prog, *inputs, return_all=True)`` holds once it has run: every input, param and
    node result at once (floats as float64), since return_all frees nothing. The branch flip diagnosis
    of the end to end check (runtime ``_branch_flips``) asks it before such a run."""
    bindings = bind_symbols(prog, inputs, known)
    total = 0
    values = list(prog.inputs) + list(prog.params) + [o for n in prog.nodes for o in n.outputs if o is not None]
    for v in values:
        n = 1
        for d in v.type.shape:
            n *= int(eval_dim(d, bindings))
        total += n * (8 if v.type.dtype.is_floating_point
                      else max(1, torch.empty((), dtype=v.type.dtype).element_size()))
    return total


def _run_on_device(prog: Program, inputs, known, return_all: bool, dev: torch.device, overrides=None,
                   capture=None, keep_patches: bool = False, keep=None):
    keep = None if keep is None else frozenset(keep)
    bindings = bind_symbols(prog, inputs, known)
    env: Dict[int, torch.Tensor] = {}
    patch = _patch_inputs(prog, return_all, keep_patches)
    for v, t in zip(prog.inputs, inputs):
        env[id(v)] = _as_patch(t.detach(), id(v) in patch, dev)
        if env[id(v)] is None:
            env[id(v)] = t.detach().to(dev, _compute_dtype(t.dtype))
    lazy = _lazy_params(prog)       # moved to the device at their first reader, freed after their last
    last = {} if return_all else _last_use(prog)
    named: Dict[str, torch.Tensor] = {}
    for i, node in enumerate(prog.nodes):
        if node.op not in IMPLS:
            raise IRError(f"the reference interpreter has no implementation of {node.op}", code="TS2179")
        for x in node.inputs:
            if x is not None and id(x) in lazy:
                data = lazy.pop(id(x))
                env[id(x)] = data.detach().to(dev, _compute_dtype(data.dtype))
        args = _call_args(node, [None if x is None else env[id(x)] for x in node.inputs])
        outs_decl = node.outputs
        if node.op in _RESULT_TYPED and not outs_decl[0].type.dtype.is_floating_point:
            args = _in_result_dtype(node.op, args, outs_decl[0].type.dtype)
        shapes = [tuple(eval_dim(d, bindings) for d in o.type.shape) for o in outs_decl]
        result = call_on_device(node.op, node.attrs, args, shapes[0] if len(shapes) == 1 else shapes, dev,
                                bindings=bindings)
        results = list(result) if isinstance(result, (list, tuple)) else [result]
        if len(results) != len(outs_decl):
            raise IRError(f"internal error: reference {node.op} produced {len(results)} values, the node defines "
                          f"{len(outs_decl)}")
        for out, o, shape in zip(results, outs_decl, shapes):
            want_dtype = _compute_dtype(o.type.dtype)
            if tuple(out.shape) != shape or out.dtype != want_dtype:
                raise IRError(f"internal error: reference {node.op}"
                              f" produced {out.dtype} {list(out.shape)} but %{o.name} "
                              f"is declared {o.type} = {want_dtype} {list(shape)} ({node.source})")
            if capture is not None or overrides is not None:
                with torch.device(dev):
                    out = _decision_hooks(node, args, o, out, overrides, capture, dev)
            env[id(o)] = out
            if return_all or (keep is not None and o.name in keep):
                named[o.name] = out
        del args
        if not return_all:
            for x in list(node.inputs) + list(outs_decl):
                if x is not None and last.get(id(x), -1) <= i:
                    env.pop(id(x), None)
    outs = [env[id(v)] if id(v) in env else lazy[id(v)].detach().to(dev, _compute_dtype(lazy[id(v)].dtype))
            for v in prog.outputs]
    if not keep_patches:
        outs = [_dense(o) for o in outs]
    if keep is not None and not return_all:
        return outs, {k: _dense(t) for k, t in named.items()}
    return (outs, named) if return_all else outs


# ----------------------------------------------------------------------------- ops added 2026-11-24
# Same policy as above: written from the definition with elementwise math, sums, comparisons and
# plain indexing; no fused PyTorch op (no F.avg_pool2d, F.group_norm, F.rms_norm, torch.cumsum,
# torch.gather, torch.linalg.vector_norm, F.pad, torch.triu).


def _iota(n: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.arange(n, dtype=dtype)


IMPLS["cos"] = lambda attrs, args, shape: torch.cos(args[0].to(compute_dtype()))
IMPLS["sin"] = lambda attrs, args, shape: torch.sin(args[0].to(compute_dtype()))
IMPLS["log"] = lambda attrs, args, shape: torch.log(args[0].to(compute_dtype()))
IMPLS["erf"] = lambda attrs, args, shape: torch.erf(args[0].to(compute_dtype()))
IMPLS["expm1"] = lambda attrs, args, shape: torch.expm1(args[0].to(compute_dtype()))
IMPLS["reciprocal"] = lambda attrs, args, shape: 1.0 / args[0].to(compute_dtype())
# torch.abs clears the sign bit: abs(-0.0) is +0.0 and a negative NaN gives a positive NaN, as the
# kernels' fabs (SEM-ABS-2); integers stay integers
IMPLS["abs"] = lambda attrs, args, shape: torch.abs(args[0])


def _pow(a, b):
    return a ** b


def _fmod(a, b):
    """C fmod, the sign of a. Floats: the exact IEEE remainder (torch.fmod). The formula
    a - trunc(a / b) * b used here before cover4b is not exact: fmod(1, 0.1) is 0.09999999999999995,
    the formula gives 0, and fmod(1e17, 3) is 1 where it gave 0."""
    if a.dtype.is_floating_point:
        return _repair_extreme(torch.fmod(a, b), a, b, False)
    return a - torch.div(a, b, rounding_mode="trunc") * b


def _repair_extreme(r, a, b, python_mod: bool):
    """torch 2.11's vectorized CPU fmod returns NaN where a / b overflows (fmod(1e308, 1e-308) on 8 or
    more elements; the scalar path and C's fmod give 3.5e-309). Those entries are recomputed with C's
    fmod (NumPy), and for Python's % moved to the sign of b, so the reference is the exact remainder."""
    a, b = torch.broadcast_tensors(a, b)
    bad = torch.isnan(r) & torch.isfinite(a) & torch.isfinite(b) & (b != 0)
    if not bool(bad.any()):
        return r
    import numpy as np
    m = torch.from_numpy(np.fmod(a[bad].cpu().numpy(), b[bad].cpu().numpy())).to(r.device, r.dtype)
    if python_mod:
        bb = b[bad]
        m = torch.where((m != 0) & ((m < 0) != (bb < 0)), m + bb, m)
    r = r.clone()
    r[bad] = m
    return r


def _remainder(a, b):
    """Python %, the sign of b. Floats: torch.remainder (built on the exact fmod; the formula
    a - floor(a / b) * b used before cover4b is off where a / b rounds to an integer)."""
    if a.dtype.is_floating_point:
        return _repair_extreme(torch.remainder(a, b), a, b, True)
    return a - torch.div(a, b, rounding_mode="floor") * b


def _same(a, b):
    if a.dtype != b.dtype:
        dtype = torch.promote_types(a.dtype, b.dtype)
        a, b = a.to(dtype), b.to(dtype)
    return a, b


def _shift(a, b, left: bool):
    """a << b or a >> b of integer tensors, defined for every count: a count below 0 or of the width
    and above shifts every bit out (0, or -1 for the right shift of a negative number, which keeps
    the sign). The right shift is arithmetic for signed and logical for unsigned dtypes. The machine
    shift of such a count is undefined, so the count is replaced before the shift."""
    bits = torch.iinfo(a.dtype).bits
    ok = (b >= 0) & (b < bits)
    n = torch.where(ok, b, torch.zeros_like(b))
    if left:
        return torch.where(ok, torch.bitwise_left_shift(a, n), torch.zeros_like(a))
    return torch.where(ok, torch.bitwise_right_shift(a, n), -(a < 0).to(a.dtype) if a.dtype.is_signed
                       else torch.zeros_like(a))


# integer tensors only (shapes.BITWISE_OPS): exact, so the reference is the integer result itself
IMPLS["bitwise_and"] = _binary(lambda a, b: torch.bitwise_and(*_same(a, b)))
IMPLS["bitwise_or"] = _binary(lambda a, b: torch.bitwise_or(*_same(a, b)))
IMPLS["bitwise_xor"] = _binary(lambda a, b: torch.bitwise_xor(*_same(a, b)))
IMPLS["shift_left"] = _binary(lambda a, b: _shift(*_same(a, b), True))
IMPLS["shift_right"] = _binary(lambda a, b: _shift(*_same(a, b), False))
IMPLS["pow"] = _binary(lambda a, b: _pow(*_same(a, b)))
IMPLS["fmod"] = _binary(lambda a, b: _fmod(*_same(a, b)))
IMPLS["remainder"] = _binary(lambda a, b: _remainder(*_same(a, b)))
# NaN propagates, as in torch.maximum / torch.minimum
def zero_tie_max(a, b, m):
    """IEEE 754-2019 maximum on a +0 / -0 tie: -0 counts as less than +0, so the result is +0 unless
    both are -0, whatever the operand order. m is the NaN propagating maximum; where both operands
    are zero the result is a + b (round to nearest: +0 unless both are -0). Owner decision 2026-12-01
    (docs/IR.md, "Signed zero in min and max")."""
    if not (isinstance(m, torch.Tensor) and m.is_floating_point()):
        return m                    # integers and booleans have one zero
    return torch.where((a == 0) & (b == 0), a + b, m)


def zero_tie_min(a, b, m):
    """IEEE 754-2019 minimum on a +0 / -0 tie: -0 unless both are +0; -((-a) + (-b)) where both are
    zero (see zero_tie_max)."""
    if not (isinstance(m, torch.Tensor) and m.is_floating_point()):
        return m
    return torch.where((a == 0) & (b == 0), -((-a) + (-b)), m)


IMPLS["maximum"] = _binary(lambda a, b: (lambda a, b: zero_tie_max(a, b, torch.where((a > b) | (a != a), a, b)))(
    *_same(a, b)))
IMPLS["minimum"] = _binary(lambda a, b: (lambda a, b: zero_tie_min(a, b, torch.where((a < b) | (a != a), a, b)))(
    *_same(a, b)))


# elementwise ops whose integer or bool result torch computes in the result dtype: an operand of
# another integer dtype (a 0 dim int64 next to an int32 tensor, a bool next to an int) is converted
# to it first, as torch converts it (so int32 arithmetic wraps as in torch)
_RESULT_TYPED = frozenset({"add", "sub", "mul", "pow", "maximum", "minimum", "fmod", "remainder", "where",
                           "bitwise_and", "bitwise_or", "bitwise_xor", "shift_left", "shift_right"})


def _in_result_dtype(op, args, dtype):
    out = list(args)
    for i, a in enumerate(args):
        if a is None or (op == "where" and i == 0) or a.dtype.is_floating_point or a.dtype == dtype:
            continue
        out[i] = a.to(dtype)
    return out


_CREATION = {"tensor", "as_tensor", "full", "zeros", "ones", "empty", "arange", "linspace", "full_like",
             "zeros_like", "ones_like", "empty_like", "rand", "randn", "scalar_tensor"}


class exact_float32_casts(torch.overrides.TorchFunctionMode):
    """Run a float64 PyTorch model with its casts to float32 kept in float64.

    The reference interpreter treats ``cast`` to float32 as exact (see ``_cast``), so a model that
    computes part of its math in float32 on purpose (Hugging Face rotary embeddings and T5's layer
    norm call ``.float()``) differs from its own float64 copy by float32 rounding, about 1e-7, while
    the imported program is right. Inside this mode ``.float()``, ``.to(torch.float32)`` and
    ``.type(torch.float32)`` convert to float64 instead, so both sides compute the same exact math and
    the 1e-10 bar still applies. 16 bit casts are untouched (the reference rounds those). ``count``
    is the number of casts changed; callers report it. A ``dtype=torch.float32`` argument of any
    other function given a float64 tensor (``softmax(x, dim, dtype=torch.float32)`` in Gemma 2's eager
    attention) is kept float64 the same way. A tensor created with ``dtype=torch.float32`` (Gemma 3n's
    sparsity target, ``torch.tensor(0.95, dtype=torch.float32)``) is created in float32, so its value
    is rounded as in the model and as in the exported constant, and then converted to float64.
    """

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        name = getattr(func, "__name__", "")
        if name in ("float", "to", "type") and args and isinstance(args[0], torch.Tensor):
            if name == "float":
                self.count += 1
                return args[0].to(torch.float64)
            if any(a is torch.float32 for a in args[1:]) or kwargs.get("dtype") is torch.float32:
                self.count += 1
                args = tuple(torch.float64 if a is torch.float32 else a for a in args)
                if kwargs.get("dtype") is torch.float32:
                    kwargs["dtype"] = torch.float64
        elif kwargs.get("dtype") is torch.float32 and name in _CREATION:
            # created as the model creates it (a Python 0.95 rounds to float32), then carried in
            # float64, so the values are the export's constants and the math after them is exact
            self.count += 1
            return func(*args, **kwargs).to(torch.float64)
        elif kwargs.get("dtype") is torch.float32 and any(
                isinstance(x, torch.Tensor) and x.dtype == torch.float64 for x in args):
            self.count += 1
            kwargs["dtype"] = torch.float64
        return func(*args, **kwargs)


@impl("cast")
def _cast(attrs, args, shape):
    x, dtype = args[0], attrs["dtype"]
    if attrs.get("profile") and dtype.is_floating_point:
        # A rounding inserted by emulate_precision(profile=...): round to the simulated device's
        # storage dtype under its rules (truestar.devsim), the value keeps the declared dtype.
        from ..devsim import get_profile
        from ..devsim.kernels import rnd

        p = get_profile(attrs["profile"])
        store = attrs.get("storage") or p.storage or dtype
        if torch.finfo(store).bits > torch.finfo(dtype).bits:
            store = dtype
        return rnd(x.to(compute_dtype()), store, p)
    if attrs.get("toward_zero") and dtype.is_floating_point and torch.finfo(dtype).bits < 32:
        # A rounding inserted by emulate_precision(rounding="toward_zero"): the 16 bit neighbour on
        # the zero side (at most one unit in the last place from round to nearest). Comparing it with
        # the round to nearest run shows how far one ulp of every 16 bit value moves each output.
        r = x.to(dtype)
        fin = torch.isfinite(r)
        back = torch.nextafter(r, torch.zeros_like(r))
        r = torch.where(fin & (r.to(x.dtype).abs() > x.abs()), back, r)
        return r.to(compute_dtype())
    if attrs.get("random_round") is not None and dtype.is_floating_point and torch.finfo(dtype).bits < 32:
        # A rounding inserted by emulate_precision(rounding="random"): one of the two 16 bit neighbours,
        # the one above |x| with probability (|x| - lo) / spacing (lo = |x| rounded toward zero), from a
        # generator seeded by the attribute (the same draw on every run). Exact values stay.
        r = x.to(dtype)
        fin = torch.isfinite(r)
        rb = r.to(x.dtype)
        lo = torch.where(fin & (rb.abs() > x.abs()), torch.nextafter(r, torch.zeros_like(r)), r)
        hi = torch.where(fin & (lo.to(x.dtype) != x), torch.nextafter(lo, torch.where(x < 0, -math.inf, math.inf).to(dtype)), lo)
        lo64, hi64 = lo.to(x.dtype), hi.to(x.dtype)
        gap = (hi64 - lo64).abs()
        p = torch.where(gap > 0, (x - lo64).abs() / torch.where(gap > 0, gap, torch.ones_like(gap)), torch.zeros_like(gap))
        g = torch.Generator(device="cpu").manual_seed(int(attrs["random_round"]) % (2 ** 63))
        u = torch.rand(x.shape, generator=g, dtype=torch.float64).to(x.device)
        out = torch.where(fin & torch.isfinite(hi64) & (u < p), hi, lo)
        return out.to(compute_dtype())
    if attrs.get("range_only") and dtype.is_floating_point:
        # A range check inserted by emulate_precision(range_only=True): the value stays exact but
        # overflows where the declared dtype overflows. Round to nearest sends |x| >= max + ulp(max) / 2
        # to infinity; NaN passes through.
        fi = torch.finfo(dtype)
        thr = fi.max + fi.max / (2.0 - fi.eps) * fi.eps / 2.0
        x = x.to(compute_dtype())
        return torch.where(x.abs() >= thr, torch.where(x > 0, math.inf, -math.inf).to(x.dtype), x)
    if dtype == torch.bool:
        return x != 0
    if dtype.is_floating_point:
        # Every float is computed in float64 here, but a cast to a 16 bit or 8 bit float really loses
        # precision and can overflow, so it rounds through the target dtype (mixed precision training
        # and its loss scaling depend on that). float32 and wider stay exact, matching how models are
        # compared against their float64 PyTorch copies.
        if dtype == torch.float8_e4m3fn:
            # e4m3fn has no infinity. PyTorch's own conversion of a finite value past the grid changed
            # between releases (448 in older ones, NaN from 2.11 for |x| >= 464), so the bits followed
            # the installed torch. Truestar fixes the rule: a finite value saturates to +-448 (the
            # satfinite conversion of the NVIDIA fp8 instructions), +-inf and NaN give NaN.
            m = torch.finfo(dtype).max
            y = x.clamp(-m, m).to(dtype).to(compute_dtype())
            return torch.where(torch.isfinite(x), y, torch.full_like(y, math.nan))
        if torch.finfo(dtype).bits < 32:
            y = x.to(dtype)
            nan = torch.isnan(x)
            if dtype in (torch.float16, torch.bfloat16) and bool(nan.any()):
                y = torch.where(nan, nan_to_16(x, dtype), y)
            return y.to(compute_dtype())
        return x.to(compute_dtype())
    if x.dtype.is_floating_point:
        return float_to_int(x, dtype)
    return x.to(dtype)


def nan_to_16(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The float16 or bfloat16 NaN a cast gives each element of x (SEM-CAST-5): the sign and the top
    payload bits of x's float32 NaN, quiet. bfloat16 keeps the top 16 bits of the float32 pattern
    with the quiet bit set, float16 the sign, the quiet bit and the top 10 fraction bits. PyTorch's
    own conversion gave other bits on other CPUs: on x86 it turned NaNs into the bfloat16 pattern
    0xFFFF, a negative NaN (seen for whole tensors and, on Windows with torch 2.14, for a single
    element too), where arm64 gives 0x7FC0 for the default NaN, so the witness corpus recorded on
    x86 failed on a Graviton. The patterns are built
    as integers and viewed as the 16 bit dtype, so no float conversion of a NaN is involved past the
    float32 one (which keeps the sign and the top payload bits on x86_64 and arm64)."""
    b = x.to(torch.float32).contiguous().view(torch.int32).to(torch.int64)
    if dtype == torch.bfloat16:
        h = ((b >> 16) & 0xFFFF) | 0x0040
    else:
        h = ((b >> 16) & 0x8000) | 0x7E00 | ((b >> 13) & 0x03FF)
    h = torch.where(h >= 0x8000, h - 0x10000, h)
    return h.to(torch.int16).view(dtype)


# Integer dtypes whose float conversion float_to_int defines: the signed conversion each goes
# through (its low bits are the result). uint8 goes through int64, as PyTorch routes it.
_FLOAT_TO_INT_BITS = {torch.int64: 64, torch.int32: 32, torch.int16: 32, torch.int8: 32, torch.uint8: 64}


def float_to_int(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """A float tensor cast to an integer dtype with the same values on every platform and device
    (SEM-CAST-2, SEM-CAST-3). In range values truncate toward zero. NaN, ±inf and values whose
    truncation is outside the signed 64 bit range (int64, uint8) or signed 32 bit range (int32,
    int16, int8) give that range's minimum, -2^63 or -2^31; int16, int8 and uint8 then keep the low
    16 or 8 bits of that result (two's complement). These are the values of x86's truncating
    conversion instructions, so x86 PyTorch converts to the same values and x86 results do not
    change; arm64 saturates instead (float32 3e9 to int32 gives 2^31 - 1, NaN gives 0), and there
    the reference (float64 input) and the compiled cast (float32 input) used to disagree. Only exact
    torch operations are used: truncation, an in range float to integer conversion and an integer
    narrowing. Other integer dtypes (uint16, uint32, uint64) keep torch's conversion of the
    truncated value."""
    bits = _FLOAT_TO_INT_BITS.get(dtype)
    t = torch.trunc(x)
    if bits is None:
        return t.to(dtype)
    lo = -(2.0 ** (bits - 1))
    ok = (t >= lo) & (t < -lo)            # False for NaN
    wide = torch.int64 if bits == 64 else torch.int32
    r = torch.where(ok, t, torch.zeros_like(t)).to(wide)
    r = torch.where(ok, r, torch.full_like(r, int(lo)))
    return r if wide == dtype else r.to(dtype)


# x86 adds already give the NaN bits SEM-CUMSUM-4 states: an invalid add (inf + -inf) gives x86's
# default NaN, the negative quiet NaN, and torch's float add there keeps the added term's NaN when
# both operands are NaN (the reductions/cumsum_fallback golden holds both cases). Elsewhere (arm64:
# the positive default NaN, the running sum's NaN) _scan_nan_bits sets them, so on x86 nothing runs
# and its values cannot change.
_SCAN_NAN_FIX = platform.machine().lower() not in ("x86_64", "amd64", "i386", "i686")


def _scan_nan_bits(running: torch.Tensor, xk: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``s = running + xk`` with defined NaN bits: where both operands are NaN, xk's NaN (quieted,
    xk + xk); where neither is NaN but s is, the negative quiet NaN. One NaN operand passes as the
    add gives it (that NaN, quieted, on every platform)."""
    sn = s.isnan()
    if not bool(sn.any()):
        return s
    rn, xn = running.isnan(), xk.isnan()
    s = torch.where(rn & xn, xk + xk, s)
    return torch.where(sn & ~rn & ~xn, torch.full_like(s, math.nan).neg(), s)


@impl("cumsum")
def _cumsum(attrs, args, shape):
    """out[k] = out[k - 1] + x[k] along dim. NaN bits (SEM-CUMSUM-4): a NaN the sum makes
    (inf + -inf) is the negative quiet NaN, a NaN meeting a NaN gives the added term's NaN."""
    x = args[0]
    if not x.dtype.is_floating_point:
        x = x.to(torch.int64)
    d = attrs["dim"] % x.dim()
    if x.shape[d] == 0:
        return x.clone()
    parts = []
    running = torch.zeros_like(x.select(d, 0))
    for k in range(x.shape[d]):
        xk = x.select(d, k)
        s = running + xk
        if _SCAN_NAN_FIX and x.dtype.is_floating_point:
            s = _scan_nan_bits(running, xk, s)
        running = s
        parts.append(running)
    return torch.stack(parts, dim=d)


def _tri_keep(x, diagonal, upper):
    rows = _iota(x.shape[-2], torch.int64).reshape(-1, 1)
    cols = _iota(x.shape[-1], torch.int64).reshape(1, -1)
    return (cols - rows >= diagonal) if upper else (cols - rows <= diagonal)


@impl("triu")
def _triu(attrs, args, shape):
    """Keep x[..., i, j] where j - i >= diagonal, else 0."""
    x = args[0]
    return torch.where(_tri_keep(x, attrs.get("diagonal", 0), True), x, torch.zeros_like(x))


@impl("tril")
def _tril(attrs, args, shape):
    """Keep x[..., i, j] where j - i <= diagonal, else 0."""
    x = args[0]
    return torch.where(_tri_keep(x, attrs.get("diagonal", 0), False), x, torch.zeros_like(x))


@impl("vector_norm")
def _vector_norm(attrs, args, shape):
    """(sum |x|^p)^(1/p); p = inf is max |x|, p = -inf is min |x|, p = 0 counts nonzeros."""
    x = args[0]
    dims = _dims(attrs, x)
    keep = attrs.get("keepdim", False)
    p = float(attrs.get("ord", 2.0))
    a = torch.where(x < 0, -x, x)
    if p == math.inf:
        return a.amax(dim=dims, keepdim=keep)
    if p == -math.inf:
        return a.amin(dim=dims, keepdim=keep)
    if p == 0:
        return (a != 0).to(x.dtype).sum(dim=dims, keepdim=keep)
    if p == 2:
        return torch.sqrt((x * x).sum(dim=dims, keepdim=keep))
    return (a ** p).sum(dim=dims, keepdim=keep) ** (1.0 / p)


@impl("group_norm")
def _group_norm(attrs, args, shape):
    """Per sample and group of C / G channels: (x - mean) / sqrt(biased variance + eps), then
    weight and bias per channel."""
    x, w, b = args
    n, c = x.shape[0], x.shape[1]
    g = attrs["num_groups"]
    xg = x.reshape(n, g, -1)
    count = xg.shape[-1]
    mu = xg.sum(dim=-1, keepdim=True) / count
    var = ((xg - mu) * (xg - mu)).sum(dim=-1, keepdim=True) / count
    y = ((xg - mu) / torch.sqrt(var + attrs["eps"])).reshape(x.shape)
    view = (1, c) + (1,) * (x.dim() - 2)
    if w is not None:
        y = y * w.reshape(view)
    if b is not None:
        y = y + b.reshape(view)
    return y


@impl("rms_norm")
def _rms_norm(attrs, args, shape):
    """y = x / sqrt(mean(x^2) + eps) * weight over the trailing dims."""
    x, w = args
    dims = list(range(x.dim() - len(attrs["normalized_shape"]), x.dim()))
    count = 1
    for d in dims:
        count *= x.shape[d]
    ms = (x * x).sum(dim=dims, keepdim=True) / count
    y = x / torch.sqrt(ms + attrs["eps"])
    return y if w is None else y * w


@impl("avg_pool2d")
def _avg_pool2d(attrs, args, shape):
    """Sum over the kernel taps of a zero padded input, divided per output cell by the window size:
    the window clipped to the padded input when count_include_pad, else clipped to the real input."""
    x = args[0]
    kh, kw = _pair(attrs["kernel_size"])
    sh, sw = _pair(attrs.get("stride") or attrs["kernel_size"])
    ph, pw = _pair(attrs.get("padding", 0))
    h, w = x.shape[-2:]
    oh, ow = shape[-2:]
    lead = tuple(x.shape[:-2])
    H = max(h + 2 * ph, (oh - 1) * sh + kh)
    W = max(w + 2 * pw, (ow - 1) * sw + kw)
    xp = torch.zeros(lead + (H, W), dtype=x.dtype, device=x.device)
    xp[..., ph:ph + h, pw:pw + w] = x
    total = torch.zeros(lead + (oh, ow), dtype=x.dtype, device=x.device)
    for u in range(kh):
        for v in range(kw):
            total = total + xp[..., u:u + sh * (oh - 1) + 1:sh, v:v + sw * (ow - 1) + 1:sw]
    div = torch.zeros((oh, ow), dtype=x.dtype, device=x.device)
    for i in range(oh):
        for j in range(ow):
            h0, w0 = i * sh - ph, j * sw - pw
            h1, w1 = min(h0 + kh, h + ph), min(w0 + kw, w + pw)
            size = (h1 - h0) * (w1 - w0)
            if not attrs.get("count_include_pad", True):
                size = (min(h1, h) - max(h0, 0)) * (min(w1, w) - max(w0, 0))
            div[i, j] = attrs["divisor_override"] if attrs.get("divisor_override") else size
    return total / div


@impl("adaptive_max_pool2d")
def _adaptive_max_pool2d(attrs, args, shape):
    """Output cell i takes the max of input rows floor(i*H/out) to ceil((i+1)*H/out), same for columns."""
    x = args[0]
    h, w = x.shape[-2:]
    oh, ow = shape[-2:]
    if oh == 0 or ow == 0:            # no cell: an empty result, as torch gives
        return x.new_empty(tuple(x.shape[:-2]) + (oh, ow))
    rows = []
    for i in range(oh):
        r0, r1 = (i * h) // oh, -(-((i + 1) * h) // oh)
        cols = []
        for j in range(ow):
            c0, c1 = (j * w) // ow, -(-((j + 1) * w) // ow)
            cell = x[..., r0:r1, c0:c1]
            top = cell.amax(dim=(-2, -1))
            if top.is_floating_point():     # -0 < +0 (docs/IR.md): a +0 in the cell makes a zero maximum +0
                plus = ((cell == 0) & ~torch.signbit(cell)).flatten(-2).any(dim=-1)
                top = torch.where((top == 0) & plus, torch.zeros_like(top), top)
            cols.append(top)
        rows.append(torch.stack(cols, dim=-1))
    return torch.stack(rows, dim=-2)


@impl("pad")
def _pad(attrs, args, shape):
    """A tensor of ``value`` with x copied in; negative pads crop."""
    x = args[0]
    pads = list(attrs["pads"])
    out = torch.full(shape, attrs.get("value", 0.0), dtype=x.dtype, device=x.device)
    src = [slice(None)] * x.dim()
    dst = [slice(None)] * x.dim()
    for i in range(len(pads) // 2):
        d = x.dim() - 1 - i
        lo, hi = pads[2 * i], pads[2 * i + 1]
        s0, s1 = max(0, -lo), x.shape[d] - max(0, -hi)
        src[d] = slice(s0, s1)
        dst[d] = slice(max(0, lo), max(0, lo) + max(0, s1 - s0))
    out[tuple(dst)] = x[tuple(src)]
    return out


def _check_bounds(op, index, size, low=None):
    """Every entry of ``index`` in [low, size); ``low`` defaults to -size (a negative index counts
    from the end). gather passes 0: torch.gather refuses a negative index."""
    low = -size if low is None else low
    if index.numel() and (int(index.min()) < low or int(index.max()) >= size):
        raise IRError(f"{op}: index out of range for a dim of size {size} "
                      f"(min {int(index.min())}, max {int(index.max())})", code="TS504")


@impl("index")
def _index(attrs, args, shape):
    x, idx = args[0], list(args[1:])
    for d, i in enumerate(idx):
        if i is not None:
            _check_bounds("index", i, x.shape[d])
    return x[tuple(slice(None) if i is None else i.to(torch.int64) for i in idx)]


@impl("index_select")
def _index_select(attrs, args, shape):
    x, i = args
    d = attrs["dim"] % x.dim()
    _check_bounds("index_select", i, x.shape[d])
    return x[(slice(None),) * d + (i.reshape(-1).to(torch.int64),)]


@impl("gather")
def _gather(attrs, args, shape):
    """out[p] = x[p with coordinate dim replaced by index[p]]."""
    x, i = args
    d = attrs["dim"] % x.dim()
    _check_bounds("gather", i, x.shape[d], low=0)
    coords = []
    for j in range(x.dim()):
        if j == d:
            coords.append(i.to(torch.int64))
        else:
            view = [1] * x.dim()
            view[j] = i.shape[j]
            coords.append(_iota(i.shape[j], torch.int64).reshape(view).expand(i.shape))
    return x[tuple(coords)]


@impl("slice_scatter")
def _slice_scatter(attrs, args, shape):
    x, src = args
    out = x.clone()
    d = attrs["dim"] % x.dim()
    idx = [slice(None)] * x.dim()
    idx[d] = slice(attrs.get("start"), attrs.get("end"), attrs.get("step", 1))
    out[tuple(idx)] = src.to(out.dtype)
    return out


@impl("select_scatter")
def _select_scatter(attrs, args, shape):
    x, src = args
    out = x.clone()
    d = attrs["dim"] % x.dim()
    idx = [slice(None)] * x.dim()
    idx[d] = attrs["index"]
    out[tuple(idx)] = src.to(out.dtype)
    return out


# ----------------------------------------------------------------------------- ops added for decoder LLMs
# (2026-11-24, see docs/LLM.md). Same policy: written from the definition with comparisons, sums and
# plain indexing. No torch.flip, torch.sort, torch.topk, torch.argmax, torch.index_copy or
# torch.multinomial.


def _reverse_index(n: int) -> torch.Tensor:
    return n - 1 - _iota(n, torch.int64)


@impl("flip")
def _flip(attrs, args, shape):
    """out[..., i, ...] = x[..., n - 1 - i, ...] along every flipped dim."""
    x = args[0]
    if x.dim() == 0:
        return x.clone()
    for d in attrs["dims"]:
        d %= x.dim()
        idx = [slice(None)] * x.dim()
        idx[d] = _reverse_index(x.shape[d])
        x = x[tuple(idx)]
    return x


def _isnan(x):
    return x != x


def _less(u, v):
    """u < v with NaN as the largest value (PyTorch's sort order)."""
    if not u.dtype.is_floating_point:
        return u < v
    return (u < v) | (~_isnan(u) & _isnan(v))


def _equal(u, v):
    if not u.dtype.is_floating_point:
        return u == v
    return (u == v) | (_isnan(u) & _isnan(v))


def _sort_last(y: torch.Tensor, descending: bool):
    """Stable sort of the last dim by rank counting: the rank of entry i is the number of entries
    that go before it (strictly smaller, or larger when descending) plus the number of equal entries
    at an earlier position. Returns (values, indices)."""
    n = y.shape[-1]
    pos = _iota(n, torch.int64)
    ranks = []
    block = 512
    for s in range(0, n, block):
        yi = y[..., s:s + block].unsqueeze(-1)       # [..., b, 1]  entry i
        yj = y.unsqueeze(-2)                         # [..., 1, n]  entry j
        before = _less(yi, yj) if descending else _less(yj, yi)
        tie = _equal(yj, yi) & (pos.reshape(1, n) < pos[s:s + block].reshape(-1, 1))
        ranks.append((before | tie).to(torch.int64).sum(dim=-1))
    rank = torch.cat(ranks, dim=-1) if ranks else torch.zeros(y.shape, dtype=torch.int64, device=y.device)
    # indices[r] = the i whose rank is r
    hit = rank.unsqueeze(-1) == pos.reshape(*([1] * rank.dim()), n)   # [..., i, r]
    indices = (hit.to(torch.int64) * pos.reshape(-1, 1)).sum(dim=-2)
    values = IMPLS["gather"]({"dim": -1}, [y, indices], tuple(indices.shape))
    return values, indices


@impl("sort")
def _sort(attrs, args, shapes):
    x = args[0]
    if x.dim() == 0:
        return [x.clone(), torch.zeros((), dtype=torch.int64, device=x.device)]
    d = attrs.get("dim", -1) % x.dim()
    v, i = _sort_last(x.movedim(d, -1), bool(attrs.get("descending", False)))
    return [v.movedim(-1, d).contiguous(), i.movedim(-1, d).contiguous()]


@impl("topk")
def _topk(attrs, args, shapes):
    """The first k entries of a stable sort, descending for the largest, ascending for the smallest."""
    x = args[0]
    k = attrs["k"]
    if x.dim() == 0:
        return [x.clone(), torch.zeros((), dtype=torch.int64, device=x.device)]
    d = attrs.get("dim", -1) % x.dim()
    v, i = _sort_last(x.movedim(d, -1), bool(attrs.get("largest", True)))
    return [v[..., :k].movedim(-1, d).contiguous(), i[..., :k].movedim(-1, d).contiguous()]


def _arg_extreme(attrs, x, largest: bool):
    """Index of the first maximum (or minimum) along dim; a NaN counts as the extreme, as in PyTorch."""
    dim = attrs.get("dim")
    keep = bool(attrs.get("keepdim", False))
    rank = x.dim()
    y = x.reshape(-1) if dim is None else (x if rank == 0 else x.movedim(dim % rank, -1))
    if y.dim() == 0:
        y = y.reshape(1)
    n = y.shape[-1]
    if n == 0:
        raise IRError("argmax/argmin over an empty dim", code="TS2172")
    ext = y.amax(dim=-1, keepdim=True) if largest else y.amin(dim=-1, keepdim=True)
    target = y == ext
    if y.dtype.is_floating_point:
        nan = _isnan(y)
        target = torch.where(nan.any(dim=-1, keepdim=True), nan, target)
    pos = _iota(n, torch.int64).expand(y.shape)
    out = torch.where(target, pos, torch.full_like(pos, n)).amin(dim=-1)
    if dim is None:
        return out.reshape((1,) * rank) if keep else out.reshape(())
    if rank == 0:
        return out.reshape(())
    return out.unsqueeze(dim % rank) if keep else out


IMPLS["argmax"] = lambda attrs, args, shape: _arg_extreme(attrs, args[0], True)
IMPLS["argmin"] = lambda attrs, args, shape: _arg_extreme(attrs, args[0], False)


@impl("index_copy")
def _index_copy(attrs, args, shape):
    """out = x; out.select(dim, index[j]) = src.select(dim, j). Repeated indices would make the result
    depend on write order, so they are an error."""
    x, i, src = args
    d = attrs["dim"] % x.dim()
    _check_bounds("index_copy", i, x.shape[d])
    idx = i.to(torch.int64) % max(x.shape[d], 1)
    if len(set(idx.tolist())) != idx.numel():
        raise IRError(f"index_copy: repeated indices {idx.tolist()}; the result would depend on write order",
                      code="TS504")
    if isinstance(x, RowPatch):
        if d == 0:
            return x.index_copy(idx, src)
        x = x.dense()
    out = x.clone()
    out[(slice(None),) * d + (idx,)] = src.to(out.dtype)
    return out


_MASK64 = (1 << 64) - 1


def splitmix64(z: int) -> int:
    """One SplitMix64 step (Steele, Lea and Flood 2014) on a 64 bit unsigned integer."""
    z = (z + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def uniform01(seed: int, offset: int, counter: int) -> float:
    """The uniform draw in [0, 1) of the IR's sampling ops: 53 bits of
    splitmix64(splitmix64(splitmix64(seed) ^ offset) ^ counter). Pure integer arithmetic, so every
    backend can reproduce it exactly."""
    h = splitmix64(splitmix64(splitmix64(seed & _MASK64) ^ (offset & _MASK64)) ^ (counter & _MASK64))
    return (h >> 11) * (2.0 ** -53)


@impl("multinomial")
def _multinomial(attrs, args, shape):
    """Inverse CDF sampling: with u the uniform draw for (seed, offset, row * num_samples + s), the
    sample is the first category whose running weight sum exceeds u times the total weight."""
    p = args[0]
    offset = int(args[1].item()) if len(args) > 1 and args[1] is not None else 0
    rows = p.reshape(1, -1) if p.dim() == 1 else p
    n = attrs.get("num_samples", 1)
    out = torch.zeros((rows.shape[0], n), dtype=torch.int64, device=p.device)
    for r in range(rows.shape[0]):
        w = rows[r].tolist()
        if any(not math.isfinite(v) or v < 0 for v in w):
            raise IRError(f"multinomial: row {r} has a negative, infinite or NaN weight", code="TS2193")
        cum, run = [], 0.0
        for v in w:
            run += v
            cum.append(run)
        total = run
        if total <= 0:
            raise IRError(f"multinomial: row {r} has no positive weight", code="TS2193")
        last = max(k for k, v in enumerate(w) if v > 0)
        for s in range(n):
            target = uniform01(attrs["seed"], offset, r * n + s) * total
            k = sum(1 for c in cum if c <= target)
            out[r, s] = min(k, last)
    return out.reshape(shape)


def _extreme_over(attrs, x, largest: bool):
    """The running max (or min) over each reduced dim in turn; a NaN anywhere in a window wins, and
    -0 counts as less than +0 (zero_tie_max), so the result does not depend on the order."""
    keep = attrs.get("keepdim", False)
    out = x
    for d in sorted(_dims(attrs, x), reverse=True):
        if out.dim() == 0:
            break
        acc = out.select(d, 0)
        for k in range(1, out.shape[d]):
            v = out.select(d, k)
            better = (v > acc) if largest else (v < acc)
            if v.dtype.is_floating_point:
                better = better | (v != v)
                better = better & (acc == acc)
            acc = torch.where(better, v, acc)
            if v.dtype.is_floating_point:   # -0 < +0 (zero_tie_max): the same result in any order
                acc = zero_tie_max(acc, v, acc) if largest else zero_tie_min(acc, v, acc)
        out = acc.unsqueeze(d) if keep else acc
    return out


IMPLS["amax"] = lambda attrs, args, shape: _extreme_over(attrs, args[0], True)
IMPLS["amin"] = lambda attrs, args, shape: _extreme_over(attrs, args[0], False)


@impl("random")
def _random(attrs, args, shape):
    """The keyed generator through its torch implementation (truestar.rng), on the device the
    interpreter runs on (its torch path gives the same bits on the CPU and on CUDA). Floating draws
    are exact in their declared dtype, so holding them in float64 loses nothing."""
    from .. import rng

    key = int(args[0].item())
    streams = [int(a.item()) for a in args[1:]]
    out = rng.generate(attrs["dist"], shape, attrs["dtype"], key, attrs["site"], streams,
                       p=attrs.get("p"), low=attrs.get("low", 0), high=attrs.get("high"),
                       device=args[0].device, backend="torch")
    return out.to(compute_dtype()) if out.dtype.is_floating_point else out


@impl("scatter_add")
def _scatter_add(attrs, args, shape):
    """out = x; out[p with coordinate dim replaced by index[p]] += src[p] for every p.

    Written with indexed assignment, never torch.scatter_add. When no row repeats an index along dim
    (the gradients of sort and topk) every entry receives at most one addition and one assignment
    does it. Otherwise the positions along dim are added one at a time, in increasing order, so
    repeated indices sum in a fixed order."""
    x, i, src = args
    d = attrs["dim"] % max(x.dim(), 1)
    out = x.to(compute_dtype()).clone() if x.dtype.is_floating_point else x.clone()
    if x.dim() == 0:
        return out + src
    _check_bounds("scatter_add", i, x.shape[d])
    i = i.to(torch.int64) % x.shape[d]
    src = src.to(out.dtype)
    grids = []
    for j in range(x.dim()):
        view = [1] * x.dim()
        view[j] = i.shape[j]
        grids.append(_iota(i.shape[j], torch.int64).reshape(view).expand(i.shape))
    srt = i.sort(dim=d).values if i.shape[d] > 1 else i
    repeats = i.shape[d] > 1 and bool((srt.narrow(d, 1, i.shape[d] - 1) == srt.narrow(d, 0, i.shape[d] - 1)).any())
    if not repeats:
        coords = tuple(i if j == d else grids[j] for j in range(x.dim()))
        out[coords] = out[coords] + src
        return out
    for k in range(i.shape[d]):
        coords = tuple((i if j == d else grids[j]).select(d, k) for j in range(x.dim()))
        out[coords] = out[coords] + src.select(d, k)
    return out


# ----------------------------------------------------------------------------- convolution and pooling
# gradients, written from the forward formulas (each kernel tap is a strided slice), not F.conv2d.


def _padded_extent(size: int, out: int, s: int, d: int, k: int, p: int) -> int:
    return max(size + 2 * p, (out - 1) * s + d * (k - 1) + 1)


@impl("conv2d_input_grad")
def _conv2d_input_grad(attrs, args, shape):
    """x_bar = the adjoint of conv2d in x: each tap (u, v) sends g[n, o, i, j] * w[o, c, u, v] to
    padded position (i*s + u*d, j*s + v*d); the padding is dropped at the end."""
    g, w = args
    sh, sw = _pair(attrs.get("stride", 1))
    ph, pw = _pair(attrs.get("padding", 0))
    dh, dw = _pair(attrs.get("dilation", 1))
    groups = attrs.get("groups", 1)
    n, c, h, wd = shape
    o, cg, kh, kw = w.shape
    oh, ow = g.shape[2:]
    H, W = _padded_extent(h, oh, sh, dh, kh, ph), _padded_extent(wd, ow, sw, dw, kw, pw)
    xp = torch.zeros((n, groups, cg, H, W), dtype=g.dtype, device=g.device)
    gg = g.reshape(n, groups, o // groups, oh, ow)
    wg = w.reshape(groups, o // groups, cg, kh, kw)
    for u in range(kh):
        for v in range(kw):
            r0, c0 = u * dh, v * dw
            xp[:, :, :, r0:r0 + sh * (oh - 1) + 1:sh, c0:c0 + sw * (ow - 1) + 1:sw] += \
                _contract("ngohw,goc->ngchw", gg, wg[:, :, :, u, v])
    return xp.reshape(n, c, H, W)[:, :, ph:ph + h, pw:pw + wd].contiguous()


@impl("conv2d_weight_grad")
def _conv2d_weight_grad(attrs, args, shape):
    """w_bar[o, c, u, v] = sum over n, i, j of xpad[n, g(o) Cg + c, i*s + u*d, j*s + v*d] g[n, o, i, j]."""
    x, g = args
    sh, sw = _pair(attrs.get("stride", 1))
    ph, pw = _pair(attrs.get("padding", 0))
    dh, dw = _pair(attrs.get("dilation", 1))
    groups = attrs.get("groups", 1)
    o, cg, kh, kw = shape
    n, c, h, wd = x.shape
    oh, ow = g.shape[2:]
    H, W = _padded_extent(h, oh, sh, dh, kh, ph), _padded_extent(wd, ow, sw, dw, kw, pw)
    xp = torch.zeros((n, c, H, W), dtype=x.dtype, device=x.device)
    xp[:, :, ph:ph + h, pw:pw + wd] = x
    xg = xp.reshape(n, groups, cg, H, W)
    gg = g.reshape(n, groups, o // groups, oh, ow)
    out = torch.zeros((groups, o // groups, cg, kh, kw), dtype=x.dtype, device=x.device)
    for u in range(kh):
        for v in range(kw):
            r0, c0 = u * dh, v * dw
            patch = xg[:, :, :, r0:r0 + sh * (oh - 1) + 1:sh, c0:c0 + sw * (ow - 1) + 1:sw]
            out[:, :, :, u, v] = torch.einsum("ngchw,ngohw->goc", patch, gg)
    return out.reshape(o, cg, kh, kw)


def _pool_tap_grid(attrs, x_shape, out_hw):
    """For max_pool2d over an input of ``x_shape`` with ``out_hw`` windows: the padded extent, and for
    each tap (u, v) in row major order its slices into the padded input and the flat index
    (h * W + w, into the unpadded input) of the cell each window reads there, -1 in the padding."""
    kh, kw = _pair(attrs["kernel_size"])
    sh, sw = _pair(attrs.get("stride") or attrs["kernel_size"])
    ph, pw = _pair(attrs.get("padding", 0))
    dh, dw = _pair(attrs.get("dilation", 1))
    h, w = x_shape[2:]
    oh, ow = out_hw
    H, W = _padded_extent(h, oh, sh, dh, kh, ph), _padded_extent(w, ow, sw, dw, kw, pw)
    taps = []
    for u in range(kh):
        for v in range(kw):
            r0, c0 = u * dh, v * dw
            rows, cols = slice(r0, r0 + sh * (oh - 1) + 1, sh), slice(c0, c0 + sw * (ow - 1) + 1, sw)
            hi = torch.arange(oh, dtype=torch.int64) * sh + r0 - ph
            wi = torch.arange(ow, dtype=torch.int64) * sw + c0 - pw
            inside = ((hi >= 0) & (hi < h))[:, None] & ((wi >= 0) & (wi < w))[None, :]
            flat = torch.where(inside, hi[:, None] * w + wi[None, :], torch.full((oh, ow), -1, dtype=torch.int64))
            taps.append((rows, cols, flat))
    return (H, W, ph, pw), taps


def max_pool2d_taps(attrs, x, out_hw):
    """The decision of ``max_pool2d_grad``: for each window [n, c, i, j], the flat index (h * W + w)
    of the input cell its cotangent goes to, the first maximal tap in row major order (PyTorch's tie
    rule); -1 when no cell takes it (a window whose maximum is NaN, or reached only in the padding).
    int64, on x's device."""
    n, c, h, w = x.shape
    oh, ow = out_hw
    (H, W, ph, pw), grid = _pool_tap_grid(attrs, x.shape, out_hw)
    y = IMPLS["max_pool2d"](attrs, [x], (n, c, oh, ow))
    xp = torch.full((n, c, H, W), -math.inf, dtype=x.dtype, device=x.device)
    xp[:, :, ph:ph + h, pw:pw + w] = x
    taps = torch.full((n, c, oh, ow), -1, dtype=torch.int64, device=x.device)
    taken = torch.zeros((n, c, oh, ow), dtype=torch.bool, device=x.device)
    for rows, cols, flat in grid:
        first = (xp[:, :, rows, cols] == y) & ~taken
        taken = taken | first
        taps = torch.where(first, flat.to(taps.device), taps)
    return taps


@impl("max_pool2d_grad")
def _max_pool2d_grad(attrs, args, shape, taps=None):
    """Each window sends its cotangent to its first maximal tap in row major order (PyTorch's tie
    rule), the taps walked as strided slices of the input padded with minus infinity. ``taps``
    (the layout of max_pool2d_taps) replaces that decision: the cotangent of each window goes to the
    cell named there (the noise verdict replays a compiled run's winners this way)."""
    x, g = args
    n, c, h, w = x.shape
    oh, ow = g.shape[2:]
    (H, W, ph, pw), grid = _pool_tap_grid(attrs, x.shape, (oh, ow))
    if taps is None:
        taps = max_pool2d_taps(attrs, x, (oh, ow))
    taps = taps.to(g.device)
    out = torch.zeros((n, c, H, W), dtype=g.dtype, device=g.device)
    for rows, cols, flat in grid:
        first = (taps == flat.to(taps.device)) & (taps >= 0)
        out[:, :, rows, cols] += torch.where(first, g, torch.zeros_like(g))
    return out[:, :, ph:ph + h, pw:pw + w].contiguous()


def _decision_hooks(node, args, o, out, overrides, capture, dev):
    """capture and overrides for one output of one node (run and its device twin). A float decision
    op's output is the decision itself. ``max_pool2d_grad`` decides inside the op, so its captured
    and overriding tensors are window winners (max_pool2d_taps), and an override reroutes the
    cotangent the reference computed to those winners. ``topk`` and ``sort`` decide with their index
    output: an override of it makes the values output the entries at those indices."""
    pool = node.op == "max_pool2d_grad"
    if (node.op in ("topk", "sort") and overrides is not None and o is node.outputs[0]
            and id(node.outputs[1]) in overrides and args[0].dim() > 0):
        if capture is not None and id(o) in capture:
            capture[id(o)] = out
        return args[0].gather(node.attrs.get("dim", -1) % args[0].dim(),
                              overrides[id(node.outputs[1])].to(args[0].device, torch.int64))
    if capture is not None and id(o) in capture:
        capture[id(o)] = max_pool2d_taps(node.attrs, args[0], tuple(args[1].shape[2:])) if pool else out
    if overrides is not None and id(o) in overrides:
        if pool:
            out = _max_pool2d_grad(node.attrs, args, tuple(out.shape), taps=overrides[id(o)].to(dev))
        else:
            out = overrides[id(o)].to(dev, out.dtype)
    return out


@impl("mla_attention")
def _mla_attention(attrs, args, shape):
    """float64 absorbed MLA attention over the cache before pos[0] and the step's new latents
    (truestar.mla.latent.reference)."""
    from ..mla.latent import reference as mla_ref
    return mla_ref(*args, attrs["scale"]).to(args[0].dtype)


@impl("paged_attention")
def _paged_attention(attrs, args, shape):
    """float64 attention of every row over its own slots 0 .. pos through its block table row
    (truestar.serve.paged.reference)."""
    from ..serve.paged import reference as paged_ref
    return paged_ref(*args, attrs["layer"], attrs["block"], attrs["scale"]).to(args[0].dtype)


@impl("quant_linear")
def _quant_linear(attrs, args, shape):
    """float64 x @ dequant(W)^T + b from the exactly decoded weight (truestar.quant.native); the
    W8A8 formats round the activations by the format's rule first."""
    from ..quant import native as QN
    x, data, scale, zero, perm, bias = args
    qw = QN.weight_of(attrs["spec"], data, scale, zero, perm)
    # in the interpreter's compute dtype like every other op: float64 by default, float32 for the
    # independent float32 evaluation of a verified call (before 12-01 it stayed float64 there, that
    # evaluation failed, and the routes of a quantized MoE were judged with no measured noise)
    return QN.reference(x, qw, bias).to(compute_dtype())


@impl("kvq_attention")
def _kvq_attention(attrs, args, shape):
    """float64 attention over the dequantized cache and the live tail after it, grouped query heads
    mapped h -> h // (Hq / Hkv): exactly what truestar.kvquant's kernel computes, unrounded."""
    q, kd, ks, vd, vs, tk, tv, tl = args[:8]
    pl = args[8] if len(args) > 8 else None      # live keys of a fixed capacity prefix, or None
    kb, vb = (args[9], args[10]) if len(args) > 10 and args[9] is not None else (None, None)
    fmt, group, vgroup, channel = attrs["fmt"], attrs["group"], attrs["vgroup"], attrs["channel"]

    def deq(d, s, g, per_channel, bs=None):
        if bs is not None:                       # int4 / nvfp4 (truestar.kvquant.low), back to x
            from ..kvquant import low
            x = low.dequantize(d.to(torch.uint8), bs.to(torch.uint8).view(torch.float8_e4m3fn), s, fmt, g)
            return low.unrotate(x) if attrs.get("rot") else x
        if fmt == "fp8":
            d = d.to(torch.uint8).view(torch.float8_e4m3fn)
        n = d.shape[2]
        s = s.to(torch.float64).repeat_interleave(g, dim=2)[:, :, :n]
        return d.to(torch.float64) * (s if per_channel else s[..., None])

    k = deq(kd, ks, group, channel, kb)
    v = deq(vd, vs, vgroup, False, vb)
    if pl is not None:
        p = int(pl.reshape(-1)[0])
        k, v = k[:, :, :p], v[:, :, :p]
    n = int(tl.reshape(-1)[0])
    k = torch.cat([k, tk[:, :, :n].to(torch.float64)], dim=2)
    v = torch.cat([v, tv[:, :, :n].to(torch.float64)], dim=2)
    rep = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    scale = attrs.get("scale") or 1.0 / math.sqrt(q.shape[-1])
    w = softmax(torch.matmul(q.to(torch.float64), k.transpose(-2, -1)) * scale, -1)
    return torch.matmul(w, v).to(q.dtype)


class _PerThreadModule(type(math)):
    """``reference.COMPUTE_DTYPE`` reads this thread's compute dtype; assigning it raises (
    the former process wide value was swapped and restored by assignment, and such code must move to
    set_compute_dtype, which returns the previous value to restore). ``reference.COND_TRACE`` reads and
    sets this thread's value."""

    COMPUTE_DTYPE = property(lambda self: compute_dtype(), lambda self, v: _no_compute_dtype_assignment(v))
    COND_TRACE = property(lambda self: cond_trace(), lambda self, v: set_cond_trace(v))


import sys as _sys  # noqa: E402

_sys.modules[__name__].__class__ = _PerThreadModule
