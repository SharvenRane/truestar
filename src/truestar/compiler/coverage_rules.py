"""Kernel rules added with the op coverage work (2026-11-24, docs/MODEL_COVERAGE.md, docs/COMPILER.md).

Before these, every op below ran on the float64 CPU reference (a fallback) in the compiled programs
of the coverage list: the causal mask of Llama, Qwen2 and Whisper (``triu``), Swin's window padding
and shifted window mask (``pad``, ``slice_scatter``), group and RMS norms, the 3D and unfold padding.

* ``triu`` and ``tril``: ``where(col - row >= k, x, 0)`` with the kernel IR's index values.
* ``pad`` (constant): a strided read of the input at ``i - before`` along every padded dim, with the
  pad value where the read falls outside (the same load convolution uses for zero padding).
* ``flip``: a read at ``size - 1 - i`` (fixed sizes).
* ``slice_scatter`` (step 1) and ``select_scatter``: ``where(i in the slice, src at i - start, x)``.
* ``pow`` with any constant exponent: an integer exponent up to 16 is a product chain (binary
  powering); another exponent is ``exp(c log x)`` for x > 0, with the reference's values at 0 and
  below (0 or inf at 0, NaN below 0 for a non integer exponent).

``group_norm``, ``rms_norm`` and ``vector_norm`` are compiled through the lowerings autodiff uses
(ir/grad_rules_extra.py, each equal to the fused op to rounding): ``lower_composites`` rewrites them
into primitive ops, which all have kernel rules, before the program is lowered.
"""

from __future__ import annotations

import math
from typing import List

import torch

from .. import kernel as K
from ..ir.core import Program
from ..kernel import ir as kir
from .conv_rules import aff
from .lower import NotLowerable, _bool, _num, bidx, kind_of, rule

# ----------------------------------------------------------------------------- masks


@rule("triu", "tril")
def _tri(L, node):
    x = L.operand(node.inputs[0])
    shape = L.shape_of(node.output)
    if len(shape) < 2:
        raise NotLowerable("triu and tril need at least two dims")
    k = int(node.attrs.get("diagonal", 0))
    upper = node.op == "triu"

    def fn(idx, lo):
        r, c = idx[-2], idx[-1]
        diff = K.index(c) - K.index(r)
        keep = (diff >= float(k)) if upper else (diff <= float(k))
        return K.where(keep, _num(lo(x, idx), x.kind), 0.0)

    return L.new(shape, "f", fn, (x,), node=node)


# ----------------------------------------------------------------------------- data movement


def _shifted(a, offset: int):
    """The index ``a + offset`` as a strided index even when offset is 0, so a load of a buffer whose
    dim differs from the axis (padding, a scatter source) checks its bounds and reads the pad value
    outside."""
    if isinstance(a, kir.Axis):
        return kir.Strided([kir.Term(a, 1)], offset, 1)
    return aff([(a, 1)], offset)


@rule("pad")
def _pad(L, node):
    x = L.strided_operand(node.inputs[0])
    pads = [int(p) for p in node.attrs["pads"]]
    value = float(node.attrs.get("value", 0.0) or 0.0)
    shape = L.shape_of(node.output)
    rank = len(shape)
    before = [0] * rank
    padded = [False] * rank
    for i in range(len(pads) // 2):
        before[rank - 1 - i] = pads[2 * i]
        padded[rank - 1 - i] = bool(pads[2 * i] or pads[2 * i + 1])

    def fn(idx, lo):
        read = tuple(_shifted(a, -b) if p else a for a, b, p in zip(idx, before, padded))
        return lo(x, read, value)

    return L.new(shape, "f", fn, (x,), node=node)


@rule("flip")
def _flip(L, node):
    x = L.strided_operand(node.inputs[0])
    shape = L.shape_of(node.output)
    dims = {d % len(shape) for d in node.attrs["dims"]}
    for d in dims:
        if not isinstance(shape[d], int):
            raise NotLowerable("flip of a symbolic dim has no kernel form yet")

    def fn(idx, lo):
        read = tuple(aff([(a, -1)], shape[d] - 1) if d in dims else a for d, a in enumerate(idx))
        return lo(x, read)

    return L.new(shape, "f", fn, (x,), node=node)


def _bounds(size, start, end):
    """Normalized [start, end) of a step 1 slice; symbolic sizes take a plain start and end None."""
    if isinstance(size, int):
        s, e, _ = slice(start, end, 1).indices(size)
        return s, e
    if (start or 0) < 0 or (end is not None and end < 0):
        raise NotLowerable("a negative slice bound over a symbolic dim")
    return start or 0, end


@rule("slice_scatter")
def _slice_scatter(L, node):
    xv, sv = node.inputs
    x = L.operand(xv)
    a = node.attrs
    shape = L.shape_of(node.output)
    d = a["dim"] % len(shape)
    step = int(a.get("step", 1) or 1)
    kind = kind_of(node.output.type.dtype)      # a bool mask stays a bool
    conv = _bool if kind == "b" else _num
    if any(s == 0 for s in sv.type.shape):
        # an empty source writes nothing: the result is x (SigLIP2 before transformers 5.24 copies its
        # resized position embeddings into rows [n:] of an n row buffer, an empty slice)
        return L.pointwise(L.new(shape, kind, lambda idx, lo: conv(lo(x, idx), x.kind), (x,), node=node))
    src = L.strided_operand(sv)
    if step != 1:
        # a strided write of one entry over a fixed size dim (Qwen3.5's rotary sections at small head
        # widths, P60) is a write at one index; more entries have no kernel form yet (an exact
        # division read gave wrong values in the first call check, 2026-11-24) and fall back
        size = xv.type.shape[d]
        if not isinstance(size, int):
            raise NotLowerable("slice_scatter with a step other than 1 over a symbolic dim")
        pos = list(range(*slice(a.get("start"), a.get("end"), step).indices(size)))
        if len(pos) != 1:
            raise NotLowerable(f"slice_scatter with a step other than 1 writing {len(pos)} entries (kernel form: 1)")

        def fn_step(idx, lo):
            read = tuple(_shifted(e, -pos[0]) if k == d else e for k, e in enumerate(idx))
            # K.eq: ``==`` of kernel expressions is Python's structural equality (always False here,
            # so the entry was never written; the first call check refused the program)
            return K.where(K.eq(K.index(idx[d]), float(pos[0])), conv(lo(src, read, 0.0), src.kind), conv(lo(x, idx), x.kind))

        return L.new(shape, kind, fn_step, (x, src), node=node)
    start, end = _bounds(xv.type.shape[d], a.get("start"), a.get("end"))

    def fn(idx, lo):
        i = K.index(idx[d])
        inside = i >= float(start)
        if end is not None:
            inside = inside & (i < float(end))
        read = tuple(_shifted(e, -start) if k == d else e for k, e in enumerate(idx))
        return K.where(inside, conv(lo(src, read, 0.0), src.kind), conv(lo(x, idx), x.kind))

    return L.new(shape, kind, fn, (x, src), node=node)


@rule("select_scatter")
def _select_scatter(L, node):
    xv, sv = node.inputs
    x, src = L.operand(xv), L.operand(sv)
    shape = L.shape_of(node.output)
    d = node.attrs["dim"] % len(shape)
    index = int(node.attrs["index"])
    if index < 0:
        if not isinstance(shape[d], int):
            raise NotLowerable("a negative select_scatter index over a symbolic dim")
        index += shape[d]

    kind = kind_of(node.output.type.dtype)      # a bool mask stays a bool (it was a float32 0/1 before)
    conv = _bool if kind == "b" else _num

    def fn(idx, lo):
        at = K.eq(K.index(idx[d]), float(index))
        read = tuple(e for k, e in enumerate(idx) if k != d)
        return K.where(at, conv(lo(src, read), src.kind), conv(lo(x, idx), x.kind))

    return L.new(shape, kind, fn, (x, src), node=node)


# ----------------------------------------------------------------------------- maximum and minimum


@rule("maximum", "minimum")
def _extreme(L, node):
    """The larger (smaller) operand; a NaN in either propagates, as the reference (torch.maximum), and
    -0 counts as less than +0 (IEEE 754-2019, docs/IR.md): a zero tie is a + b for the maximum, +0
    unless both are -0, and -((-a) + (-b)) for the minimum, so the result is the same in either order."""
    a, b = (L.operand(v) for v in node.inputs)
    shape = L.shape_of(node.output)
    larger = node.op == "maximum"

    def fn(idx, lo):
        va = _num(lo(a, bidx(a.shape, shape, idx)), a.kind)
        vb = _num(lo(b, bidx(b.shape, shape, idx)), b.kind)
        pick = (va > vb) if larger else (va < vb)
        tie = (va + vb) if larger else -((-va) + (-vb))
        return K.where(K.eq(va, 0.0) & K.eq(vb, 0.0), tie, K.where(pick | K.ne(va, va), va, vb))

    return L.new(shape, "f", fn, (a, b), node=node)


# ----------------------------------------------------------------------------- pow


def _int_power(x, n: int):
    """x ** n for an integer 1 <= n <= 16 by binary powering (at most 7 products)."""
    result, base = None, x
    while n:
        if n & 1:
            result = base if result is None else result * base
        n >>= 1
        if n:
            base = base * base
    return result


@rule("pow")
def _pow(L, node):
    a, b = node.inputs
    xb = L.operand(b)
    xa = L.operand(a)
    if (xb.const is None and xa.const is not None and a.type.rank == 0 and float(xa.const) > 0.0
            and xb.kind == "f"):
        # c ** x for a positive constant base (the rotary inverse frequencies 10000 ** (2i / d)):
        # exp(x * ln c). It took the float64 CPU fallback on every call before (2026-11-25).
        lc = math.log(float(xa.const))
        shape = L.shape_of(node.output)
        return L.new(shape, "f", lambda idx, lo: K.exp(_num(lo(xb, bidx(xb.shape, shape, idx)), xb.kind) * lc),
                     (xb,), node=node)
    if xb.const is None or b.type.rank != 0:
        raise NotLowerable("pow with a tensor exponent has no kernel rule yet")
    c = float(xb.const)
    x = L.operand(a)
    shape = L.shape_of(node.output)

    def base(idx, lo):
        return _num(lo(x, bidx(x.shape, shape, idx)), x.kind)

    if c == 0.0:
        return L.new(shape, "f", lambda idx, lo: kir.Const(1.0) + base(idx, lo) * 0.0, (x,), node=node)
    if c == 0.5:
        return L.new(shape, "f", lambda idx, lo: K.sqrt(base(idx, lo)), (x,), node=node)
    if c == -0.5:
        return L.new(shape, "f", lambda idx, lo: K.rsqrt(base(idx, lo)), (x,), node=node)
    if c.is_integer() and abs(c) <= 16:
        n = int(abs(c))
        if c > 0:
            return L.new(shape, "f", lambda idx, lo: _int_power(base(idx, lo), n), (x,), node=node)
        return L.new(shape, "f", lambda idx, lo: 1.0 / _int_power(base(idx, lo), n), (x,), node=node)

    at_zero = 0.0 if c > 0 else math.inf

    def general(idx, lo):
        v = base(idx, lo)
        pos = v > 0.0
        safe = K.where(pos, v, 1.0)
        y = K.exp(K.log(safe) * c)
        below = math.nan if not c.is_integer() else None
        if below is None:   # an integer exponent beyond 16: |x|^c with the sign of x^c
            mag = K.exp(K.log(K.abs_(K.where(K.eq(v, 0.0), 1.0, v))) * c)
            neg = (-mag) if int(c) % 2 else mag
            return K.where(pos, y, K.where(K.eq(v, 0.0), at_zero, neg))
        return K.where(pos, y, K.where(K.eq(v, 0.0), at_zero, below))

    return L.new(shape, "f", general, (x,), node=node)


# ----------------------------------------------------------------------------- layer norm backward rows


@rule("norm_rows_grad")
def _norm_rows_grad(L, node):
    """The parameter free layer norm backward (ir/norm_rows_grad.py) as one kernel: per row of x, y and g
    the four row means (of x, of the centred square, of g and of g y) are reductions over the last dim
    inside the kernel, then x_bar = (g - mean(g) - y mean(g y)) / sqrt(var + eps), in the reference's
    order. Each row is summed in a fixed order, so it is the same bits on every run."""
    x, y, g = (L.operand(v) for v in node.inputs)
    if any(o.kind != "f" for o in (x, y, g)):
        raise NotLowerable("norm_rows_grad of a non float operand")
    n = x.shape[-1]
    if not isinstance(n, int):
        raise NotLowerable("norm_rows_grad over a symbolic last dim")
    eps = float(node.attrs["eps"])
    lid = len(L.lvs)

    def fn(idx, lo):
        def at(v, ax):
            return lo(v, tuple(idx[:-1]) + (ax,))

        r1, r2, r3, r4 = (K.axis(f"r{lid}{c}", n) for c in "abcd")
        mean = kir.Reduce("sum", r1, at(x, r1)) / K.dim(n)
        d = at(x, r2) - mean
        s = K.sqrt(kir.Reduce("sum", r2, d * d) / K.dim(n) + eps)
        a = kir.Reduce("sum", r3, at(g, r3)) / K.dim(n)
        b = kir.Reduce("sum", r4, at(g, r4) * at(y, r4)) / K.dim(n)
        return (lo(g, idx) - a - lo(y, idx) * b) / s

    return L.new(L.shape_of(node.output), "f", fn, (x, y, g), heavy=True, node=node)


# ----------------------------------------------------------------------------- composites by lowering

COMPOSITE_OPS = ("group_norm", "rms_norm", "vector_norm", "adaptive_max_pool2d",
                 "fft", "rfft", "irfft")   # the DFT as matmul stages (ir/fft.py, lower_fft), not a grad_rules lowering


def device_arg_extreme(attrs, args, shape):
    """argmax and argmin on the device's own tensors: the reference's definition (first index of the
    extreme, a NaN counts as the extreme) with the position vector made on the same device."""
    x = args[0]
    largest = attrs.get("_largest", True)
    dim = attrs.get("dim")
    keep = bool(attrs.get("keepdim", False))
    rank = x.dim()
    y = x.reshape(-1) if dim is None else (x if rank == 0 else x.movedim(dim % rank, -1))
    if y.dim() == 0:
        y = y.reshape(1)
    n = y.shape[-1]
    ext = y.amax(dim=-1, keepdim=True) if largest else y.amin(dim=-1, keepdim=True)
    target = y == ext
    if y.dtype.is_floating_point:
        nan = y != y
        target = torch.where(nan.any(dim=-1, keepdim=True), nan, target)
    pos = torch.arange(n, dtype=torch.int64, device=y.device).expand(y.shape)
    out = torch.where(target, pos, torch.full_like(pos, n)).amin(dim=-1)
    if dim is None:
        return out.reshape((1,) * rank) if keep else out.reshape(())
    if keep and rank:
        out = out.unsqueeze(dim % rank)
    return out


DEVICE_INT_IMPLS = {"argmax": lambda attrs, args, shape: device_arg_extreme(dict(attrs, _largest=True), args, shape),
                    "argmin": lambda attrs, args, shape: device_arg_extreme(dict(attrs, _largest=False), args, shape)}


def _strided_scatter(n) -> bool:
    return n.op == "slice_scatter" and int(n.attrs.get("step", 1) or 1) != 1


def lower_strided_slice_scatter(e, node) -> None:
    """Write a ``slice_scatter`` with step s > 1 along a fixed size dim n (a multiple of s) as kernel
    ready ops: view the dim as ``[n / s, s]``, take the column ``r = first % s`` (``select``), write
    the source into it with a step 1 ``slice_scatter`` at ``first // s``, and put the column back
    (``select_scatter``). Every entry is copied, never computed, so the result is the same bits as
    the strided write. Interleaved rotary embeddings write this way (Wan 2.1 and 2.2 assign
    ``out[..., 0::2]`` and ``out[..., 1::2]``); before, each such write ran on the float64 CPU
    reference inside a compiled program. A symbolic dim, an n that is not a multiple of s, or a
    write of no entry raises, and the node keeps its usual path."""
    x, src = node.inputs
    shape = list(node.output.type.shape)
    d = node.attrs["dim"] % len(shape)
    s = int(node.attrs.get("step", 1))
    n = shape[d]
    if not isinstance(n, int) or s < 1 or n % s:
        raise NotLowerable(f"strided slice_scatter over dim size {n} with step {s}")
    pos = list(range(*slice(node.attrs.get("start"), node.attrs.get("end"), s).indices(n)))
    if not pos:
        raise NotLowerable("a strided slice_scatter that writes nothing")
    r, k0 = pos[0] % s, pos[0] // s
    split = shape[:d] + [n // s, s] + shape[d + 1:]
    xr = e.op("reshape", x, shape=split)
    col = e.op("select", xr, dim=d + 1, index=r)
    col = e.op("slice_scatter", col, src, dim=d, start=k0, end=k0 + len(pos), step=1)
    yr = e.op("select_scatter", xr, col, dim=d + 1, index=r)
    e.op("reshape", yr, shape=shape, out=node.output)


def _mean_sizes(node):
    x = node.inputs[0]
    rank = len(x.type.shape)
    dims = node.attrs.get("dims")
    dims = list(range(rank)) if not dims else sorted({d % max(rank, 1) for d in dims})
    return dims, [x.type.shape[d] for d in dims]


def _expression_mean(n) -> bool:
    return n.op == "mean" and any(not isinstance(d, int) and not str(d).isidentifier() for d in _mean_sizes(n)[1])


def lower_expression_mean(e, node) -> None:
    """Write a ``mean`` that divides by a dim expression (``2*h``, ``h*w``) as ``sum`` then ONE division
    by the whole element count as a ``dim_scalar`` value. The mean kernel divides by its sizes as
    kernel symbols, and a symbol must be the size of one of the kernel's inputs; when the reduction
    is split (a full mean of ``[B, C, 2*h, 2*w]`` as row sums, then a sum over B), the last kernel
    reads only the ``[B]`` row sums and ``2*h`` is bound by nothing (the step of a flow transformer
    (nn.Veloformer) trained on symbolic latent sizes refused with "symbol d2xh is not the size of any
    input dim"). A ``dim_scalar`` is a host value the runtime evaluates from the program's inputs, so
    it is always bound. The count is an exact int64 on the device, widened once in the dividing
    kernel, and the sum is divided once, as a program with fixed sizes divides it (
    2026-12-01: one division per size rounded several times). Plain symbols keep the kernel form."""
    from .._sympy import sympy as _sp
    from ..ir.core import norm_dim
    x = node.inputs[0]
    dims, sizes = _mean_sizes(node)
    s = e.op("sum", x, dims=dims, keepdim=bool(node.attrs.get("keepdim", False)))
    count = _sp.Integer(1)
    for n in sizes:
        count = count * (n if isinstance(n, int) else _sp.sympify(n))
    d = e.op("dim_scalar", expr=norm_dim(count), dtype=torch.int64, device_scalar=True)
    e.op("div", s, d, out=node.output)


def lower_composites(prog: Program) -> Program:
    """``prog`` with every ``group_norm``, ``rms_norm`` and ``vector_norm`` written as the primitive
    ops of its verified lowering, and every ``fft`` of a fixed length as matmul stages (ir/fft.py),
    (the node's output value is kept, so readers are unchanged). A node whose lowering refuses it
    (a 0 norm, a symbolic fft length) is kept and takes its usual path."""
    from ..ir.grad_rules import LOWERINGS
    from ..ir.fft import lower_fft, lower_irfft, lower_rfft
    from ..ir.transform_util import Emitter
    lowerings = dict(LOWERINGS, fft=lower_fft, rfft=lower_rfft, irfft=lower_irfft,
                     slice_scatter=lower_strided_slice_scatter, mean=lower_expression_mean)
    if not any(n.op in COMPOSITE_OPS or _strided_scatter(n) or _expression_mean(n) for n in prog.nodes):
        return prog
    e = Emitter(Emitter.names_of(prog), "c_", list(prog.params), dict(prog.param_data))
    nodes: List = []
    for n in prog.nodes:
        if n.op in COMPOSITE_OPS or _strided_scatter(n) or _expression_mean(n):
            tmp = Emitter(set(e.names), "c_")
            tmp.context = n.source
            try:
                lowerings[n.op](tmp, n)
            except Exception:   # noqa: BLE001  (an unsupported setting: compile the node as it is)
                nodes.append(n)
                continue
            e.names |= tmp.names
            e.params.extend(tmp.params)
            e.param_data.update(tmp.param_data)
            nodes.extend(tmp.nodes)
            continue
        nodes.append(n)
    out = Program(prog.name, prog.inputs, e.params, e.param_data, nodes, prog.outputs, prog.symbols,
                  prog.state, prog.state_init, prog.key)
    return out



def mean_symbolic_divisors(prog: Program, opts=None) -> Program:
    """``prog`` with every float32 ``mean`` that reduces a symbolic dim away written as ``sum`` and ONE
    division by the whole element count, a ``dim_scalar`` int64 tensor placed on the device
    (2026-11-30, one division since 2026-12-01). The mean's kernel rule divides by
    ``dim(B)`` inside the kernel, and a kernel binds B only from the shape of an input: when the sum
    is stored first (a training step's MSE loss over [B, S, E]), the dividing kernel reads only the
    sum, shape [1], and could not bind B.

    The divisor is the product of the reduced symbolic dims times the static count, an exact
    integer, and the sum is divided once by it: a program compiled with B fixed divides its sum once
    by the same count (lower.py ``_mean``), so both give the same bits. Dividing by B and then by the
    static count rounded twice and differed on most inputs. The integer is widened to the
    compute float inside the dividing kernel, once, as a static count constant is; it never passes
    through a stored 16 bit value (B = 257 stored in bfloat16 is 256)."""
    from .._sympy import sympy as _sp
    from ..ir.core import is_const, norm_dim
    from ..ir.transform_util import Emitter
    todo = []
    for n in prog.nodes:
        if n.op != "mean" or n.extra_outputs or n.inputs[0] is None:
            continue
        x = n.inputs[0]
        if x.type.dtype != torch.float32:
            continue
        dims = n.attrs.get("dims")
        dims = list(range(x.type.rank)) if not dims else [d % x.type.rank for d in dims]
        sym = [x.type.shape[d] for d in dims if not is_const(x.type.shape[d])]
        if not sym:
            continue
        kept = [x.type.shape[d] for d in range(x.type.rank) if d not in dims]
        free = set().union(*[_sp.sympify(d).free_symbols for d in kept]) if kept else set()
        if any(_sp.sympify(d).free_symbols <= free for d in sym):
            continue            # a kept dim carries the symbol: the kernel binds it from its input
        todo.append(n)
    if not todo:
        return prog
    e = Emitter(Emitter.names_of(prog), "ms_", list(prog.params), dict(prog.param_data))
    want = {id(n) for n in todo}
    nodes: List = []
    for n in prog.nodes:
        if id(n) not in want:
            nodes.append(n)
            continue
        x = n.inputs[0]
        e.nodes = []
        e.context = n.source
        dims = n.attrs.get("dims")
        dims = list(range(x.type.rank)) if not dims else [d % x.type.rank for d in dims]
        keep = n.attrs.get("keepdim", False)
        count = _sp.Integer(1)
        for d in dims:
            size = x.type.shape[d]
            count = count * (int(size) if is_const(size) else _sp.sympify(size))
        v = e.op("sum", x, dims=list(n.attrs.get("dims") or []), keepdim=keep)
        div = e.op("dim_scalar", expr=norm_dim(count), dtype=torch.int64, device_scalar=True)
        e.op("div", v, div, out=n.output)
        nodes.extend(e.nodes)
    return Program(prog.name, prog.inputs, e.params, e.param_data, nodes, prog.outputs, prog.symbols,
                   prog.state, prog.state_init, prog.key)


# ----------------------------------------------------------------------------- cat and full as kernels
#
# Both used to be steps of their own: ``cat`` a torch copy that materialized every operand and its
# own result, ``full`` a fill. A rotary embedding (``cat([-x2, x1])``) and the gradient of a slice
# (``cat([dy, zeros])``) then wrote and read the whole activation once more per use. As kernel
# rules the result of a cat is read where it is used (the rotary product inlines it, the two slice
# gradients and their sum are one kernel) and a constant fill is a number inside its reader. The
# lowering tries these rules first and keeps the old steps when a rule refuses (lower.py,
# KERNEL_FIRST_OPS). Every entry is copied, not computed, so the result is the same bits.


@rule("full")
def _full_rule(L, node):
    value = node.attrs.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NotLowerable("full with a value that is not a number")
    from .runtime import saturate_scalar
    value = saturate_scalar(float(value), getattr(torch, L._cur_fdtype or L.opts.dtype))
    shape = L.shape_of(node.output)
    if any(not isinstance(d, int) for d in shape) and any(u.op != "cat" for u in _users(L, node.output)):
        # a kernel without inputs cannot bind a symbolic size: only a constant that every reader
        # (a cat) reads as a number, never stored, may have one
        raise NotLowerable("full of a symbolic shape read by something other than cat")
    return L.new(shape, "f", lambda idx, lo: kir.Const(value), (), node=node)


def _users(L, v):
    users = getattr(L, "_users_cache", None)
    if users is None:
        users = {}
        for n in L.prog.nodes:
            for x in n.inputs:
                if x is not None:
                    users.setdefault(id(x), []).append(n)
        L._users_cache = users
    out = list(users.get(id(v), []))
    if any(o is v for o in L.prog.outputs):
        out.append(type("Out", (), {"op": "output"})())
    return out


def _const_of(L, v):
    """The number a ``full`` value holds, or None."""
    lv = L.vals.get(id(v))
    if lv is None or lv.leaf or lv.args or lv.node is None or lv.node.op != "full":
        return None
    e = lv.fn((), None)
    return float(e.value) if isinstance(e, kir.Const) else None


@rule("cat")
def _cat_rule(L, node):
    xs = [x for x in node.inputs if x is not None]
    shape = L.shape_of(node.output)
    d = node.attrs.get("dim", 0) % len(shape)
    parts, start = [], 0
    for xv in xs:
        size = xv.type.shape[d]
        if not isinstance(size, int):
            raise NotLowerable("cat along a symbolic dim has no kernel form yet")
        if size == 0:
            continue
        if kind_of_value(xv) != "f":
            raise NotLowerable("cat of a bool or integer operand")
        c = _const_of(L, xv)
        parts.append((start, size, c, L.operand(xv) if c is not None else L.masked_operand(xv, (d,))))
        start += size
    if not parts:
        raise NotLowerable("cat of empty operands")

    def piece(p, idx, lo):
        s, _, c, lv = p
        if c is not None:
            return kir.Const(c)
        read = tuple(_shifted(e, -s) if k == d else e for k, e in enumerate(idx))
        return lo(lv, read, 0.0)

    def fn(idx, lo):
        if not isinstance(idx[d], kir.Axis):
            raise kir.IRError("a cat is read along its own dim at an index that is not an axis")
        i = K.index(idx[d])
        e = piece(parts[-1], idx, lo)
        for p in reversed(parts[:-1]):
            e = K.where(i < float(p[0] + p[1]), piece(p, idx, lo), e)
        return e

    # a constant operand stays an argument (never loaded) so that its node belongs to this kernel
    out = L.new(shape, "f", fn, tuple(p[3] for p in parts), node=node)
    # every other dim hands its index on to the pieces (view fusion, LV.sdims)
    ok = set(range(len(shape))) - {d}
    for p in parts:
        if p[2] is None:
            ok &= set(L.sd(p[3]))
    out.sdims = frozenset(ok)
    return out


def kind_of_value(v):
    """The dtype kind of a value, as the lowering classifies it.

    Args:
        v: the IR value.
    """
    from .lower import kind_of
    return kind_of(v.type.dtype)
