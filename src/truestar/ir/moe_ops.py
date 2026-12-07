"""The IR ops of routed mixture of experts layers (docs/MOE.md).

``moe_experts(x, idx, w, gate_up, down) act=`` is the experts half of a routed top k MoE block:
x ``[T, H]`` float, idx ``[T, k]`` int (expert of each slot), w ``[T, k]`` float (its weight),
gate_up ``[E, 2I, H]``, down ``[E, H, I]``; act one of ``silu``, ``gelu``, ``gelu_tanh``, ``relu``.
The result ``[T, H]`` has x's dtype::

    out[t] = sum_j w[t, j] * down[e] @ (act(gate_up[e, :I] @ x[t]) * (gate_up[e, I:] @ x[t])),  e = idx[t, j]

* Reference: that sum in float64, one slot and expert at a time (the definition).
* Reverse mode: ``moe_experts_grad(x, idx, w, gate_up, down, dout) act=`` defines four values,
  the cotangents of x, w, gate_up and down (idx has none), emitted once per node; its reference is
  torch.autograd through the float64 definition.
* Forward mode and batching: the static form as IR ops (every expert on every token, a mask keeps the
  routed ones; the importer's form before 2026-11-27), registered as the op's lowering. Reverse mode
  keeps the op whole (``grad_rules.KEEP_WHOLE``) so its gradient is the routed backward.
* Compiled (compiler/runtime.py, an index step): both ops run truestar.moe.routed (Triton on CUDA,
  only the routed experts; the torch grouped form on the CPU), checked against these references on
  their first run like every library step. Expert indices outside 0..E-1 are recorded on the device
  and raised after the run (no host sync).

The importer maps ``torch.ops.truestar.moe_experts`` (truestar/moe/torch_op.py, called by
``truestar.moe.lowered``) to ``moe_experts``.
"""

from __future__ import annotations

from typing import Sequence

import torch

from . import reference, shapes
from .core import ShapeError, TensorType, dims_equal

ACTS = ("silu", "gelu", "gelu_tanh", "relu")
NAMES = ["x", "idx", "w", "gate_up", "down"]


def _check(op: str, types: Sequence, attrs) -> TensorType:
    labels = shapes._labels(types[:5], NAMES)
    if attrs.get("act") not in ACTS:
        raise ShapeError(op, f"act must be one of {ACTS}, got {attrs.get('act')!r}", labels)
    x, idx, w, gu, dn = types[:5]
    if any(t is None for t in (x, idx, w, gu, dn)):
        raise ShapeError(op, "x, idx, w, gate_up and down are all required", labels)
    if x.rank != 2 or not x.dtype.is_floating_point:
        raise ShapeError(op, "x must be a float [T, H]", labels)
    if idx.rank != 2 or idx.dtype.is_floating_point or idx.dtype == torch.bool or not dims_equal(idx.shape[0], x.shape[0]):
        raise ShapeError(op, "idx must be an integer [T, k] with x's T", labels)
    if w.rank != 2 or not w.dtype.is_floating_point or not all(dims_equal(a, b) for a, b in zip(w.shape, idx.shape)):
        raise ShapeError(op, "w must be a float [T, k] like idx", labels)
    if gu.rank != 3 or dn.rank != 3:
        raise ShapeError(op, "gate_up must be [E, 2I, H] and down [E, H, I]", labels)
    E, I2, H = gu.shape
    if not (dims_equal(H, x.shape[1]) and dims_equal(dn.shape[0], E) and dims_equal(dn.shape[1], H)
            and isinstance(I2, int) and isinstance(dn.shape[2], int) and I2 == 2 * dn.shape[2]
            and isinstance(E, int)):
        raise ShapeError(op, "gate_up must be [E, 2I, H] and down [E, H, I] with x's H (E and I fixed)", labels)
    if not (gu.dtype.is_floating_point and dn.dtype.is_floating_point):
        raise ShapeError(op, "gate_up and down must be float", labels)
    return x


@shapes.rule("moe_experts")
def _shape(types, attrs):
    if len(types) != 5:
        raise ShapeError("moe_experts", f"takes 5 operands (x, idx, w, gate_up, down), got {len(types)}")
    return _check("moe_experts", types, attrs)


@shapes.rule("moe_experts_grad")
def _shape_grad(types, attrs):
    op = "moe_experts_grad"
    if len(types) != 6:
        raise ShapeError(op, f"takes 6 operands (x, idx, w, gate_up, down, dout), got {len(types)}")
    x = _check(op, types, attrs)
    do = types[5]
    if do is None or not do.dtype.is_floating_point or not all(dims_equal(a, b) for a, b in zip(do.shape, x.shape)) \
            or do.rank != 2:
        raise ShapeError(op, f"dout must be a float cotangent of the output's shape {x}", [("dout", do)] if do else [])
    return [types[0], types[2], types[3], types[4]]


# ----------------------------------------------------------------------------- float64 references


def _act(name):
    from ..moe.routed import act_fn
    return act_fn(name)


def definition(x, idx, w, gate_up, down, act: str) -> torch.Tensor:
    """The float64 definition, one slot and one expert at a time (differentiable)."""
    f = _act(act)
    out = torch.zeros(x.shape[0], down.shape[1], dtype=x.dtype, device=x.device)
    I = down.shape[2]
    for j in range(idx.shape[1]):
        for e in idx[:, j].unique().tolist():
            rows = (idx[:, j] == e).nonzero().squeeze(1)
            if not 0 <= e < gate_up.shape[0]:
                raise ValueError(f"[TS1180] expert index {e} outside 0..{gate_up.shape[0] - 1}")
            h = x[rows] @ gate_up[e].t()
            y = (f(h[:, :I]) * h[:, I:]) @ down[e].t()
            out = out.index_add(0, rows, w[rows, j, None] * y)
    return out


def _f64(args):
    """float64 on the operands' own device (the reference executor puts them on the CPU, or on the
    kernel's CUDA device for a big check, kernel.verify.verify_device)."""
    return [a.detach().to(torch.float64) if a.is_floating_point() else a.detach() for a in args]


@reference.impl("moe_experts")
def _ref(attrs, args, shape):
    # float64 math, given back in the interpreter's compute dtype (float64, or float32 in a float32 run)
    return definition(*_f64(args[:5]), attrs["act"]).to(reference.compute_dtype())


@reference.impl("moe_experts_grad")
def _ref_grad(attrs, args, shape):
    x, idx, w, gu, dn = _f64(args[:5])
    do = args[5].detach().to(torch.float64)
    with torch.enable_grad():
        leaves = [t.requires_grad_(True) for t in (x.clone(), w.clone(), gu.clone(), dn.clone())]
        o = definition(leaves[0], idx, leaves[1], leaves[2], leaves[3], attrs["act"])
        gs = torch.autograd.grad(o, leaves, do, allow_unused=True)
    return [(torch.zeros_like(t) if g is None else g).to(reference.compute_dtype()) for g, t in zip(gs, leaves)]


# ----------------------------------------------------------------------------- derivative rules
# Called at the end of grad_rules.py, batching.py and importer.py, so each registry gets the rule when it
# is loaded and this module never imports them at its own import (no cycle).


def register_grad(grad_rule, lowering, keep_whole: set) -> None:
    """Register the gradient rule of ``moe_experts`` (one ``moe_experts_grad`` node for the four
    cotangents) and its lowering, and keep ``moe_experts`` whole.

    Args:
        grad_rule: the decorator factory of the gradient rule table.
        lowering: the decorator factory of the lowering table.
        keep_whole: the set of ops not decomposed; ``moe_experts`` is added.
    """
    from .core import Node, Value
    from .shapes import infer_outputs

    @grad_rule("moe_experts")
    def _grad(e, n, g):
        """One ``moe_experts_grad`` node for the four cotangents, emitted on the first request."""
        ins = list(n.inputs)
        memo = {}

        def packed():
            if "o" not in memo:
                if g.type.dtype != n.output.type.dtype:
                    gg = e.op("cast", g, dtype=n.output.type.dtype)
                else:
                    gg = g
                args = tuple(ins) + (gg,)
                attrs = dict(act=n.attrs["act"])
                ts = infer_outputs("moe_experts_grad", [x.type for x in args], attrs)
                outs = tuple(Value(e.fresh(f"d_moe_{nm}"), t, "op") for nm, t in zip(("x", "w", "gate_up", "down"), ts))
                e.nodes.append(Node("moe_experts_grad", args, attrs, outs[0], e.context, outs[1:]))
                memo["o"] = outs
            return memo["o"]

        def one(i):
            return lambda: packed()[i]
        return [one(0), None, one(1), one(2), one(3)]

    @lowering("moe_experts")
    def _lower(e, n):
        """The static form: every expert on every token, the routed ones kept by a mask, summed in
        expert order. Unrouted experts add an exact zero (a ``where``, never ``0 * y``)."""
        x, idx, w, gu, dn = n.inputs
        E, I2, _H = gu.type.shape
        I = I2 // 2
        act = n.attrs["act"]
        dt = x.type.dtype
        if w.type.dtype != dt:
            w = e.op("cast", w, dtype=dt)
        if gu.type.dtype != dt:
            gu = e.op("cast", gu, dtype=dt)
        if dn.type.dtype != dt:
            dn = e.op("cast", dn, dtype=dt)
        zw = e.op("full_like", w, value=0.0, dtype=None)
        acc = None
        for ei in range(E):
            h = e.op("linear", x, e.op("select", gu, dim=0, index=ei), None)
            gate = e.op("slice", h, dim=1, start=0, end=I, step=1)
            up = e.op("slice", h, dim=1, start=I, end=2 * I, step=1)
            if act == "gelu":
                ga = e.op("gelu", gate, approximate="none")
            elif act == "gelu_tanh":
                ga = e.op("gelu", gate, approximate="tanh")
            else:
                ga = e.op(act, gate)
            y = e.op("linear", e.op("mul", ga, up), e.op("select", dn, dim=0, index=ei), None)
            hit = e.op("eq", idx, e.tensor_const("moe_expert", torch.tensor(ei, dtype=idx.type.dtype), idx.type.dtype))
            we = e.op("sum", e.op("where", hit, w, zw), dims=[1], keepdim=True)
            routed = e.op("any", hit, dims=[1], keepdim=True)
            last = ei == E - 1
            c = e.op("where", routed, e.op("mul", y, we), e.op("full_like", y, value=0.0, dtype=None),
                     out=n.output if (last and acc is None) else None)
            if acc is None:
                acc = c
            else:
                acc = e.op("add", acc, c, out=n.output if last else None)

    keep_whole.add("moe_experts")


def register_batching(loop_fallback: set) -> None:
    """Register the MoE ops as batched by a loop over the batch.

    Args:
        loop_fallback: the set of ops batched by a loop; the ops are added to it.
    """
    loop_fallback.update(("moe_experts", "moe_experts_grad"))


def register_import(aten) -> None:
    """Register the importer of ``torch.ops.truestar.moe_experts``.

    Args:
        aten: the decorator factory of the importer table.
    """
    @aten("truestar.moe_experts.default")
    def _import(c, a):
        """torch.ops.truestar.moe_experts (truestar/moe/torch_op.py), produced by truestar.moe.lowered."""
        ins = [c.tensor(a[n]) for n in NAMES]
        return c.emit("moe_experts", ins, act=str(a["act"]))
