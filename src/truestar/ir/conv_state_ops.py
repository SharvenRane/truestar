"""The IR op of the short causal convolution with a carried state (docs/LINEAR_ATTENTION.md section 14).

``causal_conv_state(x, s0, w, b) width= activation=`` defines two values: ``y`` [B, C, T] (x's
dtype) and the state for the next call ``S`` [B, C, width]. ``z = [s0 | x]`` along the steps (s0
absent: zeros), ``y[b, c, t] = act(b[c] + sum_j w[c, j] z[b, c, width - (K - 1) + t + j])`` for
``w`` [C, K], ``S = z[:, :, T:]``; ``width >= K - 1``, ``activation`` "" (identity) or "silu".

* Reference: the definition in float64 (truestar.linattn.conv_state.reference).
* Reverse mode: ``causal_conv_state_vjp(x, s0, w, b, dy, dS) wrt=i``, the cotangent of operand i
  (0 to 3), reference torch.autograd through the float64 definition; either cotangent may be absent.
* Forward mode: ``causal_conv_state_jvp(x, s0, w, b, tx, ts0, tw, tb)``, the tangents of y and S,
  reference torch.func.jvp through the float64 definition.
* batching: the exact per element loop.
* Compiled (compiler/runtime.py, a library step): the Triton kernel on CUDA, the fixed order
  PyTorch form on the CPU; the derivative ops run autograd and forward AD through that form. The
  first run is checked against the reference: y element by element at the derived bound of
  conv_state.tolerance times the element's term magnitude (no rms floor), S bit for bit; neither
  falls back to another measure. The derivative ops: conv_state.grad_tolerance over their term
  magnitudes, the state tangent exact; for the w and b cotangents that bar is a worst case bound
  over B T terms, 50 to 470 times the rounding measured on random data.

The importer maps ``torch.ops.truestar.causal_conv_state`` (truestar/linattn/torch_op.py) to this
op; the Hugging Face lowerings of ``hf_linattn.py`` produce it for every convolution call of a
lowered layer.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from . import reference, shapes
from .core import ShapeError, TensorType, dims_equal

OPS = ("causal_conv_state", "causal_conv_state_vjp", "causal_conv_state_jvp")
NAMES = ["x", "s0", "w", "b"]


def _same(a: Sequence, b: Sequence) -> bool:
    return len(a) == len(b) and all(dims_equal(x, y) for x, y in zip(a, b))


def _types(op: str, types: Sequence[Optional[TensorType]], attrs):
    """(type of y, type of S)."""
    x, s0, w, b = types[:4]
    labels = shapes._labels(types[:4], NAMES)
    act = attrs.get("activation")
    if act not in ("", "silu"):
        raise ShapeError(op, f"activation must be '' or 'silu', got {act!r}", labels)
    width = attrs.get("width")
    if x is None or w is None:
        raise ShapeError(op, "x and w are required", labels)
    if x.rank != 3:
        raise ShapeError(op, "x must be [B, C, T]", labels)
    if isinstance(x.shape[2], int) and x.shape[2] < 1:
        raise ShapeError(op, "x must carry at least one step (T >= 1)", labels)
    if w.rank != 2 or not isinstance(w.shape[1], int) or not dims_equal(w.shape[0], x.shape[1]):
        raise ShapeError(op, "w must be [C, K] with x's C and a static K", labels)
    K = w.shape[1]
    if not isinstance(width, int) or isinstance(width, bool) or width < K - 1:
        raise ShapeError(op, f"width must be an int of at least K - 1 = {K - 1}, got {width!r}", labels)
    state = TensorType(x.dtype, (x.shape[0], x.shape[1], width))
    if s0 is not None and not _same(s0.shape, state.shape):
        raise ShapeError(op, f"s0 must be the state of the previous call, {state} ([B, C, width])", labels)
    if b is not None and not _same(b.shape, (x.shape[1],)):
        raise ShapeError(op, "b must be [C]", labels)
    for t in (x, s0, w, b):
        if t is not None and (not t.dtype.is_floating_point or t.dtype != x.dtype):
            raise ShapeError(op, f"every operand must be floating point with x's dtype {x.dtype}", labels)
    return x, state


@shapes.rule("causal_conv_state")
def _shape(types, attrs):
    if len(types) != 4:
        raise ShapeError("causal_conv_state", f"takes 4 operands (x, s0, w, b), got {len(types)}")
    return _types("causal_conv_state", types, attrs)


@shapes.rule("causal_conv_state_vjp")
def _shape_vjp(types, attrs):
    op = "causal_conv_state_vjp"
    if len(types) != 6:
        raise ShapeError(op, f"takes 6 operands (x, s0, w, b, dy, dS), got {len(types)}")
    y, state = _types(op, types, attrs)
    dy, dS = types[4], types[5]
    if dy is None and dS is None:
        raise ShapeError(op, "needs a cotangent of y or of the state (both are absent)")
    for name, cot, of in (("dy", dy, y), ("dS", dS, state)):
        if cot is not None and (not cot.dtype.is_floating_point or not _same(cot.shape, of.shape)):
            raise ShapeError(op, f"{name} must be a float cotangent of shape {of}", [(name, cot)])
    i = attrs.get("wrt")
    if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < 4 or types[i] is None:
        raise ShapeError(op, f"wrt must name a present operand (0 to 3), got {i!r}")
    return types[i]


@shapes.rule("causal_conv_state_jvp")
def _shape_jvp(types, attrs):
    op = "causal_conv_state_jvp"
    if len(types) != 8:
        raise ShapeError(op, f"takes 8 operands (x, s0, w, b and one tangent each), got {len(types)}")
    y, state = _types(op, types, attrs)
    for name, x, t in zip(NAMES, types[:4], types[4:]):
        if t is not None and (x is None or not t.same_as(x)):
            raise ShapeError(op, f"the tangent of {name} must have its operand's type", [(name, x), ("tangent", t)])
    return y, state


# ----------------------------------------------------------------------------- float64 references


def _f64(args):
    return [None if a is None else a.to(torch.float64) for a in args]


def _definition(attrs):
    from ..linattn.conv_state import reference as conv_reference

    def f(x, s0, w, b):
        return conv_reference(x, s0, w, b, int(attrs["width"]), attrs["activation"])
    return f


def _like(x, *outs):
    """The results in the operands' dtype: float64 in the reference interpreter, the declared
    dtype in the declared precision evaluation of a mixed program (computed in float64, rounded once)."""
    return [o.to(x.dtype) for o in outs]


@reference.impl("causal_conv_state")
def _ref(attrs, args, shape):
    return _like(args[0], *_definition(attrs)(*_f64(args[:4])))


@reference.impl("causal_conv_state_vjp")
def _ref_vjp(attrs, args, shape):
    ins, (dy, dS) = _f64(args[:4]), _f64(args[4:6])
    i = attrs["wrt"]
    with torch.enable_grad():
        leaves = [None if x is None else x.detach().requires_grad_(j == i) for j, x in enumerate(ins)]
        y, S = _definition(attrs)(*leaves)
        pairs = [(r, d) for r, d in ((y, dy), (S, dS)) if d is not None and r.requires_grad]
        gx = None
        if pairs:
            (gx,) = torch.autograd.grad([r for r, _ in pairs], [leaves[i]], [d for _, d in pairs], allow_unused=True)
    return (torch.zeros_like(ins[i]) if gx is None else gx).to(args[i].dtype)


@reference.impl("causal_conv_state_jvp")
def _ref_jvp(attrs, args, shape):
    ins, ts = _f64(args[:4]), _f64(args[4:])
    present = [j for j, x in enumerate(ins) if x is not None]
    f = _definition(attrs)

    def g(*xs):
        full = list(ins)
        for j, x in zip(present, xs):
            full[j] = x
        return f(*full)
    tans = tuple(torch.zeros_like(ins[j]) if ts[j] is None else ts[j] for j in present)
    return _like(args[0], *torch.func.jvp(g, tuple(ins[j] for j in present), tans)[1])


# ----------------------------------------------------------------------------- derivative rules
# Called at the end of autodiff.py, forward.py, batching.py and importer.py (as linattn_ops.py is).


def register_grad_multi(rules: dict) -> None:
    """The reverse rule: one cotangent per result in (None: unread), one per operand out."""
    def _grad(e, n, gs, active):
        dy, dS = gs
        ins = list(n.inputs)
        attrs = dict(width=n.attrs["width"], activation=n.attrs["activation"])
        return [None if x is None or id(x) not in active
                else e.op("causal_conv_state_vjp", *ins, dy, dS, wrt=i, **attrs) for i, x in enumerate(ins)]
    rules["causal_conv_state"] = _grad


def register_pushforward(pushforward_rule) -> None:
    """Register the forward mode rule of ``causal_conv_state``.

    Args:
        pushforward_rule: the decorator factory of the forward mode rule table.
    """
    @pushforward_rule("causal_conv_state")
    def _jvp(e, n, ts):
        ts = list(ts) + [None] * (4 - len(ts))
        if all(t is None for t in ts):
            return [None, None]
        return list(e.op_multi("causal_conv_state_jvp", *n.inputs, *ts, width=n.attrs["width"],
                               activation=n.attrs["activation"]))


def register_batching(loop_fallback: set) -> None:
    """Register the causal conv state ops as batched by a loop over the batch.

    Args:
        loop_fallback: the set of ops batched by a loop; the ops are added to it.
    """
    loop_fallback.update(OPS)


def register_import(aten) -> None:
    """Register the importer of ``torch.ops.truestar.causal_conv_state``.

    Args:
        aten: the decorator factory of the importer table.
    """
    @aten("truestar.causal_conv_state.default")
    def _import(c, a):
        """torch.ops.truestar.causal_conv_state (truestar/linattn/torch_op.py), produced by the
        convolution lowerings of hf_linattn.py."""
        from .importer import _emit_multi
        ins = [None if a.get(n) is None else c.tensor(a[n]) for n in NAMES]
        return _emit_multi(c, "causal_conv_state", ins, width=int(a["width"]), activation=str(a["activation"]))
