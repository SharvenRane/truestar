"""The IR ops of chunked linear attention and state space scans (pain row P60).

``linear_attention(q, k, v, g, beta) rule= scale=`` is the recurrence of docs/LINEAR_ATTENTION.md
section 1 as one IR op: per batch, head and step, ``S_t = D_t S_{t-1} + k_t u_t^T`` with
``u_t = v_t`` (rule ``add``, the Mamba 2 SSD scan) or ``u_t = beta_t (v_t - (D_t S_{t-1})^T k_t)``
(rule ``delta``, Gated DeltaNet), ``D_t = diag(exp(g_t))`` and ``o_t = scale * S_t^T q_t``. q and
k are ``[B, T, H, dk]``, v ``[B, T, H, dv]``, g ``[B, T, H]``, ``[B, T, H, dk]`` or absent, beta
``[B, T, H]`` or absent (the delta rule needs it); the output has v's type.

* Reference: the float64 sequential recurrence (``truestar.linattn.recurrent``), one step at a
  time, no chunks: the definition, not an algorithm.
* Reverse mode: ``linear_attention_vjp(q, k, v, g, beta, do) wrt=i``, the cotangent of operand i,
  whose reference is torch.autograd through the float64 recurrence.
* Forward mode: ``linear_attention_jvp(q, k, v, g, beta, tq, tk, tv, tg, tbeta)``, the tangent of
  o (an absent tangent is zero), reference torch.func.jvp through the float64 recurrence.
* Compiled (compiler/runtime.py, library steps on the executor's device): ``linear_attention`` runs
  ``truestar.linattn.linear_attention`` (the Triton kernels on CUDA, the chunked PyTorch form on
  the CPU), the two derivative ops run autograd and forward AD through the chunked form at chunk
  16. Every step is checked against these references on its first run, like a library kernel.
* batching: the exact per element loop (the ops are pure).

The importer maps ``torch.ops.truestar.linear_attention`` (truestar/linattn/torch_op.py) to
``linear_attention``; the Hugging Face lowerings in ``hf_linattn.py`` produce that op.

With a recurrent state (generation with a cache, docs/LINEAR_ATTENTION.md section 13):
``linear_attention_state(q, k, v, g, beta, s0) rule= scale=`` defines two values, ``o`` and the
state after the last step ``S`` ``[B, H, dk, dv]`` (float32, float64 for float64 operands). ``s0``
is the state before the first step (absent: zeros) and enters before that step's decay.

* Reference: the same float64 recurrence, which returns both.
* Reverse mode: ``linear_attention_state_vjp(q, k, v, g, beta, s0, do, dS) wrt=i``, i from 0 to 5
  (5 is the state); either cotangent may be absent (zero), not both.
* Forward mode: ``linear_attention_state_jvp(q, k, v, g, beta, s0, tq, tk, tv, tg, tbeta, ts0)``,
  the tangents of ``o`` and ``S``.
* Compiled and batching as above: the kernels with ``initial_state`` and the final state on CUDA, the
  chunked form on the CPU, the per element loop under batching.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from . import reference, shapes
from .core import ShapeError, TensorType, dims_equal

OPS = ("linear_attention", "linear_attention_vjp", "linear_attention_jvp")
STATE_OPS = ("linear_attention_state", "linear_attention_state_vjp", "linear_attention_state_jvp")
NAMES = ["q", "k", "v", "g", "beta"]
STATE_NAMES = NAMES + ["s0"]
# the anchored decode of one layer (truestar.linattn.anchored.anchored_call): no derivative (it samples)
ANCHORED_OPS = ("linear_attention_anchored",)
ANCHORED_NAMES = NAMES + ["sb", "tail", "n"]


def _same(a: Sequence, b: Sequence) -> bool:
    return len(a) == len(b) and all(dims_equal(x, y) for x, y in zip(a, b))


def _check(op: str, types: Sequence[Optional[TensorType]], attrs) -> TensorType:
    q, k, v, g, beta = types[:5]
    labels = shapes._labels(types[:5], NAMES)
    rule = attrs.get("rule")
    if rule not in ("add", "delta"):
        raise ShapeError(op, f"rule must be 'add' or 'delta', got {rule!r}", labels)
    if not isinstance(attrs.get("scale"), (int, float)) or isinstance(attrs.get("scale"), bool):
        raise ShapeError(op, f"scale must be a number, got {attrs.get('scale')!r}", labels)
    if q is None or k is None or v is None:
        raise ShapeError(op, "q, k and v are required", labels)
    if q.rank != 4 or not _same(q.shape, k.shape):
        raise ShapeError(op, "q and k must both be [B, T, H, dk]", labels)
    if v.rank != 4 or not _same(v.shape[:3], q.shape[:3]):
        raise ShapeError(op, "v must be [B, T, H, dv] with q's B, T and H", labels)
    if g is not None and not (_same(g.shape, q.shape[:3]) or _same(g.shape, q.shape)):
        raise ShapeError(op, "g must be [B, T, H] (one decay per head) or [B, T, H, dk] (per key channel)", labels)
    if rule == "delta" and beta is None:
        raise ShapeError(op, "the delta rule needs beta [B, T, H]", labels)
    if rule == "add" and beta is not None:
        raise ShapeError(op, "beta is only read by the delta rule", labels)
    if beta is not None and not _same(beta.shape, q.shape[:3]):
        raise ShapeError(op, "beta must be [B, T, H]", labels)
    for t in (q, k, v, g, beta):
        if t is not None and (not t.dtype.is_floating_point or t.dtype != v.dtype):
            raise ShapeError(op, f"every operand must be floating point with v's dtype {v.dtype}", labels)
    return v


@shapes.rule("linear_attention")
def _shape(types, attrs):
    if len(types) != 5:
        raise ShapeError("linear_attention", f"takes 5 operands (q, k, v, g, beta), got {len(types)}")
    return _check("linear_attention", types, attrs)


@shapes.rule("linear_attention_vjp")
def _shape_vjp(types, attrs):
    op = "linear_attention_vjp"
    if len(types) != 6:
        raise ShapeError(op, f"takes 6 operands (q, k, v, g, beta, do), got {len(types)}")
    out = _check(op, types, attrs)
    do = types[5]
    if do is None or not do.dtype.is_floating_point or not _same(do.shape, out.shape):
        raise ShapeError(op, f"do must be a float cotangent of o's shape {out}", [("do", do)] if do else [])
    i = attrs.get("wrt")
    if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < 5 or types[i] is None:
        raise ShapeError(op, f"wrt must name a present operand (0 to 4), got {i!r}")
    return types[i]


@shapes.rule("linear_attention_jvp")
def _shape_jvp(types, attrs):
    op = "linear_attention_jvp"
    if len(types) != 10:
        raise ShapeError(op, f"takes 10 operands (q, k, v, g, beta and one tangent each), got {len(types)}")
    out = _check(op, types, attrs)
    for name, x, t in zip(NAMES, types[:5], types[5:]):
        if t is not None and (x is None or not t.same_as(x)):
            raise ShapeError(op, f"the tangent of {name} must have its operand's type", [(name, x), ("tangent", t)])
    return out


def _state_types(op: str, types: Sequence[Optional[TensorType]], attrs):
    """(type of o, type of the state) of a call with a recurrent state; checks s0 when present."""
    out = _check(op, types, attrs)
    q, v, s0 = types[0], types[2], types[5]
    dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
    state = TensorType(dtype, (q.shape[0], q.shape[2], q.shape[3], v.shape[3]))
    if s0 is not None and (s0.dtype != dtype or not _same(s0.shape, state.shape)):
        raise ShapeError(op, f"s0 must be the state before the first step, {state} ([B, H, dk, dv])",
                         shapes._labels(types[:6], STATE_NAMES))
    return out, state


@shapes.rule("linear_attention_state")
def _shape_state(types, attrs):
    if len(types) != 6:
        raise ShapeError("linear_attention_state", f"takes 6 operands (q, k, v, g, beta, s0), got {len(types)}")
    return _state_types("linear_attention_state", types, attrs)


@shapes.rule("linear_attention_state_vjp")
def _shape_state_vjp(types, attrs):
    op = "linear_attention_state_vjp"
    if len(types) != 8:
        raise ShapeError(op, f"takes 8 operands (q, k, v, g, beta, s0, do, dS), got {len(types)}")
    out, state = _state_types(op, types, attrs)
    do, dS = types[6], types[7]
    if do is None and dS is None:
        raise ShapeError(op, "needs a cotangent of o or of the state (both are absent)")
    for name, cot, of in (("do", do, out), ("dS", dS, state)):
        if cot is not None and (not cot.dtype.is_floating_point or not _same(cot.shape, of.shape)):
            raise ShapeError(op, f"{name} must be a float cotangent of shape {of}", [(name, cot)])
    i = attrs.get("wrt")
    if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < 6 or types[i] is None:
        raise ShapeError(op, f"wrt must name a present operand (0 to 5, 5 is the state), got {i!r}")
    return types[i]


@shapes.rule("linear_attention_state_jvp")
def _shape_state_jvp(types, attrs):
    op = "linear_attention_state_jvp"
    if len(types) != 12:
        raise ShapeError(op, f"takes 12 operands (q, k, v, g, beta, s0 and one tangent each), got {len(types)}")
    out, state = _state_types(op, types, attrs)
    for name, x, t in zip(STATE_NAMES, types[:6], types[6:]):
        if t is not None and (x is None or not t.same_as(x)):
            raise ShapeError(op, f"the tangent of {name} must have its operand's type", [(name, x), ("tangent", t)])
    return out, state


@shapes.rule("linear_attention_anchored")
def _shape_anchored(types, attrs):
    op = "linear_attention_anchored"
    if len(types) != 8:
        raise ShapeError(op, f"takes 8 operands (q, k, v, g, beta, sb, tail, n), got {len(types)}")
    out = _check(op, types[:5], attrs)
    q, v, sb, tail, n = types[0], types[2], types[5], types[6], types[7]
    labels = shapes._labels(types, ANCHORED_NAMES)
    dk, dv = q.shape[3], v.shape[3]
    if not isinstance(dk, int) or not isinstance(dv, int):
        raise ShapeError(op, f"the head dims must be fixed, got dk {dk} and dv {dv}", labels)
    from ..linattn.anchored import tail_shape
    C, TW = tail_shape(dk, dv)
    dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
    B, H = q.shape[0], q.shape[2]
    want = {"sb": TensorType(dtype, (B, H, dk, dv)), "tail": TensorType(dtype, (B, H, C, TW)),
            "n": TensorType(torch.int32, (B,))}
    for name, got in zip(("sb", "tail", "n"), (sb, tail, n)):
        if got is None or not got.same_as(want[name]):
            raise ShapeError(op, f"{name} must be {want[name]}, got {got}", labels)
    return out, want["sb"], want["tail"], want["n"]


# ----------------------------------------------------------------------------- float64 references


def _f64(args):
    return [None if a is None else a.to(torch.float64) for a in args]


def _recurrent(attrs):
    from ..linattn.reference import recurrent

    def f(q, k, v, g, beta):
        return recurrent(q, k, v, g, beta, rule=attrs["rule"], scale=float(attrs["scale"]))[0]
    return f


@reference.impl("linear_attention")
def _ref(attrs, args, shape):
    return _recurrent(attrs)(*_f64(args[:5]))


@reference.impl("linear_attention_vjp")
def _ref_vjp(attrs, args, shape):
    ins, do = _f64(args[:5]), args[5].to(torch.float64)
    i = attrs["wrt"]
    with torch.enable_grad():
        leaves = [None if x is None else x.detach().requires_grad_(j == i) for j, x in enumerate(ins)]
        o = _recurrent(attrs)(*leaves)
        (gx,) = torch.autograd.grad(o, [leaves[i]], do, allow_unused=True)
    return torch.zeros_like(ins[i]) if gx is None else gx


@reference.impl("linear_attention_jvp")
def _ref_jvp(attrs, args, shape):
    ins, ts = _f64(args[:5]), _f64(args[5:])
    present = [j for j, x in enumerate(ins) if x is not None]
    f = _recurrent(attrs)

    def g(*xs):
        full = list(ins)
        for j, x in zip(present, xs):
            full[j] = x
        return f(*full)
    tans = tuple(torch.zeros_like(ins[j]) if ts[j] is None else ts[j] for j in present)
    return torch.func.jvp(g, tuple(ins[j] for j in present), tans)[1]


def _recurrent_state(attrs):
    from ..linattn.reference import recurrent

    def f(q, k, v, g, beta, s0):
        return recurrent(q, k, v, g, beta, rule=attrs["rule"], scale=float(attrs["scale"]), initial_state=s0)
    return f


@reference.impl("linear_attention_state")
def _ref_state(attrs, args, shape):
    return list(_recurrent_state(attrs)(*_f64(args[:6])))


@reference.impl("linear_attention_anchored")
def _ref_anchored(attrs, args, shape):
    from ..linattn.anchored import anchored_reference
    q, k, v, g, beta, sb, tail = _f64(args[:7])
    n = args[7].to(torch.int32)
    return list(anchored_reference(q, k, v, g, beta, sb, tail, n, rule=attrs["rule"], scale=float(attrs["scale"])))


@reference.impl("linear_attention_state_vjp")
def _ref_state_vjp(attrs, args, shape):
    ins, (do, dS) = _f64(args[:6]), _f64(args[6:8])
    i = attrs["wrt"]
    with torch.enable_grad():
        leaves = [None if x is None else x.detach().requires_grad_(j == i) for j, x in enumerate(ins)]
        o, S = _recurrent_state(attrs)(*leaves)
        # a result that does not depend on the operand (the final state never reads q) has no graph
        pairs = [(y, d) for y, d in ((o, do), (S, dS)) if d is not None and y.requires_grad]
        gx = None
        if pairs:
            (gx,) = torch.autograd.grad([y for y, _ in pairs], [leaves[i]], [d for _, d in pairs], allow_unused=True)
    return torch.zeros_like(ins[i]) if gx is None else gx


@reference.impl("linear_attention_state_jvp")
def _ref_state_jvp(attrs, args, shape):
    ins, ts = _f64(args[:6]), _f64(args[6:])
    present = [j for j, x in enumerate(ins) if x is not None]
    f = _recurrent_state(attrs)

    def g(*xs):
        full = list(ins)
        for j, x in zip(present, xs):
            full[j] = x
        return f(*full)
    tans = tuple(torch.zeros_like(ins[j]) if ts[j] is None else ts[j] for j in present)
    return list(torch.func.jvp(g, tuple(ins[j] for j in present), tans)[1])


# ----------------------------------------------------------------------------- derivative rules
# Called at the end of grad_rules.py, forward.py, batching.py and importer.py, so each registry gets the
# rule when it is loaded and this module never imports them at its own import (no cycle).


def register_grad(grad_rule) -> None:
    """Register the gradient rule of ``linear_attention``: one ``linear_attention_vjp`` per operand needing one.

    Args:
        grad_rule: the decorator factory of the gradient rule table.
    """
    @grad_rule("linear_attention")
    def _grad(e, n, g):
        """One ``linear_attention_vjp`` per operand that needs a cotangent."""
        ins = list(n.inputs)
        attrs = dict(rule=n.attrs["rule"], scale=n.attrs["scale"])

        def one(i):
            return lambda: e.op("linear_attention_vjp", *ins, g, wrt=i, **attrs)
        return [None if ins[i] is None else one(i) for i in range(5)]


def register_grad_multi(rules: dict) -> None:
    """The reverse rule of ``linear_attention_state``, an op with two differentiable results: it
    gets one cotangent per result (None: nothing on the gradient path reads that result) and
    returns one cotangent per operand, emitted only for the operands on the path."""
    def _grad_state(e, n, gs, active):
        do, dS = gs
        ins = list(n.inputs)
        attrs = dict(rule=n.attrs["rule"], scale=n.attrs["scale"])
        return [None if x is None or id(x) not in active
                else e.op("linear_attention_state_vjp", *ins, do, dS, wrt=i, **attrs) for i, x in enumerate(ins)]
    rules["linear_attention_state"] = _grad_state


def register_pushforward(pushforward_rule) -> None:
    """Register the forward mode rules of ``linear_attention`` and ``linear_attention_state``.

    Args:
        pushforward_rule: the decorator factory of the forward mode rule table.
    """
    @pushforward_rule("linear_attention_state")
    def _jvp_state(e, n, ts):
        ts = list(ts) + [None] * (6 - len(ts))
        if all(t is None for t in ts):
            return [None, None]
        return list(e.op_multi("linear_attention_state_jvp", *n.inputs, *ts, rule=n.attrs["rule"],
                               scale=n.attrs["scale"]))

    @pushforward_rule("linear_attention")
    def _jvp(e, n, ts):
        ts = list(ts) + [None] * (5 - len(ts))
        if all(t is None for t in ts):
            return [None]
        return [e.op("linear_attention_jvp", *n.inputs, *ts, rule=n.attrs["rule"], scale=n.attrs["scale"])]


def register_batching(loop_fallback: set) -> None:
    """Register the linear attention ops as batched by a loop over the batch.

    Args:
        loop_fallback: the set of ops batched by a loop; the ops are added to it.
    """
    loop_fallback.update(OPS + STATE_OPS + ANCHORED_OPS)


def register_import(aten) -> None:
    """Register the importers of ``torch.ops.truestar.linear_attention`` and ``linear_attention_state``.

    Args:
        aten: the decorator factory of the importer table.
    """
    @aten("truestar.linear_attention.default")
    def _import(c, a):
        """torch.ops.truestar.linear_attention (truestar/linattn/torch_op.py), produced by the
        Hugging Face lowerings of hf_linattn.py."""
        ins = [None if a.get(n) is None else c.tensor(a[n]) for n in NAMES]
        return c.emit("linear_attention", ins, rule=str(a["rule"]), scale=float(a["scale"]))

    @aten("truestar.linear_attention_state.default")
    def _import_state(c, a):
        """torch.ops.truestar.linear_attention_state: the recurrence from a state, returning the
        state after the last step (the cached lowerings of hf_linattn.py)."""
        from .importer import _emit_multi
        ins = [None if a.get(n) is None else c.tensor(a[n]) for n in STATE_NAMES]
        return _emit_multi(c, "linear_attention_state", ins, rule=str(a["rule"]), scale=float(a["scale"]))

    @aten("truestar.linear_attention_anchored.default")
    def _import_anchored(c, a):
        """torch.ops.truestar.linear_attention_anchored: one layer's anchored decode call (the cached
        lowerings of hf_linattn.py in decode mode "trainer")."""
        from .importer import _emit_multi
        ins = [None if a.get(n) is None else c.tensor(a[n]) for n in ANCHORED_NAMES]
        return _emit_multi(c, "linear_attention_anchored", ins, rule=str(a["rule"]), scale=float(a["scale"]))
