"""Fused cross entropy: ``fused_cross_entropy(logits, target) -> loss`` (EW-12).

A single op that replaces the log_softmax, one_hot pick, negate and reduce chain in the cross
entropy loss.  Forward: one kernel pass per row of logits, no materialized [N, C] log_softmax.
Backward: the grad rule emits ``softmax(logits) - one_hot(target)`` using standard IR ops that
the compiler fuses normally; the original logits are read (not a saved log_softmax).

Attributes: ``label_smoothing`` (float, must be 0: smoothing takes the unfused chain),
``ignore_index`` (int), ``reduction`` ("mean" or "sum").

Semantics, the same on every path (the reference, the lowering, the CUDA kernel, the CPU
fallback): a row whose target equals ``ignore_index`` adds 0 and is not counted; "mean" over no
counted row is 0/0 = NaN, like torch. A target outside [0, C) that is not ``ignore_index`` is refused
at run time, as torch refuses it (the reference raises, compiled steps raise TS504 after the run).
The kernels and the lowering still give such a row 0 rather than read out of
bounds, but no result of a run with one is returned.

The lowering (the op as its definition in IR ops) serves forward mode (pushforward, and a Hessian, which
is forward over reverse) and batched; the reverse pass keeps the op whole and uses the grad rule.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .. import softmax_stable as _stable
from . import reference, shapes
from .core import ShapeError, TensorType, dims_equal
from .grad_rules import REVERSE_KEEPS_WHOLE, grad_rule, lowering

OP = "fused_cross_entropy"
REVERSE_KEEPS_WHOLE[OP] = lambda n: True


@shapes.rule(OP)
def _shape(types, attrs):
    if len(types) != 2:
        raise ShapeError(OP, f"takes 2 operands (logits, target), got {len(types)}")
    logits, target = types
    if logits is None or target is None:
        raise ShapeError(OP, "operands must not be None")
    if logits.rank != 2:
        raise ShapeError(OP, f"logits must be [N, C], got {logits}", shapes._labels(types, ["logits", "target"]))
    if target.rank != 1 or target.dtype not in (torch.int64, torch.int32):
        raise ShapeError(OP, f"target must be int [N], got {target}", shapes._labels(types, ["logits", "target"]))
    if not logits.dtype.is_floating_point:
        raise ShapeError(OP, "logits must be floating point", shapes._labels(types, ["logits", "target"]))
    if not dims_equal(logits.shape[0], target.shape[0]):
        raise ShapeError(OP, "logits and target disagree on N", shapes._labels(types, ["logits", "target"]))
    if float(attrs.get("label_smoothing", 0.0)) != 0.0:
        raise ShapeError(OP, "label_smoothing must be 0 (the fused kernel has no smoothing term)")
    if attrs.get("reduction") not in ("mean", "sum"):
        raise ShapeError(OP, f"reduction must be 'mean' or 'sum', got {attrs.get('reduction')!r}")
    return TensorType(logits.dtype, ())


def rows(logits: torch.Tensor, target: torch.Tensor, ignore_index: int):
    """(per row loss, counted rows) in ``logits``' dtype, by the module's semantics (torch ops)."""
    c = logits.shape[1]
    t = target.to(torch.int64)
    counted = t != ignore_index
    hit = counted & (t >= 0) & (t < c)
    lsm = torch.log_softmax(logits, dim=1)
    # -log p_t, as log1p(other / p_t) where p_t > 1/2 (softmax_stable.pick): -lsm_t is 0 there once
    # 1 + other rounds to 1
    nll = _stable.nll(lsm, torch.where(hit, t, 0).unsqueeze(1))
    zero = torch.zeros((), dtype=logits.dtype, device=logits.device)
    return torch.where(hit, nll, zero), counted


def reduce_rows(nll: torch.Tensor, counted: torch.Tensor, reduction: str) -> torch.Tensor:
    """Reduce per row losses: the sum, or for ``mean`` the sum over the counted rows (NaN with none).

    Args:
        nll: the per row losses.
        counted: the rows not ignored.
        reduction: ``"mean"`` or ``"sum"``.

    Returns:
        The loss.
    """
    total = nll.sum()
    if reduction == "mean":
        return total / counted.sum().to(nll.dtype)   # no counted row: 0/0 = NaN, as torch
    return total


def check_targets(op: str, target: torch.Tensor, classes: int, ignore_index: int) -> None:
    """Every target a class in [0, classes) or ``ignore_index``, as torch requires (
    a label outside the classes trained on a loss of 0 for its row, still counted in the mean)."""
    from .core import IRError
    t = target.to(torch.int64)
    bad = (t != ignore_index) & ((t < 0) | (t >= classes))
    if bool(bad.any()):
        first = int(bad.reshape(-1).nonzero()[0])
        raise IRError(f"[TS504] {op}: target {int(t.reshape(-1)[first])} at position {first} is out of range "
                      f"for {classes} classes (and is not ignore_index {ignore_index})")


@reference.impl(OP)
def _ref(attrs, args, shape):
    logits, target = args
    check_targets(OP, target, logits.shape[1], int(attrs.get("ignore_index", -100)))
    nll, counted = rows(logits.to(reference.compute_dtype()), target, int(attrs.get("ignore_index", -100)))
    return reduce_rows(nll, counted, attrs["reduction"])


def eligible(label_smoothing: float, ignore_index: int) -> bool:
    """The fused path handles the common case: no label smoothing."""
    return label_smoothing == 0.0


def _masks(e, logits, target, ignore_index):
    """(one hot [N, C] bool, counted [N] bool) as IR values."""
    n_rows, c = logits.type.shape
    classes = e.op("arange", start=0, end=c, step=1, dtype=target.type.dtype)
    col = e.op("reshape", target, shape=[n_rows, 1])
    onehot = e.op("eq", classes, col)
    ign = e.tensor_const("ce_ign", torch.tensor(ignore_index, dtype=target.type.dtype), target.type.dtype)
    counted = e.op("ne", target, ign)
    return onehot, counted


@lowering(OP)
def _lower(e, n):
    """fused_cross_entropy as its definition in IR ops (the unfused chain of train/losses.py)."""
    logits, target = n.inputs
    ignore_index = int(n.attrs.get("ignore_index", -100))
    onehot, counted = _masks(e, logits, target, ignore_index)
    zero, one = e.const(0.0, logits), e.const(1.0, logits)
    lsm = e.op("log_softmax", logits, dim=1)
    picked = e.op("where", onehot, lsm, zero)
    nll = e.op("neg", e.op("sum", picked, dims=[1], keepdim=False))
    nll = e.op("where", counted, nll, zero)
    if n.attrs["reduction"] == "mean":
        total = e.op("sum", nll, dims=None, keepdim=False)
        count = e.op("sum", e.op("where", counted, one, zero), dims=None, keepdim=False)
        e.op("div", total, count, out=n.output)
    else:
        e.op("sum", nll, dims=None, keepdim=False, out=n.output)


def target_minus_one(e, sm, onehot, onehot_f):
    """softmax - one hot of a [N, C] cross entropy: sm - onehot_f, except a target entry with
    sm > 1/2, which is -(the sum of its row's other entries). sm - 1 there is 0 once sm rounds to 1
    (float32 from a margin of 16.6, float64 from 36.7) while the other entries keep their values,
    so the row stops summing to zero (softmax_stable.py). Every other entry is sm - onehot_f, the
    same bits as before."""
    grad_sm = e.op("sub", sm, onehot_f)
    zero = e.const(0.0, sm)
    other = e.op("sum", e.op("where", onehot, zero, sm), dims=[1], keepdim=True)
    big = e.op("logical_and", onehot, e.op("gt", sm, e.const(0.5, sm)))
    return e.op("where", big, e.op("sub", zero, other), grad_sm)


@grad_rule(OP)
def _grad(e, n, g):
    """d_logits = (softmax(logits) * hit - one_hot(target)) * counted * d_loss / max(count, 1).

    ``hit`` is 1 on a row whose target is a class (its loss depends on the logits) and 0 on a row
    whose target is out of range (its loss is the constant 0). Emitted as standard IR ops so the
    compiler's fusion handles the backward kernels.  The key win is the forward: one fused
    kernel instead of log_softmax + pick + reduce."""
    logits, target = n.inputs
    reduction = n.attrs["reduction"]
    ignore_index = int(n.attrs.get("ignore_index", -100))

    def fn():
        dt = logits.type.dtype
        n_rows, _c = logits.type.shape
        onehot, counted = _masks(e, logits, target, ignore_index)
        onehot_f = e.op("cast", onehot, dtype=dt)
        hit = e.op("sum", onehot_f, dims=[1], keepdim=True)            # [N, 1], 1 or 0
        sm = e.op("mul", e.op("softmax", logits, dim=1), hit)
        grad_sm = target_minus_one(e, sm, onehot, onehot_f)
        counted_f = e.op("cast", e.op("reshape", counted, shape=[n_rows, 1]), dtype=dt)
        grad_sm = e.op("mul", grad_sm, counted_f)
        if reduction == "mean":
            one, zero = e.const(1.0, grad_sm), e.const(0.0, grad_sm)
            count = e.op("sum", e.op("where", counted, one, zero), dims=None, keepdim=False)
            # no counted row: every row of grad_sm is already 0, and torch returns 0 (not 0/0)
            grad_sm = e.op("div", grad_sm, e.op("maximum", count, one))
        if g.type.rank == 0:
            grad_sm = e.op("mul", grad_sm, g)
        return grad_sm
    return [fn, None]


# ----------------------------------------------------------------------------- linear + cross entropy
# ``linear_cross_entropy(x, w, b, target) -> loss`` (2026-11-28): the head of a language model and its
# loss as one op, ``fused_cross_entropy(x w^T + b, target)``, that never holds the ``[N, C]`` logits.
# The logits of a GPT 2 small step (4096 rows by 50304 classes) are 0.77 GiB in float32; the unfused
# step held them, their gradient, and float64 copies of both in every check of the first call.
#
#   x [N, D], w [C, D], b [C] or None, target int [N]
#   attrs: reduction ("mean" or "sum"), ignore_index, grads (bool), out_dtype (optional)
#   out_dtype: the dtype of every result (default: the dtype of x). A mixed precision step has 16 bit
#              x and w and a float32 loss (autocast runs cross entropy in float32); its gradients
#              come out in float32 too and the reverse pass casts them to the operands' dtype, so
#              the 16 bit rounding (and a float16 overflow the loss scaler looks for) is an IR cast.
#   grad_dtype: optional, a 16 bit dtype: dx, dw and db are the gradients in out_dtype rounded to it,
#              the cast the reverse pass put after them (compiler/layout_chain.py merge_grad_casts
#              moves a cast that is a gradient's only reader into the op: one launch fewer each).
#   logits_dtype: optional, a 16 bit dtype: the logits overflow where that dtype overflows (a logit
#              whose magnitude rounds to infinity there is infinite, so the loss is NaN and a float16
#              loss scaler skips the step, as with 16 bit logits); they are not rounded to it.
#   grads=False: one value, the loss (0 dim)
#   grads=True:  loss, dx [N, D], dw [C, D] and, with a bias, db [C]: the gradients of the loss for a
#                seed of 1 (the reverse pass turns the forward node into this form, so the logits
#                are computed once for the loss and its gradients)
#
# Semantics per row are those of ``fused_cross_entropy`` above (ignored and out of range targets).
# Reference: float64 in blocks of rows (``REF_BLOCK_ELEMENTS`` logits at a time), so the check of a
# large head never allocates the logits either. Compiled: compiler/fused_ce.py.

LINEAR_OP = "linear_cross_entropy"
REF_BLOCK_ELEMENTS = 1 << 22        # 32 MiB of float64 logits per block of the reference
REVERSE_KEEPS_WHOLE[LINEAR_OP] = lambda n: not n.attrs.get("grads", False)


# A training step fuses its linear head and its loss (linear_enabled); False keeps the separate head
# (other bits; a measurement hook, keyed in the program record as linear_ce).
LINEAR = True


def linear_enabled(logits_dtype: torch.dtype = torch.float32) -> bool:
    """Whether a training step fuses its linear head and loss. LINEAR: False never, True (the
    default) always, 16 bit logits included. From 2026-11-28 15:09 to the
    stable mixed precision bar (compiler/runtime.py _mixed_bars: random neighbour evaluations and the
    root mean square bar) 16 bit logits kept the separate head by default: the bfloat16 AdamW llama
    step of scripts/bench_train_amp.py failed its end to end check with the fused head, because the
    derived bar of one near quantized output came out 10x tighter than its peers
    (tests/test_train_amp_llama.py). ``logits_dtype`` is kept for callers."""
    return LINEAR


@shapes.rule(LINEAR_OP)
def _linear_shape(types, attrs):
    labels = shapes._labels(types, ["x", "w", "b", "target"])
    if len(types) != 4:
        raise ShapeError(LINEAR_OP, f"takes 4 operands (x, w, b or None, target), got {len(types)}")
    x, w, b, target = types
    if x is None or w is None or target is None:
        raise ShapeError(LINEAR_OP, "x, w and target must not be None")
    if x.rank != 2 or w.rank != 2 or not dims_equal(x.shape[1], w.shape[1]):
        raise ShapeError(LINEAR_OP, f"x must be [N, D] and w [C, D], got {x} and {w}", labels)
    if not x.dtype.is_floating_point or w.dtype != x.dtype or (b is not None and b.dtype != x.dtype):
        raise ShapeError(LINEAR_OP, "x, w and b must have one floating point dtype", labels)
    if b is not None and (b.rank != 1 or not dims_equal(b.shape[0], w.shape[0])):
        raise ShapeError(LINEAR_OP, f"b must be [C], got {b}", labels)
    if target.rank != 1 or target.dtype not in (torch.int64, torch.int32) \
            or not dims_equal(target.shape[0], x.shape[0]):
        raise ShapeError(LINEAR_OP, f"target must be int [N], got {target}", labels)
    if not isinstance(w.shape[0], int) or not isinstance(w.shape[1], int):
        raise ShapeError(LINEAR_OP, f"w must have a fixed shape, got {w}", labels)
    if attrs.get("reduction") not in ("mean", "sum"):
        raise ShapeError(LINEAR_OP, f"reduction must be 'mean' or 'sum', got {attrs.get('reduction')!r}")
    dt = attrs.get("out_dtype") or x.dtype
    if not isinstance(dt, torch.dtype) or not dt.is_floating_point:
        raise ShapeError(LINEAR_OP, f"out_dtype must be a floating point dtype, got {dt!r}")
    loss = TensorType(dt, ())
    if not attrs.get("grads", False):
        return loss
    gd = attrs.get("grad_dtype") or dt
    if not isinstance(gd, torch.dtype) or not gd.is_floating_point or torch.finfo(gd).bits > torch.finfo(dt).bits:
        raise ShapeError(LINEAR_OP, f"grad_dtype must be a floating point dtype no wider than {dt}, got {gd!r}")
    out = [loss, TensorType(gd, tuple(x.shape)), TensorType(gd, tuple(w.shape))]
    if b is not None:
        out.append(TensorType(gd, tuple(b.shape)))
    return out


def linear_blocks(n_rows: int, classes: int, block_elements: int):
    """Row ranges [lo, hi) of at most ``block_elements`` logits each, in increasing order."""
    rows = max(1, block_elements // max(1, classes))
    return [(lo, min(n_rows, lo + rows)) for lo in range(0, n_rows, rows)]


def overflow_threshold(dtype) -> float:
    """The magnitude from which round to nearest in ``dtype`` gives infinity: max + ulp(max) / 2
    (the reference's range check of a declared 16 bit value, ir/reference.py ``cast`` range_only)."""
    fi = torch.finfo(dtype)
    return fi.max + fi.max / (2.0 - fi.eps) * fi.eps / 2.0


def linear_reference(x, w, b, target, reduction: str, ignore_index: int, grads: bool,
                     block_elements: int = REF_BLOCK_ELEMENTS, logits_dtype=None, mm=None):
    """The op by its definition in the dtype of ``x`` (float64 for the reference), a block of rows at
    a time. Returns [loss] or [loss, dx, dw(, db)]. ``mm``: the matrix product (logits, dx and dw)
    (default torch.matmul; the CPU executor passes its fixed order GEMM, compiler/fused_ce._cpu_mm)."""
    mm = mm or torch.matmul
    thr = overflow_threshold(logits_dtype) if logits_dtype is not None else None
    n_rows, c = x.shape[0], w.shape[0]
    t = target.to(torch.int64)
    counted = t != ignore_index
    hit = counted & (t >= 0) & (t < c)
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    total = zero.clone()
    dx = torch.zeros_like(x) if grads else None
    dw = torch.zeros_like(w) if grads else None
    db = torch.zeros_like(b) if grads and b is not None else None
    for lo, hi in linear_blocks(n_rows, c, block_elements):
        logits = mm(x[lo:hi], w.transpose(0, 1))
        if b is not None:
            logits = logits + b
        if thr is not None:
            logits = torch.where(logits.abs() >= thr, torch.where(logits > 0, math.inf, -math.inf).to(logits.dtype),
                                 logits)
        lsm = torch.log_softmax(logits, dim=1)
        del logits
        h = hit[lo:hi]
        idx = torch.where(h, t[lo:hi], 0).unsqueeze(1)
        if not grads:
            total = total + torch.where(h, _stable.nll(lsm, idx), zero).sum()
            continue
        # (softmax - one hot) on rows whose target is a class, 0 on every other row; the target's
        # entry and the loss in their stable forms where p_t > 1/2 (softmax_stable.pick)
        nll, g, gt = _stable.pick(lsm, idx)
        del lsm
        total = total + torch.where(h, nll, zero).sum()
        g.scatter_(1, idx, gt.unsqueeze(1))
        g = g * h.unsqueeze(1).to(x.dtype)
        dx[lo:hi] = mm(g, w)
        dw += mm(g.transpose(0, 1), x[lo:hi])
        if db is not None:
            db += g.sum(0)
        del g
    n = counted.sum().to(x.dtype)
    loss = total / n if reduction == "mean" else total
    if not grads:
        return [loss]
    if reduction == "mean":
        inv = 1.0 / torch.clamp(n, min=1.0)     # no counted row: every gradient is already 0
        dx, dw = dx * inv, dw * inv
        db = db * inv if db is not None else None
    return [loss, dx, dw] + ([db] if db is not None else [])


@reference.impl(LINEAR_OP)
def _linear_ref(attrs, args, shape):
    x, w, b, target = args
    check_targets(LINEAR_OP, target, w.shape[0], int(attrs.get("ignore_index", -100)))
    dt = reference.compute_dtype()
    out = linear_reference(x.to(dt), w.to(dt), None if b is None else b.to(dt), target, attrs["reduction"],
                           int(attrs.get("ignore_index", -100)), bool(attrs.get("grads", False)),
                           logits_dtype=attrs.get("logits_dtype"))
    gd = attrs.get("grad_dtype")
    if gd is not None and torch.finfo(gd).bits < 32:      # the gradients rounded as a 16 bit cast rounds
        out = out[:1] + [o.to(gd).to(dt) for o in out[1:]]
    return out if len(out) > 1 else out[0]


@lowering(LINEAR_OP)
def _linear_lower(e, n):
    """The op as its definition in IR ops (linear, then the fused cross entropy's chain and, with
    grads, its gradient through the logits), for the transforms that look inside it."""
    x, w, b, target = n.inputs
    ignore_index = int(n.attrs.get("ignore_index", -100))
    reduction = n.attrs["reduction"]
    dt = n.attrs.get("out_dtype")
    if dt is not None and dt != x.type.dtype:      # the definition: the math of the result dtype
        x, w = e.op("cast", x, dtype=dt), e.op("cast", w, dtype=dt)
        b = None if b is None else e.op("cast", b, dtype=dt)
    logits = e.op("linear", x, w, b)
    ld = n.attrs.get("logits_dtype")
    if ld is not None:      # the overflow of the declared 16 bit logits (the reference keeps them exact)
        logits = e.op("cast", e.op("cast", logits, dtype=ld, range_only=True), dtype=logits.type.dtype)
    n_rows, _c = logits.type.shape
    onehot, counted = _masks(e, logits, target, ignore_index)
    zero, one = e.const(0.0, logits), e.const(1.0, logits)
    lsm = e.op("log_softmax", logits, dim=1)
    nll = e.op("neg", e.op("sum", e.op("where", onehot, lsm, zero), dims=[1], keepdim=False))
    nll = e.op("where", counted, nll, zero)
    total = e.op("sum", nll, dims=None, keepdim=False)
    count = e.op("sum", e.op("where", counted, one, zero), dims=None, keepdim=False)
    if reduction == "mean":
        e.op("div", total, count, out=n.output)
    else:
        e.op("mul", total, one, out=n.output)
    if not n.attrs.get("grads", False):
        return
    dt = logits.type.dtype
    onehot_f = e.op("cast", onehot, dtype=dt)
    hit = e.op("sum", onehot_f, dims=[1], keepdim=True)
    g = target_minus_one(e, e.op("mul", e.op("softmax", logits, dim=1), hit), onehot, onehot_f)
    g = e.op("mul", g, e.op("cast", e.op("reshape", counted, shape=[n_rows, 1]), dtype=dt))
    if reduction == "mean":
        g = e.op("div", g, e.op("maximum", count, one))
    extras = n.extra_outputs
    gd = n.attrs.get("grad_dtype")      # the gradients rounded to it: a cast of each
    if gd is None or gd == dt:
        e.op("matmul", g, w, out=extras[0])
        e.op("matmul", e.op("permute", g, dims=[1, 0]), x, out=extras[1])
        if b is not None:
            e.op("sum", g, dims=[0], keepdim=False, out=extras[2])
        return
    e.op("cast", e.op("matmul", g, w), dtype=gd, out=extras[0])
    e.op("cast", e.op("matmul", e.op("permute", g, dims=[1, 0]), x), dtype=gd, out=extras[1])
    if b is not None:
        e.op("cast", e.op("sum", g, dims=[0], keepdim=False), dtype=gd, out=extras[2])


def _is_one(e, g) -> bool:
    """True when the cotangent ``g`` is the emitter's scalar constant 1 (the seed of a scalar loss)."""
    return any(v is g and key[0] == 1.0 for key, v in getattr(e, "_consts", {}).items())


@grad_rule(LINEAR_OP)
def _linear_grad(e, n, g):
    """The forward node is turned into its ``grads=True`` form in place (same inputs, same loss
    value, three more values), so one pass over the logits gives the loss and the gradients for a
    seed of 1; each cotangent is that gradient times ``g`` (nothing to multiply for a seed of 1)."""
    from .core import IRError, Node, UnsupportedOpError, Value
    _x, _w, b, _target = n.inputs
    if n.attrs.get("grads", False):
        raise UnsupportedOpError(f"{LINEAR_OP} with grads=True is differentiated through its lowering", code="TS2216")
    at = next((i for i, m in enumerate(e.nodes) if m is n), None)
    if at is None:
        raise IRError(f"internal error: the forward {LINEAR_OP} node is not in the program being built")
    types = _linear_shape([None if v is None else v.type for v in n.inputs], {**n.attrs, "grads": True})
    names = ["d_lce_x", "d_lce_w", "d_lce_b"]
    extras = tuple(Value(e.fresh(nm), t, "op") for nm, t in zip(names, types[1:]))
    e.nodes[at] = Node(n.op, n.inputs, {**n.attrs, "grads": True}, n.output, n.source, extras)

    def times_g(u):
        def fn():
            if _is_one(e, g):
                return u
            gg = g if g.type.dtype == u.type.dtype else e.op("cast", g, dtype=u.type.dtype)
            return e.op("mul", u, gg)
        return fn
    return [times_g(extras[0]), times_g(extras[1]), times_g(extras[2]) if b is not None else None, None]


def linear_head(nodes, logits):
    """The ``linear`` node behind ``logits: [N, C]`` when the loss can take it over: ``logits`` is the
    output of ``linear(x, w, b)``, or of reshapes and float casts of one (a mixed precision step
    casts 16 bit logits to float32 for the loss), and nothing else reads the logits or a value in
    between. Returns (linear node, the nodes to drop) or None."""
    by_out = {id(o): m for m in nodes for o in m.outputs}
    readers = {}
    for m in nodes:
        for v in m.inputs:
            if v is not None:
                readers[id(v)] = readers.get(id(v), 0) + 1
    drop = []
    v = logits
    m = by_out.get(id(v))
    if readers.get(id(v), 0) != 0:
        return None
    while m is not None and not m.extra_outputs and (
            m.op == "reshape" or (m.op == "cast" and m.inputs[0].type.dtype.is_floating_point
                                  and set(m.attrs) <= {"dtype"})):
        drop.append(m)
        v = m.inputs[0]
        m = by_out.get(id(v))
        if readers.get(id(v), 0) != 1:
            return None
    if m is None or m.op != "linear" or m.extra_outputs:
        return None
    x, w, _b = m.inputs
    if not all(isinstance(d, int) for d in w.type.shape) or x.type.dtype != w.type.dtype:
        return None
    drop.append(m)
    return m, drop


def fuse_linear_heads(prog):
    """``prog`` with every ``fused_cross_entropy`` whose logits come from a linear head (through
    reshapes and float casts that nothing else reads) turned into one ``linear_cross_entropy`` that
    never holds the [N, C] logits, their log probabilities or their gradient. The loss value keeps its
    name and identity; the head's input is reshaped to [N, D] first when it has more dims. Every other
    node is kept as it was, in its order. LINEAR False returns ``prog`` itself.

    A training step (fitting.train_step) runs this on its forward program before the reverse pass:
    ``nn.cross_entropy`` emits ``fused_cross_entropy``, and ``linear_cross_entropy``'s gradient rule
    then gives the loss and the head's gradients from one walk over the rows in blocks."""
    import dataclasses

    from .core import Node, Value
    if not linear_enabled() or not any(n.op == OP for n in prog.nodes):
        return prog
    names = {v.name for v in list(prog.inputs) + list(prog.params)}
    for n in prog.nodes:
        names.update(o.name for o in n.outputs)

    def fresh(base):
        name, k = base, 0
        while name in names:
            k += 1
            name = f"{base}_{k}"
        names.add(name)
        return name

    outs = {id(v) for v in prog.outputs}
    nodes = list(prog.nodes)
    changed = False
    for n in [m for m in prog.nodes if m.op == OP and not m.extra_outputs]:
        if float(n.attrs.get("label_smoothing", 0.0)) != 0.0:
            continue
        logits, target = n.inputs
        if id(logits) in outs:
            continue
        head = linear_head([m for m in nodes if m is not n], logits)
        if head is None:
            continue
        lin, drop = head
        if any(id(o) in outs for m in drop for o in m.outputs):
            continue
        x, w, b = lin.inputs
        rows = logits.type.shape[0]
        new = []
        if x.type.rank != 2:
            t = shapes.infer("reshape", [x.type], {"shape": [rows, w.type.shape[1]]})
            xr = Value(fresh("ce_head_rows"), t, "op")
            new.append(Node("reshape", (x,), {"shape": [rows, w.type.shape[1]]}, xr, lin.source))
            x = xr
        attrs = {"reduction": n.attrs["reduction"], "ignore_index": int(n.attrs.get("ignore_index", -100))}
        if n.output.type.dtype != x.type.dtype:
            attrs["out_dtype"] = n.output.type.dtype
        if torch.finfo(lin.output.type.dtype).bits < 32:     # the 16 bit logits' overflow is kept
            attrs["logits_dtype"] = lin.output.type.dtype
        t = shapes.infer(LINEAR_OP, [x.type, w.type, None if b is None else b.type, target.type], attrs)
        if not t.same_as(n.output.type):
            continue
        new.append(Node(LINEAR_OP, (x, w, b, target), attrs, n.output, lin.source or n.source))
        gone = {id(m) for m in drop}
        out = []
        for m in nodes:
            if m is n:
                out.extend(new)
            elif id(m) not in gone:
                out.append(m)
        nodes = out
        changed = True
    if not changed:
        return prog
    fused = dataclasses.replace(prog, nodes=nodes)
    fused.verify()
    return fused
