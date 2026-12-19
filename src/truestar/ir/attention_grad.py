"""The fused attention backward: ``attention_grad`` (2026-11-25).

Before, the gradient pass lowered ``attention`` to its parts (a score matmul, the causal ``where``,
``softmax``, a matmul with v) and differentiated those: the forward stored the full ``[.., T, T]``
probabilities, and the backward was two score sized matmuls, a softmax backward and several full
passes over score sized intermediates. Now, when the attention is plain self attention (q, k, v
and the output of one shape ``[.., T, D]``, no explicit mask, causal or not, a fixed head dim of
at most 128), the forward ``attention`` node is kept whole (it compiles to the online softmax
kernel and stores nothing score sized) and its gradient rule emits one op:

    attention_grad(q, k, v, o, do) scale= is_causal=  ->  [3, .., T, D]  (dq, dk, dv stacked)

* Reference (``ir.reference``): the definition in float64, ``s = q k^T scale`` (masked above the
  diagonal when causal), ``p = softmax(s)``, ``dv = p^T do``, ``dp = do v^T``,
  ``ds = p (dp - rowsum(dp p))``, ``dq = ds k scale``, ``dk = ds^T q scale``. It does not read
  ``o``: the reference is the gradient of the attention itself, so a wrong forward output cannot
  vouch for its own gradient.
* Compiled (``compiler/attention_bwd.py``): on CUDA three Truestar Triton kernels (row statistics,
  then dk and dv per key block, then dq per query block), each output element written by exactly
  one program that sums in a fixed order fixed by the shapes alone, so the bits are the same on
  every call; on the CPU the same three passes in float32 torch blocks. Region checked against the
  reference on its first run like every library step.

``ENABLED = False`` keeps the old lowering (for measurement).
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from . import reference, shapes
from .core import ShapeError, TensorType, dims_equal

OP = "attention_grad"
MAX_HEAD = 128


def _same(a, b) -> bool:
    return len(a) == len(b) and all(dims_equal(x, y) for x, y in zip(a, b))


def mask_fits(mshape, qshape) -> bool:
    """True when a mask of shape ``mshape`` broadcasts to [.., T, T] over q's [.., T, D]: at most q's
    rank, each dim 1 or q's (the last two: T), every size fixed."""
    want = tuple(qshape[:-1]) + (qshape[-2],)
    if len(mshape) > len(want) or len(mshape) < 1:
        return False
    for m, w in zip(reversed(tuple(mshape)), reversed(want)):
        if not isinstance(m, int) or not (m == 1 or dims_equal(m, w)):
            return False
    return True


@shapes.rule(OP)
def _shape(types, attrs):
    if len(types) == 6 and types[5] is None:
        types = types[:5]
    if len(types) not in (5, 6) or any(t is None for t in types):
        raise ShapeError(OP, f"takes 5 operands (q, k, v, o, do) and an optional boolean mask, got {len(types)}")
    q = types[0]
    labels = shapes._labels(types, ["q", "k", "v", "o", "do", "mask"][:len(types)])
    if len(types) == 6:
        m = types[5]
        if m.dtype != torch.bool or not mask_fits(m.shape, q.shape):
            raise ShapeError(OP, "the mask must be boolean and broadcast to [.., T, T] of q's [.., T, D]", labels)
        types = types[:5]
    if q.rank < 3:
        raise ShapeError(OP, "q must be [.., T, D] with at least one batch dim", labels)
    for t in types[1:]:
        if not _same(t.shape, q.shape) or t.dtype != q.dtype:
            raise ShapeError(OP, "q, k, v, o and do must have one shape and dtype (self attention)", labels)
    if not q.dtype.is_floating_point:
        raise ShapeError(OP, "operands must be floating point", labels)
    if not isinstance(attrs.get("scale"), (int, float)) or isinstance(attrs.get("scale"), bool):
        raise ShapeError(OP, f"scale must be a number, got {attrs.get('scale')!r}", labels)
    return TensorType(q.dtype, (3,) + tuple(q.shape))


def reference_grad(q, k, v, do, scale: float, causal: bool, rows: Optional[int] = None, mask=None):
    """dq, dk, dv of softmax(q k^T scale) v in the dtype of the operands (float64 for the reference).
    Evaluated in blocks of ``rows`` query rows (default: ``reference.DEVICE_CHUNK_ELEMENTS`` scores per
    block) so that no ``[.., T, T]`` value is ever held whole: each row's softmax, ``delta`` and dq
    are the same, and dk and dv add the blocks' contributions in increasing row order. ``mask``
    (boolean, broadcast to [.., T, T]): masked pairs have probability 0, and a row with no live key
    has none (torch's zero rows: its output is 0, so its gradients are 0)."""
    L, S = q.shape[-2], k.shape[-2]
    lead = 1
    for d in q.shape[:-2]:
        lead *= d
    if mask is not None:
        mask = mask.to(q.device).bool().expand(tuple(q.shape[:-1]) + (S,))
    if rows is None:
        rows = max(1, reference.DEVICE_CHUNK_ELEMENTS // max(1, lead * S))
    if rows >= L or q.shape[:-2] != k.shape[:-2]:
        return _reference_grad_rows(q, k, v, do, scale, causal, 0, L, mask)
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    for lo in range(0, L, rows):
        hi = min(L, lo + rows)
        bq, bk, bv = _reference_grad_rows(q[..., lo:hi, :], k, v, do[..., lo:hi, :], scale, causal, lo, hi,
                                          None if mask is None else mask[..., lo:hi, :])
        dq[..., lo:hi, :] = bq
        dk += bk
        dv += bv
    return dq, dk, dv


def _reference_grad_rows(q, k, v, do, scale, causal, lo, hi, mask=None):
    """dq of query rows lo..hi and their contributions to dk and dv (q and do hold those rows; mask,
    when given, those rows of the mask)."""
    s = torch.matmul(q, k.transpose(-1, -2)) * scale
    if causal:        # tril of ones(T, T): keep key j for query row i when j <= i
        keep = (torch.arange(s.shape[-1], device=s.device)[None, :]
                <= torch.arange(lo, hi, device=s.device)[:, None])
        s = s.masked_fill(~keep, -math.inf)
    if mask is not None:
        s = s.masked_fill(~mask, -math.inf)
    p = torch.softmax(s, dim=-1)
    if mask is not None:       # a row with no live key: 0, not the NaN of its softmax
        live = (s > -math.inf).any(dim=-1, keepdim=True)
        p = torch.where(live, p, torch.zeros((), dtype=p.dtype, device=p.device))
    dv = torch.matmul(p.transpose(-1, -2), do)
    dp = torch.matmul(do, v.transpose(-1, -2))
    ds = p * (dp - (dp * p).sum(-1, keepdim=True))
    dq = torch.matmul(ds, k) * scale
    dk = torch.matmul(ds.transpose(-1, -2), q) * scale
    return dq, dk, dv


@reference.impl(OP)
def _ref(attrs, args, shape):
    # the interpreter's compute dtype: float64 for the reference, float32 for the independent float32
    # evaluation the end to end check compares against (accept_ill_conditioned, docs/COMPILER.md)
    q, k, v, _o, do = (a.to(reference.compute_dtype()) for a in args[:5])
    mask = args[5] if len(args) > 5 else None
    r = torch.stack(reference_grad(q, k, v, do, float(attrs["scale"]), bool(attrs["is_causal"]), mask=mask))
    # pos_zero (compiler/layout_chain.merge_zero_cats): +0.0 where -0.0, as the zero padded sum it replaces
    return r + 0.0 if attrs.get("pos_zero") else r


ENABLED = True    # False: the attention backward lowered to its parts (other bits; a measurement hook)


def enabled() -> bool:
    """ENABLED: the fused attention backward (the default), or the old lowering."""
    return ENABLED


def mask_eligible(n) -> bool:
    """True when an attention node's mask can go to ``attention_grad`` whole: boolean, broadcast to
    [.., T, T] with fixed sizes, and torch's zero row rule (``masked_rows`` "zero", which the
    gradient's zero rows follow). Any float dtype: the program's compute dtype is chosen at compile
    time, and the masked kernels take every precision of the recompute order."""
    mask = n.inputs[3]
    if mask is None:
        return True
    qt = n.inputs[0].type
    return (mask.type.dtype == torch.bool and n.attrs.get("masked_rows") == "zero"
            and mask_fits(mask.type.shape, qt.shape))


def eligible(n) -> bool:
    """True when the gradient pass keeps this ``attention`` node whole and differentiates it with
    ``attention_grad`` instead of lowering it to its parts."""
    if n.op != "attention" or not enabled():
        return False
    q, k, v, mask = n.inputs
    if not mask_eligible(n):
        return False
    out = n.output.type
    qt = q.type
    if qt.rank < 3 or not qt.dtype.is_floating_point:
        return False
    if not all(x.type.dtype == qt.dtype and _same(x.type.shape, qt.shape) for x in (k, v)):
        return False
    if not _same(out.shape, qt.shape) or out.dtype != qt.dtype:
        return False
    d = qt.shape[-1]
    return isinstance(d, int) and 1 <= d <= MAX_HEAD


def grouped(n) -> bool:
    """True for an ``attention`` node that is plain self attention once its k and v are expanded to
    q's shape: the grouped query form the importer emits (ir/importer.py ``_gqa_grouped``), where k
    and v have size 1 on a head group dim that q has larger, and match q on every other dim. The
    gradient pass then expands k and v (``expand_grouped``) and keeps the node whole, so it gets the
    fused backward; lowered to its parts it stored the full ``[.., T, T]`` scores and ran a score
    sized softmax backward (the Llama block training step, PLAN_06 M9: about 7 of 18.6 ms at batch 4
    on the L40S)."""
    if n.op != "attention" or not enabled():
        return False
    q, k, v, mask = n.inputs
    if mask is not None or eligible(n):
        return False
    qt, kt = q.type, k.type
    if qt.rank < 3 or not qt.dtype.is_floating_point or kt.rank != qt.rank:
        return False
    if any(x.type.dtype != qt.dtype for x in (k, v)) or not _same(v.type.shape, kt.shape):
        return False
    if not _same(n.output.type.shape, qt.shape) or n.output.type.dtype != qt.dtype:
        return False
    if not _same(kt.shape[-2:], qt.shape[-2:]):
        return False
    wider = False
    for a, b in zip(qt.shape[:-2], kt.shape[:-2]):
        if dims_equal(a, b):
            continue
        if not (isinstance(b, int) and b == 1):
            return False
        wider = True
    d = qt.shape[-1]
    return wider and isinstance(d, int) and 1 <= d <= MAX_HEAD


def expand_grouped(e, n) -> None:
    """Emits ``attention(q, expand(k), expand(v))`` defining ``n.output`` (``grouped`` must hold).
    The expanded node is plain self attention (``eligible``); the gradient of each expand sums the
    group's dk and dv back onto the shared head."""
    q, k, v, _ = n.inputs
    shape = list(q.type.shape)
    ke = e.op("expand", k, shape=shape)
    ve = e.op("expand", v, shape=shape)
    e.op("attention", q, ke, ve, None, out=n.output, **n.attrs)


def scale_of(n) -> float:
    """The softmax scale of an attention node: its ``scale`` attribute, else ``1 / sqrt(head width)``.

    Args:
        n: the attention node.

    Returns:
        The scale.
    """
    s = n.attrs.get("scale")
    return float(s) if s is not None else 1.0 / math.sqrt(n.inputs[0].type.shape[-1])


def register_grad(grad_rule) -> None:
    """Register the gradient rule of ``attention``: one fused ``attention_grad`` node for all three cotangents.

    Args:
        grad_rule: the decorator factory of the gradient rule table.
    """
    @grad_rule("attention")
    def _grad(e, n, g):
        """One ``attention_grad`` for all three cotangents (emitted once, on the first request); a
        boolean mask (``mask_eligible``) is its sixth operand."""
        q, k, v, mask = n.inputs
        memo = {}

        def packed():
            if "p" not in memo:
                ins = (q, k, v, n.output, g) + ((mask,) if mask is not None else ())
                memo["p"] = e.op(OP, *ins, scale=scale_of(n), is_causal=bool(n.attrs.get("is_causal", False)))
            return memo["p"]

        def one(i):
            return lambda: e.op("select", packed(), dim=0, index=i)
        return [one(0), one(1), one(2), None]


def register_lowering(lowering) -> None:
    """Register the lowering of ``attention_grad`` into plain IR ops, for forward mode and a second reverse pass.

    Args:
        lowering: the decorator factory of the lowering table.
    """
    @lowering(OP)
    def _lower(e, n):
        """attention_grad as its definition in IR ops (the reference's formulas), for transforms that
        look inside it: forward mode (a Hessian of a model with attention is forward over reverse)
        and a second reverse pass. It reads q, k, v and do, not o, like the reference."""
        q, k, v, _o, do = n.inputs[:5]
        mask = n.inputs[5] if len(n.inputs) > 5 else None
        scale = float(n.attrs["scale"])
        swap = list(range(q.type.rank))
        swap[-1], swap[-2] = swap[-2], swap[-1]
        s = e.scale(e.op("matmul", q, e.op("permute", k, dims=swap)), scale)
        keep = None
        if n.attrs.get("is_causal", False):
            rows, cols = q.type.shape[-2], k.type.shape[-2]
            if not (isinstance(rows, int) and isinstance(cols, int)):
                from .core import UnsupportedOpError
                raise UnsupportedOpError(f"{OP} with is_causal needs a fixed sequence length to be lowered, "
                                         f"got {rows} x {cols}", code="TS2216")
            keep = e.tensor_const("causal_mask", torch.ones((rows, cols), dtype=torch.bool).tril(), torch.bool)
        if mask is not None:
            keep = mask if keep is None else e.op("logical_and", keep, mask)
        if keep is not None:
            s = e.op("where", keep, s, e.op("full_like", s, value=-math.inf, dtype=None))
        p = e.op("softmax", s, dim=-1)
        if mask is not None:       # a row with no live key: probabilities 0 (the forward's zero rows)
            live = e.op("any", keep, dims=[keep.type.rank - 1], keepdim=True)
            p = e.op("where", live, p, e.op("full_like", p, value=0.0, dtype=None))
        dv = e.op("matmul", e.op("permute", p, dims=swap), do)
        dp = e.op("matmul", do, e.op("permute", v, dims=swap))
        row = e.op("sum", e.op("mul", dp, p), dims=[q.type.rank - 1], keepdim=True)
        ds = e.op("mul", p, e.op("sub", dp, row))
        dq = e.scale(e.op("matmul", ds, k), scale)
        dk = e.scale(e.op("matmul", e.op("permute", ds, dims=swap), q), scale)
        parts = [e.op("reshape", x, shape=[1] + list(q.type.shape)) for x in (dq, dk, dv)]
        e.op("cat", *parts, dim=0, out=n.output)


def register_batching(batch_rule) -> None:
    """Register the batching rule of ``attention_grad``.

    Args:
        batch_rule: the decorator factory of the batching rule table.
    """
    @batch_rule(OP)
    def _batch(bt, n, ins):
        """Every operand has the same shape: unbatched ones are expanded along the batch dim, the op
        runs on [n, .., T, D] operands and its stacked [3, n, ..] result is permuted to [n, 3, ..].
        A mask (sixth operand) is expanded the same way, which keeps it a broadcast of the rows."""
        args = [bt.full(p) for p in ins]
        y = bt.e.op(OP, *args, **n.attrs)
        dims = list(range(y.type.rank))
        dims[0], dims[1] = 1, 0
        return [(bt.e.op("permute", y, dims=dims), True)]
