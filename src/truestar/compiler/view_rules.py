"""Layout ops as index maps (view fusion, 2026-11-28, docs/history/COMPILER_LOG.md).

A ``slice``, ``reshape``, ``permute`` or ``expand`` of a tensor that exists is a view: a layout step,
no copy. Of a value that kernels would otherwise compute inline (an elementwise chain over stored
values) it used to force a store: the layout step needs a tensor, so the chain became a kernel of
its own, the view was taken, and the reader loaded the view. A rotary embedding's backward did that
four times per tensor (the product with sin is stored for two slices, a negated slice is stored for
a cat), a grouped query attention's key gradient was cast up by one kernel and summed over its
repeats by the next.

The rules here lower such a layout op as what it is, a map from the reader's index to the input's:

* ``permute``: the entries reordered;
* ``expand``: a broadcast dim read at 0, new leading dims dropped;
* ``slice``: ``start + step * i`` along its dim;
* ``reshape``: dims that are merged or split between the two shapes are read at
  ``i // rest % size`` or at ``i0 * rest0 + i1 * rest1 + ...``; unit dims come and go; everything
  else stays. Only static sizes are merged or split; a general regrouping is refused.

The reader's kernel then loads the stored operands of the chain at the mapped index (a strided load,
docs/KERNEL_IR.md), and no tensor is stored for the chain. ``Lowering._view_wanted`` decides when a
layout op takes its rule: the input is an inlined elementwise value (not a leaf, a product or a
value some step already reads as a tensor) and every reader computes in a kernel. Each rule checks
that the dims it reads at a mapped index allow that all the way down (``LV.sdims``), and records
where its own result may be read at one. When a rule refuses, the op keeps its layout step.

The values are the same numbers either way: an index map moves entries, it computes nothing. A 16
bit input that the layout step used to read from its buffer is rounded where it is now computed
(``Lowering.keep_rounding``), so the bits do not change either.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ..kernel import ir as kir
from .lower import NotLowerable, VIEW_RULES


def view_rule(*names):
    def deco(fn):
        for n in names:
            VIEW_RULES[n] = fn
        return fn
    return deco


def affine(parts: Sequence[Tuple[object, int]], offset: int = 0):
    """The index ``sum of coeff * entry + offset`` as a strided index (never collapsed to a plain
    axis: the entry's size and the buffer dim it reads differ), or an int when no axis is left. An
    entry is what the reader handed down: an axis, an int, or a strided index without division."""
    terms, off = [], offset
    for e, c in parts:
        if isinstance(e, kir.Axis):
            terms.append(kir.Term(e, c))
        elif isinstance(e, int) and not isinstance(e, bool):
            off += c * e
        elif isinstance(e, kir.Strided) and e.exact == 1:
            terms += [kir.Term(t.axis, t.coeff * c, t.mul, t.div, t.mod) for t in e.terms]
            off += c * e.offset
        else:
            raise kir.IRError("a mapped index of an index with an exact division")
    s = kir.Strided(terms, off, 1)
    return s if s.terms else off


def _source(L, node):
    x = L.operand(node.inputs[0])
    if x.kind != "f":
        raise NotLowerable("an index map of a bool or integer value")
    return x, L.sd(x)


def _finish(L, node, x, shape, fn, sdims):
    L.keep_rounding(x)
    out = L.new(shape, "f", fn, (x,), node=node)
    out.sdims = frozenset(sdims)
    return out


@view_rule("permute")
def _permute(L, node):
    x, sx = _source(L, node)
    shape = L.shape_of(node.output)
    n = len(shape)
    dims = [int(d) % n for d in node.attrs["dims"]]
    if sorted(dims) != list(range(n)) or len(x.shape) != n:
        raise NotLowerable("permute dims are not a permutation of the input's")

    def fn(idx, lo):
        src = [None] * n
        for k, d in enumerate(dims):
            src[d] = idx[k]
        return lo(x, tuple(src), 0.0)

    return _finish(L, node, x, shape, fn, {k for k, d in enumerate(dims) if d in sx})


@view_rule("expand")
def _expand(L, node):
    x, sx = _source(L, node)
    shape = L.shape_of(node.output)
    n, m = len(shape), len(x.shape)
    off = n - m
    if off < 0:
        raise NotLowerable("expand to fewer dims")
    ok = set(range(off))
    for k in range(m):
        if x.shape[k] == 1 and shape[off + k] != 1:
            if k not in sx:
                raise NotLowerable("the input cannot be read at a constant along a broadcast dim")
            ok.add(off + k)            # the entry there is replaced by 0: any index may stand
        elif x.shape[k] != shape[off + k]:
            raise NotLowerable("expand of a dim that is not 1")
        elif k in sx:
            ok.add(off + k)

    def fn(idx, lo):
        return lo(x, tuple(0 if (x.shape[k] == 1 and shape[off + k] != 1) else idx[off + k] for k in range(m)), 0.0)

    return _finish(L, node, x, shape, fn, ok)


@view_rule("slice")
def _slice(L, node):
    x, sx = _source(L, node)
    shape = L.shape_of(node.output)
    n = len(shape)
    if len(x.shape) != n:
        raise NotLowerable("slice changes the rank")
    d = int(node.attrs["dim"]) % n
    step = node.attrs.get("step", 1)
    step = 1 if step is None else int(step)
    start = node.attrs.get("start")
    start = 0 if start is None else int(start)
    size = x.shape[d]
    if step < 1:
        raise NotLowerable("slice with a step below 1")
    if start < 0:
        if not isinstance(size, int):
            raise NotLowerable("a slice from the end of a symbolic dim")
        start = max(0, start + size)
    if isinstance(size, int):
        start = min(start, size)
        if isinstance(shape[d], int) and shape[d] > 0 and start + step * (shape[d] - 1) >= size:
            raise NotLowerable("slice reads past its input")
    if d not in sx:
        raise NotLowerable("the input cannot be read at a mapped index along the sliced dim")

    def fn(idx, lo):
        return lo(x, tuple(affine([(e, step)], start) if k == d else e for k, e in enumerate(idx)), 0.0)

    return _finish(L, node, x, shape, fn, {k for k in range(n) if k in sx})


def _groups(src: Sequence, dst: Sequence) -> Optional[List[Tuple[List[int], List[int]]]]:
    """Align two shapes of the same element count into groups of dims with equal products, unit
    dims left out: [(input dims, output dims)], each one to one, one to many (a split) or many to
    one (a merge). None when the shapes regroup in another way or a symbolic size would be merged
    or split."""
    a = [k for k, s in enumerate(src) if s != 1]
    b = [k for k, s in enumerate(dst) if s != 1]
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        sa, sb = src[a[i]], dst[b[j]]
        if sa == sb:
            out.append(([a[i]], [b[j]]))
            i, j = i + 1, j + 1
            continue
        if not isinstance(sa, int) or not isinstance(sb, int):
            return None
        ga, gb, pa, pb = [a[i]], [b[j]], sa, sb
        i, j = i + 1, j + 1
        while pa != pb:
            if pa < pb:
                if i >= len(a) or not isinstance(src[a[i]], int):
                    return None
                pa *= src[a[i]]
                ga.append(a[i])
                i += 1
            else:
                if j >= len(b) or not isinstance(dst[b[j]], int):
                    return None
                pb *= dst[b[j]]
                gb.append(b[j])
                j += 1
        if len(ga) > 1 and len(gb) > 1:
            return None
        out.append((ga, gb))
    if i != len(a) or j != len(b):
        return None
    return out


@view_rule("reshape")
def _reshape(L, node):
    x, sx = _source(L, node)
    shape = L.shape_of(node.output)
    groups = _groups(x.shape, shape)
    if groups is None:
        raise NotLowerable("a reshape that regroups dims other than by merging or splitting static sizes")
    m = len(x.shape)
    unit_in = [k for k, s in enumerate(x.shape) if s == 1]
    if any(k not in sx for k in unit_in):
        raise NotLowerable("the input cannot be read at a constant along a unit dim")
    ok = {k for k, s in enumerate(shape) if s == 1}       # the entry at a unit dim is dropped
    for ga, gb in groups:
        if len(ga) == 1 and len(gb) == 1:
            if ga[0] in sx:
                ok.add(gb[0])
        elif len(ga) == 1:                                 # split: an affine map, which composes
            if ga[0] not in sx:
                raise NotLowerable("the input cannot be read at a mapped index along a split dim")
            ok.update(gb)
        else:                                              # merge: i // rest % size needs a plain axis
            if any(k not in sx for k in ga):
                raise NotLowerable("the input cannot be read at a mapped index along a merged dim")

    def fn(idx, lo):
        src = [0] * m
        for ga, gb in groups:
            if len(ga) == 1 and len(gb) == 1:
                src[ga[0]] = idx[gb[0]]
            elif len(ga) == 1:
                parts, rest = [], 1
                for k in reversed(gb):
                    parts.append((idx[k], rest))
                    rest *= shape[k]
                src[ga[0]] = affine(parts)
            else:
                e = idx[gb[0]]
                if isinstance(e, int) and not isinstance(e, bool):
                    rest = 1
                    for k in reversed(ga):
                        src[k] = (e // rest) % x.shape[k]
                        rest *= x.shape[k]
                    continue
                if not isinstance(e, kir.Axis):
                    raise kir.IRError("a merged dim is read at an index that is not an axis")
                rest = 1
                for n_, k in enumerate(reversed(ga)):
                    last = n_ == len(ga) - 1
                    src[k] = kir.Strided([kir.Term(e, 1, 1, rest, 0 if last else x.shape[k])], 0, 1)
                    rest *= x.shape[k]
        return lo(x, tuple(src), 0.0)

    return _finish(L, node, x, shape, fn, ok)
