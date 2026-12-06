"""A chain of layout ops written as one strided view of its source, before lowering (2026-11-30).

The layout ops (reshape, permute, select, slice, expand) run as torch calls on the working tensors
(runtime ``ImplStep``). Each call is a view when torch can keep the strides, else a copy. A chain can
need a copy halfway although the chain as a whole is a plain strided view of its source: an
attention block's in_proj output [S, B, 3E] goes through unflatten, transpose, squeeze, select,
a merge of B with the heads (``view(S, B * H, D)``: stride 3E against D, not viewable, so a copy),
transpose and a split of B * H back into [B, H] for every one of q, k and v. Composed, q[b, h, s, d]
is in_proj[s, b, h * D + d]: strides 3E, D, B * 3E, 1, a view.

The pass tracks the elements of the chain's source through every op of the chain as "atoms": the
source dims, split where a reshape cuts one apart, each atom either a dim of the result (alone or
merged with the atoms next to it), selected at one index, sliced, or broadcast by an expand. When the
result's merged atoms are adjacent in memory (stride of the outer one = size times stride of the
inner one), the chain is written again as at most five views: one reshape that splits the source
into its atoms, slices, selects, one permute and one reshape that merges, plus an expand. Readers
keep the chain's final value; the old intermediate layout nodes are dropped when nothing else
reads them.

Values do not change: every op is a layout op, exact in any dtype; kernels read their stored
operands through strides (the attention kernels as well), and a reader that needs unit stride makes
its own copy as before. Only chains whose source is a stored result (a product, attention or its
gradient) are rewritten, so no value that kernels compute inline changes its lowering, and a
chain is rewritten only when the new one is shorter. TRUESTAR_LAYOUT_COMPOSE=0 turns it off.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from .._sympy import sympy
from ..ir.core import Node, Program, dims_equal, norm_dim

CHAIN_OPS = frozenset({"reshape", "permute", "select", "slice", "expand"})
# ops whose result is always a stored tensor of its own (never computed inline by its readers)
SOURCE_OPS = frozenset({"linear", "matmul", "attention", "attention_grad"})


def enabled() -> bool:
    return os.environ.get("TRUESTAR_LAYOUT_COMPOSE", "1") != "0"


class _Refused(Exception):
    pass


class _Atom:
    """A run of the source's elements: ``base`` positions with stride ``unit`` in the split source,
    of which the result keeps ``size`` starting at ``start`` every ``step``; ``fixed``: one index."""

    __slots__ = ("base", "start", "step", "size", "fixed")

    def __init__(self, base):
        self.base = base
        self.start = 0
        self.step = 1
        self.size = base
        self.fixed: Optional[int] = None


def _one(d) -> bool:
    return isinstance(d, int) and d == 1


def _pos_int(e) -> bool:
    if isinstance(e, int):
        return e >= 1
    e = sympy.simplify(e)
    if e.is_Integer:
        return int(e) >= 1
    return e.is_integer is True and e.is_positive is True


def _quot(a, b):
    return sympy.simplify(sympy.sympify(a) / sympy.sympify(b))


def _prod(xs) -> object:
    r = sympy.Integer(1)
    for x in xs:
        r = r * sympy.sympify(x)
    return norm_dim(r)


def _size(group) -> object:
    kind, x = group
    return x if kind == "b" else _prod(a.size for a in x)


class _Chain:
    """The atoms of a source value and the result dims: ("a", [atoms]) or ("b", size) for an expand."""

    def __init__(self, shape):
        self.atoms: List[_Atom] = [_Atom(d) for d in shape]
        self.out: List[Tuple[str, object]] = [("a", [a]) for a in self.atoms]

    def _split(self, a: _Atom, outer) -> Tuple[_Atom, _Atom]:
        if a.fixed is not None or a.start != 0 or a.step != 1 or not dims_equal(a.size, a.base):
            raise _Refused("split of a sliced dim")
        o, i = _Atom(norm_dim(outer)), _Atom(norm_dim(_quot(a.base, outer)))
        k = next(j for j, b in enumerate(self.atoms) if b is a)
        self.atoms[k:k + 1] = [o, i]
        return o, i

    def reshape(self, shape):
        seq: List[_Atom] = []
        for kind, x in self.out:
            if kind == "b":
                if not _one(x):
                    raise _Refused("reshape of a broadcast dim")
                continue
            seq.extend(a for a in x if not _one(a.size))
        out = []
        i = 0
        for t in shape:
            grp: List[_Atom] = []
            acc = 1
            while not dims_equal(acc, t):
                if i >= len(seq):
                    raise _Refused("reshape sizes")
                a = seq[i]
                if _pos_int(_quot(t, sympy.sympify(acc) * sympy.sympify(a.size))):
                    grp.append(a)
                    acc = norm_dim(sympy.sympify(acc) * sympy.sympify(a.size))
                    i += 1
                    continue
                need = _quot(t, acc)
                if _pos_int(need) and _pos_int(_quot(a.size, need)) and not _one(norm_dim(need)):
                    o, inner = self._split(a, need)
                    seq[i] = inner
                    grp.append(o)
                    acc = t
                    continue
                raise _Refused("reshape cuts a dim")
            out.append(("a", grp))
        if i != len(seq):
            raise _Refused("reshape sizes")
        self.out = out

    def permute(self, dims):
        r = len(self.out)
        self.out = [self.out[d % r] for d in dims]

    def select(self, dim, index):
        r = len(self.out)
        kind, x = self.out.pop(dim % r)
        if kind == "b" or not x:
            return
        if len(x) != 1:
            raise _Refused("select of a merged dim")
        a = x[0]
        if index < 0:
            if not isinstance(a.size, int):
                raise _Refused("negative index on a symbolic dim")
            index += a.size
        a.fixed = a.start + index * a.step

    def slice(self, dim, start, end, step):
        r = len(self.out)
        kind, x = self.out[dim % r]
        if kind == "b" or len(x) != 1 or not isinstance(x[0].size, int) or not isinstance(x[0].base, int):
            raise _Refused("slice of a merged or symbolic dim")
        a = x[0]
        s, e, st = slice(start, end, step).indices(a.size)
        n = max(0, -(-(e - s) // st))
        if n == 0:
            raise _Refused("empty slice")
        a.start += s * a.step
        a.step *= st
        a.size = n

    def expand(self, shape):
        off = len(shape) - len(self.out)
        if off < 0:
            raise _Refused("expand rank")
        out = []
        for j, t in enumerate(shape):
            if j < off:
                out.append(("b", t) if not _one(t) else ("a", []))
                continue
            g = self.out[j - off]
            cur = _size(g)
            if (isinstance(t, int) and t == -1) or dims_equal(cur, t):
                out.append(g)
            elif _one(cur):
                out.append(("b", t))
            else:
                raise _Refused("expand of a dim above 1")
        self.out = out

    # ------------------------------------------------------------------ the views that replace the chain

    def stride(self, a: _Atom):
        k = next(j for j, b in enumerate(self.atoms) if b is a)
        return _prod([a.step] + [b.base for b in self.atoms[k + 1:]])

    def views(self, src_shape) -> List[Tuple[str, Dict]]:
        """The ops (op, attrs) from the source to the result, or _Refused when the result is not a
        plain strided view of the source (merged atoms that are not adjacent in memory)."""
        self.out = [(kind, [a for a in x if not _one(a.size)] if kind == "a" else x) for kind, x in self.out]
        live = {id(a) for kind, x in self.out if kind == "a" for a in x}
        for a in self.atoms:   # an atom no dim keeps is one element: size 1 dims dropped by a reshape
            if a.fixed is None and id(a) not in live:
                if not _one(a.size):
                    raise _Refused("dropped atom")
                a.fixed = a.start
        for kind, x in self.out:   # merged atoms must be adjacent in memory
            if kind != "a":
                continue
            for a, b in zip(x, x[1:]):
                if not dims_equal(self.stride(a), sympy.sympify(b.size) * sympy.sympify(self.stride(b))):
                    raise _Refused("merged dims are not adjacent")
        ops: List[Tuple[str, Dict]] = []
        bases = [a.base for a in self.atoms]
        if len(bases) != len(src_shape) or not all(dims_equal(x, y) for x, y in zip(bases, src_shape)):
            ops.append(("reshape", {"shape": list(bases)}))
        order = list(self.atoms)
        for p, a in enumerate(order):
            if a.fixed is None and (a.start != 0 or a.step != 1 or not dims_equal(a.size, a.base)):
                ops.append(("slice", {"dim": p, "start": a.start, "end": a.start + (a.size - 1) * a.step + 1,
                                      "step": a.step}))
        for p in range(len(order) - 1, -1, -1):
            if order[p].fixed is not None:
                ops.append(("select", {"dim": p, "index": order[p].fixed}))
                del order[p]
        want = [a for kind, x in self.out if kind == "a" for a in x]
        if sorted(map(id, want)) != sorted(map(id, order)):
            raise _Refused("atoms")
        perm = [next(j for j, b in enumerate(order) if b is a) for a in want]
        if perm != list(range(len(perm))):
            ops.append(("permute", {"dims": perm}))
        cur = [a.size for a in want]
        merged = [1 if kind == "b" else _size((kind, x)) for kind, x in self.out]
        if len(cur) != len(merged) or not all(dims_equal(x, y) for x, y in zip(cur, merged)):
            ops.append(("reshape", {"shape": list(merged)}))
        final = [_size(g) for g in self.out]
        if any(kind == "b" and not _one(x) for kind, x in self.out):
            ops.append(("expand", {"shape": list(final)}))
        return ops


def _replay(n: Node, ch: _Chain) -> None:
    a = n.attrs
    if n.op == "reshape":
        ch.reshape(list(n.output.type.shape))
    elif n.op == "permute":
        ch.permute(list(a["dims"]))
    elif n.op == "select":
        ch.select(int(a["dim"]), int(a["index"]))
    elif n.op == "slice":
        ch.slice(int(a["dim"]), a.get("start"), a.get("end"), a.get("step", 1))
    elif n.op == "expand":
        ch.expand(list(n.output.type.shape))
    else:
        raise _Refused(n.op)


def compose_layout_chains(prog: Program) -> Program:
    """``prog`` with every chain of layout ops over a stored result written as one strided view when
    that is shorter (module doc). Returns ``prog`` itself when nothing changes."""
    if not enabled():
        return prog
    from ..ir.transform_util import Emitter
    producer: Dict[int, Node] = {}
    readers: Dict[int, List[Node]] = {}
    for n in prog.nodes:
        for o in n.outputs:
            producer[id(o)] = n
        for x in n.inputs:
            if x is not None:
                readers.setdefault(id(x), []).append(n)
    outputs = {id(o) for o in prog.outputs}
    plans: Dict[int, Tuple[object, List[Tuple[str, Dict]]]] = {}
    for n in prog.nodes:
        if n.op not in CHAIN_OPS or n.extra_outputs or id(n.output) in outputs:
            continue
        if all(r.op in CHAIN_OPS for r in readers.get(id(n.output), [])):
            continue    # not the end of a chain (or not read at all)
        path = [n]
        while True:
            x = path[-1].inputs[0]
            p = producer.get(id(x))
            if p is None or p.op not in CHAIN_OPS or p.extra_outputs:
                break
            path.append(p)
        src = path[-1].inputs[0]
        p = producer.get(id(src))
        if len(path) < 2 or p is None or p.op not in SOURCE_OPS:
            continue
        ch = _Chain(list(src.type.shape))
        try:
            for m in reversed(path):
                _replay(m, ch)
            ops = ch.views(list(src.type.shape))
        except (_Refused, TypeError, ValueError, ZeroDivisionError):
            continue
        if not ops or len(ops) >= len(path):
            continue
        plans[id(n)] = (src, ops)
    if not plans:
        return prog
    e = Emitter(Emitter.names_of(prog), "lc_", list(prog.params), dict(prog.param_data))
    shared: Dict[Tuple, object] = {}
    nodes: List[Node] = []
    for n in prog.nodes:
        plan = plans.get(id(n))
        if plan is None:
            nodes.append(n)
            continue
        src, ops = plan
        e.nodes = []
        e.context = n.source
        x = src
        made: Dict[Tuple, object] = {}
        try:
            for k, (op, attrs) in enumerate(ops):
                last = k == len(ops) - 1
                key = (id(x), op, repr(sorted(attrs.items())))
                if not last and key in shared:
                    x = shared[key]
                    continue
                x = e.op(op, x, out=n.output if last else None, **attrs)
                if not last:
                    made[key] = x
        except Exception:   # noqa: BLE001  (a shape the IR refuses: keep the chain as it was)
            nodes.append(n)
            continue
        shared.update(made)
        nodes.extend(e.nodes)
    # drop the layout nodes nothing reads any more
    while True:
        used = {id(x) for m in nodes for x in m.inputs if x is not None} | outputs
        keep = [m for m in nodes if m.op not in CHAIN_OPS or m.extra_outputs or id(m.output) in used]
        if len(keep) == len(nodes):
            break
        nodes = keep
    return Program(prog.name, prog.inputs, e.params, e.param_data, nodes, prog.outputs, prog.symbols,
                   prog.state, prog.state_init, prog.key)


# ----------------------------------------------------------------------------- storage order of a source

# sources whose kernels write their output through strides, so it can be stored in another dim order
# (compiler/attention_bwd.py ``out_order``): the stacked dq, dk and dv of the attention backward
ORDERED_SOURCES = frozenset({"attention_grad", "attention"})
# a cast is a kernel's stored root when its readers are layout ops (compiler/lower.py keeps them views
# of it, Lowering._view_wanted), and a kernel stores through strides (kernel/compiler.py out_orders):
# a LayerNorm backward's 16 bit output, permuted and merged into the rows of the out projection's
# gradient, is then stored in that order and read as a view, not copied by a kernel of its own
KERNEL_SOURCES = frozenset({"cast"})
_PROBE = 3      # the size a symbolic dim takes in the probe (not 1: a unit dim is viewable in any order)


def orders_enabled() -> bool:
    """True unless TRUESTAR_SOURCE_ORDER=0 keeps the plain dim order of stored outputs."""
    return os.environ.get("TRUESTAR_SOURCE_ORDER", "1") != "0"


def _concrete(shape) -> Optional[Tuple[int, ...]]:
    out = []
    for d in shape:
        if isinstance(d, int):
            out.append(d)
            continue
        try:
            e = sympy.sympify(d)
            v = e.subs({s: _PROBE for s in e.free_symbols})
            out.append(int(v))
        except Exception:  # noqa: BLE001
            return None
    return tuple(out)


def _probe(src_node: Node, order, readers, outputs) -> Optional[Tuple[int, Dict[int, tuple]]]:
    """Run the layout ops that read ``src_node``'s output on a small tensor stored in ``order`` (its
    dims, outermost first): (copies made, {id of every value a non layout op or the program reads:
    its strides}). None when a shape or an op cannot be probed."""
    import torch
    from ..ir import reference as iref
    shape = _concrete(src_node.output.type.shape)
    if shape is None or sorted(order) != list(range(len(shape))):
        return None
    phys = torch.empty([shape[d] for d in order], dtype=torch.int8)
    inv = [order.index(k) for k in range(len(shape))]
    t = phys.permute(*inv)
    copies, ends = 0, {}
    todo = [(src_node.output, t)]
    while todo:
        v, tv = todo.pop()
        rs = readers.get(id(v), [])
        if id(v) in outputs or any(r.op not in CHAIN_OPS or r.extra_outputs for r in rs):
            ends[id(v)] = (tuple(tv.shape), tuple(tv.stride()))
        for r in rs:
            if r.op not in CHAIN_OPS or r.extra_outputs:
                continue
            oshape = _concrete(r.output.type.shape)
            if oshape is None:
                return None
            try:
                impl = iref.IMPLS[r.op]
                y = impl(r.attrs, [tv], oshape)
            except Exception:  # noqa: BLE001
                return None
            if y.untyped_storage().data_ptr() != tv.untyped_storage().data_ptr():
                copies += 1
            todo.append((r.output, y))
    return copies, ends


def choose_source_orders(prog: Program) -> Program:
    """``prog`` with an ``out_order`` attribute on each ORDERED_SOURCES node whose layout readers copy
    less when the output is stored in another dim order (the last dim stays innermost: the kernels
    need it at unit stride). An order is taken only when it removes a copy and every value a non
    layout op reads (and every program output) gets exactly the shape and strides it had: each kernel
    and library step then sees the tensors it saw before, so no launch and no bit changes; only
    copies of entries are gone. An attention block's dq, dk and dv go through select, a merge of B
    with the heads, a transpose and a merge of the heads with D into [S, B, E]: stored [3, S, B, H,
    D], all of it is views (the torch encoder layer: three 8 MB copies a step). TRUESTAR_SOURCE_ORDER=0
    turns it off."""
    if not orders_enabled():
        return prog
    cast_orders = os.environ.get("TRUESTAR_CAST_ORDER", "1") != "0"
    import itertools
    import dataclasses
    readers: Dict[int, List[Node]] = {}
    producer: Dict[int, Node] = {}
    for n in prog.nodes:
        for o in n.outputs:
            producer[id(o)] = n
        for x in n.inputs:
            if x is not None:
                readers.setdefault(id(x), []).append(n)
    outputs = {id(o) for o in prog.outputs}
    swap: Dict[int, Node] = {}
    for n in prog.nodes:
        if (n.op not in ORDERED_SOURCES and (n.op not in KERNEL_SOURCES or not cast_orders)) or n.extra_outputs or "out_order" in n.attrs \
                or id(n.output) in outputs:
            continue
        rank = n.output.type.rank
        if rank < 2 or rank > 6:
            continue
        ident = tuple(range(rank))
        # an attention output read directly as the backward's o: the backward copies o and do to
        # one layout when their strides differ, so there the strides may change, to do's
        grad_o = [r for r in readers.get(id(n.output), []) if r.op == "attention_grad"
                  and len(r.inputs) > 4 and r.inputs[3] is n.output and r.inputs[4] is not None]
        if any(r.op not in CHAIN_OPS and r not in grad_o for r in readers.get(id(n.output), [])):
            continue
        want = None
        if grad_o:
            want = {_do_strides(r.inputs[4], producer) for r in grad_o}
            if len(want) != 1 or None in want:
                continue
            want = want.pop()

        def judged(order):
            got = _probe(n, order, readers, outputs)
            if got is None:
                return None
            copies, ends = got
            if grad_o:
                o_st = ends.pop(id(n.output), (None, None))[1]
                copies += int(o_st != want)
            return copies, ends

        base = judged(ident)
        if base is None or base[0] == 0:
            continue
        best = None
        for head in itertools.permutations(range(rank - 1)):
            order = tuple(head) + (rank - 1,)
            if order == ident:
                continue
            got = judged(order)
            if got is None or got[1] != base[1] or got[0] >= base[0]:
                continue
            if best is None or got[0] < best[0]:
                best = (got[0], order)
        if best is not None:
            swap[id(n)] = dataclasses.replace(n, attrs={**n.attrs, "out_order": list(best[1])})
    if not swap:
        return prog
    nodes = [swap.get(id(n), n) for n in prog.nodes]
    return Program(prog.name, prog.inputs, prog.params, prog.param_data, nodes, prog.outputs, prog.symbols,
                   prog.state, prog.state_init, prog.key)


def _do_strides(v, producer) -> Optional[tuple]:
    """The strides of ``v`` on the probe sizes when it is a chain of layout ops over a contiguous
    stored result (a product's output gradient), None otherwise."""
    import torch
    from ..ir import reference as iref
    path = []
    while True:
        p = producer.get(id(v))
        if p is None or p.op not in CHAIN_OPS or p.extra_outputs:
            break
        path.append(p)
        v = p.inputs[0]
    p = producer.get(id(v))
    if p is None or p.op in CHAIN_OPS or p.op in ORDERED_SOURCES:
        return None
    shape = _concrete(v.type.shape)
    if shape is None:
        return None
    t = torch.empty(shape, dtype=torch.int8)
    for m in reversed(path):
        oshape = _concrete(m.output.type.shape)
        if oshape is None:
            return None
        try:
            impl = iref.IMPLS[m.op]
            t = impl(m.attrs, [t], oshape)
        except Exception:  # noqa: BLE001
            return None
    return tuple(t.stride())
