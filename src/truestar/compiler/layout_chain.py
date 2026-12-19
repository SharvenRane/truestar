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
chain is rewritten only when the new one is shorter. COMPOSE False turns it off.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from .._sympy import sympy
from ..ir.core import Node, Program, dims_equal, norm_dim

CHAIN_OPS = frozenset({"reshape", "permute", "select", "slice", "expand"})
# ops whose result is always a stored tensor of its own (never computed inline by its readers)
SOURCE_OPS = frozenset({"linear", "matmul", "attention", "attention_grad"})


# The rewrites of this module, each exact (layout ops only); False keeps the program's own chains,
# for the tests that compare the two plans.
COMPOSE = True             # chains of layout ops composed into shorter ones
ZERO_CAT_VIEW = True       # merge_zero_cats
CE_GRAD_CAST = True        # merge_grad_casts
SOURCE_ORDER = True        # stored outputs in the dim order their readers view
CAST_ORDER = True          # the same through a cast


def enabled() -> bool:
    """COMPOSE (default True)."""
    return bool(COMPOSE)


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



# ----------------------------------------------------------------------------- zero padded sums of one result

def zero_cats_enabled() -> bool:
    """ZERO_CAT_VIEW (default True): merge_zero_cats runs."""
    return bool(ZERO_CAT_VIEW)


def _shape_at(shape, size: int) -> Optional[Tuple[int, ...]]:
    """``shape`` with every symbol at ``size``; None when a dim is not an integer expression."""
    out = []
    for d in shape:
        if isinstance(d, int):
            out.append(d)
            continue
        try:
            e = sympy.sympify(d)
            out.append(int(e.subs({x: size for x in e.free_symbols})))
        except Exception:  # noqa: BLE001
            return None
    return tuple(out)


def _plus_zero(n: Optional[Node]) -> bool:
    """``n`` fills its result with +0.0 (not -0.0: -0.0 + -0.0 keeps the sign)."""
    if n is None or n.op != "full" or n.extra_outputs:
        return False
    v = n.attrs.get("value")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != 0:
        return False
    import math
    return math.copysign(1.0, float(v)) > 0


def _zero_cat_plan(root: Node, producer, readers, outputs):
    """(source node, [layout chain from the source, in order] per piece, permutation) when ``root``
    is a sum of zero padded concatenations (``add`` of ``cat`` s along one dim, each piece of the dim
    non zero in exactly one of them) whose non zero pieces are layout chains over the selects of one
    attention_grad result along its stacking dim, and that result read through the permutation and
    a reshape is the sum's value up to the sign of a zero. None otherwise."""
    if root.op != "add" or root.extra_outputs or len(root.inputs) != 2:
        return None
    dt = root.output.type.dtype
    if not dt.is_floating_point:
        return None
    leaves: List[Node] = []
    inner: List[Node] = []

    def single(v) -> bool:
        """``v`` has one reader and is no program output."""
        return id(v) not in outputs and len(readers.get(id(v), [])) == 1

    def walk(v) -> bool:
        """Collects the adds and cats of the sum below ``v``; False on any other producer."""
        p = producer.get(id(v))
        if p is None or p.extra_outputs or not single(v) or p.output.type.dtype != dt:
            return False
        if p.op == "add" and len(p.inputs) == 2:
            inner.append(p)
            return all(walk(x) for x in p.inputs)
        if p.op == "cat":
            leaves.append(p)
            return True
        return False

    if not all(walk(x) for x in root.inputs) or len(leaves) < 2:
        return None
    rank = root.output.type.rank
    dims = {norm_dim_index(int(c.attrs.get("dim", 0)), rank) for c in leaves}
    if len(dims) != 1:
        return None
    d = dims.pop()
    total = root.output.type.shape[d]
    if not isinstance(total, int):
        return None
    pieces: List[Tuple[int, int, object]] = []
    for c in leaves:
        if not dims_equal_shape(c.output.type.shape, root.output.type.shape):
            return None
        off = 0
        for x in c.inputs:
            if x is None:
                return None
            size = x.type.shape[d]
            if not isinstance(size, int):
                return None
            if not _plus_zero(producer.get(id(x))):
                pieces.append((off, off + size, x))
            off += size
        if off != total:
            return None
    pieces.sort(key=lambda t: t[0])
    at = 0
    for a, b, _ in pieces:
        if a != at:
            return None     # pieces overlap or leave a gap: the sum is not one piece per entry
        at = b
    if at != total:
        return None
    src = None
    chains: List[List[Node]] = []
    for _, _, x in pieces:
        path: List[Node] = []
        v = x
        while True:
            p = producer.get(id(v))
            if p is None or p.op not in CHAIN_OPS or p.extra_outputs or not single(v):
                return None
            path.append(p)
            if p.op == "select":
                break
            v = p.inputs[0]
        sel = path[-1]
        s = sel.inputs[0]
        sp = producer.get(id(s))
        if sp is None or sp.op != "attention_grad" or sp.extra_outputs or sp.attrs.get("pos_zero") \
                or int(sel.attrs.get("dim", -1)) != 0 or id(s) in outputs:
            return None
        if src is None:
            src = s
        elif s is not src:
            return None
        chains.append(list(reversed(path)))
    firsts = {id(ch[0]) for ch in chains}
    if {id(r) for r in readers.get(id(src), [])} != firsts or len(firsts) != len(chains):
        return None     # another reader would see the +0.0 entries
    perm = None
    import itertools
    for size in (3, 5):     # two sizes for the symbolic dims: a match at one size alone may be a coincidence
        got = _zero_cat_probe(src, chains, d, root.output.type.shape, size, perm)
        if got is None:
            return None
        perm = got
    return producer[id(src)], chains, perm


def norm_dim_index(d: int, rank: int) -> int:
    """A dim index counted from the front."""
    return d + rank if d < 0 else d


def dims_equal_shape(a, b) -> bool:
    """Two shapes with equal dims (symbolic ones compared as expressions)."""
    return len(a) == len(b) and all(dims_equal(x, y) for x, y in zip(a, b))


def _zero_cat_probe(src, chains, d, out_shape, size, perm):
    """The permutation p with ``src.permute(p).reshape(out)`` equal to the concatenation of the chains'
    results along ``d`` on a probe of ``src`` (distinct entries) at ``size`` for the symbolic dims;
    only ``perm`` is tried when given. None when there is none."""
    import itertools
    import torch
    from ..ir import reference as iref
    shape = _shape_at(src.type.shape, size)
    oshape = _shape_at(out_shape, size)
    if shape is None or oshape is None:
        return None
    x = torch.arange(1, 1 + int(torch.Size(shape).numel()), dtype=torch.float64).reshape(shape)
    outs = []
    for ch in chains:
        t = x
        for m in ch:
            ms = _shape_at(m.output.type.shape, size)
            if ms is None:
                return None
            try:
                impl = iref.IMPLS[m.op]
                t = impl(m.attrs, [t], ms)
            except Exception:  # noqa: BLE001
                return None
        outs.append(t)
    try:
        want = torch.cat(outs, dim=d)
    except Exception:  # noqa: BLE001
        return None
    if tuple(want.shape) != tuple(oshape):
        return None
    cands = [perm] if perm is not None else list(itertools.permutations(range(len(shape))))
    for p in cands:
        y = x.permute(*p)
        if y.numel() == want.numel() and torch.equal(y.reshape(oshape), want):
            return tuple(p)
    return None


def merge_zero_cats(prog: Program) -> Program:
    """``prog`` with each sum of zero padded concatenations of an attention backward's dq, dk and dv
    (the gradient of a fused in projection split three ways: cat(0, 0, dv) + cat(0, dk, 0) +
    cat(dq, 0, 0) along the projection's dim, the torch encoder layer) read as a permute and a
    reshape of the stacked result, which ``choose_source_orders`` then stores so that both are views:
    the kernel that summed the pieces is gone. The sum's entries are 0 + x for the one non zero piece
    of each entry, x with -0.0 as +0.0 (NaN and infinities as they are); the attention backward then
    stores that (``pos_zero``, compiler/attention_bwd.py), so every entry keeps its bits. Taken only
    when the stacked result has no other reader. ZERO_CAT_VIEW False turns it off."""
    if not zero_cats_enabled():
        return prog
    import dataclasses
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
    plans: Dict[int, Tuple[Node, List[List[Node]], tuple]] = {}
    marked: Dict[int, Node] = {}
    for n in prog.nodes:
        if n.op != "add" or any(r.op == "add" for r in readers.get(id(n.output), [])):
            continue    # the root of a sum only
        got = _zero_cat_plan(n, producer, readers, outputs)
        if got is None or id(got[0]) in marked:
            continue
        plans[id(n)] = got
        marked[id(got[0])] = got[0]
    if not plans:
        return prog
    e = Emitter(Emitter.names_of(prog), "zc_", list(prog.params), dict(prog.param_data))
    nodes: List[Node] = []
    for n in prog.nodes:
        if id(n) in marked:
            nodes.append(dataclasses.replace(n, attrs={**n.attrs, "pos_zero": True}))
            continue
        plan = plans.get(id(n))
        if plan is None:
            nodes.append(n)
            continue
        src_node, _, perm = plan
        e.nodes = []
        e.context = n.source
        x = src_node.output
        if list(perm) != list(range(len(perm))):
            x = e.op("permute", x, dims=list(perm))
        e.op("reshape", x, out=n.output, shape=list(n.output.type.shape))
        nodes.extend(e.nodes)
    # drop what nothing reads any more of what the sums read: their adds, concatenations, zeros and
    # the old chains (the attention_grad node itself stays)
    gone = set()
    todo = [x for r in plans for x in next(m for m in prog.nodes if id(m) == r).inputs]
    while todo:
        v = todo.pop()
        p = producer.get(id(v)) if v is not None else None
        if p is None or id(p) in gone or p.op not in CHAIN_OPS | {"add", "cat", "full"}:
            continue
        gone.add(id(p))
        todo.extend(p.inputs)
    while True:
        used = {id(x) for m in nodes for x in m.inputs if x is not None} | outputs
        keep = [m for m in nodes if id(m) not in gone or id(m.output) in used]
        if len(keep) == len(nodes):
            break
        nodes = keep
    return Program(prog.name, prog.inputs, e.params, e.param_data, nodes, prog.outputs, prog.symbols,
                   prog.state, prog.state_init, prog.key)


# ----------------------------------------------------------------------------- 16 bit gradients of the head

def grad_casts_enabled() -> bool:
    """CE_GRAD_CAST (default True): merge_grad_casts runs."""
    return bool(CE_GRAD_CAST)


def merge_grad_casts(prog: Program) -> Program:
    """``prog`` with the 16 bit casts of a ``linear_cross_entropy``'s gradients (a mixed precision
    step: the op's float32 dx and dw, cast to the 16 bit dtype of x and w by the reverse pass) moved
    into the op as its ``grad_dtype`` (ir/fused_ce.py): the CUDA path stores each product's float32
    result rounded to nearest even at its store, the rounding the cast makes, so every gradient keeps
    its bits and the two cast kernels are gone (the Llama step: 0.044 ms). Taken when x is 16 bit and
    each gradient's only reader is a cast to that dtype, neither a program output.
    CE_GRAD_CAST False turns it off."""
    if not grad_casts_enabled():
        return prog
    import dataclasses
    readers: Dict[int, List[Node]] = {}
    for n in prog.nodes:
        for x in n.inputs:
            if x is not None:
                readers.setdefault(id(x), []).append(n)
    outputs = {id(o) for o in prog.outputs}
    swap: Dict[int, Node] = {}
    gone: set = set()
    for n in prog.nodes:
        if n.op != "linear_cross_entropy" or not n.attrs.get("grads", False) or n.attrs.get("grad_dtype") is not None:
            continue
        xd = n.inputs[0].type.dtype
        if not xd.is_floating_point or torch.finfo(xd).bits >= 32:
            continue
        casts = []
        for g in n.extra_outputs:
            rs = readers.get(id(g), [])
            if id(g) in outputs or len(rs) != 1 or rs[0].op != "cast" or rs[0].attrs.get("dtype") != xd \
                    or set(rs[0].attrs) != {"dtype"}:
                break
            casts.append(rs[0])
        else:
            swap[id(n)] = dataclasses.replace(n, attrs={**n.attrs, "grad_dtype": xd},
                                              extra_outputs=tuple(c.output for c in casts))
            gone.update(id(c) for c in casts)
    if not swap:
        return prog
    nodes = [swap.get(id(n), n) for n in prog.nodes if id(n) not in gone]
    return Program(prog.name, prog.inputs, prog.params, prog.param_data, nodes, prog.outputs, prog.symbols,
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
    """True unless SOURCE_ORDER False keeps the plain dim order of stored outputs."""
    return bool(SOURCE_ORDER)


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
    D], all of it is views (the torch encoder layer: three 8 MB copies a step). SOURCE_ORDER False
    turns it off."""
    if not orders_enabled():
        return prog
    cast_orders = bool(CAST_ORDER)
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
