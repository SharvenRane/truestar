"""Sibling linears of a decode step as one product (``ENABLED``, default on).

A decode step reads its weights once per call, and a few rows make each product a launch of a few
microseconds: the q and k projections of a Llama style block were two launches of 14 and 7 us plus
their split K merges, for 2.6 MB of weight between them (S4 decode block, L40S, 2026-12-06). Linears
that read the same input with weight params of one dtype and K, and the same bias form, run here as
one linear over the weights stacked along their outputs, followed by a slice per original linear (the
slice is a view: no copy). The pass rewrites the program before it is lowered, so what follows sees
one contraction.

Same bits: every output column of a contraction is its own sum over K, and the K walk (BK, KTAIL,
the K chunks of det_k_chunk) follows the operand class and K alone; the tile and the split along K
chunks are launch choices with the same bits (kernel/triton_backend.py, ORDER_FREE, _decode_split).
A row count up to FOLDED_ROWS keeps one 16 row tile (the folded decode tile is one tile at every N).
The bias, when every linear has one, is stacked the same way and added in the same epilogue.

Which linears: top level linears of one input whose rows (the input's dims but the last) are known
and at most FOLDED_ROWS, with weight params (not computed weights), each consumed only by kernels.
A linear whose output reaches an op that copies rows as they are stored (index_put, scatter) is
left alone: its slice of the stacked output would be a strided view, and those ops take contiguous
rows. index_copy (the cache write of a decode's value projection) stacks: a strided source is
written in one launch by compiler/index_copy_strided.py (until 0.5 v stayed apart, a 2 MB weight
read by a launch of its own: 7.8 us of a 279 us batch 8 step on the L40S, 2026-12-09). Two linears whose outputs meet in
one elementwise expression (a SwiGLU gate and up projection) stay two: the fusion pass already runs
them as one twin contraction with their product in its epilogue.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Set

import torch

from .core import Node, Program, TensorType, Value

FOLDED_ROWS = 16          # rows of one decode tile (kernel/triton_backend.py DECODE_SPLIT_ROWS)
# ops a value passes through as a view of the same elements
_VIEWS = {"reshape", "permute", "expand", "slice", "select", "unsqueeze", "squeeze", "transpose", "view"}
# ops that store their rows as they are and want them contiguous
# (index_copy is not here: compiler/index_copy_strided.py writes a strided source row by row)
_ROW_COPIES = {"index_put", "scatter", "slice_scatter", "index_add", "scatter_add"}
# a unary elementwise step a gate passes through before it meets its twin
_UNARY = {"silu", "gelu", "relu", "sigmoid", "tanh", "neg", "exp"}


# False leaves sibling linears apart (a measurement hook, not an environment switch since 2026-12-09: tests and benchmarks set it).
ENABLED = True


def enabled() -> bool:
    """Whether sibling linears are stacked into one (``ENABLED``, default True; False turns it off)."""
    return ENABLED


def _rows(t: TensorType) -> Optional[int]:
    n = 1
    for d in t.shape[:-1]:
        if not isinstance(d, int):
            return None
        n *= d
    return n


def _consumers(prog: Program) -> Dict[int, List[Node]]:
    out: Dict[int, List[Node]] = {}
    for n in prog.nodes:
        for x in n.inputs:
            if x is not None:
                out.setdefault(id(x), []).append(n)
    return out


def _reaches_row_copy(v: Value, cons: Dict[int, List[Node]]) -> bool:
    todo, seen = [v], set()
    while todo:
        x = todo.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        for n in cons.get(id(x), []):
            if n.op in _ROW_COPIES:
                return True
            if n.op in _VIEWS:
                todo.append(n.output)
    return False


def _meet_set(v: Value, cons: Dict[int, List[Node]]) -> Set[int]:
    """Nodes that read v directly or after one unary elementwise step."""
    out: Set[int] = set()
    for n in cons.get(id(v), []):
        out.add(id(n))
        if n.op in _UNARY:
            out.update(id(m) for m in cons.get(id(n.output), []))
    return out


def fuse_sibling_linears(prog: Program) -> Program:
    """prog with each group of sibling linears (module docstring) run as one linear and slices; prog
    itself when there is none. A new program: prog is not changed."""
    if not enabled() or prog.state or prog.regions():
        return prog
    cons = _consumers(prog)
    groups: Dict[tuple, List[Node]] = {}
    for n in prog.nodes:
        if n.op != "linear" or n.attrs or len(n.inputs) < 2:
            continue
        x, w = n.inputs[0], n.inputs[1]
        b = n.inputs[2] if len(n.inputs) > 2 else None
        if x is None or w is None or w.kind != "param" or (b is not None and b.kind != "param"):
            continue
        if len(w.type.shape) != 2 or not all(isinstance(d, int) for d in w.type.shape):
            continue
        r = _rows(x.type)
        if r is None or r > FOLDED_ROWS or _reaches_row_copy(n.output, cons):
            continue
        key = (id(x), w.type.dtype, w.type.shape[1], b is not None, None if b is None else b.type.dtype)
        groups.setdefault(key, []).append(n)
    fused: Dict[int, tuple] = {}
    for members in groups.values():
        # drop members that meet another one in one elementwise expression (twin contractions)
        keep = []
        for n in members:
            m = _meet_set(n.output, cons)
            if any(m & _meet_set(o.output, cons) for o in members if o is not n):
                continue
            keep.append(n)
        if len(keep) >= 2:
            for n in keep:
                fused[id(n)] = tuple(keep)
    if not fused:
        return prog
    names = {v.name for v in prog.inputs + prog.params}
    for n in prog.nodes:
        names.update(o.name for o in n.outputs)

    def fresh(base: str) -> str:
        k, name = 0, base
        while name in names:
            k += 1
            name = f"{base}_{k}"
        names.add(name)
        return name

    from .shapes import infer_outputs
    params = list(prog.params)
    data = dict(prog.param_data)
    nodes: List[Node] = []
    done: Set[tuple] = set()
    stacked: Dict[tuple, tuple] = {}
    for n in prog.nodes:
        grp = fused.get(id(n))
        if grp is None:
            nodes.append(n)
            continue
        if grp not in done:      # the stacked linear, at the place of the group's first member
            done.add(grp)
            x = grp[0].inputs[0]
            ws = [m.inputs[1] for m in grp]
            wname = fresh("_".join(w.name for w in ws) + "_stacked")
            wd = torch.cat([data[w.name] for w in ws], dim=0)
            wv = Value(wname, TensorType(ws[0].type.dtype, tuple(wd.shape)), "param")
            params.append(wv)
            data[wname] = wd
            ins = [x, wv, None]
            if len(grp[0].inputs) > 2 and grp[0].inputs[2] is not None:
                bs = [m.inputs[2] for m in grp]
                bname = fresh("_".join(b.name for b in bs) + "_stacked")
                bd = torch.cat([data[b.name] for b in bs], dim=0)
                bv = Value(bname, TensorType(bs[0].type.dtype, tuple(bd.shape)), "param")
                params.append(bv)
                data[bname] = bd
                ins[2] = bv
            (ty,) = infer_outputs("linear", [None if v is None else v.type for v in ins], {})
            out = Value(fresh(grp[0].output.name + "_stacked"), ty)
            nodes.append(Node("linear", tuple(ins), {}, out, grp[0].source))
            start = 0
            spans = {}
            for m in grp:
                width = m.inputs[1].type.shape[0]
                spans[id(m)] = (start, start + width)
                start += width
            stacked[grp] = (out, spans)
        out, spans = stacked[grp]
        lo, hi = spans[id(n)]
        nodes.append(Node("slice", (out,), {"dim": len(out.type.shape) - 1, "start": lo, "end": hi, "step": 1},
                          n.output, n.source))
    used = {id(x) for nd in nodes for x in nd.inputs if x is not None}
    params = [p for p in params if id(p) in used]
    data = {p.name: data[p.name] for p in params}
    new = copy.copy(prog)
    new.params, new.param_data, new.nodes = params, data, nodes
    new.verify()
    return new
