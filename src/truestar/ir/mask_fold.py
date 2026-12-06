"""Boolean mask indexing ``x[..., mask]`` whose mask no input value reaches (import03, 12-01).

``x[mask]`` returns as many entries as the mask keeps, a size the IR cannot hold in general, so the
importer refuses it. A model often builds such a mask from sizes and weights only, for example GLM 5
next's indexer, which keeps the key pools that are complete (``pool_valid.any(0)``, a validity flag
that is all ones without a padding mask, packed next to the keys and split off again). Its value is
then the same for every input of the traced size, and the count is a constant.

``fold_mask_index`` handles one rank 1 bool index on a leading dim (``x[:, mask]``):

1. It walks the program emitted so far back from the mask. A param or constant ends a path. A
   slice that lies inside one operand of a concatenation reads only that operand (the validity
   flag above), so the walk follows that operand alone. Any other path that reaches a program
   input value means the mask depends on the input: no fold, the import is refused as before.
2. The mask is computed once at import by the float64 reference on the traced example inputs
   (sizes only, by step 1), and ``x[:, mask]`` becomes ``index_select`` through the constant
   positions of its True entries. torch.export's own symbol for the count becomes that number.
3. A ``require`` (TS505) compares the mask computed at run time with the folded one, so another
   batch size or new weights that change it stop the program instead of selecting other entries.
   No entry is ever selected that the mask at run time would not keep.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import sympy
import torch

from .core import Node, Program, Value


def _producers(c) -> Dict[int, Node]:
    return {id(n.output): n for n in c.nodes}


def _inside_one_piece(prod: Dict[int, Node], node: Node) -> Optional[Node]:
    """For a slice that reads inside one operand of a ``cat`` along the same dim: the same slice of
    that operand alone (a new node defining the same value); else None."""
    if node.op != "slice" or not node.inputs or node.inputs[0] is None:
        return None
    src = prod.get(id(node.inputs[0]))
    if src is None or src.op != "cat":
        return None
    rank = node.inputs[0].type.rank
    d, cd = node.attrs["dim"] % rank, src.attrs["dim"] % rank
    start, end, step = node.attrs.get("start"), node.attrs.get("end"), node.attrs.get("step", 1)
    if d != cd or not all(isinstance(v, int) for v in (start, end, step)) or step < 1 or end <= start:
        return None
    off = 0
    for piece in src.inputs:
        n = piece.type.shape[d]
        if not isinstance(n, int):
            return None
        if off <= start and end <= off + n:
            return Node("slice", (piece,), dict(node.attrs, start=start - off, end=end - off), node.output,
                        node.source)
        off += n
    return None


def input_free_nodes(c, x: Value) -> Optional[List[Node]]:
    """The nodes (in program order, slices of a concatenation narrowed to their operand) that compute
    ``x`` from params, constants and sizes; None when an input value reaches ``x``."""
    prod = _producers(c)
    need: Dict[int, Node] = {}
    seen, stack = set(), [x]
    while stack:
        v = stack.pop()
        if v is None or id(v) in seen:
            continue
        seen.add(id(v))
        if v.kind == "param":
            continue
        n = prod.get(id(v))
        if v.kind == "input" or n is None or n.extra_outputs:
            return None
        n = _inside_one_piece(prod, n) or n
        need[id(v)] = n
        stack.extend(n.inputs)
    order = {id(n.output): i for i, n in enumerate(c.nodes)}
    return sorted(need.values(), key=lambda n: order[id(n.output)])


def _example_inputs(c) -> Optional[List[torch.Tensor]]:
    """The traced example inputs in program input order, or None when the exported program has none."""
    ex = getattr(c.ep, "example_inputs", None)
    if not ex:
        return None
    flat = [t for t in torch.utils._pytree.tree_leaves(ex) if isinstance(t, torch.Tensor)]
    if len(flat) != len(c.inputs) or any(tuple(t.shape) != tuple(int(d) for d in t.shape) for t in flat):
        return None
    return flat


def mask_value(c, mask: Value) -> Optional[torch.Tensor]:
    """The value of a bool ``mask`` no input value reaches, at the traced example sizes; else None."""
    if any(not isinstance(d, int) for d in mask.type.shape):
        return None
    nodes = input_free_nodes(c, mask)
    xs = _example_inputs(c)
    if nodes is None or xs is None:
        return None
    from .reference import run

    used = {i.name for n in nodes for i in n.inputs if i is not None and i.kind == "param"}
    params = [p for p in c.params if p.name in used]
    prog = Program("mask_fold", list(c.inputs), params, {k: c.param_data[k] for k in used}, nodes, [mask],
                   dict(getattr(c, "ranges", {}) or {}))
    out = run(prog, *xs)
    out = out[0] if isinstance(out, (list, tuple)) else out
    return out.to(torch.bool)


def candidate(indices: List[Any], is_bool) -> Optional[int]:
    """The dim of ``x[:, ..., mask]``: exactly one bool index, after only ``None`` entries; else None."""
    pos = [i for i, t in enumerate(indices) if t is not None and is_bool(t)]
    if len(pos) != 1 or pos[0] != len(indices) - 1 or any(t is not None for t in indices[:-1]):
        return None
    return pos[0]


def fold_mask_index(c, x: Value, mask: Value, d: int, fake_out) -> Optional[Value]:
    """``x[:, ..., mask]`` (mask on dim ``d``) as an index_select through constant positions, checked
    by a require against the mask at run time; None when the mask cannot be folded."""
    from .importer_gen import _declared
    from .require import OP as REQUIRE

    if mask.type.rank != 1 or x.type.rank <= d or not isinstance(x.type.shape[d], int) \
            or mask.type.shape[0] != x.type.shape[d]:
        return None
    folds = c.__dict__.setdefault("mask_folds", {})
    hit = folds.get(id(mask))
    if hit is None:
        value = mask_value(c, mask)
        if value is None:
            return None
        positions = value.nonzero().reshape(-1).to(torch.int64)
        index = _declared(c, "mask_positions", positions, torch.int64)
        fixed = _declared(c, "folded_mask", value, torch.bool)
        same = c.emit("eq", [mask, fixed])
        kept = int(positions.numel())
        checked = c.emit(REQUIRE, [same], message=(
            f"x[mask] at {c.node.name if c.node is not None else 'an index'}: the boolean mask differs from "
            f"the one fixed at import ({kept} of {value.numel()} kept). It is built from sizes and weights "
            "only, so another input size or other weights changed it; import again at that size")[:400])
        # every output reads it (importer_text.tie_requires takes 0 dim conditions): all(checked)
        none_off = c.emit("any", [c.emit("logical_not", [checked])], dims=None, keepdim=False)
        c.requires.append(c.emit("logical_not", [none_off]))
        hit = folds[id(mask)] = (index, kept)
    index, kept = hit
    if fake_out is not None and d < len(fake_out.shape):
        size = fake_out.shape[d]
        if isinstance(size, torch.SymInt):
            expr = size.node.expr
            if isinstance(expr, sympy.Symbol):
                old = c.sym_map.get(expr)
                if old is not None and old != sympy.Integer(kept):
                    return None
                c.sym_map[expr] = sympy.Integer(kept)     # torch.export's count symbol is this number
        elif int(size) != kept:
            return None
    return c.emit("index_select", [x, index], dim=d)
