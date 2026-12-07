"""Ops whose output size is a count of the input's values (nonzero, masked_select, argwhere) as a
chain of programs split at the op (cover4, 2026-11-29).

An IR program has shapes that are fixed or symbolic in its inputs, so ``x[torch.nonzero(m)]`` cannot
be one program. ``import_module`` splits the exported graph at the first such op:

1. program A: everything the op and the rest of the graph read that does not depend on the op;
2. the compaction program: the op's operands to a buffer of the upper bound size (the number of
   entries) plus the count. The stable sort of "entry is zero" puts the selected entries first, in
   row major order, so ``buffer[:count]`` is exactly torch's result (coordinates for nonzero and
   argwhere, values for masked_select); every step is an existing IR op, exact and deterministic;
3. the host reads the count (one int) and slices the buffer to it;
4. program B: the rest of the graph, the op's result an input whose dim 0 is a symbol of its own.
   B is split again when it holds another such op.

The result is a ``ProgramChain``. ``ir.run`` runs it on the float64 reference and
``compiler.compile_program`` compiles every program of it; each part is the ordinary bitwise program.
The host read of the count is a synchronization, so a chain cannot be captured into a CUDA graph:
``graphed()`` refuses it (TS862). A chain is not differentiated (``grad`` refuses it). Only fixed
input shapes are taken (TS861 for a symbolic input dim of a graph that needs the split).
"""

from __future__ import annotations

import operator
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .core import UnsupportedOpError

# an empty selection where the rest of the graph is not defined on one (a max of nothing), at run time
EMPTY_SELECTION_CODE = "TS2251"

SPLIT_OPS = {"aten.nonzero.default": "nonzero", "aten.argwhere.default": "nonzero",
             "aten.masked_select.default": "masked_select"}


def needs_split(gm: torch.fx.GraphModule) -> bool:
    """True when the graph holds an op whose output size is a count of its input (nonzero,
    masked_select, argwhere), so it imports as a ProgramChain."""
    return any(n.op == "call_function" and str(n.target) in SPLIT_OPS for n in gm.graph.nodes)


class _Compact(torch.nn.Module):
    """(buffer, count): the selected entries first, in row major order, then zeros."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind

    def forward(self, x, mask=None):
        if self.kind == "masked_select":
            x, mask = torch.broadcast_tensors(x, mask)
            keep = mask.reshape(-1)
        else:
            keep = (x != 0).reshape(-1)
        order = torch.argsort((~keep).to(torch.int8), stable=True)
        count = keep.to(torch.int64).sum()
        if self.kind == "masked_select":
            vals = x.reshape(-1).index_select(0, order)
            return torch.where(torch.arange(vals.shape[0]) < count, vals, torch.zeros_like(vals)), count
        coords = torch.stack(torch.unravel_index(torch.arange(keep.shape[0]), x.shape), -1) if x.dim() else \
            torch.zeros(1, 0, dtype=torch.int64)
        rows = coords.index_select(0, order)
        live = (torch.arange(rows.shape[0]) < count).unsqueeze(-1)
        return torch.where(live, rows, torch.zeros_like(rows)), count


class ProgramChain:
    """Stages run in order on named values: ("program", Program, in_names, out_names) or
    ("compact", Program, in_names, out_name). ``outputs`` are the names returned."""

    def __init__(self, name: str, inputs: List[str], stages: List[Tuple], outputs: List[str]):
        self.name, self.inputs, self.stages, self.outputs = name, inputs, stages, outputs

    @property
    def programs(self):
        """Every leaf Program, branches included, in stage order."""
        out = []
        for st in self.stages:
            if st[0] == "branch":
                for sub in (st[2], st[3]):
                    out += sub.programs if isinstance(sub, (ProgramChain, _Empty)) else [sub]
            elif st[0] == "guarded":     # a traced import's options (ir/trace_import.py)
                for sub, _, _ in st[1]:
                    out += sub.programs if isinstance(sub, ProgramChain) else [sub]
            else:
                out.append(st[1])
        return out

    def _go(self, run, args):
        if len(args) != len(self.inputs):
            raise UnsupportedOpError(f"{self.name} takes {len(self.inputs)} inputs, got {len(args)}", code="TS023")
        env = dict(zip(self.inputs, args))
        for st in self.stages:
            if st[0] == "guarded":      # ("guarded", options, in names, out names): ir/trace_import.py
                from .trace_import import run_guarded

                def one(sub, xs):
                    return sub._go(run, xs) if isinstance(sub, ProgramChain) else run(sub, xs)
                env.update(zip(st[3], run_guarded(st[1], one, [env[n] for n in st[2]], self.name)))
                continue
            if st[0] == "branch":       # ("branch", selected name, rows >= 1, no rows, in names, out names)
                sub = st[2] if env[st[1]].shape[0] > 0 else st[3]
                xs = [env[n] for n in st[4]]
                if isinstance(sub, _Empty):
                    raise UnsupportedOpError(sub.why, code=EMPTY_SELECTION_CODE)
                outs = sub._go(run, xs) if isinstance(sub, ProgramChain) else run(sub, xs)
                env.update(zip(st[5], outs))
                continue
            outs = run(st[1], [env[n] for n in st[2]])
            if st[0] == "program":
                env.update(zip(st[3], outs))
            else:
                buf, count = outs
                env[st[3]] = buf[: int(count)]          # the host reads the count
        return [env[n] for n in self.outputs]

    def run(self, *args, **kw):
        """Run every stage in order with the reference interpreter and return the chain's outputs."""
        from .reference import run as ref_run
        return self._go(lambda p, xs: ref_run(p, *xs, **kw), args)

    def to_text(self) -> str:
        """The IR text of every stage, each under a header naming its kind and outputs."""
        parts = []
        for st in self.stages:
            if st[0] == "guarded":
                for i, (sub, decs, _) in enumerate(st[1]):
                    parts.append(f"# stage guarded option {i}, decisions {[d['where'] for d in decs]}\n" + sub.to_text())
                continue
            parts.append(f"# stage {st[0]} -> {st[3]}\n" + st[1].to_text())
        return "\n".join(parts)


class _Empty:
    """The branch for an empty selection where the rest of the graph is not defined on one (a max of
    nothing): running it raises, as torch does."""

    def __init__(self, why: str):
        self.why = why
        self.programs = []


class CompiledChain:
    """A ProgramChain with every stage compiled; called like a CompiledProgram."""

    def __init__(self, chain: ProgramChain, compiled: List[Any]):
        self.chain, self.parts = chain, compiled

    def __call__(self, inputs):
        by_prog = {id(p): c for p, c in zip(self.chain.programs, self.parts)}
        return self.chain._go(lambda p, xs: by_prog[id(p)](list(xs)), list(inputs))

    def graphed(self, *a, **k):
        """Refused (TS862): the host reads a count between stages, which a CUDA graph cannot capture.
        TS1774 for a traced import, whose host checks its decisions after each run."""
        if any(st[0] == "guarded" for st in self.chain.stages):
            err = UnsupportedOpError(f"[TS1774] {self.chain.name} is a traced import with decisions (values the model "
                                     "reads into Python): the host checks them after every run, which a CUDA graph "
                                     "capture cannot hold; call it without graphed()")
            err.code = "TS1774"
            raise err
        err = UnsupportedOpError(f"[TS862] {self.chain.name} holds an op whose output size is a count of its "
                                 "input (nonzero, masked_select, argwhere): the host reads that count between "
                                 "programs, which a CUDA graph cannot capture; call it without graphed()")
        err.code = "TS862"
        raise err


def compile_chain(chain: ProgramChain, *args, **kw) -> CompiledChain:
    """Compile every stage of ``chain`` with ``compile_program`` and the same arguments."""
    from ..compiler import compile_program
    return CompiledChain(chain, [compile_program(p, *args, **kw) for p in chain.programs])


# ----------------------------------------------------------------------------- the split


def _depends(graph: torch.fx.Graph, root: torch.fx.Node) -> set:
    out, todo = set(), [root]
    while todo:
        n = todo.pop()
        for u in n.users:
            if u not in out:
                out.add(u)
                todo.append(u)
    return out


def _graph_module(root, nodes: Sequence[torch.fx.Node], inputs: Sequence[torch.fx.Node],
                  outputs: Sequence[torch.fx.Node], extra: Dict[torch.fx.Node, str] = None):
    """A GraphModule of ``nodes`` (in order) with placeholders for ``inputs`` and the values
    ``extra`` names (nodes computed elsewhere), returning ``outputs`` as a tuple."""
    g = torch.fx.Graph()
    env: Dict[torch.fx.Node, torch.fx.Node] = {}
    for n in inputs:
        env[n] = g.placeholder(n.name)
    for n, label in (extra or {}).items():
        env[n] = g.placeholder(label)
    for n in nodes:
        env[n] = g.node_copy(n, lambda m: env[m])
    g.output(tuple(env[o] for o in outputs))
    return torch.fx.GraphModule(root, g)


def _example(gm, args):
    with torch.no_grad():
        out = gm(*args)
    return list(out)


def split_import(model: torch.nn.Module, args: Tuple, name: str, **kw):
    """The ProgramChain of ``model`` (fixed shapes), split at every op of SPLIT_OPS."""
    from .importer import import_module
    ep = torch.export.export(model, args, strict=False)
    gm = ep.module()
    flat_args = list(args)
    names = [n.name for n in gm.graph.nodes if n.op == "placeholder"]
    stages, final = _split(gm, flat_args, names, name, 0, kw, import_module)
    return ProgramChain(name, names, stages, final)


def _split(gm, args, in_names, name, depth, kw, import_module):
    g = gm.graph
    places = [n for n in g.nodes if n.op == "placeholder"]
    out_node = next(n for n in g.nodes if n.op == "output")
    outs = list(torch.fx.node.map_arg(out_node.args[0], lambda x: x) if isinstance(out_node.args[0], (tuple, list))
                else [out_node.args[0]])
    cut = next((n for n in g.nodes if n.op == "call_function" and str(n.target) in SPLIT_OPS), None)
    if cut is None:
        prog = import_module(gm, tuple(args), name=f"{name}_{depth}", **kw)
        return [("program", prog, list(in_names), [o.name for o in outs])], [o.name for o in outs]
    kind = SPLIT_OPS[str(cut.target)]
    dep = _depends(g, cut)
    body = [n for n in g.nodes if n.op not in ("placeholder", "output")]
    a_nodes = [n for n in body if n is not cut and n not in dep]
    # values the cut and the later nodes read that come from A or the inputs
    later = [n for n in body if n in dep] + [cut]
    need: List[torch.fx.Node] = []
    for n in later:
        for m in n.all_input_nodes:
            if m not in dep and m is not cut and m not in need:
                need.append(m)
    for o in outs:
        if o not in dep and o is not cut and o not in need:
            need.append(o)
    a_out = [m for m in need if m.op != "placeholder"]
    stages: List[Tuple] = []
    env_names = {p: p.name for p in places}
    if a_out:
        A = _graph_module(gm, a_nodes, places, a_out)
        a_vals = _example(A, args)
        stages.append(("program", import_module(A, tuple(args), name=f"{name}_{depth}a", **kw),
                       [p.name for p in places], [m.name for m in a_out]))
        values = dict(zip(places, args))
        values.update(zip(a_out, a_vals))
    else:
        values = dict(zip(places, args))
    for m in a_out:
        env_names[m] = m.name
    # the compaction program
    operands = [m for m in cut.args if isinstance(m, torch.fx.Node)]
    comp_in = [values[m] for m in operands]
    if any(not isinstance(d, int) for v in comp_in for d in v.shape):
        raise UnsupportedOpError(f"[TS861] {cut.target} of a tensor with a symbolic dim: the split program needs "
                                 "fixed input shapes")
    comp = import_module(_Compact(kind), tuple(comp_in), name=f"{name}_{depth}compact", **kw)
    with torch.no_grad():
        buf, count = _Compact(kind)(*comp_in)
    res_name = f"{cut.name}_selected"
    stages.append(("compact", comp, [env_names[m] for m in operands], res_name))
    result = buf[: int(count)]
    # program B: the rest, the cut's result an input with a symbolic dim 0
    b_nodes = [n for n in body if n in dep]
    b_in = list(need)
    B = _graph_module(gm, b_nodes, [], outs, extra={**{m: env_names[m] for m in b_in}, cut: res_name})
    b_args = [values[m] for m in b_in] + [result]
    b_names = [env_names[m] for m in b_in] + [res_name]
    # B for one row and more: exported at a stand in result of 3 rows (zeros: valid coordinates,
    # plain values) so the count's symbol is not specialized; B for no rows: exported at 0 rows (an IR
    # symbol is at least 1). The chain picks by the count at run time.
    outn = [f"out{i}" for i in range(len(outs))]
    stand_in = torch.zeros((3,) + tuple(result.shape[1:]), dtype=result.dtype)
    empty = torch.zeros((0,) + tuple(result.shape[1:]), dtype=result.dtype)

    def part(example, dynamic, tag):
        xs = list(b_args[:-1]) + [example]
        if needs_split(B):
            st, fin = _split(B, xs, b_names, f"{name}_{tag}", depth + 1, kw, import_module)
            return ProgramChain(f"{name}_{tag}", list(b_names), st, fin)
        dyn = None
        if dynamic:
            U = torch.export.Dim(f"selected{depth}", min=1, max=max(int(buf.shape[0]), 3))
            dyn = tuple([None] * len(b_in) + [{0: U}])
        return import_module(B, tuple(xs), dynamic_shapes=dyn, name=f"{name}_{depth}{tag}", **kw)

    rows = part(result if needs_split(B) and result.shape[0] else stand_in, True, "b")
    try:
        none = part(empty, False, "b0")
    except Exception as e:  # noqa: BLE001  (max of nothing: torch raises too, so the chain does at run time)
        none = _Empty(f"{cut.target} selected nothing and the rest of {name} is not defined on an empty "
                      f"selection: {str(e).splitlines()[0][:200]}")
    stages.append(("branch", res_name, rows, none, b_names, outn))
    return stages, outn


__all__ = ["ProgramChain", "CompiledChain", "compile_chain", "split_import", "SPLIT_OPS", "needs_split"]
