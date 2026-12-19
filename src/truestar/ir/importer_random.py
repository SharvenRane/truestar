"""Importer handlers for the random ATen ops of an inference graph, and their PyTorch twin.

A model that draws noise in eval mode (a vocoder's excitation noise, a diffusion sampler's start)
exports ``aten.rand``, ``aten.randn_like`` and friends, which read PyTorch's global generator: other
numbers on another device, in another order of calls, or next to another batch. Here each of them
becomes a draw of Truestar's keyed counter based generator (``truestar.rng``, docs/RANDOM.md), the
one the front end, dropout and sampling already use. Nothing new is invented for the bits:

* KEY. The program gets the int64 scalar input ``Program.key`` (after the user inputs), or, with
  ``import_module(..., seed=n)``, the constant ``n`` and no extra input. With ``row_keys=True`` the
  input is one key per batch row, shape ``[B]``.
* SITE. ``<module path>/<dist>#k``: the innermost module that ran the op, k counting the draws of
  that distribution in that module in program order (``m_source.l_sin_gen/normal#0``). A site
  depends on the model's structure only, not on shapes, dtypes, the device or the graph form
  (``import_module`` names the sites before it decomposes; decomposition drops unused draws and the
  module path of ops under ``torch.no_grad``, so an ExportedProgram the caller decomposed first
  gets the names that graph still shows).
* ROWS. Dim 0 of a draw is its batch. Row ``r`` is the keyed draw of shape ``shape[1:]`` with ``r``
  as its stream, and element ``i`` (row major inside the row) takes the bits ``mix(K_r ^ i)``. So a
  row does not change when the batch grows, and element ``[r, t, ...]`` does not change when dim 1
  grows: noise for longer audio starts with the noise for shorter audio. This is the IR op
  ``random_batched``; a draw whose dim 0 is the constant 1 is the same bits as ``random`` with
  stream 0 and is written that way, which runs on the compiled generator kernel.
  With ``row_keys=True`` row ``r`` uses key ``keys[r]`` and stream 0: what the same request draws
  alone (a batch of one with that key), at any position of any batch.

``keyed_torch_random(model, key)`` runs the PyTorch module itself on the same draws, so an imported
program can be compared with PyTorch with the randomness fixed on both sides.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .core import TensorType, UnsupportedOpError, Value, dims_equal, norm_dim
from .importer import HANDLERS, _Ctx, _unsupported

_I64 = torch.int64

# ATen overload -> (distribution, how the shape is given)
RANDOM_ATEN: Dict[str, Tuple[str, str]] = {
    "aten.rand.default": ("uniform", "size"),
    "aten.randn.default": ("normal", "size"),
    "aten.rand_like.default": ("uniform", "like"),
    "aten.randn_like.default": ("normal", "like"),
    "aten.randint.default": ("randint", "size"),
    "aten.randint.low": ("randint", "size"),
    "aten.randint_like.default": ("randint", "like"),
    "aten.randint_like.low_dtype": ("randint", "like"),
    # built on a draw (cover4): a uniform draw below the probability, the stable order of a draw
    "aten.bernoulli.default": ("bernoulli", "like"),
    "aten.bernoulli.p": ("bernoulli", "like"),
    "aten.randperm.default": ("randperm", "n"),
}
# (distribution of the site) -> the draw under it: bernoulli draws a uniform of the probabilities'
# dtype and keeps u < p; randperm draws n float64 uniforms and returns their stable ascending order
_BUILT = {"bernoulli", "randperm"}


def _random_nodes(graph: torch.fx.Graph) -> List[torch.fx.Node]:
    return [n for n in graph.nodes if n.op == "call_function" and str(n.target) in RANDOM_ATEN]


def _live(graph: torch.fx.Graph) -> set:
    """Nodes the outputs depend on. An in place op counts when the tensor it changes does."""
    from .importer import _INPLACE, _alias_root

    live: set = set()
    todo = [n for n in graph.nodes if n.op == "output"]
    inplace = [n for n in graph.nodes if n.op == "call_function" and _INPLACE.match(str(n.target))
               and n.args and isinstance(n.args[0], torch.fx.Node)]
    while todo:
        while todo:
            n = todo.pop()
            if n not in live:
                live.add(n)
                todo.extend(n.all_input_nodes)
        todo = [n for n in inplace if n not in live and (n.args[0] in live or _alias_root(n.args[0]) in live)]
    return live


def draw_plan(graph: torch.fx.Graph) -> List[Tuple[str, str, bool]]:
    """(distribution, site, used) of every random op of a graph, in program order."""
    live = _live(graph)
    counts: Dict[str, int] = {}
    plan = []
    for n in _random_nodes(graph):
        dist = RANDOM_ATEN[str(n.target)][0]
        stack = n.meta.get("nn_module_stack")
        path = list(stack.values())[-1][0] if stack else ""
        base = f"{path}/{dist}" if path else dist
        k = counts.get(base, 0)
        counts[base] = k + 1
        plan.append((dist, f"{base}#{k}", n in live))
    return plan


def match_draws(plan: Sequence[Tuple[str, str, bool]], graph: torch.fx.Graph, name: str) -> Dict[str, str]:
    """The site of each random node of ``graph``, a retraced form of the graph ``plan`` was taken
    from: the same draws in the same order, some unused ones possibly gone."""
    nodes = _random_nodes(graph)
    dists = [RANDOM_ATEN[str(n.target)][0] for n in nodes]
    if dists == [d for d, _, _ in plan]:
        return {n.name: s for n, (_, s, _) in zip(nodes, plan)}
    live = _live(graph)
    used = [(n, d) for n, d in zip(nodes, dists) if n in live]
    want = [(d, s) for d, s, u in plan if u]
    if [d for _, d in used] != [d for d, _ in want]:
        raise UnsupportedOpError(f"truestar.ir cannot import {name}: the decomposed graph draws "
                                 f"{[d for _, d in used]} but the exported graph {[d for d, _ in want]}, so its random "
                                 "ops cannot be matched to their sites; import with decompose=False", code="TS2252")
    out = {n.name: s for (n, _), (_, s) in zip(used, want)}
    out.update({n.name: f"unused/{n.name}" for n in nodes if n.name not in out})
    return out


def drop_unused_draws(c: _Ctx, outputs: Sequence[Value]) -> None:
    """Remove the draws no output reads, with the dead ops computed from them, and the key when
    nothing reads it any more. torch.export keeps a draw whose value is unused (random ops are not
    dead code to it), as transformers 5.0 to 5.22 make one: wav2vec2 and HuBERT call
    ``torch.rand([])`` for LayerDrop in eval mode and only read it when training. Kept, it gave the
    program an ``rng_key`` input that changes nothing, so ``run(prog, x)`` was refused with TS023."""
    needed = {id(v) for v in outputs}
    live = set()
    for n in reversed(c.nodes):
        if any(id(o) in needed for o in n.outputs):
            live.add(id(n))
            needed.update(id(x) for x in n.inputs if x is not None)
    gone: set = set()
    keep = []
    for n in c.nodes:
        if id(n) not in live and (n.op in ("random", "random_batched")
                                  or any(x is not None and id(x) in gone for x in n.inputs)):
            gone.update(id(o) for o in n.outputs)
            continue
        keep.append(n)
    if not gone:
        return
    c.nodes[:] = keep
    read = {id(x) for n in keep for x in n.inputs if x is not None}
    if c.key is not None and id(c.key) not in read:
        c.key = None
    if c.key_const is not None and id(c.key_const) not in read:
        c.params[:] = [p for p in c.params if p is not c.key_const]
        c.param_data.pop(c.key_const.name, None)
        c.key_const = None


def _key_value(c: _Ctx, shape: Sequence[Any]) -> Value:
    if c.region:
        _unsupported(c, "a random draw inside torch.cond, while_loop or scan is not supported yet; draw before "
                        "the control flow and pass the tensor in")
    if c.seed is not None:
        return c.random_key()
    if not c.row_keys:
        return c.random_key()
    if not shape:
        _unsupported(c, "row_keys=True needs a batch dim, and this draw has rank 0")
    if c.key is None:
        c.key = Value(c.fresh("rng_key"), TensorType(_I64, (shape[0],)), "input")
    elif not dims_equal(c.key.type.shape[0], shape[0]):
        _unsupported(c, f"row_keys=True: this draw has {shape[0]} rows but an earlier draw has "
                        f"{c.key.type.shape[0]}; every draw must have the batch as dim 0")
    return c.key


def emit_draw(c: _Ctx, dist: str, shape: Sequence[Any], dtype: torch.dtype, site: str, **kw) -> Value:
    """The keyed draw of ``shape`` at ``site`` (module docstring)."""
    from .. import rng

    shape = [norm_dim(d) for d in shape]
    key = _key_value(c, shape)
    attrs = dict(dist=dist, shape=shape, dtype=dtype, site=rng.site_id(site), site_name=site, **kw)
    if key.type.rank:
        return c.emit("random_batched", [key], **attrs)
    if not shape:
        return c.emit("random", [key], **attrs)
    if shape[0] == 1:
        return c.emit("random", [key, c.const(0, Value("_", TensorType(_I64, ()), "param"))], **attrs)
    return c.emit("random_batched", [key], **attrs)


def _random(c: _Ctx, a: Dict[str, Any]):
    dist, how = RANDOM_ATEN[str(c.node.target)]
    if a.get("layout") not in (None, torch.strided):
        _unsupported(c, f"layout {a['layout']} is not supported")
    shape = c.dims(a["size"]) if how == "size" else list(c.tensor(a["self"]).type.shape)
    dtype = c.node.meta["val"].dtype        # what torch recorded: dtype=, the input's, or the default
    kw = {}
    if dist == "randint":
        kw = dict(low=int(a.get("low", 0)), high=int(a["high"]))
    drawn = _I64 if dist == "randint" and dtype not in (_I64, torch.int32) else dtype
    y = emit_draw(c, dist, shape, drawn, c.draw_sites[c.node.name] if not c.region else "", **kw)
    return y if drawn == dtype else c.emit("cast", [y], dtype=dtype)


def _built(c: _Ctx, a: Dict[str, Any]):
    dist, _ = RANDOM_ATEN[str(c.node.target)]
    site = c.draw_sites[c.node.name] if not c.region else ""
    dtype = c.node.meta["val"].dtype
    if dist == "randperm":
        n = c.dim(a["n"])
        if not isinstance(n, int):
            _unsupported(c, f"randperm of a symbolic length ({n})")
        u = emit_draw(c, "uniform", [n], torch.float64, site)
        from .importer import _emit_multi
        order = _emit_multi(c, "sort", [u], dim=0, descending=False, stable=True)[1]
        return order if dtype == _I64 else c.emit("cast", [order], dtype=dtype)
    x = c.tensor(a["self"])
    if not x.type.dtype.is_floating_point:
        _unsupported(c, f"bernoulli of a {x.type.dtype} tensor")
    u = emit_draw(c, "uniform", list(x.type.shape), x.type.dtype, site)
    p = c.tensor(a["p"]) if isinstance(c.val(a.get("p")), Value) else None
    if p is None and "p" in a:
        p = c.const(float(a["p"]), x)
    elif p is None:
        p = x
    return c.emit("cast", [c.emit("lt", [u, p])], dtype=dtype)


for _n in RANDOM_ATEN:
    HANDLERS[_n] = _built if RANDOM_ATEN[_n][0] in _BUILT else _random


# ----------------------------------------------------------------------------- the PyTorch twin


def keyed_draw(dist: str, shape: Sequence[int], dtype: torch.dtype, key, site: str, device="cpu",
               **kw) -> torch.Tensor:
    """The tensor an imported program draws at ``site``: ``key`` an int (row r: stream r) or a
    sequence of ints, one per row (row r: key[r], stream 0)."""
    from .. import rng

    shape = tuple(int(d) for d in shape)
    if dist == "randint" and dtype not in (_I64, torch.int32):     # integers, then cast
        return keyed_draw(dist, shape, _I64, key, site, device, **kw).to(dtype)
    if isinstance(key, int):
        if not shape:
            return rng.generate(dist, shape, dtype, key, site, device=device, backend="torch", **kw)
        return rng.generate_batch(dist, shape, dtype, key, site, device=device, **kw)
    keys = torch.tensor([rng.as_i64(int(k)) for k in key], dtype=_I64)
    return rng.generate_batch(dist, shape, dtype, keys, site, device=device, **kw)


class _KeyedRandom(TorchDispatchMode):
    def __init__(self, key, stack: List[str]):
        super().__init__()
        self.key = key
        self.stack = stack
        self.sites: Dict[str, int] = {}
        self.draws: List[Tuple[str, torch.Tensor]] = []
        self.inside = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        spec = RANDOM_ATEN.get(str(func))
        if spec is None:
            if torch.Tag.nondeterministic_seeded in func.tags and "dropout" not in str(func):
                raise NotImplementedError(f"[TS2252] keyed_torch_random: {func} has no keyed form")
            return func(*args, **kwargs)
        dist, how = spec
        names = [x.name for x in func._schema.arguments if not x.kwarg_only]
        a = {**dict(zip(names, args)), **kwargs}
        if dist in _BUILT:
            return self._built(dist, a)
        like = a.get("self")
        shape = tuple(a["size"]) if how == "size" else tuple(like.shape)
        dtype = a.get("dtype") or (like.dtype if how == "like" else
                                   (_I64 if dist == "randint" else torch.get_default_dtype()))
        device = a.get("device") or (like.device if how == "like" else "cpu")
        path = self.stack[-1] if self.stack else ""
        base = f"{path}/{dist}" if path else dist
        k = self.sites.get(base, 0)
        self.sites[base] = k + 1
        kw = dict(low=int(a.get("low", 0)), high=int(a["high"])) if dist == "randint" else {}
        out = keyed_draw(dist, shape, dtype, self.key, f"{base}#{k}", device, **kw)
        self.draws.append((f"{base}#{k}", out.clone()))   # the model may write into the tensor it drew
        return out

    def _site(self, dist: str) -> str:
        path = self.stack[-1] if self.stack else ""
        base = f"{path}/{dist}" if path else dist
        k = self.sites.get(base, 0)
        self.sites[base] = k + 1
        return f"{base}#{k}"

    def _built(self, dist: str, a: Dict[str, Any]) -> torch.Tensor:
        site = self._site(dist)
        if dist == "randperm":
            n = int(a["n"])
            u = keyed_draw("uniform", (n,), torch.float64, self.key, site, a.get("device") or "cpu")
            out = torch.argsort(u, stable=True).to(a.get("dtype") or _I64)
        else:
            x = a["self"]
            u = keyed_draw("uniform", tuple(x.shape), x.dtype, self.key, site, x.device)
            p = a.get("p", x)
            out = (u < p).to(x.dtype)
        self.draws.append((site, out.clone()))
        return out


@contextlib.contextmanager
def keyed_torch_random(model: torch.nn.Module, key):
    """Inside the block, ``model(...)`` run by PyTorch draws exactly what its imported program draws
    for ``key`` (an int, or one int per row for a ``row_keys`` import): same sites, same bits. Yields
    the list of ``(site, tensor)`` drawn so far. One call of the model per block (sites count on)."""
    stack: List[str] = []
    handles = []

    def enter(name):
        def hook(mod, args):
            stack.append(name)
        return hook

    def leave(mod, args, out):
        stack.pop()

    for name, m in model.named_modules():
        handles.append(m.register_forward_pre_hook(enter(name)))
        handles.append(m.register_forward_hook(leave, always_call=True))
    mode = _KeyedRandom(key, stack)
    try:
        with mode:
            yield mode.draws
    finally:
        for h in handles:
            h.remove()


__all__ = ["RANDOM_ATEN", "emit_draw", "keyed_draw", "keyed_torch_random"]
