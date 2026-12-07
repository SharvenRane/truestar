"""A torch.nn.Module called inside a native function: imported to IR and inlined (one way, cover4).

    import truestar
    from truestar import Tensor
    from truestar.interop.torch_module import TorchModule

    block = TorchModule(torch_block)                  # any module truestar.ir.import_module takes

    @truestar.native
    def stage(p: block.spec, h: Tensor["B", 16, "f64"]) -> Tensor["B", 16, "f64"]:
        return block(p, h)

    stage(block.init(), h)

The module's parameters are the structured argument ``p`` (``block.spec``: one leaf per
``named_parameters`` entry, the name with every character that is not a letter, digit or underscore
written as ``_``; ``block.init()`` the module's current values), so a training step, its gradient
and a pipeline stage (``truestar.pipeline_step``) treat them as the native function's own weights.
Buffers and constants stay constants of the program. At each call site the module is exported with
torch.export and imported (``truestar.ir.import_module``) for the argument types the native
function has there: a symbolic dim of an argument is exported as a ``torch.export.Dim`` of the same
name, so the inlined program uses the caller's symbols. The import is cached per argument types.
Nothing of PyTorch runs when the native function runs: the module is IR from then on, so this is an
importer, not a backend. Random draws inside the module are refused (the native function has its
own keyed sites).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import torch

from ..ir.core import Program, UnsupportedOpError


def _key(name: str) -> str:
    return re.sub(r"\W", "_", name)


class TorchModule:
    """``TorchModule(module)``: call it as ``module(p, *tensors)`` inside a native function."""

    def __init__(self, module: torch.nn.Module, name: str = ""):
        self.module = module
        self.name = name or type(module).__name__
        self.param_names = [n for n, _ in module.named_parameters()]
        keys = [_key(n) for n in self.param_names]
        if len(set(keys)) != len(keys):
            raise UnsupportedOpError(f"TorchModule {self.name}: two parameter names give the same key {keys}",
                                     code="TS023")
        self.keys = dict(zip(self.param_names, keys))
        self._cache: Dict[Tuple, Tuple[Program, List[str]]] = {}

    @property
    def spec(self) -> Dict[str, Any]:
        """The parameter specs by key (shape and dtype)."""
        from ..frontend.types import TensorSpec
        return {self.keys[n]: TensorSpec(tuple(p.shape), p.dtype) for n, p in self.module.named_parameters()}

    def init(self) -> Dict[str, torch.Tensor]:
        """Copies of the module's parameters by key."""
        return {self.keys[n]: p.detach().clone() for n, p in self.module.named_parameters()}

    def program(self, types, symbols: Dict[str, Tuple[int, Any]]) -> Tuple[Program, List[str]]:
        """The module imported for these argument types, its weights as the last inputs (in
        ``param_names`` order), and the names of those inputs."""
        from .. import ir
        from .._sympy import is_a

        key = tuple((t.dtype, tuple(str(d) for d in t.shape)) for t in types)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        dims: Dict[str, Any] = {}
        args, dyn = [], []
        for t in types:
            shape, spec = [], {}
            for i, d in enumerate(t.shape):
                if isinstance(d, int):
                    shape.append(d)
                    continue
                if not is_a(d, "Symbol"):
                    raise UnsupportedOpError(f"TorchModule {self.name}: argument dim {d} is an expression; give it "
                                             "a symbol of its own or a fixed size", code="TS2170")
                name = str(d)
                lo, hi = symbols.get(name, (1, None))
                if name not in dims:
                    dims[name] = torch.export.Dim(name, min=max(int(lo), 2), max=hi if hi is not None else 2 ** 20)
                spec[i] = dims[name]
                shape.append(max(int(lo), 2) + 3)        # an example size inside the range, not 0 or 1
            args.append(torch.zeros(shape, dtype=t.dtype) if t.dtype.is_floating_point
                        else torch.zeros(shape, dtype=t.dtype))
            dyn.append(spec or None)
        prog = ir.import_module(self.module, tuple(args), dynamic_shapes=tuple(dyn) if dims else None, name=self.name)
        if prog.key is not None:
            raise UnsupportedOpError(f"TorchModule {self.name} draws random numbers; draw them in the native function "
                                     "(ops.random) and pass them in", code="TS023")
        by_name = {v.name: v for v in prog.params}
        missing = [n for n in self.param_names if n not in by_name]
        if missing:
            raise UnsupportedOpError(f"TorchModule {self.name}: the imported program has no weight {missing[0]} "
                                     "(a parameter the forward never reads, or one folded into a constant)",
                                     code="TS023")
        weights = [by_name[n] for n in self.param_names]
        rest = [v for v in prog.params if v.name not in self.keys]
        lifted = Program(prog.name, list(prog.inputs) + weights, rest, {v.name: prog.param_data[v.name] for v in rest},
                         prog.nodes, prog.outputs, dict(prog.symbols))
        self._cache[key] = (lifted, list(self.param_names))
        return self._cache[key]

    def __truestar_program__(self, builder, args, kwargs):
        """Inline the module at a call site of a native function: args = (p, *tensor values)."""
        from ..ir.regions import inline

        if kwargs:
            raise UnsupportedOpError(f"TorchModule {self.name}: pass tensors positionally", code="TS023")
        if not args or not isinstance(args[0], dict):
            raise UnsupportedOpError(f"TorchModule {self.name} takes its weights first: {self.name}(p, *tensors)",
                                     code="TS023")
        p, xs = args[0], list(args[1:])
        want = set(self.keys.values())
        if set(p) != want:
            raise UnsupportedOpError(f"TorchModule {self.name}: the weights are {sorted(want)}, got {sorted(p)}",
                                     code="TS023")
        prog, names = self.program([x.type for x in xs], dict(builder.symbols))
        return inline(builder, prog, xs + [p[self.keys[n]] for n in names], self.name)


__all__ = ["TorchModule"]
