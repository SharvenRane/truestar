"""Shapes and branches beyond what was declared: one handle that compiles a new shape range, a new
fixed shape or a new Python branch on first use, each checked, never a silent wrong result.

Author: Sharven Rane. 2026-12-16. docs/DYNAMIC_SHAPES.md (Beyond declared ranges and traced branches).

``compile_dynamic`` serves the sizes inside its declared ranges and refuses any other (TS1420); a
traced import (a model with a Python ``if`` on a tensor value, the Longformer pattern) runs only the
branches its examples took (TS1771) at the shapes it was traced at (TS1775). ``compile_growing``
keeps those promises and widens what one handle serves:

* **A size outside every range** compiles one more range segment: the dims that differ from the
  first example become symbolic (axes whose two sizes agree share one name), each over a range
  that holds the new size, through ``compile_dynamic`` with ``bitwise_static``. Segments do not
  overlap the declared range; a grown upper range doubles at least, so n new sizes cost about
  log2(n) compiles. Without any declaration the first new size starts the first segment.
* **A shape no segment can take** (the dynamic compile refuses the range: a library step, a
  channel count under 16, a merge cap crossing, a size 0 or 1 that torch.export specializes, or a
  model torch.export cannot trace at all) compiles that exact shape statically.
* **A Python branch no example took** (TS1771 from a traced import's guarded stage) traces the
  model again on this input, adds the new path to the traced options and compiles again. The new
  path is verified against float64 on its first call like every compiled program.

Every result therefore has the bits of the static compile of its shape that took its branch: a
segment by the bitwise promise of ``compile_dynamic`` (deterministic launches, refusals where it
cannot hold), a static entry by construction. ``prove`` checks that against fresh static compiles.
``max_programs`` bounds the compiled entries: past it a new shape is refused (TS1420), never
compiled silently forever. Branch learning is bounded by ``max_branches`` per shape.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..ir.core import UnsupportedOpError
from ..ir.trace_import import COUNT_FIXED
from .dynamic import DynamicProgram, DynamicShapeError, _bit_differences, _pow2, compile_dynamic
from .executor import compile_program

Shape = Tuple[Tuple[int, ...], ...]


@dataclass
class GrowingStats:
    """What one handle compiled and why: ``segments`` are range compiles (declared one included),
    ``statics`` exact shape compiles, ``branches`` traced paths added at run time, ``refusals`` the
    reason each range compile that was tried fell back to a static compile."""
    calls: int = 0
    segments: int = 0
    statics: int = 0
    branches: int = 0
    compile_seconds: float = 0.0
    refusals: List[str] = field(default_factory=list)


class _Static:
    """One exact input shape: its compiled program and the argument tuples traced for it."""

    def __init__(self, cp, examples: List[Tuple[torch.Tensor, ...]]):
        self.cp, self.examples = cp, examples


def _shape_key(inputs: Sequence[torch.Tensor]) -> Shape:
    return tuple(tuple(int(s) for s in t.shape) for t in inputs)


def _axis_set(axes) -> Tuple[Tuple[int, int], ...]:
    """The (input, axis) pairs a plan makes symbolic."""
    return tuple(sorted((i, ax) for i, a in enumerate(axes) for ax in a))


def _grown(lo: int, hi: Optional[int], v: int) -> Optional[Tuple[int, int]]:
    """A range next to [lo, hi] that holds v: above, from hi + 1 to at least twice hi; below, from
    2 to lo - 1 (torch.export specializes sizes 0 and 1). None when no such range exists."""
    if hi is not None and v > hi:
        return hi + 1, max(2 * hi, _pow2(v))
    if v < lo and v >= 2 and lo - 1 > 2:
        return 2, lo - 1
    return None


class GrowingProgram:
    """Serve every input shape and every Python branch of a module, compiling each new range,
    shape or branch on first use. Called like a compiled program: a list of inputs in, a list of
    outputs back."""

    def __init__(self, module: torch.nn.Module, example: Sequence[torch.Tensor], *, axes, dims, device: str,
                 dtype: str, max_programs: int, max_branches: int, learn_branches: bool, verify: str,
                 kw: Dict[str, Any]):
        self.module, self.device, self.dtype = module.eval(), device, dtype
        self.example = tuple(example)
        self.axes = [dict(a) if a else {} for a in axes] if axes is not None else [{} for _ in self.example]
        self.dims = {k: (int(lo), None if hi is None else int(hi)) for k, (lo, hi) in (dims or {}).items()}
        self.max_programs, self.max_branches = int(max_programs), int(max_branches)
        self.learn_branches, self.verify, self.kw = learn_branches, verify, dict(kw)
        self.stats = GrowingStats()
        self.segments: List[Tuple[DynamicProgram, Dict[str, Tuple[int, int]]]] = []
        self.statics: Dict[Shape, _Static] = {}
        self._route: Dict[Shape, Any] = {}
        self._failed: set = set()          # differing axis sets whose range compile was refused

    # ------------------------------------------------------------------ compiles

    def _count(self) -> int:
        return len(self.segments) + len(self.statics)

    def _room(self, inputs) -> None:
        if self._count() >= self.max_programs:
            raise DynamicShapeError("TS1420", f"input shapes {list(_shape_key(inputs))} need a new compile but this "
                                              f"handle holds max_programs={self.max_programs} already; it is refused, "
                                              f"not compiled. Raise max_programs or declare wider ranges")

    def _segment(self, axes, dims, inputs) -> Optional[DynamicProgram]:
        t0 = time.perf_counter()
        try:
            dp = compile_dynamic(self.module, tuple(inputs), axes=axes, dims=dims, device=self.device,
                                 dtype=self.dtype, verify=self.verify, **self.kw)
        except (DynamicShapeError, UnsupportedOpError) as e:
            self.stats.refusals.append(f"{getattr(e, 'code', '')} {str(e)[:160]}".strip())
            return None
        except Exception as e:      # torch.export could not trace these dims (a guard, a specialization)
            self.stats.refusals.append(f"{type(e).__name__}: {str(e)[:160]}")
            return None
        finally:
            self.stats.compile_seconds += time.perf_counter() - t0
        self.segments.append((dp, dict(dp.buckets.ranges)))
        self.stats.segments += 1
        return dp

    def _static(self, inputs, examples=None) -> _Static:
        from ..ir.importer import import_module
        from ..ir.trace_import import import_traced
        t0 = time.perf_counter()
        xs = tuple(inputs)
        if examples:
            prog = import_traced(self.module, examples[0], examples=examples[1:])
        else:
            prog = import_module(self.module, xs)
            examples = [xs]
        cp = compile_program(prog, self.device, self.dtype, deterministic=True, **self.kw)
        self.stats.compile_seconds += time.perf_counter() - t0
        return _Static(cp, list(examples))

    def _plan(self, inputs) -> Optional[Tuple[List[Dict[int, str]], Dict[str, Tuple[int, int]]]]:
        """Axes and dims of a range segment that holds these inputs, or None when no range can."""
        ref = _shape_key(self.example)
        new = _shape_key(inputs)
        if len(ref) != len(new) or any(len(a) != len(b) for a, b in zip(ref, new)):
            return None
        axes = [dict(a) for a in self.axes]
        dims: Dict[str, Tuple[int, int]] = {}
        names: Dict[Tuple[int, int], str] = {}
        for i, (r, n) in enumerate(zip(ref, new)):
            for ax, (rv, nv) in enumerate(zip(r, n)):
                nm = axes[i].get(ax)
                if nm is not None:
                    if nm in dims:
                        continue
                    lo, hi = self.dims[nm]
                    if lo <= nv and (hi is None or nv <= hi):
                        dims[nm] = (lo, hi)
                    else:
                        # grow from the edge of every segment compiled so far, not the declared one
                        seen = [r[nm] for _, r in self.segments if nm in r]
                        top = None if hi is None or any(h is None for _, h in seen) else \
                            max([hi] + [h for _, h in seen])
                        g = _grown(min([lo] + [lw for lw, _ in seen]), top, nv)
                        if g is None:
                            return None
                        dims[nm] = g
                elif rv != nv:
                    if min(rv, nv) < 2:
                        return None
                    nm = names.get((rv, nv))
                    if nm is None:
                        nm = names[(rv, nv)] = f"g{len(names)}"
                        dims[nm] = (2, _pow2(max(rv, nv)))
                    axes[i][ax] = nm
        if not dims:
            return None
        if _axis_set(axes) in self._failed:     # refused once for these axes: static compiles from now on
            return None
        return axes, dims

    # ------------------------------------------------------------------ routing

    def _target(self, inputs):
        key = _shape_key(inputs)
        hit = self._route.get(key)
        if hit is not None:
            return hit
        for dp, _ in self.segments:
            try:
                dp.bind(inputs)
            except DynamicShapeError:
                continue
            self._route[key] = dp
            return dp
        if key in self.statics:
            return self.statics[key]
        self._room(inputs)
        plan = self._plan(inputs)
        if plan is not None:
            dp = self._segment(plan[0], plan[1], inputs)
            if dp is not None:
                self._route[key] = dp
                return dp
            self._failed.add(_axis_set(plan[0]))
        st = self._static(inputs)
        self.statics[key] = st
        self.stats.statics += 1
        self._route[key] = st
        return st

    def __call__(self, inputs: Sequence[torch.Tensor], **kw) -> List[torch.Tensor]:
        inputs = list(inputs)
        self.stats.calls += 1
        tgt = self._target(inputs)
        if isinstance(tgt, DynamicProgram):
            return tgt(inputs, **kw)
        while True:
            try:
                return tgt.cp(inputs, **kw)
            except (UnsupportedOpError, RuntimeError) as e:
                # TS1771: a decision no example took; TS505 with the traced count text: a nonzero or
                # x[mask] count no example had (it stops the program before the decisions are read)
                new_path = getattr(e, "code", None) == "TS1771" or (
                    getattr(e, "code", None) == "TS505" and COUNT_FIXED in str(e))
                if not new_path or not self.learn_branches:
                    raise
                if len(tgt.examples) >= self.max_branches:
                    raise UnsupportedOpError(f"{e} (this shape holds max_branches={self.max_branches} traced "
                                             f"paths already)", code=getattr(e, "code", "TS1771")) from e
                # a branch no example took: trace this input too and compile every traced path again
                new = self._static(inputs, examples=tgt.examples + [tuple(inputs)])
                tgt.cp, tgt.examples = new.cp, new.examples
                self.stats.branches += 1

    def prove(self, shapes: Sequence[Sequence[torch.Tensor]]) -> List[Dict]:
        """Compare this handle's result at each input set with a fresh static compile of that shape
        (traced on that input, so it takes the same branch); TS1426 at the first differing bit."""
        from ..ir.importer import import_module
        rows = []
        for inputs in shapes:
            got = self(list(inputs))
            st = compile_program(import_module(self.module, tuple(inputs)), self.device, self.dtype,
                                 deterministic=True, **self.kw)
            want = st(list(inputs))
            diffs = [_bit_differences(a, b) for a, b in zip(got, want)]
            row = {"shapes": [tuple(t.shape) for t in inputs], "differing": sum(diffs),
                   "elements": sum(int(a.numel()) for a in got)}
            rows.append(row)
            if row["differing"]:
                raise DynamicShapeError("TS1426", f"at input shapes {row['shapes']} the growing handle differs from "
                                                  f"the static compile in {row['differing']} of {row['elements']} "
                                                  f"elements")
        return rows


def compile_growing(module: torch.nn.Module, example: Sequence[torch.Tensor], *,
                    axes: Optional[Sequence[Optional[Dict[int, str]]]] = None,
                    dims: Optional[Dict[str, Tuple[int, Optional[int]]]] = None,
                    device: str = "cuda", dtype: str = "float32", max_programs: int = 32,
                    max_branches: int = 8, learn_branches: bool = True, verify: str = "shape",
                    **kw) -> GrowingProgram:
    """One handle for every input shape and every Python branch of ``module``.

    With ``axes`` and ``dims`` the declared range is compiled now (as ``compile_dynamic``); without
    them the example's exact shape is. A later call outside everything compiled grows a range
    segment, else compiles that shape statically; a traced branch no example took is traced on
    first use (``learn_branches``). Every result has the bits of the static compile of its shape.

    Args:
        module: the torch module.
        example: example inputs (the reference shapes new sizes are compared with).
        axes: per input, {axis: dim name} of the declared symbolic dims.
        dims: {dim name: (min, max)} of the declared ranges.
        device: "cuda" or "cpu".
        dtype: the compute dtype.
        max_programs: the most range segments plus static shapes one handle compiles (TS1420 past it).
        max_branches: the most traced paths per static shape.
        learn_branches: trace a new branch on first use instead of refusing it (TS1771).
        verify: the kernel check unit of range segments ("shape", "bucket" or "off").
        **kw: passed on to the compiler.
    Example:
        import torch
        from truestar.compiler.growing import compile_growing

        mlp = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 8)).eval()
        gp = compile_growing(mlp, (torch.randn(4, 8),), device="cpu")
        for b in (4, 7, 30):
            y = gp([torch.randn(b, 8)])[0]
        print(gp.stats.segments, gp.stats.statics)
    """
    if kw.get("deterministic") is False or kw.get("bitwise_static") is False:
        raise DynamicShapeError("TS1421", "compile_growing promises the static compile's bits at every shape, which "
                                          "needs deterministic launches; drop deterministic=False and "
                                          "bitwise_static=False")
    kw.pop("deterministic", None)
    kw.pop("bitwise_static", None)
    if not isinstance(module, torch.nn.Module):
        raise TypeError(f"[TS023] compile_growing takes a torch.nn.Module, not {type(module).__name__}")
    if (axes is None) != (dims is None):
        raise DynamicShapeError("TS1424", "declare dims with both axes and dims, or neither")
    gp = GrowingProgram(module, example, axes=axes, dims=dims, device=device, dtype=dtype,
                        max_programs=max_programs, max_branches=max_branches, learn_branches=learn_branches,
                        verify=verify, kw=kw)
    if axes is not None:
        t0 = time.perf_counter()
        dp = compile_dynamic(gp.module, tuple(example), axes=axes, dims=dims, device=device, dtype=dtype,
                             verify=verify, **kw)
        gp.stats.compile_seconds += time.perf_counter() - t0
        gp.segments.append((dp, dict(dp.buckets.ranges)))
        gp.stats.segments += 1
    else:
        gp.statics[_shape_key(example)] = gp._static(tuple(example))
        gp.stats.statics += 1
    return gp


__all__ = ["compile_growing", "GrowingProgram", "GrowingStats"]
