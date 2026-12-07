"""Error budget profiler and certified low precision allocation (docs/ERROR_BUDGET.md).

    from truestar import errbudget
    prof = errbudget.profile(model, batches, formats=("bf16", "fp8", "fp4"))
    print(prof.text())                         # error each layer adds in each format, largest first
    plan = errbudget.allocate(prof, budget=1e-2, holdout=validation_batches, test=test_batches)
    print(plan.text()); plan.save("plan.json")  # per layer format, predicted and measured error

The model runs in float64 (streamed, one module's float64 weights at a time). A unit is a Linear,
a Conv or an Embedding. Running a unit "in" a format means its input and weight are rounded to the
format (``formats.quantize``), the product is exact, and its output is rounded once to the format's
output dtype (bf16 for fp8 and fp4, the format itself otherwise). Everything else stays float64, so
the error measured is that unit's own, propagated through the rest of the model.

Error of a run: ``max |y - y64| / rms(y64)`` over every output element and every batch.
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from ..decisions.shadow import Float64Guard, narrowing_allowed, streamed_float64
from .formats import BITS, quantize

F64 = torch.float64
UNIT_TYPES = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)
OUT_FORMAT = {"fp32": "fp32", "bf16": "bf16", "fp16": "fp16", "fp8": "bf16", "fp4": "bf16", "fp64": "fp64"}
LADDER = ("fp64", "fp32", "bf16", "fp16", "fp8", "fp4")


class BudgetError(ValueError):
    """Raised by :func:`allocate` when no plan it finds meets the budget on every batch set.

    Args:
        args: the message, as for ValueError.
    Attributes:
        code: TS2271.
    """

    code = "TS2271"


def _outputs(out: Any) -> List[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return [out]
    lg = getattr(out, "logits", None)
    if isinstance(lg, torch.Tensor):
        return [lg]
    if isinstance(out, dict):
        return [v for v in out.values() if isinstance(v, torch.Tensor)]
    if isinstance(out, (tuple, list)):
        return [t for x in out for t in _outputs(x)]
    return []


def _emulated(mod: nn.Module, x: torch.Tensor, fmt: str) -> torch.Tensor:
    w = quantize(mod.weight, fmt)
    of = OUT_FORMAT[fmt]
    if isinstance(mod, nn.Embedding):
        # every option of the module (max_norm renormalizes the rows read, on this quantized copy)
        return F.embedding(x, w, mod.padding_idx, mod.max_norm, mod.norm_type, mod.scale_grad_by_freq,
                           mod.sparse)
    xq = quantize(x, fmt)
    b = mod.bias.to(F64) if getattr(mod, "bias", None) is not None else None
    if isinstance(mod, nn.Linear):
        y = F.linear(xq, w, b)
    else:
        # the module's own conv forward: padding_mode (reflect, replicate, circular) included
        y = mod._conv_forward(xq, w, b)
    return quantize(y, of)


@contextlib.contextmanager
def emulate(model: nn.Module, assign: Dict[str, str]):
    """Within the block, each unit named in ``assign`` runs in its format (float64 emulation).

    A forward hook replaces the unit's output by the emulated one; ``fp64`` units are left alone.
    The hooks are removed on exit.

    Args:
        model: the module holding the units.
        assign: unit name (as in ``named_modules``) to format.
    """
    mods = dict(model.named_modules())
    hs = []
    for name, fmt in assign.items():
        if fmt == "fp64":
            continue
        mod = mods[name]

        def hook(m, args, out, fmt=fmt):
            with narrowing_allowed():
                return _emulated(m, args[0], fmt).to(F64)
        hs.append(mod.register_forward_hook(hook))
    try:
        yield model
    finally:
        for h in hs:
            h.remove()


def _err(y: List[torch.Tensor], ref: List[torch.Tensor]) -> float:
    """max |y - y64| / rms(y64) over the outputs; inf when an output holds a NaN or inf where the
    float64 answer is finite (max(0.0, nan) is 0.0 in Python, so NaN must never reach a max)."""
    e = 0.0
    for a, r in zip(y, ref):
        r = r.to(F64)
        a = a.to(F64)
        if bool((~torch.isfinite(a) & torch.isfinite(r)).any()):
            return math.inf
        rms = float(r.pow(2).mean().sqrt()) or 1.0
        d = float((a - r).abs().max()) / rms
        if not d <= e:
            e = d if math.isfinite(d) else math.inf
    return e


def _run64(model: nn.Module, batch: Tuple) -> List[torch.Tensor]:
    args = tuple(t.to(F64) if isinstance(t, torch.Tensor) and t.is_floating_point() else t for t in batch)
    # the guard keeps the model's own narrowing casts in float64 (an RMSNorm's .to(float32)); the
    # emulated units round on purpose inside narrowing_allowed()
    with torch.no_grad(), streamed_float64(model), Float64Guard(strict=True):
        return [t.detach() for t in _outputs(model(*args))]


def _as_batches(batches) -> List[Tuple]:
    if isinstance(batches, torch.Tensor):
        return [(batches,)]
    out = []
    for b in batches:
        out.append(b if isinstance(b, tuple) else (b,))
    return out


@dataclass
class Profile:
    """``errors[unit][fmt]``: error of the model output with only ``unit`` in ``fmt``. ``macs``,
    ``params``: per unit. ``baseline``: float64 outputs per batch (kept for allocation).

    Args:
        model: the profiled module.
        batches: input batches, each a tuple of forward arguments.
        units: profiled unit names.
        formats: profiled formats, in the order given to :func:`profile`.
        errors: unit to format to output error.
        macs: multiply accumulates per unit over all batches (0 for embeddings).
        params: parameter count per unit (its own, not its children's).
        baseline: float64 outputs per batch.
    """

    model: nn.Module
    batches: List[Tuple]
    units: List[str]
    formats: Tuple[str, ...]
    errors: Dict[str, Dict[str, float]]
    macs: Dict[str, int]
    params: Dict[str, int]
    baseline: List[List[torch.Tensor]] = field(repr=False, default_factory=list)

    def rows(self) -> List[Tuple[str, str, float]]:
        """(unit, format, error) sorted by error, largest first."""
        r = [(u, f, e) for u, d in self.errors.items() for f, e in d.items()]
        return sorted(r, key=lambda t: -t[2])

    def text(self, fmt: Optional[str] = None, top: int = 40) -> str:
        """Flame table: per unit, the error it adds in ``fmt`` (default: the lowest profiled
        format), its share of the sum over units and a bar.

        Args:
            fmt: format to rank by; defaults to the last profiled format.
            top: number of units shown.
        """
        fmt = fmt or self.formats[-1]
        es = {u: self.errors[u].get(fmt, 0.0) for u in self.units}
        tot = sum(es.values()) or 1.0
        lines = [f"error budget profile ({fmt}): output error added by each unit alone, vs float64",
                 f"{'unit':<40} {'error':>10} {'share':>6}  " + " ".join(f"{f:>9}" for f in self.formats)]
        for u in sorted(es, key=lambda k: -es[k])[:top]:
            bar = "#" * max(0, int(round(40 * es[u] / tot)))
            lines.append(f"{u[-40:]:<40} {es[u]:>10.3e} {100 * es[u] / tot:>5.1f}%  "
                         + " ".join(f"{self.errors[u].get(f, float('nan')):>9.2e}" for f in self.formats)
                         + f"  {bar}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Plain data for JSON."""
        return {"units": self.units, "formats": list(self.formats), "errors": self.errors,
                "macs": self.macs, "params": self.params}


def profile(model: nn.Module, batches, formats: Sequence[str] = ("bf16", "fp8", "fp4"),
            units: Optional[Sequence[str]] = None) -> Profile:
    """Measure the output error each unit adds in each format, alone (one float64 run per unit
    and format, plus the float64 baseline).

    Args:
        model: the module; it is put in eval mode.
        batches: a tensor (one batch) or an iterable of batches, each a tensor or tuple of arguments.
        formats: formats to profile each unit in.
        units: unit names to profile; default every Linear, Conv1d, Conv2d and Embedding.

    Returns:
        :class:`Profile`. Raises ValueError when there are no units.
    """
    model.eval()
    bs = _as_batches(batches)
    mods = dict(model.named_modules())
    names = list(units) if units is not None else [n for n, m in mods.items() if isinstance(m, UNIT_TYPES)]
    if not names:
        raise ValueError("[TS023] errbudget: no Linear, Conv or Embedding units in the model")
    macs = {n: 0 for n in names}
    params = {n: sum(p.numel() for p in mods[n].parameters(recurse=False)) for n in names}

    def count(name):
        def h(m, args, out):
            if isinstance(m, nn.Linear):
                macs[name] += out.numel() * m.in_features
            elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
                k = math.prod(m.kernel_size) * m.in_channels // m.groups
                macs[name] += out.numel() * k
        return h
    hs = [mods[n].register_forward_hook(count(n)) for n in names]
    try:
        base = [_run64(model, b) for b in bs]
    finally:
        for h in hs:
            h.remove()
    errors: Dict[str, Dict[str, float]] = {}
    for n in names:
        errors[n] = {}
        for f in formats:
            with emulate(model, {n: f}):
                errors[n][f] = max(_err(_run64(model, b), ref) for b, ref in zip(bs, base))
    return Profile(model, bs, names, tuple(formats), errors, macs, params, base)


def cost_of(prof: Profile, assign: Dict[str, str]) -> float:
    """Proxy cost: MACs times bits of the unit's format (tensor core throughput scales with
    1 / bits), plus weight bits for units without MACs (embeddings).

    Args:
        prof: the profile giving MACs and parameter counts.
        assign: unit name to format.
    """
    c = 0.0
    for u, f in assign.items():
        c += prof.macs[u] * BITS[f] if prof.macs[u] else prof.params[u] * BITS[f]
    return c


@dataclass
class Plan:
    """A per unit format choice. ``predicted``: root sum of squares of the units' profiled errors
    (first order, independent roundings); ``measured``: error of the whole plan vs float64 on every calibration and held
    out batch; ``certified``: measured <= budget on all of them.

    Args:
        assign: unit name to format.
        budget: error budget, as relative max error vs float64.
        predicted: root sum of squares prediction.
        measured: measured error on the calibration batches.
        measured_holdout: measured error on the validation batches, or None.
        cost: :func:`cost_of` the plan.
        cost_reference: cost with every unit at the reference format.
        reference_format: highest profiled format, where the search starts.
        steps: search log, one line per change.
        measured_test: measured error on the test batches, or None.
    """

    assign: Dict[str, str]
    budget: float
    predicted: float
    measured: float
    measured_holdout: Optional[float]
    cost: float
    cost_reference: float
    reference_format: str
    steps: List[str] = field(default_factory=list)
    measured_test: Optional[float] = None

    @property
    def certified(self) -> bool:
        """Measured error within the budget on calibration, validation and test batches."""
        vals = [self.measured, self.measured_holdout, self.measured_test]
        return all(v <= self.budget for v in vals if v is not None)

    @property
    def speedup_proxy(self) -> float:
        """Reference cost over plan cost (all units at the reference format = 1)."""
        return self.cost_reference / self.cost if self.cost else float("inf")

    def counts(self) -> Dict[str, int]:
        """Units per format."""
        c: Dict[str, int] = {}
        for f in self.assign.values():
            c[f] = c.get(f, 0) + 1
        return c

    def text(self) -> str:
        """Readable summary."""
        ho = "n/a" if self.measured_holdout is None else f"{self.measured_holdout:.3e}"
        te = "n/a" if self.measured_test is None else f"{self.measured_test:.3e}"
        lines = [f"plan: {'CERTIFIED' if self.certified else 'NOT CERTIFIED'} budget {self.budget:.3e}  "
                 f"measured {self.measured:.3e}  validation {ho}  test {te}  predicted {self.predicted:.3e}",
                 f"cost proxy {self.speedup_proxy:.2f}x cheaper than all {self.reference_format}; units per format "
                 + ", ".join(f"{k} {v}" for k, v in sorted(self.counts().items()))]
        lines += [f"  {u}: {f}" for u, f in self.assign.items()]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Plain data for JSON."""
        return {"assign": self.assign, "budget": self.budget, "predicted": self.predicted,
                "measured": self.measured, "measured_holdout": self.measured_holdout,
                "measured_test": self.measured_test,
                "certified": self.certified, "cost_proxy_speedup": self.speedup_proxy,
                "reference_format": self.reference_format, "steps": self.steps}

    def save(self, path: str) -> str:
        """Write the plan as JSON (:meth:`to_dict`); returns the path.

        Args:
            path: file to write; overwritten if it exists.
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)
        return path


def measure(prof: Profile, assign: Dict[str, str], batches=None) -> float:
    """Error of the whole plan vs float64 on ``batches`` (default: the profile's batches).

    Args:
        prof: profile holding the model, batches and float64 baseline.
        assign: unit name to format.
        batches: other batches to measure on; their float64 reference is computed here.

    Returns:
        max over batches of ``max |y - y64| / rms(y64)``; inf when a finite reference became NaN or inf.
    """
    bs = prof.batches if batches is None else _as_batches(batches)
    refs = prof.baseline if batches is None else [_run64(prof.model, b) for b in bs]
    with emulate(prof.model, assign):
        return max(_err(_run64(prof.model, b), r) for b, r in zip(bs, refs))


def allocate(prof: Profile, budget: float, holdout=None, safety: float = 0.8,
             max_fixes: int = 500, refine: bool = True, test=None, margin: float = 0.7) -> Plan:
    """Cheapest per unit formats whose whole model error stays within ``budget``.

    1. Greedy on the profile: from every unit at the highest profiled format, repeatedly lower the
       unit with the best cost saved per error added while the predicted error (root sum of
       squares of the units' errors: independent roundings) stays within ``safety * budget``.
    2. Fix: the whole plan runs against float64 on the calibration batches and ``holdout``; while
       it misses the budget, the unit adding the most error goes back up one format.
    3. Refine (``refine``): each remaining lowering, best gain first, is tried by measurement and
       kept when the whole plan still meets the budget.
    The search (steps 2 and 3) aims under margin * budget; certification compares calibration,
    validation and test with the full budget. The plan is certified by measurement, not by the
    prediction. ``holdout`` takes part in the
    search (a validation set); ``test``, when given, is measured once at the end only and must also
    be within the budget: that is the number to quote for unseen inputs. Raises
    :class:`BudgetError` when the budget is not met.

    Args:
        prof: the :class:`Profile`.
        budget: maximum allowed relative error vs float64.
        holdout: validation batches used in the search, or None.
        safety: share of the budget the greedy prediction may use.
        max_fixes: maximum number of raise steps in the fix phase.
        refine: run the measured refine phase.
        test: test batches measured once at the end, or None.
        margin: share of the budget the measured search aims under.

    Returns:
        a certified :class:`Plan`.
    """
    # strictly fewer bits at every step down: two formats of equal cost (bf16, fp16) would make
    # the second a step that saves nothing and blocks every lowering past it; keep the first
    # (bf16: float32's exponent range)
    # the search aims under margin x budget on calibration and validation, so a plan has room to
    # hold on inputs it never saw; certification still compares every set with the full budget.
    # Measured 11-30 (SmolLM2 135M, 2 validation sequences): plans filled to the budget missed it on
    # the test split by about 1.4x.
    target = margin * budget
    order: List[str] = []
    for f in sorted((f for f in LADDER if f in prof.formats), key=lambda f: (-BITS[f], LADDER.index(f))):
        if not order or BITS[f] < BITS[order[-1]]:
            order.append(f)
    top = order[0]
    assign = {u: top for u in prof.units}
    steps: List[str] = []

    def pred(a):
        return math.sqrt(sum(prof.errors[u][f] ** 2 for u, f in a.items()))

    def within(a):
        m = measure(prof, a)
        h = measure(prof, a, holdout) if holdout is not None else None
        return m, h, m <= target and (h is None or h <= target)

    while True:
        best, best_gain = None, 0.0
        for u, f in assign.items():
            i = order.index(f)
            if i + 1 >= len(order):
                continue
            g = order[i + 1]
            trial = dict(assign)
            trial[u] = g
            if pred(trial) > safety * budget:
                continue
            saved = cost_of(prof, assign) - cost_of(prof, trial)
            added = prof.errors[u][g] - prof.errors[u][f]
            gain = saved / max(added, 1e-300)
            if saved > 0 and gain > best_gain:
                best, best_gain = (u, g), gain
        if best is None:
            break
        assign[best[0]] = best[1]
        steps.append(f"lower {best[0]} to {best[1]}")
    ref_cost = cost_of(prof, {u: top for u in prof.units})
    measured = measure(prof, assign)
    ho = measure(prof, assign, holdout) if holdout is not None else None
    fixes = 0
    rejected = set()
    while (measured > target or (ho is not None and ho > target)) and fixes < max_fixes:
        cand = [u for u, f in assign.items() if order.index(f) > 0]
        if not cand:
            break
        u = max(cand, key=lambda k: prof.errors[k][assign[k]])
        assign[u] = order[order.index(assign[u]) - 1]
        steps.append(f"measured over budget: raise {u} to {assign[u]}")
        measured = measure(prof, assign)
        ho = measure(prof, assign, holdout) if holdout is not None else None
        fixes += 1
    tried = 0
    while refine and measured <= target and (ho is None or ho <= target) and tried < 2 * len(assign):
        opts = []
        for u, f in assign.items():
            i = order.index(f)
            if i + 1 < len(order):
                trial = dict(assign)
                trial[u] = order[i + 1]
                saved = cost_of(prof, assign) - cost_of(prof, trial)
                added = prof.errors[u][order[i + 1]] - prof.errors[u][f]
                if saved > 0 and (u, order[i + 1]) not in rejected:
                    opts.append((saved / max(added, 1e-300), u, order[i + 1], trial))
        if not opts:
            break
        _, u, g, trial = max(opts, key=lambda t: t[0])
        tried += 1
        m, h, ok = within(trial)
        if ok:
            assign, measured, ho = trial, m, h
            steps.append(f"refine: lower {u} to {g} (measured {m:.3e})")
        else:
            rejected.add((u, g))
    te = measure(prof, assign, test) if test is not None else None
    plan = Plan(assign, budget, pred(assign), measured, ho, cost_of(prof, assign), ref_cost, top, steps,
                measured_test=te)
    if not plan.certified:
        at_top = all(f == top for f in assign.values())
        why = (f"every unit at {top} still measures {measured:.3e} (validation {ho})" if at_top else
               f"the plan measures {measured:.3e} (validation {ho}, test {te}) after {fixes} fixes")
        raise BudgetError(f"errbudget: budget {budget:.3e} not met: {why}; raise the budget or profile a higher "
                          "format")
    return plan
