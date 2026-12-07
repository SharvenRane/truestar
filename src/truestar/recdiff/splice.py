"""`truestar splice`: splice bisection, the first layer whose own computation diverges.

Run A is a recording (`truestar record`): every layer's output, on the backend or build that is
trusted. Run B is this environment (a backend, a vendor, a build), optionally with its own
recording. A replay runs the model here on run A's inputs, with layer k's output replaced by the
output run A recorded for it (the splice), and compares one observed tensor with run A's:

    P(k) = the observed tensor still differs after splicing run A's output of layer k.

Splicing at k erases every divergence made up to layer k, so P(k) is true only when something
after layer k diverges. A binary search over the L splice points finds k with P(k - 1) true and
P(k) false in at most ceil(log2 L) replays. Both sides of that bracket are observed, so the divergence
provably begins in segment k: the code from layer k - 1's output to layer k's output. Layer k
is then run alone on run A's recorded input; if it diverges alone the culprit is the layer
(TS2110), else the parent's code between the layers (TS2111). Later divergence that only
inherits from layer k is never blamed, because every replay that names k spliced it away.

To reach the first culprit when there are several, the search repeats with the input of the
culprit just found (layer k - 1's output) as the observed tensor, until that tensor matches. One
culprit costs at most ceil(log2 L) + 4 replays: the unspliced run, the splice at the last layer (does the
divergence begin after the layers?), the bisection, layer k alone, and the unspliced run
observing layer k - 1's output (does anything diverge earlier?).

Inside the first culprit layer, op drilldown (as `truestar diff`) names the ATen op, and
`write_splice_repro` writes a one op reproducer.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
from torch import nn

from ..capture import ROOT, flatten_tensors
from ..codes import Issue
from ..compare import Diff, diff_lists, threshold_for
from . import store as S
from .diff import (DIVERGED, IDENTICAL, NOISE, ModuleChange, OpChange, ReplayError, _clone,
                   _hooked, _module, _num, _op_float64, _op_recorded, _run_module, classify)
from .record import Recording, state_hashes

MATCH, DIVERGENT, OUTSIDE = "match", "divergent", "divergent_outside_layers"
EXIT_OK, EXIT_FINDING, EXIT_USAGE = 0, 1, 2


class SpliceError(Exception):
    """Splicing cannot start; `code` is the TS code (TS2113, TS064, TS001, TS021).

    Args:
        code: the TS code of the refusal.
        message: why.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class _Stop(Exception):
    """Raised by the observing hook once its tensor is captured: the rest of the run is not
    needed."""


@dataclass
class SpliceStep:
    """One replay: what was spliced, what was observed, and whether it still differs from run
    A."""

    replay: int
    kind: str  # "model" (whole model from run A's inputs) or "layer" (one layer alone)
    splice_at: Optional[str]  # layer whose output was replaced with run A's; None: no splice
    observe: str  # "output" or "<layer> output", or "<layer> alone"
    differs: bool
    identical: bool
    rel_err: Optional[float]
    max_abs: Optional[float]

    def as_dict(self) -> Dict[str, Any]:
        """The step as plain JSON values."""
        return {"replay": self.replay, "kind": self.kind, "splice_at": self.splice_at,
                "observe": self.observe, "differs": self.differs, "identical": self.identical,
                "rel_err": _num(self.rel_err), "max_abs": _num(self.max_abs)}


@dataclass
class Culprit:
    """Where a divergence begins: the segment between two splice points, and whether the layer
    that ends it diverges alone.

    Args:
        segment: 0 to L-1 for the segment up to layer k's output; L for after the last layer.
        layer: the layer that ends the segment (None for the head).
        key: that layer's call key.
        type_name: that layer's class name.
        after: the layer that starts the segment (None: the model input).
        kind: ``"layer"``, ``"glue"``, ``"prefix"``, ``"head"`` or ``"segment"`` (own check impossible).
        observed: the tensor whose divergence the bisection followed.
        own_rel_err: the layer's relative error run alone on run A's inputs.
        own_differs: whether the layer alone differs from run A.
        bracket: the replays that observed the two splice points around the segment.
    """

    segment: int  # 0..L-1: up to layer k's output; L: after the last layer
    layer: Optional[str]  # the layer that ends the segment (None for the head)
    key: Optional[str]
    type_name: Optional[str]
    after: Optional[str]  # the layer that starts the segment (None: the model input)
    kind: str  # "layer", "glue", "prefix", "head" or "segment" (own check impossible)
    observed: str  # the tensor whose divergence the bisection followed
    own_rel_err: Optional[float] = None
    own_differs: Optional[bool] = None
    bracket: List[int] = field(default_factory=list)  # replays that observed P(k-1), P(k)

    def as_dict(self) -> Dict[str, Any]:
        """The culprit as plain JSON values."""
        return {"segment": self.segment, "layer": self.layer, "key": self.key,
                "type": self.type_name, "after": self.after, "kind": self.kind,
                "observed": self.observed, "own_rel_err": _num(self.own_rel_err),
                "own_differs": self.own_differs, "bracket": list(self.bracket)}

    def where(self) -> str:
        """Where the divergence begins, in words."""
        if self.kind == "layer":
            return f"layer {self.layer} ({self.type_name})"
        if self.kind == "head":
            return f"the code after the last layer {self.after}"
        if self.kind == "prefix":
            return f"the code before the first layer {self.layer}"
        if self.kind == "glue":
            return f"the code between layers {self.after} and {self.layer}"
        return f"the segment ending at layer {self.layer}"


@dataclass
class SpliceReport:
    """The result of splice_bisect: every replay, the culprits, the op and its repro.

    Args:
        model: the model name.
        dtype: the model dtype.
        device: where run B ran.
        recorded_a: path or label of run A's recording.
        recorded_b: path or label of run B's recording, or None.
        layers: the layer chain bisected.
        exact: bits were compared instead of the dtype noise band.
        band: the dtype noise threshold.
        steps: every replay, in order.
        culprits: the culprits, in the order found (last first).
        blamed_op: the op blamed inside the first culprit layer, or None.
        op_repro_path: path of the one op repro written, or None.
        issues: coded issues.
        notes: notes for the reader.
        final: the difference of the final outputs.
        nonfinite: NaN and Inf provenance per side.
        blame_source: where the blamed layer's class is defined.
    """

    model: str
    dtype: torch.dtype
    device: str
    recorded_a: str
    recorded_b: Optional[str]
    layers: List[str]
    exact: bool
    band: float
    steps: List[SpliceStep] = field(default_factory=list)
    culprits: List[Culprit] = field(default_factory=list)  # in the order found (last first)
    blamed_op: Optional[OpChange] = None
    op_repro_path: Optional[str] = None
    issues: List[Issue] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    final: Optional[Diff] = None
    nonfinite: Dict[str, Optional[Dict[str, Any]]] = field(default_factory=dict)
    blame_source: Optional[Dict[str, Any]] = None

    @property
    def first(self) -> Optional[Culprit]:
        """The earliest culprit in execution order."""
        return min(self.culprits, key=lambda c: c.segment) if self.culprits else None

    @property
    def status(self) -> str:
        """match, divergent (the earliest culprit is a layer) or divergent_outside_layers."""
        f = self.first
        if f is None:
            return MATCH
        return DIVERGENT if f.kind == "layer" else OUTSIDE

    @property
    def replays(self) -> int:
        """Every replay used: whole model runs and single layer runs."""
        return len(self.steps)

    @property
    def model_replays(self) -> int:
        """Replays of the whole model."""
        return sum(1 for s in self.steps if s.kind == "model")

    @property
    def layer_replays(self) -> int:
        """Replays of one layer alone on run A's recorded input."""
        return sum(1 for s in self.steps if s.kind == "layer")

    @property
    def expected_replays(self) -> int:
        """ceil(log2 L) + 4: the most replays one culprit costs (module docstring)."""
        return int(math.ceil(math.log2(max(len(self.layers), 1)))) + 4

    @property
    def codes(self) -> List[str]:
        """The TS codes of the issues, each once, in order."""
        out: List[str] = []
        for i in self.issues:
            if i.code not in out:
                out.append(i.code)
        return out

    def exit_code(self) -> int:
        """0 when the unspliced run matches run A, 1 when a culprit was found."""
        return EXIT_OK if self.status == MATCH else EXIT_FINDING

    def add(self, code: str, message: str) -> None:
        """Add an issue.

        Args:
            code: the TS code.
            message: what it says.
        """
        self.issues.append(Issue(code, message))

    def as_dict(self) -> Dict[str, Any]:
        """The report as plain JSON values."""
        f = self.first
        return {
            "model": self.model, "dtype": S.dtype_name(self.dtype), "device": self.device,
            "recorded_a": self.recorded_a, "recorded_b": self.recorded_b,
            "status": self.status, "exit_code": self.exit_code(),
            "comparison": "bitwise" if self.exact else "noise_band", "band": self.band,
            "layers": {"count": len(self.layers), "names": list(self.layers)},
            "replays": self.replays, "model_replays": self.model_replays,
            "layer_replays": self.layer_replays,
            "expected_replays_one_culprit": self.expected_replays,
            "first_culprit": None if f is None else f.as_dict(),
            "culprits": [c.as_dict() for c in sorted(self.culprits, key=lambda c: c.segment)],
            "blamed_op": None if self.blamed_op is None else self.blamed_op.as_dict(),
            "op_repro": None if not self.op_repro_path else {
                "path": os.path.abspath(self.op_repro_path),
                "command": f'"{sys.executable}" "{os.path.abspath(self.op_repro_path)}"'},
            "final_output": None if self.final is None else {
                "rel_err": _num(self.final.rel_err), "max_abs": _num(self.final.max_abs)},
            "steps": [s.as_dict() for s in self.steps],
            "nonfinite": self.nonfinite,
            "blame_source": self.blame_source,
            "codes": self.codes,
            "issues": [i.as_dict() for i in self.issues],
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        """The report as strict JSON text."""
        return json.dumps(self.as_dict(), indent=2, allow_nan=False, default=str)

    def to_text(self) -> str:
        """The report for a terminal."""
        from .provenance import describe

        lines = [f"truestar splice: {self.model} ({S.dtype_name(self.dtype)}, {self.device}), "
                 f"{len(self.layers)} layers, "
                 + ("bitwise comparison" if self.exact else f"noise band {self.band:.1e}"),
                 f"  run A (spliced from): {self.recorded_a}",
                 f"  run B (replayed here): {self.recorded_b or 'this environment'}", ""]
        f = self.first
        if f is None:
            lines.append("Verdict: MATCH: the unspliced run gives run A's output")
        else:
            lines.append(("Verdict: DIVERGENT: first culprit is " if f.kind == "layer" else
                          "Verdict: DIVERGENT OUTSIDE THE LAYERS: first culprit is ") + f.where())
            if f.own_rel_err is not None:
                lines.append(f"  alone on run A's input: change {_fmt(f.own_rel_err)} "
                             f"({'diverges' if f.own_differs else 'within the comparison'})")
            src = (self.blame_source or {}).get("user")
            if src:
                lines.append(f"  inside your code: {src['file']}:{src['line']} ({src['qualname']})")
            op = self.blamed_op
            if op is not None:
                lines.append(f"  op: {op.op} (op {op.index} of {op.total}), change "
                             f"{_fmt(op.diff.rel_err)} vs band {op.band:.1e}, "
                             + ("against run A's recorded op" if op.source == "recorded_trace"
                                else "against float64 math"))
            if self.op_repro_path:
                lines.append(f"  one op repro: {self.op_repro_path}")
            if len(self.culprits) > 1:
                later = sorted(self.culprits, key=lambda c: c.segment)[1:]
                lines.append("  later culprits: " + "; ".join(c.where() for c in later))
        if self.final is not None:
            lines.append(f"Final output change, unspliced: {_fmt(self.final.rel_err)} "
                         f"(max abs {_fmt(self.final.max_abs)})")
        lines.append(f"Replays: {self.replays} ({self.model_replays} model, "
                     f"{self.layer_replays} single layer); one culprit over {len(self.layers)} "
                     f"layers costs at most ceil(log2 {len(self.layers)}) + 4 = {self.expected_replays}")
        lines.append("")
        for s in self.steps:
            at = s.splice_at if s.splice_at is not None else "none"
            lines.append(f"  {s.replay:>2} {s.kind:<5} splice {at:<20} observe {s.observe:<24} "
                         + ("differs" if s.differs else "matches")
                         + ("" if s.identical else f" ({_fmt(s.rel_err)})"))
        for side, label in (("reference", "run A"), ("replayed", "run B")):
            line = describe(self.nonfinite.get(side))
            if line is not None:
                lines.append(f"NaN/Inf origin, {label}: {line}")
        if self.issues:
            lines.append("")
            for i in self.issues:
                lines.append(f"[{i.code}] {i.message}")
        for n in self.notes:
            lines.append(f"note: {n}")
        return "\n".join(lines)

    def to_agent(self, model_file: Optional[str] = None) -> Dict[str, Any]:
        """The --format agent document (docs/AGENT_INTERFACE.md envelope, command "splice").

        Args:
            model_file: the model file, shown in the document.
        """
        from ..agent import _envelope

        doc = _envelope(self.status, self.exit_code())
        doc["command"] = "splice"
        body = self.as_dict()
        for k in ("exit_code", "dtype", "device"):
            body.pop(k)
        body["model"] = {"name": self.model, "dtype": S.dtype_name(self.dtype),
                         "device": self.device,
                         "file": os.path.abspath(model_file) if model_file else None}
        doc.update(body)
        doc["next_actions"] = _next_actions(self)
        return doc


def _fmt(x: Optional[float]) -> str:
    return "n/a" if x is None or x != x else f"{x:.2e}"


def _next_actions(rep: SpliceReport) -> List[Dict[str, Any]]:
    acts: List[Dict[str, Any]] = []
    f = rep.first
    if f is None:
        return acts
    if rep.op_repro_path:
        script = os.path.abspath(rep.op_repro_path)
        acts.append({"kind": "confirm_op_repro",
                     "description": f"Run the one op repro for {rep.blamed_op.op} here: exit "
                                    "code 1 shows that op alone diverges from float64 math.",
                     "command": f'"{sys.executable}" "{script}"'})
        acts.append({"kind": "run_control",
                     "description": "Run the same script in a known good environment"
                                    + (" or with cpu as the argument" if
                                       torch.device(rep.device).type != "cpu" else "")
                                    + " (exit code 0 expected), then attach the folder to an "
                                      "issue.",
                     "command": f'"{sys.executable}" "{script}" cpu'
                     if torch.device(rep.device).type != "cpu" else None,
                     "repro_dir": os.path.dirname(script)})
    if f.kind != "layer":
        acts.append({"kind": "inspect_parent_code",
                     "description": f"The divergence begins in {f.where()}, not inside a layer; "
                                    "read that code, or replay every module alone with "
                                    "`truestar diff A.tsrec --replay`.", "command": None})
    elif rep.blamed_op is None:
        acts.append({"kind": "drill_layer",
                     "description": f"No single op was confirmed inside {f.layer}; record run A "
                                    f"with --ops {f.layer} to compare it op by op.",
                     "command": f"truestar record <model.py> -o a.tsrec --ops {f.layer}"})
    src = (rep.blame_source or {}).get("user")
    if src:
        acts.append({"kind": "inspect_source",
                     "description": f"The culprit layer {f.layer} is defined in your code.",
                     "command": None, "file": src["file"], "line": src["line"]})
    return acts


# ----------------------------------------------------------------------------- layers


def find_layers(model: nn.Module, a: Recording, spec: Optional[str] = None) -> List[str]:
    """The layer chain to bisect over, in run A's call order.

    Args:
        model: the model (its module names).
        a: run A's recording; every layer must have run exactly once in it.
        spec: None to pick the longest ModuleList or Sequential whose children each ran once;
            a container's name to take its children; or comma separated module names.
    Example:
        import torch
        from truestar import recdiff

        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
        rec = recdiff.record(model, torch.randn(3, 4))
        assert recdiff.find_layers(model, rec) == ["0", "1", "2"]
        print(recdiff.find_layers(model, rec))
    """
    mods = dict(model.named_modules())

    def once(n: str) -> bool:
        return f"{n}#0" in a.by_key and f"{n}#1" not in a.by_key

    def children(name: str) -> List[str]:
        prefix = f"{name}." if name else ""
        return [prefix + n for n, _ in mods[name].named_children()]

    if spec:
        names = [s.strip() for s in spec.split(",") if s.strip()]
        if len(names) == 1 and names[0] in mods and isinstance(
                mods[names[0]], (nn.ModuleList, nn.Sequential)):
            names = children(names[0])
        missing = [n for n in names if n not in mods]
        if missing:
            raise SpliceError("TS2113", f"--layers names modules that do not exist: "
                                        f"{', '.join(missing[:5])}")
    else:
        best: List[str] = []
        for name, mod in mods.items():
            if isinstance(mod, (nn.ModuleList, nn.Sequential)):
                kids = children(name)
                if len(kids) > len(best) and all(once(k) for k in kids):
                    best = kids
        if len(best) < 2:
            raise SpliceError("TS2113", "no ModuleList or Sequential with two or more children "
                                        "that each ran once; pass --layers")
        names = best
    twice = [n for n in names if not once(n)]
    if twice:
        raise SpliceError("TS2113", f"each layer must run exactly once in run A; these did "
                                    f"not: {', '.join(twice[:5])}")
    if len(names) < 2:
        raise SpliceError("TS2113", "splice bisection needs two or more layers")
    return sorted(names, key=lambda n: a.by_key[f"{n}#0"]["start"])


def _replace_leaves(obj: Any, new: List[torch.Tensor]) -> Any:
    """`obj` with its tensors replaced, in capture.flatten_tensors order, by `new` (each moved
    to the device and dtype of the tensor it replaces)."""
    it = iter(new)

    def walk(o: Any) -> Any:
        if isinstance(o, torch.Tensor):
            r = next(it)
            return r.to(device=o.device, dtype=o.dtype)
        if isinstance(o, tuple) and hasattr(o, "_fields"):
            return type(o)(*[walk(x) for x in o])
        if isinstance(o, (list, tuple)):
            return type(o)(walk(x) for x in o)
        if isinstance(o, dict):
            done = {k: walk(o[k]) for k in sorted(o, key=str)}
            return {k: done[k] for k in o}
        return o

    return walk(obj)


# ----------------------------------------------------------------------------- bisection


class _Splicer:
    def __init__(self, a: Recording, base: nn.Module, device: str, dtype: torch.dtype,
                 layers: List[str], exact: bool, band: float, rep: SpliceReport):
        self.a, self.device, self.dtype, self.layers = a, device, dtype, layers
        self.exact, self.band, self.rep = exact, band, rep
        self.live = _hooked(copy.deepcopy(base).to(device))
        self.calls = [a.by_key[f"{n}#0"] for n in layers]
        self.args, self.kwargs = a.inputs(a.by_key[f"{ROOT}#0"])
        self.final_ref = a.outputs(a.by_key[f"{ROOT}#0"])
        self.last: List[torch.Tensor] = []

    def label(self, target: Optional[int]) -> str:
        return "output" if target is None else f"{self.layers[target]} output"

    def compare(self, cur: List[torch.Tensor], ref: List[torch.Tensor]):
        if S.hashes(cur) == S.hashes(ref):
            return Diff(0.0, 0.0, False, False), False, True
        d = diff_lists(cur, ref)
        if self.exact:
            return d, True, False
        return d, classify(d, False, self.band, None, True) not in (IDENTICAL, NOISE), False

    def _step(self, kind: str, splice: Optional[int], observe: str, cur, ref) -> SpliceStep:
        d, differs, same = self.compare(cur, ref)
        step = SpliceStep(len(self.rep.steps) + 1, kind,
                          None if splice is None else self.layers[splice], observe, differs,
                          same, d.rel_err, d.max_abs)
        self.rep.steps.append(step)
        return step

    def model(self, splice: Optional[int], target: Optional[int], watch=None) -> SpliceStep:
        """One replay of the whole model on run A's inputs: splice run A's output of layer
        `splice` (None: no splice), observe the output of layer `target` (None: the model's)."""
        handles = []
        seen: Dict[str, List[torch.Tensor]] = {}
        if splice is not None:
            ref = self.a.outputs(self.calls[splice])

            def put(mod, args, out, ref=ref):
                if len(flatten_tensors(out)) != len(ref):
                    raise SpliceError("TS2113", f"{self.layers[splice]} returns "
                                                f"{len(flatten_tensors(out))} tensors here but "
                                                f"{len(ref)} in run A")
                return _replace_leaves(out, ref)

            handles.append(self.live.get_submodule(self.layers[splice])
                           .register_forward_hook(put))
        if target is not None:
            def take(mod, args, out):
                seen["out"] = [t.detach().cpu() for t in flatten_tensors(out)]
                raise _Stop()

            handles.append(self.live.get_submodule(self.layers[target])
                           .register_forward_hook(take))
        try:
            with (watch if watch is not None else contextlib.nullcontext()):
                try:
                    cur = _run_module(self.live, *_clone((self.args, self.kwargs)),
                                      self.device, self.dtype)
                except _Stop:
                    cur = seen["out"]
        finally:
            for h in handles:
                h.remove()
        self.last = cur
        ref = self.final_ref if target is None else self.a.outputs(self.calls[target])
        return self._step("model", splice, self.label(target), cur, ref)

    def alone(self, k: int) -> Optional[SpliceStep]:
        """Layer k alone on run A's recorded input; None when run A kept no inputs."""
        if self.a.outputs_only:
            return None
        args, kwargs = self.a.inputs(self.calls[k])
        cur = _run_module(_module(self.live, self.layers[k]), *_clone((args, kwargs)),
                          self.device, self.dtype)
        return self._step("layer", None, f"{self.layers[k]} alone", cur,
                          self.a.outputs(self.calls[k]))

    def bisect(self, lo: int, hi: int, target: Optional[int], lo_step: int,
               hi_step: Optional[int]) -> Culprit:
        """P(lo) true, P(hi) false (observed or trivially): the segment hi is the culprit."""
        while hi - lo > 1:
            mid = (lo + hi) // 2
            s = self.model(mid, target)
            if s.differs:
                lo, lo_step = mid, s.replay
            else:
                hi, hi_step = mid, s.replay
        layer = self.layers[hi]
        c = Culprit(hi, layer, f"{layer}#0", self.calls[hi]["type"],
                    self.layers[hi - 1] if hi > 0 else None, "segment", self.label(target),
                    bracket=[lo_step] + ([hi_step] if hi_step is not None else []))
        own = self.alone(hi)
        if own is not None:
            c.own_rel_err, c.own_differs = own.rel_err, own.differs
            c.kind = "layer" if own.differs else ("glue" if hi > 0 else "prefix")
        return c


def splice_bisect(a: Recording, model: nn.Module, device: Optional[str] = None,
                  layers: Optional[str] = None, exact: bool = False,
                  b: Optional[Recording] = None, repro_dir: Optional[str] = None,
                  drill: bool = True) -> SpliceReport:
    """Find the first layer whose own computation diverges from run A, by splice bisection.

    Args:
        a: run A's recording (`truestar record`, a full recording for op drilldown).
        model: the model; it runs here, on `device`, as run B.
        device: where run B runs (default: run B's recorded device, else run A's).
        layers: the layer chain (see find_layers); None picks it.
        exact: compare bits instead of the dtype noise band (for same bits builds).
        b: run B's recording, optional: its device is the default, and the unspliced run here
            is checked against its output (TS2112).
        repro_dir: write the one op repro for the culprit op here (None: no repro).
        drill: run op drilldown inside the first culprit layer.
    """
    from ..backends import available_backends
    from ..check import _model_dtype
    from .provenance import NonfiniteWatch

    device = str(device or (b.device if b is not None else a.device))
    dev_type = torch.device(device).type
    if dev_type != "cpu" and not any(torch.device(x.device).type == dev_type
                                     for x in available_backends()):
        raise SpliceError("TS001", f"{device} is not available here; pass --backend")
    dtype = a.dtype
    base = copy.deepcopy(model).cpu().eval()
    if _model_dtype(base) != dtype:
        raise SpliceError("TS021", f"the model is {S.dtype_name(_model_dtype(base))} but run A "
                                   f"is {S.dtype_name(dtype)}")
    if f"{ROOT}#0" not in a.by_key:
        raise SpliceError("TS2113", "run A's recording has no model call")
    names = find_layers(base, a, layers)
    states = state_hashes(base)
    bad = [c["key"] for c in a.calls if states.get(c["name"]) != c["state"]]
    if bad:
        raise SpliceError("TS064", f"{len(bad)} module(s) have other parameters or buffers than "
                                   f"in run A, so this is a different model: {bad[:5]}")
    band = threshold_for(dtype, False, None)
    rep = SpliceReport(model=a.header["model"]["name"], dtype=dtype, device=device,
                       recorded_a=a.path or "<run A>",
                       recorded_b=None if b is None else (b.path or "<run B>"),
                       layers=names, exact=exact, band=band)
    sp = _Splicer(a, base, device, dtype, names, exact, band, rep)
    L = len(names)

    watch = NonfiniteWatch(sp.live)
    base_step = sp.model(None, None, watch=watch)
    rep.final = Diff(base_step.rel_err or 0.0, base_step.max_abs or 0.0, False, False)
    rep.nonfinite = {"reference": a.nonfinite, "replayed": watch.summary()}
    if b is not None:
        rb = b.by_key.get(f"{ROOT}#0")
        ra = a.by_key[f"{ROOT}#0"]
        if rb is None or rb["in_hash"] != ra["in_hash"]:
            rep.add("TS2112", "run B's recording fed the model other inputs than run A's; "
                              "the replay here uses run A's inputs")
        else:
            if S.hashes(sp.last) != [b.entries[i]["hash"] for i in rb["out"]]:
                rep.add("TS2112", f"the unspliced run here does not give run B's recorded "
                                  f"output (recorded on {b.device}), so the bisection describes "
                                  f"{device} in this environment")
    if base_step.differs:
        end = sp.model(L - 1, None)
        if end.differs:
            rep.culprits.append(Culprit(L, None, None, None, names[-1], "head", "output",
                                        bracket=[end.replay]))
            target: Optional[int] = L - 1
            again = sp.model(None, target)
            while again.differs:
                c = sp.bisect(-1, target, target, again.replay, None)
                rep.culprits.append(c)
                if c.segment == 0:
                    break
                target = c.segment - 1
                again = sp.model(None, target)
        else:
            c = sp.bisect(-1, L - 1, None, base_step.replay, end.replay)
            rep.culprits.append(c)
            while c.segment > 0:
                target = c.segment - 1
                again = sp.model(None, target)
                if not again.differs:
                    break
                c = sp.bisect(-1, target, target, again.replay, None)
                rep.culprits.append(c)
    for c in sorted(rep.culprits, key=lambda c: c.segment):
        if c.kind == "layer":
            rep.add("TS2110", f"layer {c.layer} ({c.type_name}) diverges on its own: splicing "
                              f"run A's output of {c.after or 'the model input'} still changes "
                              f"the {c.observed}, splicing its own output does not, and alone on "
                              f"run A's input it changes by {_fmt(c.own_rel_err)}")
        else:
            rep.add("TS2111", f"the divergence of the {c.observed} begins in {c.where()}"
                    + ("" if c.own_rel_err is None else
                       f"; that layer alone on run A's input changes by {_fmt(c.own_rel_err)}, "
                       "within the comparison"))
    f = rep.first
    if f is not None and f.layer is not None:
        try:
            from ..agent import module_source

            rep.blame_source = module_source(base, f.layer)
        except Exception:
            rep.blame_source = None
    if drill and f is not None and f.kind == "layer":
        _drill(rep, sp, base, f)
    if repro_dir and rep.blamed_op is not None and rep.blamed_op.args is not None:
        from .repro import write_splice_repro

        try:
            rep.op_repro_path = write_splice_repro(repro_dir, rep, device)
        except Exception as exc:
            rep.notes.append(f"no op repro written ({type(exc).__name__}: {exc})")
    if f is not None and len(rep.culprits) == 1 and rep.replays > rep.expected_replays:
        rep.notes.append(f"{rep.replays} replays for one culprit; the bound is "
                         f"{rep.expected_replays}")
    return rep


def _drill(rep: SpliceReport, sp: _Splicer, base: nn.Module, f: Culprit) -> None:
    a = sp.a
    call = sp.calls[f.segment]
    args, kwargs = a.inputs(call)
    mod = _module(sp.live, f.layer)
    t_n = sp.band
    if sp.exact and a.ops_under(call["key"]):
        rep.blamed_op = _op_bits(a, call["key"], mod, args, kwargs, sp.device, sp.dtype, t_n)
    elif a.ops_under(call["key"]):
        rep.blamed_op = _op_recorded(a, call["key"], mod, args, kwargs, sp.device, sp.dtype,
                                     t_n, None)
    else:
        m = ModuleChange(call["key"], f.layer, call["type"], call["leaf"], call["start"],
                         DIVERGED, True, "replay", noise_band=t_n)
        rep.blamed_op = _op_float64(base, m, mod, args, kwargs, sp.device, sp.dtype, rep)
    if rep.blamed_op is None:
        rep.notes.append(f"op drilldown on {f.layer}: no single ATen op was confirmed changed "
                         "for its own inputs")


def _op_bits(a: Recording, key: str, mod: nn.Module, args, kwargs, device: str,
             dtype: torch.dtype, band: float) -> Optional[OpChange]:
    """Bitwise op drilldown: the first op inside `mod` whose output bits differ from run A's
    when it is fed the inputs it had in run A."""
    from ..opdrill import _align, _call, _comparable, _leaves, trace_ops
    from .diff import _cast

    rec_ops = a.ops_under(key)
    dev_args, dev_kwargs = _cast(_clone((args, kwargs)), device, dtype)
    live_ops, _ = trace_ops(mod, dev_args, dev_kwargs)
    live_ops = [o for o in live_ops if _comparable(o)]
    pairs = _align([o["name"] for o in rec_ops], [o.name for o in live_ops])
    for i, lo in enumerate(live_ops):
        if i not in pairs:
            continue
        ro = rec_ops[pairs[i]]
        try:
            r_args, r_kwargs = S.decode_call(ro["args"], ro["kwargs"], a.tensor)
            got = _call(lo.func, r_args, r_kwargs, device)
        except Exception:
            continue
        if S.hashes(got) == [a.entries[j]["hash"] for j in ro["out"]]:
            continue
        ref = a.outputs(ro)
        leaves = _leaves((r_args, r_kwargs))
        return OpChange(lo.name, key, i + 1, len(live_ops), DIVERGED, diff_lists(got, ref), band,
                        "recorded_trace", True, [list(t.shape) for t in leaves],
                        [S.dtype_name(t.dtype) for t in leaves], r_args, r_kwargs, ref)
    return None


__all__ = ["SpliceError", "SpliceReport", "SpliceStep", "Culprit", "find_layers",
           "splice_bisect", "ReplayError"]
