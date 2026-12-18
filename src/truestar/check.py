"""`truestar check`: run a model on every backend and find where results diverge.

Method
------
1. Reference: the model in float64 on CPU (the closest thing to exact math PyTorch offers).
   Every module call is recorded, with its inputs copied before forward runs (safe with in place
   ops), its nesting, and how many tensor ops ran in its own code outside its submodules.
2. Calibration: each module replayed alone on CPU in the model's dtype gives the error a correct
   implementation shows. Thresholds never go below 10x that noise floor.
3. For each backend:
   * full run: every module's output is compared with the reference (accumulated error);
   * isolated replay: each leaf module, and each parent module that runs ops of its own (functional
     code such as attention math or a residual add), is run alone on the backend with the reference
     inputs. Its error is therefore its own, not inherited from earlier layers. A parent is only
     replayed when every module inside it matched, so a parent is blamed only for its own code;
   * decision check: for classifier style outputs, count per input prediction flips, separating
     near ties from real flips;
   * lean test (truestar.bias): each replayed module's own errors must not lean one way beyond
     what unbiased round to nearest allows, even when their size is within threshold (TS961).
4. Op drilldown (opdrill.py): the blamed module alone is traced at the ATen op level on the
   reference and on the backend, and the first op whose own error crosses the threshold is named
   (for example aten.addmm.default), confirmed by running that op alone with reference inputs.
5. For the blamed module, write a standalone repro script that needs only PyTorch, plus a single op
   repro when an op was named.
"""

from __future__ import annotations

import contextlib
import copy
import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from .backends import Backend, resolve_backends
from .capture import ROOT, Call, Recorder, flatten_tensors, map_tensors
from .codes import Issue
from .opdrill import OpResult
from .compare import (
    DIVERGENT,
    DIVERGENT_CAP,
    DIVERGENT_FACTOR,
    DTYPE_FLOOR,
    OK,
    SUSPECT,
    Diff,
    diff_lists,
    threshold_for,
    worst,
)


_STACK_KINDS = ("inductor", "ort", "trt", "truestar")  # Backend.kind of compiler or runtime stacks (truestar.stacks)

@dataclass
class LayerResult:
    """The check verdict for one module: its ``isolated`` and ``propagated`` error against the reference
    (``Diff``), the ``threshold`` it was judged by and its ``status``; ``key`` and ``name`` identify it.

    Args:
        key: the key that identifies the module in the model.
        name: the module's qualified name.
        type_name: the class name of the module.
        is_leaf: True when the module has no child modules.
        isolated: the error (a Diff) of the module replayed alone, or None when it was not replayed or diverged.
        propagated: the error (a Diff) of the module's output as it comes out of the whole run, or None.
        threshold: the error bound this module was judged by.
        status: the verdict for this module.
        replayed: True (default) when the module was replayed alone.
        error: the error text when the module raised, "" by default.
        bias: a dict with the result of the lean test (errors that lean one way), or None.
        ill_conditioned: a dict describing an ill conditioned module, or None.
    Example:
        import torch
        import truestar

        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
        report = truestar.check(model, torch.randn(3, 4), backends=["cpu"])
        layers = report.results[0].layers
        assert all(isinstance(layer, truestar.LayerResult) for layer in layers)
        assert [layer.type_name for layer in layers if layer.is_leaf] == ["Linear", "ReLU", "Linear"]
        assert all(layer.status == "ok" for layer in layers)
        print([(layer.name, layer.status) for layer in layers])
    """

    key: str
    name: str
    type_name: str
    is_leaf: bool
    isolated: Optional[Diff]
    propagated: Optional[Diff]
    threshold: float
    status: str
    replayed: bool = True
    error: str = ""
    # Lean test of the isolated replay (truestar.bias, TS961): the worst output's LeanResult as a
    # dict, None when the module was not replayed or diverged.
    bias: Optional[Dict[str, Any]] = None
    # Conditioning test (TS015): set when the module's own error is explained by the rounding its
    # float64 math amplifies (see _ill_conditioned); the status is then at most SUSPECT.
    ill_conditioned: Optional[Dict[str, Any]] = None
    # Derived per element and per slice bound (truestar.checkbound, TS017): the verdict dict, or
    # None when the module was not judged by it.
    bound: Optional[Dict[str, Any]] = None

    def as_dict(self) -> Dict[str, Any]:
        """The module verdict as a JSON compatible dict.

        Returns:
            A dict with key, name, type, leaf, status, replayed, threshold, error, bias, ill_conditioned and bound, and
            ``isolated`` and ``propagated`` as dicts of rel_err, max_abs, nonfinite_mismatch, shape_mismatch, note,
            local_err and local_at (None when that error was not measured).
        """
        def d(x: Optional[Diff]):
            return None if x is None else {
                "rel_err": x.rel_err,
                "max_abs": x.max_abs,
                "nonfinite_mismatch": x.nonfinite_mismatch,
                "shape_mismatch": x.shape_mismatch,
                "note": x.note,
                "local_err": x.local_err,
                "local_at": x.local_at,
            }

        return {
            "key": self.key,
            "name": self.name,
            "type": self.type_name,
            "leaf": self.is_leaf,
            "status": self.status,
            "replayed": self.replayed,
            "threshold": self.threshold,
            "isolated": d(self.isolated),
            "propagated": d(self.propagated),
            "error": self.error,
            "bias": self.bias,
            "ill_conditioned": self.ill_conditioned,
            "bound": self.bound,
        }


@dataclass
class BackendResult:
    """The check of one backend: its ``status``, the per module ``layers`` in execution order, the
    ``first_divergent`` module (and ATen op) to blame, the ``output`` error, repro paths and ``issues``.

    Args:
        backend: the Backend that was checked.
        status: the verdict of this backend, "ok" by default.
        layers: a LayerResult per module in execution order (default empty).
        first_divergent: the first module whose own code diverges, or None.
        first_divergent_op: the ATen op inside that module to blame, or None.
        output: the error (a Diff) of the final output against the reference, or None.
        decisions: how many argmax decisions of [N, C] logits were compared (default 0).
        flips: how many of them came out differently from the reference (default 0).
        tie_flips: how many of the flips were near ties, within the noise of the dtype (default 0).
        repro_path: the path of a repro script for the first divergent module, or None.
        op_repro_path: the path of a repro script for the first divergent op, or None.
        notes: remarks for this backend, a list of strings (default empty).
        error: the error text when the backend run itself failed, "" by default.
        issues: issues found on this backend (default empty).
        blame_source: a dict locating the blamed module's source, or None.
        stack: a dict describing the compiler or runtime stack of this backend, or None.
        extra: further facts of the backend, a dict (default empty).
        precision: a dict about the precision of the run, or None.
    Example:
        import torch
        import truestar

        torch.manual_seed(0)
        report = truestar.check(torch.nn.Linear(4, 2), torch.randn(3, 4), backends=["cpu"])
        result = report.results[0]
        assert isinstance(result, truestar.BackendResult)
        assert result.backend.name == "cpu" and result.status == "ok"
        assert result.first_divergent is None and result.codes == []
        print(result.status, len(result.layers), "layer(s)")
    """

    backend: Backend
    status: str = OK
    layers: List[LayerResult] = field(default_factory=list)  # in execution (start) order
    first_divergent: Optional[LayerResult] = None
    first_divergent_op: Optional[OpResult] = None  # the ATen op inside first_divergent to blame
    output: Optional[Diff] = None
    decisions: int = 0
    flips: int = 0
    tie_flips: int = 0
    repro_path: Optional[str] = None
    op_repro_path: Optional[str] = None
    notes: List[str] = field(default_factory=list)
    error: str = ""
    issues: List[Issue] = field(default_factory=list)
    # Where the blamed module's class is defined, and the nearest enclosing module defined in user
    # code (see truestar.agent.module_source). None when nothing is blamed.
    blame_source: Optional[Dict[str, Any]] = None
    # Compiler or runtime backends only (truestar.stacks): how the engine was checked and, after a
    # mismatch, localized (compiles, seconds, kernels or layers of the blamed module).
    stack: Optional[Dict[str, Any]] = None
    # Backend specific facts, for example where each node ran on WebGPU (truestar.webgpu).
    extra: Dict[str, Any] = field(default_factory=dict)
    # What each op class really computes here in the model's dtype (truestar.precision_probe, R8):
    # input significand bits, accumulator, subnormal handling, plus the flags meant to control it.
    precision: Optional[Dict[str, Any]] = None

    @property
    def codes(self) -> List[str]:
        """The distinct issue codes of this backend, in the order they were raised."""
        return _unique(i.code for i in self.issues)

    def add(self, code: str, message: str) -> None:
        """Record an issue against this backend.

        Args:
            code: the TS code of the issue.
            message: what went wrong, in words.
        """
        self.issues.append(Issue(code, message, self.backend.name))

    @property
    def checked(self) -> List[LayerResult]:
        """The layers that were replayed alone (``replayed`` is True), in execution order."""
        return [l for l in self.layers if l.replayed]

    def as_dict(self) -> Dict[str, Any]:
        """The result as a JSON compatible dict: status, first divergent module and op, output error, issues, layers.

        Returns:
            A dict. ``first_divergent`` is the module key (or None), ``output`` holds rel_err, max_abs, nonfinite_mismatch,
            local_err and local_at, and ``extra`` appears only when the backend recorded extra facts.
        """
        return {
            "backend": self.backend.as_dict(),
            "status": self.status,
            "first_divergent": None if self.first_divergent is None else self.first_divergent.key,
            "first_divergent_op": None if self.first_divergent_op is None
            else self.first_divergent_op.as_dict(),
            "output": None if self.output is None else {
                "rel_err": self.output.rel_err,
                "max_abs": self.output.max_abs,
                "nonfinite_mismatch": self.output.nonfinite_mismatch,
                "local_err": self.output.local_err,
                "local_at": self.output.local_at,
            },
            "decisions": self.decisions,
            "flips": self.flips,
            "tie_flips": self.tie_flips,
            "repro_path": self.repro_path,
            "op_repro_path": self.op_repro_path,
            "notes": list(self.notes),
            "error": self.error,
            "codes": self.codes,
            "issues": [i.as_dict() for i in self.issues],
            "blame_source": self.blame_source,
            "stack": self.stack,
            "precision": self.precision,
            **({"extra": self.extra} if self.extra else {}),
            "layers": [l.as_dict() for l in self.layers],
        }


@dataclass
class CheckReport:
    """What ``truestar.check`` returns: one BackendResult per backend compared with the ``reference``, the
    backends ``skipped`` with a reason, and report level ``issues``. ``status`` is the worst backend status.

    Args:
        model_name: the name of the checked model.
        dtype: the torch dtype the model was checked in.
        reference: the name of the backend every other backend is compared with.
        results: one BackendResult per backend that ran.
        skipped: (backend name, reason) pairs for backends that did not run.
        notes: report level remarks, a list of strings (default empty).
        issues: report level issues, not tied to one backend (default empty).
    Example:
        import json

        import torch
        import truestar

        torch.manual_seed(0)
        report = truestar.check(torch.nn.Linear(4, 2), torch.randn(3, 4), backends=["cpu"])
        assert isinstance(report, truestar.CheckReport)
        assert report.model_name == "Linear" and report.status == "ok" and report.skipped == []
        assert json.loads(report.to_json())["model"] == "Linear"
        print(report.to_text().splitlines()[0])
    """

    model_name: str
    dtype: torch.dtype
    reference: str
    results: List[BackendResult]
    skipped: List[Tuple[str, str]]
    notes: List[str] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)  # report level (not tied to one backend)

    @property
    def all_issues(self) -> List[Issue]:
        """Report level issues followed by the issues of every backend result."""
        return list(self.issues) + [i for r in self.results for i in r.issues]

    @property
    def codes(self) -> List[str]:
        """The distinct issue codes of the whole report, in the order they were raised.

        Example:
            import torch
            import truestar

            torch.manual_seed(0)
            report = truestar.check(torch.nn.Linear(4, 2), torch.randn(3, 4), backends=["cpu"])
            assert report.codes == []                       # nothing diverged, so no TS010
            print(report.codes)
        """
        return _unique(i.code for i in self.all_issues)

    @property
    def status(self) -> str:
        """The worst status over the backend results; OK when there are none."""
        return worst(*[r.status for r in self.results]) if self.results else OK

    def as_dict(self) -> Dict[str, Any]:
        """The report as a JSON compatible dict: model, dtype, reference, status, skipped, codes, issues, results.

        Returns:
            A dict with ``dtype`` as a name without the "torch." prefix and ``skipped`` as a list of backend and
            reason pairs.
        Example:
            import torch
            import truestar

            torch.manual_seed(0)
            d = truestar.check(torch.nn.Linear(4, 2), torch.randn(3, 4), backends=["cpu"]).as_dict()
            assert d["model"] == "Linear" and d["codes"] == [] and d["skipped"] == []
            print(d["status"])
        """
        return {
            "model": self.model_name,
            "dtype": str(self.dtype).replace("torch.", ""),
            "reference": self.reference,
            "status": self.status,
            "skipped": [{"backend": n, "reason": r} for n, r in self.skipped],
            "notes": list(self.notes),
            "codes": self.codes,
            "issues": [i.as_dict() for i in self.issues],
            "results": [r.as_dict() for r in self.results],
        }

    def to_json(self) -> str:
        """The report as indented JSON text.

        Returns:
            ``json.dumps`` of ``as_dict()`` with indent 2; values JSON cannot encode are written with ``str``.
        Example:
            import json

            import torch
            import truestar

            torch.manual_seed(0)
            doc = json.loads(truestar.check(torch.nn.Linear(4, 2), torch.randn(3, 4), backends=["cpu"]).to_json())
            assert doc["status"] == "ok" and doc["results"][0]["backend"]["name"] == "cpu"
            print(sorted(doc)[:4])
        """
        return json.dumps(self.as_dict(), indent=2, default=str)

    def to_text(self, top: int = 5) -> str:
        """The report as human readable text.

        Args:
            top: how many of the worst modules to list per backend (default 5).
        Returns:
            The rendered text.
        Example:
            import torch
            import truestar

            torch.manual_seed(0)
            report = truestar.check(torch.nn.Linear(4, 2), torch.randn(3, 4), backends=["cpu"])
            text = report.to_text()
            assert "Linear" in text and "cpu" in text
            print(text.splitlines()[0])
        """
        from .report import render_text

        return render_text(self, top=top)

    def summary_rows(self) -> List[Dict[str, Any]]:
        """One row per backend for a compact view: backend, status, the worst module error against its
        bound (the checked module with the largest error to threshold ratio), that module, the final output
        error and the codes.

        Returns:
            A list of dicts with keys backend, status, worst_error, bound, worst_module, output_error, codes
            (errors are floats or None).
        Example:
            import torch
            import truestar

            torch.manual_seed(0)
            rows = truestar.check(torch.nn.Linear(4, 2), torch.randn(3, 4), backends=["cpu"]).summary_rows()
            assert rows[0]["backend"] == "cpu" and rows[0]["status"] == "ok"
            print(rows[0]["worst_error"], rows[0]["bound"])
        """
        rows = []
        for r in self.results:
            checked = [l for l in r.checked if l.isolated is not None and l.threshold]
            w = max(checked, key=lambda l: l.isolated.rel_err / l.threshold) if checked else None
            rows.append({"backend": r.backend.name, "status": r.status,
                         "worst_error": None if w is None else float(w.isolated.rel_err),
                         "bound": None if w is None else float(w.threshold),
                         "worst_module": None if w is None else w.key,
                         "output_error": None if r.output is None else float(r.output.rel_err),
                         "codes": list(r.codes)})
        return rows

    def __repr__(self) -> str:
        backends = ", ".join(f"{r.backend.name}={r.status}" for r in self.results) or "none"
        return (f"CheckReport(model={self.model_name!r}, status={self.status!r}, backends=[{backends}], "
                f"codes={self.codes!r})")

    def _repr_markdown_(self) -> str:
        """The compact table as Markdown, for notebooks that render it."""
        from .report import summary_markdown

        return summary_markdown(self)

    def _repr_html_(self) -> str:
        """The compact table as HTML (every string escaped), shown when a notebook cell returns the report."""
        from .report import summary_html

        return summary_html(self)


# ----------------------------------------------------------------------------- helpers


class ReferenceFailed(RuntimeError):
    """The model could not run on the CPU reference at all (code TS005)."""

    code = "TS005"


def _unique(items) -> List[str]:
    out: List[str] = []
    for x in items:
        if x not in out:
            out.append(x)
    return out


def _model_dtype(model: nn.Module) -> torch.dtype:
    for p in list(model.parameters()) + list(model.buffers()):
        if p.is_floating_point():
            return p.dtype
    return torch.float32


def _cast_inputs(obj: Any, device: str, dtype: torch.dtype) -> Any:
    """Copies of the tensors on device; floating tensors take dtype, integer tensors keep theirs.
    Always a copy: a model that writes into its input (x.mul_(2)) changed the caller's tensor
    and the inputs every later backend ran on (DUET-499)."""

    def fn(t: torch.Tensor) -> torch.Tensor:
        if t.is_floating_point():
            return t.detach().to(device=device, dtype=dtype, copy=True)
        return t.detach().to(device=device, copy=True)

    return map_tensors(obj, fn)


def _run(model: nn.Module, args: Tuple, kwargs: Dict, keep_inputs: bool, count_ops: bool = False,
         ctx=None):
    # A simulated backend's mode is entered first, so the recorder's hooks see its results.
    with torch.no_grad(), (ctx or contextlib.nullcontext()),             Recorder(model, keep_inputs=keep_inputs, count_ops=count_ops) as rec:
        out = model(*args, **kwargs)
    return out, rec.calls, rec.op_counting


def _keep64_enabled() -> bool:
    """TRUESTAR_CHECK_KEEP64 (default on): keep the reference in float64 through the model's own
    narrowing casts (truestar.keep64, TS018)."""
    import os

    return os.environ.get("TRUESTAR_CHECK_KEEP64", "on").strip().lower() not in ("off", "0", "false", "no")


def _module_by_name(model: nn.Module, name: str) -> nn.Module:
    return model if name == ROOT else model.get_submodule(name)


def _replay(module: nn.Module, call: Call, device: str, dtype: torch.dtype,
            ctx=None) -> List[torch.Tensor]:
    from .trainmode import active, train_outputs

    args = _cast_inputs(call.args, device, dtype)
    kwargs = _cast_inputs(call.kwargs, device, dtype)
    tm = active()
    tm_ctx = tm.replay(call.key, call.name) if tm is not None else contextlib.nullcontext()
    with torch.no_grad(), tm_ctx, (ctx or contextlib.nullcontext()):
        out = module(*args, **kwargs)
    return [t.detach().cpu() for t in flatten_tensors(out)] + train_outputs(module)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _uses_tf32(b: Backend, c: Call, op_counting: bool) -> bool:
    """TF32 tolerance only for calls that run a matmul or convolution (TF32 rounds nothing else).
    Without op counting the op names are unknown, so every call keeps the backend's setting."""
    return b.tf32 and (not op_counting or c.tf32_ops > 0)


def _needs_replay(c: Call, op_counting: bool) -> bool:
    """Leaves always; parents only when they run tensor ops of their own (or counting failed)."""
    return c.is_leaf or not op_counting or c.own_ops > 0


class NoiseFloor:
    """Error a correct CPU run shows on each module replayed alone in a given dtype, against the
    float64 reference. Computed on first use and remembered. `get` returns None where the eager
    check never calibrates (modules it does not replay) and when there is no float64 reference."""

    def __init__(self, base: nn.Module, ref_calls, op_counting: bool, dtype: torch.dtype,
                 enabled: bool = True):
        self.base, self.op_counting, self.dtype, self.enabled = base, op_counting, dtype, enabled
        self.calls = {c.key: c for c in ref_calls}
        self._memo: Dict[Tuple[str, torch.dtype], float] = {}
        self._models: Dict[torch.dtype, nn.Module] = {}

    def get(self, key: str, dtype: Optional[torch.dtype] = None,
            always: bool = False) -> Optional[float]:
        """The error a correct CPU run shows on one module replayed alone, computed once per module and dtype.

        Args:
            key: the call key.
            dtype: the dtype; None uses the check's dtype.
            always: compute it even where the eager check does not calibrate.

        Returns:
            The relative error (NaN when the replay fails), or None when disabled, unknown or not
            calibrated.
        """
        c = self.calls.get(key)
        dtype = dtype or self.dtype
        if not self.enabled or c is None:
            return None
        if not always and dtype == self.dtype and not _needs_replay(c, self.op_counting):
            return None
        k = (key, dtype)
        if k not in self._memo:
            try:
                if dtype not in self._models:
                    self._models[dtype] = copy.deepcopy(self.base).to(dtype)
                outs = _replay(_module_by_name(self._models[dtype], c.name), c, "cpu", dtype)
                self._memo[k] = diff_lists(outs, c.outputs).rel_err
            except Exception:
                self._memo[k] = float("nan")
        return self._memo[k]


# Conditioning test (TS015). Every backend gets the inputs and weights rounded to the model dtype,
# and a correct kernel then gives the exact answer for data moved by about one rounding of the
# arithmetic it computes in (backward error analysis). That arithmetic is float32 for float32 and
# narrower dtypes (float16 and bfloat16 kernels accumulate in float32), float64 for float64, and
# TF32 for matmuls and convolutions run in TF32. So the exact float64 math on inputs and weights
# rounded to the model dtype and then moved by one unit roundoff of that arithmetic shows the error
# no correct run avoids. A flagged module whose own error is within ILL_FACTOR times that is ill
# conditioned, not shown to be wrong. ILL_FACTOR matches the 10x of the calibrated noise floor.
ILL_FACTOR = 10.0
ILL_SEEDS = 3
TF32_UNIT_ROUNDOFF = 2.0 ** -11


def _unit_roundoff(dtype: torch.dtype, tf32: bool) -> float:
    """Unit roundoff of the arithmetic a correct kernel computes `dtype` in."""
    u = float(torch.finfo(torch.float64 if dtype == torch.float64 else torch.float32).eps) / 2.0
    return max(u, TF32_UNIT_ROUNDOFF) if tf32 else u


def _arith_name(dtype: torch.dtype, tf32: bool) -> str:
    return "TF32" if tf32 else ("float64" if dtype == torch.float64 else "float32")


def _perturbed(t: torch.Tensor, dtype: torch.dtype, u: float, g: torch.Generator) -> torch.Tensor:
    """t rounded to dtype, in float64, each element moved by a relative amount in [-u, u]. Zeros,
    infinities and NaN stay as they are; integer and bool tensors are returned unchanged."""
    if not t.is_floating_point():
        return t
    x = t.detach().to("cpu").to(dtype).to(torch.float64)
    r = torch.rand(x.shape, generator=g, dtype=torch.float64) * 2.0 - 1.0
    return x * (1.0 + u * r)


def _ill_conditioned(base: nn.Module, c: Call, dtype: torch.dtype, u: float,
                     iso: Diff, thr: float) -> Optional[Dict[str, Any]]:
    """Evidence that module call `c` amplifies rounding: a dict when the backend's own error `iso`
    is within ILL_FACTOR times the error of the exact float64 math on data moved by one rounding,
    None otherwise (also when that cannot be measured). Needs a float64 reference."""
    if iso is None or iso.nonfinite_mismatch or iso.shape_mismatch:
        return None
    if not all(t.dtype == torch.float64 for t in c.outputs if t.is_floating_point()):
        return None  # degraded reference (TS003): no exact math to compare with
    if not (iso.rel_err == iso.rel_err and iso.rel_err < float("inf")):
        return None
    rel, loc = 0.0, 0.0
    try:
        for seed in range(ILL_SEEDS):
            g = torch.Generator().manual_seed(seed)
            mod = copy.deepcopy(_module_by_name(base, c.name)).to(torch.float64)
            with torch.no_grad():
                for t in list(mod.parameters()) + list(mod.buffers()):
                    if t.is_floating_point():
                        t.copy_(_perturbed(t, dtype, u, g))
            moved = copy.copy(c)
            moved.args = map_tensors(c.args, lambda t: _perturbed(t, dtype, u, g))
            moved.kwargs = map_tensors(c.kwargs, lambda t: _perturbed(t, dtype, u, g))
            d = diff_lists(_replay(mod, moved, "cpu", torch.float64), c.outputs)
            if d.nonfinite_mismatch or d.shape_mismatch:
                return None  # an amplification that cannot be put in numbers proves nothing
            rel, loc = max(rel, d.rel_err), max(loc, d.local_err)
    except Exception:
        return None
    if not (rel > 0.0 and rel < float("inf")):
        return None
    if iso.rel_err > ILL_FACTOR * rel:
        return None
    if iso.local_status(thr) != OK and iso.local_err > ILL_FACTOR * loc:
        return None  # one slice is off by more than the conditioning explains
    return {"unit_roundoff": u, "perturbed_rel_err": rel, "perturbed_local_err": loc,
            "amplification": rel / u, "own_rel_err": iso.rel_err, "factor": ILL_FACTOR,
            "seeds": ILL_SEEDS}


def _decisions(out: torch.Tensor, ref: torch.Tensor, threshold: float) -> Tuple[int, int, int]:
    """(decisions, flips, near tie flips) for [N, C] logits; (0, 0, 0) otherwise."""
    if out.ndim != 2 or out.shape[1] < 2 or out.shape != ref.shape:
        return 0, 0, 0
    if not (out.is_floating_point() and ref.is_floating_point()):
        return 0, 0, 0
    r = ref.double()
    a = out.cpu().double()
    flipped = r.argmax(dim=1) != a.argmax(dim=1)
    top2 = r.topk(2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    scale = r.abs().amax(dim=1).clamp_min(1e-12)
    # A tie is a margin smaller than what correct math in this precision can move.
    near_tie = margin <= 2.0 * threshold * scale
    return int(out.shape[0]), int(flipped.sum()), int((flipped & near_tie).sum())


# ----------------------------------------------------------------------------- main entry


def _tensor_core_codes(res, sim: str, sim_notes: set) -> None:
    """TS1094 to TS1097 for a tensor core profile (docs/TENSOR_CORE_MODELS.md). Tensor core notes
    are taken out of ``sim_notes`` so they are not repeated under TS525."""
    from .devsim import get_profile
    from .devsim.tensorcore import NOTE_FORMAT, NOTE_OP

    p = get_profile(sim)
    if not p.mma:
        return
    if not p.validated:
        res.add("TS1094", f"{p.name}: no device of this generation was measured by Truestar; the "
                          "unit model is exactly as good as the published description it follows")
    res.add("TS1097", f"{p.name}: matmuls chain the unit's groups in K order from zero; a library "
                      "may split K, pick another instruction shape or promote the accumulator, so "
                      "the device can differ even where the unit model is exact")
    for code, prefix in (("TS1095", NOTE_FORMAT), ("TS1096", NOTE_OP)):
        hits = sorted(n for n in sim_notes if n.startswith(prefix + ":"))
        if hits:
            res.add(code, "; ".join(h[len(prefix) + 2:] for h in hits))
            res.notes.extend(hits)
            sim_notes.difference_update(hits)


def _hexagon_codes(res, sim_notes: set) -> None:
    """TS1140 and TS1141 for sim:hexagon (docs/DEVICES.md section 7), taken out of ``sim_notes`` so
    they are not repeated under TS525."""
    from .devsim.mode import NOTE_FITTED, NOTE_UNMEASURED

    for code in (NOTE_FITTED, NOTE_UNMEASURED):
        hits = sorted(n for n in sim_notes if n.startswith(code + ":"))
        if hits:
            res.add(code, "; ".join(h[len(code) + 2:] for h in hits))
            res.notes.extend(hits)
            sim_notes.difference_update(hits)


def check(
    model: nn.Module,
    inputs: Union[torch.Tensor, Sequence[Any]],
    kwargs: Optional[Dict[str, Any]] = None,
    backends: Optional[List[str]] = None,
    repro_dir: Optional[str] = None,
    model_name: Optional[str] = None,
    drill_ops: bool = True,
    stack_options: Optional[Dict[str, Dict[str, Any]]] = None,
    train: bool = False,
    seed: int = 0,
) -> CheckReport:
    """Compare a model's results on every backend against a float64 CPU reference.

    Args:
        model: any nn.Module. It is copied, never modified, and run in eval mode, or in training
            mode with ``train=True`` (truestar.trainmode): batch norm uses batch statistics and its
            running statistic update is compared like an output, dropout masks are keyed by
            ``seed`` and module so every backend draws the same ones.
        inputs: a tensor or a sequence of positional arguments.
        kwargs: optional keyword arguments for forward.
        backends: names like ["cpu", "cuda"]; default is every backend available here.
        repro_dir: where to write a standalone repro for each divergent backend.
        drill_ops: trace the blamed module at the ATen op level to name the op at fault.
        stack_options: per stack backend name, options for its runner (test and study hooks such
            as an injected fault; see truestar.stacks). Never needed for normal use.
        model_name: the name shown in the report; default None, the model's class name.
        train: False (default) checks eval mode; True checks training mode as described under ``model``.
            Refused on compiler and runtime (stack) backends.
        seed: the dropout key seed in training mode, default 0.
    Returns:
        A ``CheckReport``: ``results`` (one ``BackendResult`` per checked backend, each with
        ``status`` "ok", "suspect" or "divergent", the per module ``layers``, ``first_divergent``,
        ``output`` error, ``codes`` and ``issues``), ``skipped`` (backend, reason) pairs,
        ``reference`` ("CPU float64", or the model dtype when float64 could not run), ``status``
        (the worst backend status), ``codes``, and ``to_text()``, ``to_json()`` and ``as_dict()``.
        A model that fails on a backend gives a divergent result with TS002, not an exception.
    Raises:
        TS001 (BackendUnavailable): when a backend named in ``backends`` is not available here, or
            when ``train=True`` is asked of a compiler or runtime backend.
        TS005 (ReferenceFailed): when the model cannot run on the CPU at all, so there is no reference.
    Example:
        import torch
        import truestar

        class MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(16, 32)
                self.act = torch.nn.GELU()
                self.fc2 = torch.nn.Linear(32, 5)

            def forward(self, x):
                return self.fc2(self.act(self.fc1(x)))

        torch.manual_seed(0)
        report = truestar.check(MLP(), torch.randn(8, 16), backends=["cpu"])
        cpu = report.results[0]
        assert report.reference == "CPU float64"
        assert cpu.backend.name == "cpu" and cpu.status == "ok", report.to_text()
        assert report.status == "ok" and "TS010" not in report.codes
        assert isinstance(report.to_json(), str)
    """
    args = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    kwargs = dict(kwargs or {})
    name = model_name or type(model).__name__
    dtype = _model_dtype(model)
    chosen, skipped = resolve_backends(backends, allow_sim=True, allow_stacks=True)
    if train and any(b.kind in _STACK_KINDS for b in chosen):
        from .backends import BackendUnavailable

        stacks = [b.name for b in chosen if b.kind in _STACK_KINDS]
        raise BackendUnavailable(
            "training mode is not supported on compiler and runtime backends ("
            + ", ".join(stacks) + "): they compile the model in eval mode", stacks)
    notes: List[str] = []
    issues: List[Issue] = []

    from .trainmode import TrainMode, prepare

    base = prepare(model, train)
    tm = TrainMode(seed) if train else None
    with tm if tm is not None else contextlib.nullcontext():
        return _check(base, args, kwargs, name, dtype, chosen, skipped, notes, issues, repro_dir,
                      drill_ops, tm, stack_options)


def _check(base, args, kwargs, name, dtype, chosen, skipped, notes, issues, repro_dir, drill_ops, tm,
           stack_options=None):
    if tm is not None:
        notes.append("training mode: batch statistics, running statistic updates compared as outputs, keyed "
                     "dropout masks (the same on every backend).")
        tm.recording = True
    # 1. Reference run in float64 on CPU.
    reference = "CPU float64"
    ref_dtype = torch.float64
    from .keep64 import KeepFloat64

    keep = KeepFloat64(dtype)
    keep_failed = ""
    try:
        def ref_run(ctx):
            ref_model = copy.deepcopy(base).to(torch.float64)
            if tm is not None:
                tm.attach(ref_model)
            return _run(ref_model, _cast_inputs(args, "cpu", torch.float64),
                        _cast_inputs(kwargs, "cpu", torch.float64), keep_inputs=True,
                        count_ops=True, ctx=ctx)

        if _keep64_enabled():
            try:
                ref_out, ref_calls, op_counting = ref_run(keep)
            except Exception as exc:  # never lose the float64 reference to the mode itself
                keep_failed = f"{type(exc).__name__}: {exc}"
                keep = KeepFloat64(dtype)
                ref_out, ref_calls, op_counting = ref_run(None)
        else:
            ref_out, ref_calls, op_counting = ref_run(None)
        if keep_failed:
            issues.append(Issue("TS018", "keeping the model's casts in float64 failed ("
                                + keep_failed[:200] + "); the float64 reference was rerun without "
                                "keeping them, so it is float32 math after those casts"))
        elif keep.kept or keep.narrowed:
            kept = ", ".join(f"{k} x{v}" for k, v in sorted(keep.kept.items()))
            msg = (f"the model's own casts would narrow the float64 reference ({kept}); the "
                   "reference kept those values in float64" if kept else "")
            if keep.narrowed:
                nar = ", ".join(f"{k} x{v}" for k, v in sorted(keep.narrowed.items()))
                msg += ("; " if msg else "") + (
                    f"the model's code needs a narrower dtype at {nar} (in place ops, out= buffers, "
                    "views of the bits): the reference is that dtype at those values")
            issues.append(Issue("TS018", msg))
    except Exception as exc:  # some ops have no float64 kernel
        reference = f"CPU {str(dtype).replace('torch.', '')}"
        ref_dtype = dtype
        issues.append(Issue(
            "TS003",
            "float64 reference failed, so the reference is the CPU run in the model's dtype; "
            f"CPU bugs cannot be detected in this mode. Reason: {type(exc).__name__}: {exc}"
        ))
        ref_model = copy.deepcopy(base)
        if tm is not None:
            tm.attach(ref_model)
        try:
            ref_out, ref_calls, op_counting = _run(
                ref_model, _cast_inputs(args, "cpu", dtype), _cast_inputs(kwargs, "cpu", dtype),
                keep_inputs=True, count_ops=True)
        except Exception as exc2:
            raise ReferenceFailed(
                f"the model failed on CPU, so there is no reference: {type(exc2).__name__}: {exc2}"
            ) from exc2
    if tm is not None:
        tm.recording = False
    if not op_counting:
        notes.append("op counting unavailable: every parent module is replayed (slower).")
    ref_flat = [t.detach().cpu() for t in flatten_tensors(ref_out)]

    # 2. Noise floor: isolated replay on CPU in the model dtype, computed when first asked for
    # (a stack backend whose whole model engine matches never needs it).
    noise = NoiseFloor(base, ref_calls, op_counting, dtype, enabled=reference == "CPU float64")

    results: List[BackendResult] = []
    for b in chosen:
        notes_b = [n for n in b.notes if dtype == torch.float32 or not n.startswith("TF32")]
        res = BackendResult(backend=b, notes=notes_b)
        from .precision_probe import manifest

        res.precision = manifest(b.device, dtype) if b.kind == "torch" else None  # stacks and WebGPU are not eager PyTorch
        try:
            if b.kind == "webgpu":
                from .webgpu.onnx_check import check_backend as webgpu_check

                webgpu_check(res, base, args, kwargs, dtype, ref_calls, ref_flat, noise,
                             op_counting, repro_dir, name, drill_ops)
            elif b.kind == "winml":  # a Windows ML execution provider (truestar.winml)
                from .winml import check_backend as winml_check

                winml_check(res, base, args, kwargs, dtype, ref_calls, ref_flat, noise,
                            op_counting, repro_dir, name, drill_ops)
            elif b.kind == "webnn":  # WebNN in a headless browser (truestar.webnn)
                from .webnn import check_backend as webnn_check

                webnn_check(res, base, args, kwargs, dtype, ref_calls, ref_flat, noise,
                            op_counting, repro_dir, name, drill_ops)
            elif b.kind in _STACK_KINDS:  # a compiler or runtime stack (truestar.stacks)
                from .stackcheck import check_stack

                check_stack(res, base, args, kwargs, dtype, ref_calls, ref_flat, noise,
                            op_counting, repro_dir, name, ref_dtype if drill_ops else None,
                            stack_options.get(b.name) if stack_options else None)
            else:
                noise_b = noise
                if b.sim and reference == "CPU float64":
                    # A simulated backend is calibrated on correct arithmetic in its own precision
                    # (truestar.devsim.Profile.ideal), so only what the device does beyond correct
                    # low precision math is blamed.
                    noise_b = _calibrate(base, ref_calls, op_counting, dtype, b.calibration_context)
                _check_backend(res, base, args, kwargs, dtype, ref_calls, ref_flat, noise_b,
                               op_counting, repro_dir, name, ref_dtype if drill_ops else None)
        except Exception as exc:
            res.status = DIVERGENT
            res.error = f"{type(exc).__name__}: {exc}"
            res.add("TS002", f"the model failed to run on {b.name}: {res.error}")
            res.notes.append("The model failed to run on this backend:\n" + traceback.format_exc(limit=3))
        results.append(res)
    if any(b.kind == "webgpu" for b in chosen):
        from .webgpu import close_workers

        close_workers()  # each worker holds a Dawn device; never keep them past the check
    if any(b.kind == "winml" for b in chosen):
        from .winml import close_workers as close_winml

        close_winml()
    if any(b.kind == "webnn" for b in chosen):
        from .webnn import close_browsers

        close_browsers()

    return CheckReport(name, dtype, reference, results, skipped, notes, issues)


def _calibrate(base: nn.Module, ref_calls, op_counting: bool, dtype: torch.dtype,
               make_ctx) -> Dict[str, float]:
    """Each replayed module's own error on the CPU in the model dtype (``make_ctx`` None), or under
    a simulated backend's ideal profile (``make_ctx`` returns its context)."""
    noise: Dict[str, float] = {}
    cpu_model = copy.deepcopy(base)
    for c in ref_calls:
        if not _needs_replay(c, op_counting):
            continue
        try:
            outs = _replay(_module_by_name(cpu_model, c.name), c, "cpu", dtype,
                           make_ctx() if make_ctx else None)
            noise[c.key] = diff_lists(outs, c.outputs).rel_err
        except Exception:
            noise[c.key] = float("nan")
    return noise


def _lean(outs, refs, thr: float) -> Optional[Dict[str, Any]]:
    """The lean test of a module's replayed outputs against the reference outputs: the result of
    the output that came closest to firing, as a dict, or None when nothing could be tested. The
    effect floor is BIAS_FRACTION of the module's threshold; the denominator floor is the rms, as
    in the local measure (compare._local). Modules are black boxes: every set of dims with at least
    MIN_GROUPS_BLACKBOX groups is a grouping."""
    from . import bias as B

    best = None
    if len(outs) != len(refs):
        return None
    for i, (o, r) in enumerate(zip(outs, refs)):
        if not (o.is_floating_point() and r.is_floating_point()) or o.shape != r.shape or o.numel() < 2:
            continue
        lr = B.lean_test(f"output {i}", o, r, thr * B.BIAS_FRACTION, 1.0)
        if best is None or (lr.biased, lr.margin()) > (best.biased, best.margin()):
            best = lr
    return None if best is None else best.as_dict()


def _bound_only(l: "LayerResult") -> bool:
    """True when the module passed the fixed floors and only the derived bound flagged it (TS017)."""
    return l.status == SUSPECT and l.bound is not None and not l.bound["ok"]


def _derived_bound(base: nn.Module, c: Call, outs, dtype: torch.dtype, b, tf32: bool,
                   res: "BackendResult") -> Optional[Dict[str, Any]]:
    """The derived bound verdict (truestar.checkbound) of a replayed module, or None when it cannot
    be judged (an op without an error model, or the derivation failed: noted, never a finding)."""
    from . import checkbound

    mod = _module_by_name(base, c.name)
    if not checkbound.judged_on(mod, torch.device(b.device).type):
        return None
    try:
        return checkbound.judge(_module_by_name(base, c.name), _cast_inputs(c.args, "cpu", dtype),
                                _cast_inputs(c.kwargs, "cpu", dtype), outs, dtype,
                                torch.device(b.device).type, tf32)
    except Exception as exc:  # the extra test must never break a check
        res.notes.append(f"derived bound skipped on {c.key}: {type(exc).__name__}: {exc}")
        return None


def _report_lifted(res: "BackendResult", tdt: torch.dtype) -> None:
    """TS016: modules whose own error is over DIVERGENT_CAP and over twice their noise floor, not
    DIVERGENT only because that measured noise floor lifted the threshold (compare.lifted_by_noise).
    The status stays: a correct run of the module in this precision is within 10x of it."""
    from .compare import lifted_by_noise

    hit = [l for l in res.layers if l.replayed and l.isolated is not None
           and l.status != DIVERGENT and lifted_by_noise(l.isolated.rel_err, l.threshold, tdt)]
    if not hit:
        return
    parts = [f"module {l.key} ({l.type_name}) own error {l.isolated.rel_err:.1e} vs threshold "
             f"{l.threshold:.1e} (noise floor {l.threshold / 10:.1e})" for l in hit[:5]]
    more = f"; {len(hit) - 5} more" if len(hit) > 5 else ""
    tag = str(tdt).replace("torch.", "")
    res.add("TS016", "threshold lifted by the noise floor: " + "; ".join(parts) + more
            + f". Over {DIVERGENT_CAP:g} relative error is divergent in any precision, but a "
            f"correct {tag} run of these modules is already far off float64, so the check can "
            "only say the backend is within 10x of it: compute them in a wider dtype to judge.")


def _report_lean(res: BackendResult, ref_by_key) -> None:
    """TS961 for every replayed module whose own errors lean and none of whose children's do (a
    parent inherits its children's lean)."""
    by_key = {l.key: l for l in res.layers}

    def leans(l):
        return l is not None and l.bias is not None and l.bias.get("biased")

    own = [l for l in res.layers if leans(l)
           and not any(leans(by_key.get(k)) for k in ref_by_key[l.key].children)]
    if not own:
        return
    res.status = worst(res.status, SUSPECT)
    parts = []
    for l in own[:5]:
        fired = [x for x in l.bias["leans"] if x["p"] < l.bias["alpha"] and abs(x["mean"]) > l.bias["floor"]]
        x = max(fired, key=lambda z: (z["direction"] == "outward", abs(z["mean"])))
        way = {("up", True): "toward plus infinity", ("up", False): "toward minus infinity",
               ("outward", True): "away from zero", ("outward", False): "toward zero"}[
            (x["direction"], x["mean"] > 0)]
        parts.append(f"{l.key} ({l.type_name}): own errors lean {way}, mean {x['mean']:.2e} per element "
                     f"(effect floor {l.bias['floor']:.1e}, threshold {l.threshold:.1e}), t {x['t']:.3g} over "
                     f"{x['groups']} groups, p {x['p']:.1e}")
    more = f"; {len(own) - 5} more" if len(own) > 5 else ""
    res.add("TS961", "errors within the size threshold but leaning one way: " + "; ".join(parts) + more)


def _check_backend(res: BackendResult, base: nn.Module, args, kwargs, dtype, ref_calls, ref_flat,
                   noise, op_counting, repro_dir, model_name, ref_dtype=None) -> None:
    from .trainmode import active

    b = res.backend
    dev_model = copy.deepcopy(base).to(b.device)
    tm = active()
    if tm is not None:
        tm.attach(dev_model)
    is_cpu = b.name == "cpu"
    ref_by_key = {c.key: c for c in ref_calls}

    sim_notes: set = set()
    ctx = (lambda: b.context(sim_notes)) if b.sim else (lambda: None)
    tdt = b.floor_dtype(dtype)  # the dtype whose tolerance applies (a simulated float16 device)

    # Full run on the backend.
    out, calls, _ = _run(dev_model, _cast_inputs(args, b.device, dtype),
                         _cast_inputs(kwargs, b.device, dtype), keep_inputs=False, ctx=ctx())
    _sync(b.device)
    got_by_key = {c.key: c for c in calls}
    if [c.key for c in ref_calls] != [c.key for c in calls]:
        missing = [c.key for c in ref_calls if c.key not in got_by_key]
        extra = [c.key for c in calls if c.key not in ref_by_key]
        res.add(
            "TS004",
            "The modules that ran differ from the reference (data dependent control flow?). "
            f"Missing: {missing[:5]}; extra: {extra[:5]}."
        )
        res.status = worst(res.status, SUSPECT)

    # Isolated replay, children before parents (ref_calls is in completion order).
    from . import checkbound

    use_bound = (checkbound.enabled() and b.kind == "torch" and not b.sim and tm is None
                 and getattr(noise, "enabled", False))
    base_floor = DTYPE_FLOOR.get(tdt, 1e-4)
    bad_inside: Dict[str, bool] = {}
    results: Dict[str, LayerResult] = {}
    for c in ref_calls:
        n = None if is_cpu else noise.get(c.key)
        if n is not None and n > base_floor * DIVERGENT_FACTOR:
            n = None  # a noise floor this large means the CPU itself is off; do not hide it
        thr = threshold_for(tdt, _uses_tf32(b, c, op_counting), n)
        prop = diff_lists(got_by_key[c.key].outputs, c.outputs) if c.key in got_by_key else None
        # A child flagged only by the derived bound (TS017) passed the fixed floors: the parent is
        # still replayed, so a divergence in the parent's own code is named (review 03, H3).
        inner_bad = any((results[k].status != OK and not _bound_only(results[k]))
                        or bad_inside.get(k, False) for k in c.children if k in results)
        bad_inside[c.key] = inner_bad
        # A parent whose output diverges while everything inside it matched must be replayed even
        # if the reference saw no own ops (for example a branch that only runs on this device).
        unexplained = prop is not None and prop.status(thr) == DIVERGENT
        if inner_bad or not (_needs_replay(c, op_counting) or unexplained):
            results[c.key] = LayerResult(c.key, c.name, c.type_name, c.is_leaf, None, prop, thr, OK,
                                         replayed=False)
            continue
        iso, err, lean, ill, bnd = None, "", None, None, None
        try:
            outs = _replay(_module_by_name(dev_model, c.name), c, b.device, dtype, ctx())
            iso = diff_lists(outs, c.outputs)
            status = iso.status(thr)
            if not c.is_leaf and status == SUSPECT:
                status = OK  # parents compound their children's precision; flag only clear errors
            if status != DIVERGENT:
                lean = _lean(outs, c.outputs, thr)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            status = DIVERGENT
        if status != OK and not err:
            tf32 = _uses_tf32(b, c, op_counting)
            ill = _ill_conditioned(base, c, dtype, _unit_roundoff(tdt, tf32), iso, thr)
            if ill is not None:
                ill["arithmetic"] = _arith_name(tdt, tf32)
            if ill is not None:
                status = SUSPECT  # amplified rounding: a finding, but not a wrong backend
        elif status == OK and not err and use_bound and (
                c.is_leaf or (c.own_ops > 0 and not inner_bad
                              and all(results[k].status == OK for k in c.children if k in results))):
            # within the fixed floors: judge it by the derived bound of a correct kernel (TS017)
            bnd = _derived_bound(base, c, outs, dtype, b, _uses_tf32(b, c, op_counting), res)
            if bnd is not None and not bnd["ok"]:
                status = SUSPECT
        results[c.key] = LayerResult(c.key, c.name, c.type_name, c.is_leaf, iso, prop, thr, status,
                                     True, err, lean, ill, bnd)
        res.status = worst(res.status, status)

    res.layers = sorted(results.values(), key=lambda l: ref_by_key[l.key].start)
    over_bound = [l for l in res.layers if l.bound is not None and not l.bound["ok"]]
    if over_bound:
        parts = [checkbound.describe(l.key, l.type_name, l.bound, dtype) for l in over_bound[:5]]
        more = f"; {len(over_bound) - 5} more" if len(over_bound) > 5 else ""
        res.add("TS017", "within the fixed threshold but over the derived per element bound of a "
                "correct kernel (float64 math on the same rounded inputs, docs/TOLERANCE.md): "
                + "; ".join(parts) + more)
    _report_lean(res, ref_by_key)
    _report_lifted(res, tdt)
    bad = [l for l in res.layers if l.status != OK]
    divergent = [l for l in bad if l.status == DIVERGENT]
    res.first_divergent = divergent[0] if divergent else (bad[0] if bad else None)
    ill = [l for l in bad if l.ill_conditioned is not None]
    if ill:
        tag = str(dtype).replace("torch.", "")
        parts = []
        for l in ill[:5]:
            e = l.ill_conditioned
            parts.append(
                f"module {l.key} ({l.type_name}) own error {l.isolated.rel_err:.1e} vs threshold "
                f"{l.threshold:.1e}, but its exact float64 output already moves by "
                f"{e['perturbed_rel_err']:.1e} when its inputs and weights, rounded to {tag}, move "
                f"by one {e['arithmetic']} rounding (unit roundoff {e['unit_roundoff']:.1e}): an "
                f"amplification of {e['amplification']:.1e}, and the backend's error is within "
                f"{e['factor']:g}x of that")
        more = f"; {len(ill) - 5} more" if len(ill) > 5 else ""
        res.add("TS015", "ill conditioned, the backend is not shown to be wrong: " + "; ".join(parts)
                + more + f". No correct {tag} run can do much better: compute these modules in a "
                "wider dtype or rewrite the formula (for example avoid dividing by a value that "
                "cancels to near zero).")
    fd = res.first_divergent
    if fd is not None:
        own = fd.isolated.rel_err if fd.isolated is not None else float("nan")
        why = (fd.isolated.explain(fd.threshold) if fd.isolated is not None
               else f"error {own:.2e} vs threshold {fd.threshold:.1e}")
        others = len(bad) - 1
        by_bound = fd.bound is not None and not fd.bound["ok"]
        if fd.ill_conditioned is None and not by_bound:  # TS015 and TS017 are reported above
            res.add(
                "TS010" if fd.status == DIVERGENT else "TS011",
                f"module {fd.key} ({fd.type_name}) own {why}"
                + (f"; {others} more module(s) over threshold" if others else ""),
            )
        if fd.error:
            res.add("TS014", f"module {fd.key} raised when replayed on {b.name}: {fd.error}")
        ideal = noise.get(fd.key) if b.sim else None
        if ideal is not None and ideal == ideal and ideal > fd.threshold:
            tag = str(tdt).replace("torch.", "")
            res.notes.append(
                f"{fd.key} is over its threshold under correct {tag} arithmetic too (own error "
                f"{ideal:.1e} with {b.name}/ideal): the model does not survive {tag} on any "
                f"device, so this is not specific to {b.name}. Values outside the {tag} range "
                f"(smallest normal {torch.finfo(tdt).tiny:.1e}, largest {torch.finfo(tdt).max:.1e}) "
                "are the usual cause.")
        try:
            from .agent import module_source

            res.blame_source = module_source(base, fd.name)
        except Exception:  # source lookup is best effort and must never break a check
            res.blame_source = None

    # Final output and decisions.
    out_flat = [t.detach().cpu() for t in flatten_tensors(out)]
    res.output = diff_lists(out_flat, ref_flat)
    model_tf32 = b.tf32 and (not op_counting or any(c.tf32_ops > 0 for c in ref_calls))
    out_status = res.output.status(threshold_for(tdt, model_tf32, None))
    if out_status == DIVERGENT and bad and not divergent and all(l.ill_conditioned for l in bad):
        # Every module over threshold is ill conditioned and none is wrong: the output error is
        # that amplified rounding carried forward, reported as TS015 above.
        out_status = SUSPECT
        res.status = worst(res.status, SUSPECT)
    if out_status == DIVERGENT:
        res.status = worst(res.status, DIVERGENT)
        if res.first_divergent is None:
            res.add(
                "TS012",
                "The final output diverges but no module is to blame on its own: the cause is code "
                "outside any module, or work that only runs on this backend. Wrap that code in a "
                "module to locate it."
            )
    if out_flat and ref_flat:
        n, flips, ties = _decisions(out_flat[0], ref_flat[0], threshold_for(tdt, model_tf32, None))
        res.decisions, res.flips, res.tie_flips = n, flips, ties
        if flips - ties > 0:
            res.status = worst(res.status, SUSPECT)
            res.add("TS013", f"{flips - ties} of {n} predictions changed beyond near ties "
                             f"({ties} near ties)")

    # Op drilldown: only the blamed module, never the whole model.
    fd = res.first_divergent
    if ref_dtype is not None and fd is not None and fd.replayed and not fd.error:
        from .opdrill import drill

        c = ref_by_key[fd.key]
        try:
            ref_mod = copy.deepcopy(_module_by_name(base, c.name)).to(ref_dtype)
            tm_ctx = tm.replay(c.key, c.name) if tm is not None else contextlib.nullcontext()
            with tm_ctx:
                op, op_notes = drill(ref_mod, _module_by_name(dev_model, c.name), c.key, c.args,
                                     c.kwargs, b.device, dtype, fd.threshold, is_cpu,
                                     ctx=ctx if b.sim else None,
                                     calibration=b.calibration_context if b.sim else None,
                                     tol_dtype=tdt)
            res.first_divergent_op = op
            res.notes.extend(op_notes)
        except Exception as exc:
            res.notes.append(f"op drilldown failed on {c.key}: {type(exc).__name__}: {exc}")

    if repro_dir and fd is not None and not fd.error and tm is not None:
        res.notes.append("No repro written in training mode: a standalone repro would draw PyTorch's own "
                         "dropout masks and change the module's statistics; rerun the check with train=False "
                         "to get one for an eval mode finding.")
    elif repro_dir and fd is not None and fd.bound is not None and not fd.bound["ok"]:
        res.notes.append(f"No repro written for {fd.key}: it is within the fixed threshold a repro "
                         "tests, and over the derived bound only (TS017); "
                         "truestar.assert_derived_close(module, inputs, out) reproduces that verdict.")
    elif repro_dir and fd is not None and not fd.error:
        from .repro import write_op_repro, write_repro

        c = ref_by_key[fd.key]
        try:
            res.repro_path = write_repro(
                repro_dir, model_name, b, c, _module_by_name(base, c.name), dtype, fd.threshold,
            )
        except Exception as exc:  # an unpicklable module must not hide the finding itself
            res.notes.append(f"No repro written: the module could not be saved "
                             f"({type(exc).__name__}: {exc}).")
        if res.first_divergent_op is not None:
            try:
                res.op_repro_path = write_op_repro(repro_dir, model_name, b, c,
                                                   res.first_divergent_op)
            except Exception as exc:
                res.notes.append(f"No op repro written ({type(exc).__name__}: {exc}).")
    if b.sim:
        res.add("TS520", f"{b.name} is a CPU simulation of the device's numerics; confirm a "
                         "finding on the device itself")
        _tensor_core_codes(res, b.sim, sim_notes)
        _hexagon_codes(res, sim_notes)
        if sim_notes:
            res.add("TS525", "; ".join(sorted(sim_notes)))
            res.notes.extend(sorted(sim_notes))
