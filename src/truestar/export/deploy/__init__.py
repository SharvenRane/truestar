"""truestar export --to onnx|litert|coreml|executorch|c: the deployable file, written from Truestar's
verified IR and run in its own runtime before it is kept (for c: compiled by the C compiler here).

1. The model is imported and verified against PyTorch in float64 exactly as for .tstar (exporter.py).
2. Input independent nodes are folded (lower.prepare) and the target writer emits the file.
3. The file runs in its runtime (conform.runtimes: ONNX Runtime CPU, the LiteRT interpreter, the
   ExecuTorch runtime) on the example, more samples around it and, for a symbolic batch, a second
   batch size. Each output is judged against Truestar's float64 reference with the derived
   tolerance: the float32 threshold `truestar check` uses (relative L2, calibrated on a float32
   PyTorch run) and the per element bound of docs/TOLERANCE.md.
4. The file's own math is evaluated in float64 too (ONNX reference evaluator, Truestar's TFLite
   rules, the decoded Core ML program), so a wrong lowering is told apart from a runtime error.
5. What the runtime actually ran is reported: the kernels and their element types (ONNX Runtime
   profile), delegate partitions and the nodes left on builtin or portable kernels.
6. A file whose runtime result fails is not written (TS1414, TS1418) unless force=True (TS1415).
   Core ML runs only on Apple's framework, so its runtime check is pending (TS1413).

ONNX is written at opset 17, 23 or 27 (onnx_writer), every symbolic dim kept and each symbol
checked at a second size; native functions (``@truestar.native``) export without torch.export.
A LiteRT file can be run on a phone through Qualcomm AI Hub (device.py).

Codes TS1410 to TS1419 and TS1780 to TS1785, see docs/EXPORT.md ("Deploy targets").
"""

from __future__ import annotations

import collections
import datetime as _dt
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..exporter import DEFAULT_TOLERANCE, ExportError, _second_batch, export
from .lower import Lowered, LoweringError, prepare

TARGETS = {
    "onnx": {"ext": ".onnx", "runtime": "ort:cpu", "runtimes": ("ort:cpu", "ort:cuda", "ort:webgpu")},
    "litert": {"ext": ".tflite", "runtime": "tflite:interp",
               "runtimes": ("tflite:interp", "tflite:ref", "tflite:cpu", "tflite:gpu", "tflite:gpu-f32")},
    "coreml": {"ext": ".mlpackage", "runtime": None, "runtimes": ()},
    "executorch": {"ext": ".pte", "runtime": "pte:cpu", "runtimes": ("pte:cpu",)},
    "c": {"ext": ".c", "runtime": "c:cc", "runtimes": ("c:cc",)},
}
ALIASES = {"tflite": "litert", "pte": "executorch", "mlpackage": "coreml", "c99": "c"}
SYMBOLIC_TARGETS = ("onnx", "c")   # targets that keep every symbolic dim; the others fix them
EVIDENCE_SUFFIX = ".truestar.json"


class DeployError(ExportError):
    """Export to a deploy target refused; nothing was written. ``code`` is the TS code.

    Args:
        code: the TS code, kept as ``.code`` and put before the message.
        message: why the export was refused.
        report: the DeployResult of the failed runtime check, kept as ``.report``, or None.
    """

    def __init__(self, code: str, message: str, report: Optional["DeployResult"] = None):
        super().__init__(f"{code}: {message}")
        self.code, self.report = code, report


@dataclass
class DeployResult:
    """What ``export_to`` did: the target, the path and runtime, the verdict (verified, pending,
    failed), every check with its errors, the file's float64 conversion verdict, what the runtime
    ran, the codes with their messages and notes.

    Args:
        target: the deploy target: onnx, litert, coreml or executorch.
        path: the absolute path written, or None when nothing was written.
        runtime: the conform runtime the file ran in, or None (Core ML).
        status: "verified", "runtime_only" (no float64 evaluation of the file, TS1786), "pending" or "failed".
        written: True when the file was written.
        checks: one dict per sample run: name, shapes, per output errors, thresholds and pass.
        conversion: the verdict of the file's own math evaluated in float64, or None.
        used: what the runtime ran (kernels, element types, residency; for ONNX the opset and IR version).
        issues: (TS code, message) pairs.
        notes: readable notes.
        seconds: wall time of the export.
    """

    target: str
    path: Optional[str]
    runtime: Optional[str]
    status: str  # verified, runtime_only (no float64 evaluation of the file, TS1786), pending, failed
    written: bool
    checks: List[Dict[str, Any]] = field(default_factory=list)
    conversion: Optional[Dict[str, Any]] = None
    used: Dict[str, Any] = field(default_factory=dict)
    issues: List[Tuple[str, str]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def codes(self) -> List[str]:
        """The TS codes of the result, in order."""
        return [c for c, _ in self.issues]

    def as_dict(self) -> Dict[str, Any]:
        """The result as plain JSON values (the deploy part of the evidence file)."""
        return {"target": self.target, "path": self.path, "runtime": self.runtime, "status": self.status,
                "written": self.written, "checks": self.checks, "conversion": self.conversion, "used": self.used,
                "issues": [{"code": c, "message": m} for c, m in self.issues], "notes": self.notes,
                "seconds": round(self.seconds, 3)}

    def to_text(self) -> str:
        """The report: one line per check, the conversion verdict, what ran, codes and notes."""
        head = {"verified": "verified in its runtime", "pending": "runtime verification pending",
                "runtime_only": "checked in its runtime only (no float64 evaluation of the file, TS1786)",
                "failed": "FAILED its runtime check"}[self.status]
        lines = [f"{self.target}: {self.path or '(not written)'}: {head}"
                 + (f" ({self.runtime})" if self.runtime else "")]
        for c in self.checks:
            lines.append(f"  check {c['name']} {c['shapes']}: " + ", ".join(
                f"out{j} rel {o['rel_err']:.2e} (bar {o['threshold']:.0e}), {o['beyond_bound']} of {o['elements']} "
                f"beyond the derived bound" for j, o in enumerate(c["outputs"])) + (" PASS" if c["passed"] else " FAIL"))
        if self.conversion:
            cv = self.conversion
            if cv.get("error") is None:
                lines.append(f"  file in float64 vs Truestar float64: {cv.get('reason', 'not evaluated')}")
            else:
                lines.append(f"  file in float64 vs Truestar float64: rel {cv['error']:.2e} (bar {cv['bar']:.0e}) "
                             + ("PASS" if cv["passed"] else "FAIL"))
        u = self.used
        if u.get("kernels"):
            lines.append("  runtime ran: " + ", ".join(f"{k} x{v}" for k, v in sorted(u["kernels"].items())))
        if u.get("element_types"):
            lines.append("  element types seen by kernels: " + ", ".join(u["element_types"]))
        if u.get("residency"):
            r = u["residency"]
            lines.append(f"  residency ({r['method']}): {r['nodes']} nodes, "
                         + ("all on the requested device" if r["resident"] else
                            f"{len(r['off_target'])} off it: " + ", ".join(
                                f"{p['op']} ({p['where']})" for p in r["off_target"][:8])
                            + (" ..." if len(r["off_target"]) > 8 else "")))
        for c, m in self.issues:
            lines.append(f"  {c}: {m}")
        for nline in self.notes:
            lines.append(f"  note: {nline}")
        return "\n".join(lines)


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _rel(a, b):
    from ...compare import diff_tensors

    return diff_tensors(torch.from_numpy(np.asarray(a)), torch.from_numpy(np.asarray(b)))


def _f64(x: torch.Tensor) -> torch.Tensor:
    return x.double() if x.is_floating_point() else x


def _feeds(sample: Sequence[torch.Tensor], target: str, low: Lowered) -> List[np.ndarray]:
    as32 = set()
    if target == "litert":
        from .tflite_writer import int32_ids
        as32 = int32_ids(low)
    out = []
    for v, x in zip(low.inputs, sample):
        a = _np(x)
        if (target == "coreml" and a.dtype == np.int64) or v.name in as32:
            if a.size and int(np.abs(a).max()) >= 2 ** 31:
                raise DeployError("TS1419", f"input {v.name} holds {int(np.abs(a).max())}, beyond the int32 the "
                                            f"{target} file takes for it")
            a = a.astype(np.int32)
        out.append(a if a.flags.c_contiguous else a.copy(order="C"))   # ascontiguousarray makes 0-D 1-D
    return out


def _write(target: str, low: Lowered, example, recurrence: str = "loop"):
    if target == "onnx":
        from .onnx_writer import write
        return write(low)
    if target == "litert":
        from .tflite_writer import write
        return write(low, recurrence)
    if target == "coreml":
        from .coreml_writer import write
        return write(low)
    if target == "c":
        from .c_writer import write
        return write(low, low.meta.get("probe"))
    from .pte_writer import write
    return write(low, example)


class _PtePlan:
    """What conform's ExecuTorch residency reads, from the plan the writer kept."""

    def __init__(self, instructions):
        self._ins = list(instructions)

    def instructions(self):
        return self._ins

    def node_count(self):
        return len(self._ins)


def _artifact(target: str, data, low: Optional[Lowered] = None):
    from ...conform import artifact as A

    if target == "executorch" and low is not None and "instructions" in low.meta:
        return _PtePlan(low.meta["instructions"])

    cls = {"onnx": A.OnnxArtifact, "litert": A.TfliteArtifact, "executorch": A.PteArtifact}[target]
    return cls(f"<{target} export>", data)


def _ort_used(data: bytes, rt_name: str, feeds: List[np.ndarray], plain: List[np.ndarray]) -> Dict[str, Any]:
    """One profiled ONNX Runtime session: the kernels that ran (after ORT's graph fusions), their
    providers and element types, and whether profiling changed the outputs (observer guard)."""
    import onnxruntime as ort

    d = tempfile.mkdtemp(prefix="truestar_export_")
    try:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.enable_profiling = True
        so.profile_file_prefix = os.path.join(d, "p")
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if rt_name == "ort:cuda" else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(data, so, providers=prov)
        names = [i.name for i in sess.get_inputs()]
        outs = sess.run(None, dict(zip(names, feeds)))
        path = sess.end_profiling()
        with open(path, encoding="utf-8") as f:
            events = json.load(f)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    kernels: collections.Counter = collections.Counter()
    types = set()
    for e in events:
        if e.get("cat") != "Node" or not str(e.get("name", "")).endswith("_kernel_time"):
            continue
        a = e.get("args", {})
        kernels[f"{a.get('op_name', '?')}@{a.get('provider', '?').replace('ExecutionProvider', '')}"] += 1
        for io in a.get("input_type_shape", []) + a.get("output_type_shape", []):
            types.update(io.keys())
    same = all(np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True) for x, y in zip(outs, plain))
    return {"kernels": dict(kernels), "element_types": sorted(types), "observer_changed_outputs": not same}


def _tflite_used(session, resid) -> Dict[str, Any]:
    it = getattr(session, "interpreter", None)
    if it is None:
        return {}
    off = collections.Counter(p.op for p in resid.off_target)
    kernels: collections.Counter = collections.Counter()
    for d in it._get_ops_details():
        op = d.get("op_name", "?")
        if op == "DELEGATE":
            kernels["XNNPACK partition"] += 1
        elif off.get(op, 0) > 0:
            off[op] -= 1
            kernels[f"{op}@builtin"] += 1
        elif resid.method.startswith("XNNPACK"):
            kernels[f"{op}@XNNPACK"] += 1
        else:
            kernels[op] += 1
    types = sorted({str(np.dtype(d["dtype"])) for d in it.get_tensor_details() if "dtype" in d})
    return {"kernels": dict(kernels), "element_types": types}


def _pte_used(art) -> Dict[str, Any]:
    ins = art.instructions()
    k = collections.Counter(i["op"] if i["kind"] == "kernel" else f"delegate:{i['backend']}" for i in ins)
    return {"kernels": dict(k)}


def _coreml_run(data: Dict[str, bytes], feeds_all) -> Any:
    """Run the written .mlpackage in Core ML (macOS with coremltools): outputs per feed with the
    CPU_ONLY compute unit (float32, the verified run), plus each unit's planned devices per op and
    its error against the CPU run. A reason string when Core ML cannot run here."""
    import sys
    import tempfile
    if sys.platform != "darwin":
        from ...conform.artifact import COREML_REASON
        return COREML_REASON.split(";")[0]
    try:
        import coremltools as ct
    except Exception as exc:  # pragma: no cover - macOS without coremltools
        return f"coremltools is not installed ({type(exc).__name__})"
    d = tempfile.mkdtemp(prefix="truestar_coreml_")
    pkg = os.path.join(d, "model.mlpackage")
    for rel, body in data.items():
        f = os.path.join(pkg, rel)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "wb") as fh:
            fh.write(body)
    try:
        compiled = str(ct.utils.compile_model(pkg, os.path.join(d, "model.mlmodelc")))
        spec = ct.models.MLModel(pkg, skip_model_load=True).get_spec()
        ins = [i.name for i in spec.description.input]
        onames = [o.name for o in spec.description.output]
        used: Dict[str, Any] = {}
        base = None
        for unit in ("CPU_ONLY", "CPU_AND_GPU", "ALL"):
            m = ct.models.CompiledMLModel(compiled, compute_units=getattr(ct.ComputeUnit, unit))
            outs = []
            for f in feeds_all:
                r = m.predict({n: np.asarray(x) for n, x in zip(ins, f)})
                outs.append([np.asarray(r[n]) for n in onames])
            rec: Dict[str, Any] = {}
            if base is None:
                base = outs
            else:
                rec["max_abs_vs_cpu"] = max(float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))
                                           for oa, ob in zip(outs, base) for a, b in zip(oa, ob))
            try:
                rec["planned"] = _coreml_planned(compiled, getattr(ct.ComputeUnit, unit))
            except Exception as exc:  # the plan is informational
                rec["planned_error"] = f"{type(exc).__name__}: {exc}"[:200]
            used[unit] = rec
        return base, used
    except Exception as exc:
        return f"Core ML could not load or run the file ({type(exc).__name__}: {str(exc)[:300]})"


def _coreml_planned(compiled: str, unit) -> Dict[str, int]:
    from coremltools.models import compute_device as cd
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(compiled, unit)
    counts: Dict[str, int] = {}

    def walk(block):
        for op in block.operations:
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if u is not None and op.operator_name != "const":
                dv = u.preferred_compute_device
                k = ("NE" if isinstance(dv, cd.MLNeuralEngineComputeDevice) else
                     "GPU" if isinstance(dv, cd.MLGPUComputeDevice) else "CPU")
                counts[k] = counts.get(k, 0) + 1
            for b in getattr(op, "blocks", None) or []:
                walk(b)
    walk(plan.model_structure.program.functions["main"].block)
    return counts


_ORT_OPSET: Dict[str, int] = {}


def ort_max_opset() -> int:
    """The newest of the opsets Truestar writes (onnx_writer.OPSETS) that the installed
    onnxruntime loads: a one node file at each, tried from the newest down."""
    import onnxruntime as ort

    key = ort.__version__
    if key in _ORT_OPSET:
        return _ORT_OPSET[key]
    from onnx import TensorProto, helper

    from .onnx_writer import IR_FOR, OPSETS

    got = OPSETS[0]
    for o in sorted(OPSETS, reverse=True):
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
        m = helper.make_model(helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "p", [x], [y]),
                              opset_imports=[helper.make_opsetid("", o)], ir_version=IR_FOR[o])
        try:
            so = ort.SessionOptions()
            so.log_severity_level = 4
            ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
            got = o
            break
        except Exception:
            continue
    _ORT_OPSET[key] = got
    return got


def _onnx_plan(low: Lowered, opset: Optional[int], rt_name: str) -> Tuple[int, List[str]]:
    """(opset to write, notes). ``opset`` None: the opset that keeps the program's structure,
    lowered to what the installed onnx can write and the runtime can load (TS1780 says so)."""
    import onnx
    import onnxruntime

    from .onnx_writer import OPSETS, onnx_max_opset, wanted_opset

    cap_onnx = onnx_max_opset()
    cap_ort = ort_max_opset()
    if opset is not None:
        if opset not in OPSETS:
            raise DeployError("TS1419", f"ONNX opset {opset} is not one Truestar writes; choose from {OPSETS}")
        why = []
        if opset > cap_onnx:
            why.append(f"the installed onnx {onnx.__version__} knows opsets up to {cap_onnx}")
        if opset > cap_ort:
            why.append(f"the installed onnxruntime {onnxruntime.__version__} loads opsets up to {cap_ort}")
        if why:
            raise DeployError("TS1781", f"an opset {opset} file cannot be checked here: " + "; ".join(why)
                              + ". Nothing was written (install onnx >= 1.22 and onnxruntime >= 1.32 for opset 27, "
                              "or ask for a lower opset).")
        return opset, []
    want = wanted_opset(low)
    use = max(o for o in OPSETS if o <= min(want, cap_onnx, cap_ort))
    notes = []
    if use < want:
        notes.append(f"TS1780: the program's structure needs opset {want}; written at opset {use} with exact "
                     f"decompositions because the installed onnx {onnx.__version__} writes up to opset {cap_onnx} "
                     f"and onnxruntime {onnxruntime.__version__} loads {cap_ort} at most of the opsets Truestar "
                     f"writes ({', '.join(map(str, OPSETS))})")
    return use, notes


def _resize_symbols(prog, sample: Sequence[torch.Tensor], sizes: Dict[str, Optional[int]], second_batch: int,
                    gen: torch.Generator) -> Tuple[List[Tuple[str, Tuple[torch.Tensor, ...]]], List[str]]:
    """One extra sample per symbolic input dim: that symbol at a second size, everything else as
    in the example. Returns (label, inputs) pairs and the symbols that could not be checked."""
    from ..exporter import _resize_axis
    from ..native import _new_size, _symbol_axes

    axes = _symbol_axes(prog)
    extra, unchecked = [], []
    for sym in prog.symbols:
        if sym not in axes:
            unchecked.append(f"{sym} (only inside a dim expression of an input)")
            continue
        at = axes[sym]
        cur = int(sample[at[0][0]].shape[at[0][1]])
        lo, hi = prog.symbols[sym]
        new = second_batch if sym == "B" and sym not in sizes else _new_size(sym, cur, lo, hi, sizes.get(sym))
        if sym in sizes and sizes[sym] is None or new is None:
            unchecked.append(f"{sym} (no second size {'asked' if sym in sizes else 'in its range'})")
            continue
        xs = list(sample)
        for i, ax in at:
            x = xs[i]
            if x.is_floating_point() or x.dtype == torch.bool:
                xs[i] = _resize_axis(x, ax, new, gen)
            else:   # integer inputs (token ids, positions): cycle the example's values
                idx = torch.tensor([j % x.shape[ax] for j in range(new)])
                y = x.index_select(ax, idx)
                if bool((x == torch.arange(x.shape[ax]).reshape([-1 if d == ax else 1 for d in range(x.dim())])).all()):
                    y = torch.arange(new).reshape([-1 if d == ax else 1 for d in range(x.dim())]).expand(
                        [new if d == ax else s for d, s in enumerate(x.shape)]).to(x.dtype).contiguous()
                xs[i] = y
        extra.append(((f"batch{new}" if sym == "B" else f"{sym}{new}"), tuple(xs)))
    return extra, unchecked


def export_to(model: Any, args: Any, output: Optional[str] = None, *, to: str,
              runtime: Optional[str] = None, force: bool = False, static_batch: Optional[bool] = None,
              samples: int = 4, second_batch: int = 7,
              tolerance: float = DEFAULT_TOLERANCE, decompose: bool = False,
              name: Optional[str] = None, opset: Optional[int] = None,
              dynamic_dims: Optional[Dict[str, Dict[int, Any]]] = None, weights: Sequence[str] = (),
              sizes: Optional[Dict[str, Optional[int]]] = None, recurrence: str = "loop") -> DeployResult:
    """Write ``model`` as a deployable file for ``to`` and verify it in its runtime.

    Raises DeployError (with the TS code) and writes nothing when the model, the lowering or the
    runtime check fails. A written file gets an evidence file next to it (``.truestar.json``).

    Args:
        model: a PyTorch module (imported through torch.export) or a native function
            (``@truestar.native``, its own IR, no torch.export).
        args: the example inputs (a tensor or a tuple of tensors; for a native function its call).
        output: the file to write, with the target's extension; None writes nothing and puts the
            bytes in the result's ``.data``.
        to: the target: "onnx", "litert" (or "tflite"), "coreml" (or "mlpackage"), "executorch" (or "pte"),
            "c" (or "c99": one C99 file that runs with no Python, checked by the C compiler here).
        runtime: a conform runtime name of the target's format (default: ONNX Runtime CPU, the LiteRT
            interpreter, the ExecuTorch runtime).
        force: write the file even when its runtime result fails the check (TS1415).
        static_batch: freeze the batch (always for litert, coreml and executorch; ONNX keeps a
            symbolic batch by default).
        samples: the number of input samples checked, the example included.
        second_batch: the second batch size a symbolic batch is checked at.
        tolerance: the float64 verification tolerance of the import, as for ``truestar.export.export``.
        decompose: PyTorch modules: run torch's decompositions to core ATen ops before import.
        name: the program's name; None uses the native function's name or the module's class name.
        opset: ONNX only. None picks the opset that keeps the program's structure (17 plain, 23 with
            Attention, RMSNormalization and RotaryEmbedding, 27 with LinearAttention), lowered to what
            the installed onnx and onnxruntime can write and run (TS1780); a number insists on it
            (TS1781 when it cannot be checked here).
        dynamic_dims: ONNX and C, PyTorch modules: more symbolic dims, ``{"x": {1: "T"}}`` (as for
            ``truestar.export.export``). Every symbol of the file is checked at a second size.
        weights: native functions only: the names of its parameters stored in the file, as for
            ``truestar.export.export``.
        sizes: second sizes per symbol (``{"T": 9}``; None skips that symbol's check, TS1782).
        recurrence: LiteRT only. "loop" writes a linear attention recurrence as one WHILE over time
            (the file does not grow with T); "unroll" writes the T steps as plain ops (the ops a phone
            NPU delegate takes; the file grows with T). ONNX has the recurrence as one op
            (LinearAttention at opset 27, else Scan).

    Returns:
        The DeployResult.
    """
    t0 = time.perf_counter()
    to = ALIASES.get(to, to)
    if to not in TARGETS:
        raise DeployError("TS1419", f"unknown target {to!r}; targets: {', '.join(TARGETS)}")
    spec = TARGETS[to]
    rt_name = runtime or spec["runtime"]
    if runtime is not None and runtime not in spec["runtimes"]:
        raise DeployError("TS1419", f"runtime {runtime} does not run {to} files; choose from "
                                    f"{', '.join(spec['runtimes']) or 'none (Core ML runs only on Apple devices)'}")
    if output is not None and not output.lower().endswith(spec["ext"]):
        raise DeployError("TS1419", f"{to} files end in {spec['ext']}, got {output}")
    if output is not None:
        _check_replaceable(os.path.abspath(output))
    if opset is not None and to != "onnx":
        raise DeployError("TS1419", f"opset is an ONNX setting; {to} files have none")
    if recurrence not in ("loop", "unroll") or (recurrence != "loop" and to != "litert"):
        raise DeployError("TS1419", f"recurrence is a LiteRT setting, 'loop' or 'unroll'; got {recurrence!r} "
                                    f"for {to}")
    from ..native import is_native

    native = is_native(model)
    args = tuple(args) if isinstance(args, (tuple, list)) else (args,)
    if not native and (not args or not all(isinstance(a, torch.Tensor) for a in args)):
        raise DeployError("TS1419", "deploy targets take positional tensor inputs (nested or keyword "
                                    "inputs export to .tstar only)")
    if dynamic_dims and (native or to not in SYMBOLIC_TARGETS):
        raise DeployError("TS1419", "dynamic_dims names symbolic dims of a PyTorch module's inputs for ONNX and C; a "
                                    "native function's symbols come from its signature, other targets have static "
                                    "shapes")
    sizes = dict(sizes or {})
    notes: List[str] = []
    static_target = to not in SYMBOLIC_TARGETS
    if native:
        name = name or getattr(model, "name", None) or "native"
        try:
            res = export(model, args, None, weights=weights, sizes=sizes, tolerance=tolerance, name=name)
        except ExportError as e:
            raise DeployError("TS1411", f"the native function's Truestar program could not be verified in float64, "
                                        f"so no {to} file was written:\n{e}") from None
        args = tuple(res.inputs)
        dynamic = bool(res.program.symbols)
        if not args:
            raise DeployError("TS1419", "the native function has no input left once its weights are stored")
    else:
        name = name or type(model).__name__
        model = model.eval()
        dynamic = to in SYMBOLIC_TARGETS and not static_batch and all(a.dim() and a.shape[0] == args[0].shape[0] for a in args) \
            and args[0].shape[0] >= 2
        try:
            res = export(model, args, None, dynamic_batch=dynamic, dynamic_dims=dynamic_dims, tolerance=tolerance,
                         decompose=decompose, name=name)
        except ExportError as e:
            if not dynamic or static_batch is False:
                raise DeployError("TS1411", f"the model's Truestar program could not be verified against PyTorch, "
                                            f"so no {to} file was written:\n{e}") from None
            res = None
            first = str(e).splitlines()[0]
        if res is None:
            try:
                res = export(model, args, None, dynamic_batch=False, dynamic_dims=dynamic_dims, tolerance=tolerance,
                             decompose=decompose, name=name)
            except ExportError as e:
                raise DeployError("TS1411", f"the model's Truestar program could not be verified against PyTorch, "
                                            f"so no {to} file was written:\n{e}") from None
            dynamic = False
            notes.append(f"the batch is frozen at {args[0].shape[0]}: a symbolic batch was refused ({first})")
        dynamic = dynamic or bool(res.program.symbols)
    prog = res.program
    if prog.symbols and (static_target or static_batch):
        from ...ir import reference as _ref
        from ...ir.transform_util import specialize

        bound = {str(k): int(v) for k, v in _ref.bind_symbols(prog, list(args)).items()}
        prog = specialize(prog, **bound)
        dynamic = False
        notes.append("symbolic dims fixed at the example's sizes for this static shape target: "
                     + ", ".join(f"{k}={v}" for k, v in sorted(bound.items())))
    try:
        low = prepare(prog)
    except LoweringError as e:
        raise DeployError("TS1412", str(e)) from None
    if low.folded:
        notes.append(f"{low.folded} input independent node(s) folded to constants in float64")
    if to == "litert":
        from .tflite_writer import int32_ids
        ids32 = sorted(int32_ids(low) & {v.name for v in low.inputs})
        if ids32:
            notes.append("int64 index inputs taken as int32 by the file (feed int32): " + ", ".join(ids32))

    from ...conform.core import make_samples

    smp = [tuple(s) for s in make_samples(args, max(1, samples))]
    gen = torch.Generator().manual_seed(1)
    for k in range(1, len(smp)):  # integer inputs (token ids) get other values in the range the example uses
        smp[k] = tuple(x if x.is_floating_point() or x.dtype == torch.bool or x.numel() == 0 else
                       torch.randint(int(x.min()), int(x.max()) + 1, x.shape, generator=gen, dtype=x.dtype)
                       for x in smp[k])
    labels = ["example"] + [f"sample{k}" for k in range(1, len(smp))]
    if dynamic:
        if not native and not dynamic_dims and set(prog.symbols) <= {"B"}:
            extra = [(f"batch{second_batch}", tuple(_second_batch(list(args), second_batch)))]
            unchecked = []
        else:
            extra, unchecked = _resize_symbols(prog, args, sizes, second_batch, torch.Generator().manual_seed(2))
        for lab, s in extra:
            smp.append(s)
            labels.append(lab)
        if unchecked:
            notes.append("TS1782: symbolic dims not checked at a second size: " + ", ".join(unchecked))

    from ... import ir
    from ...compare import DTYPE_FLOOR, threshold_for
    from ...tolerance import derive

    from .pte_writer import IRModule

    ref64, noise, bounds = [], None, []
    m32 = None if native else model.float()
    irm = IRModule(low).eval()
    unsound = 0
    for s in smp:
        r = [_np(t) for t in ir.run(prog, *[_f64(x) for x in s])]
        ref64.append(r)
        with torch.no_grad():
            o32 = res.eager(list(s)) if native else m32(*s)
        o32 = [_np(t) for t in (o32 if isinstance(o32, (tuple, list)) else (o32,))]
        e = [_rel(a, b).rel_err for a, b in zip(o32, r)]
        noise = e if noise is None else [max(x, y) for x, y in zip(noise, e)]
        try:
            # derived on the IR as a module of plain ops (each with an error rule), then checked
            # against that module's own float32 run: a bound its own run breaks is not used
            tol = derive(irm, s, dtype=torch.float32, device="cpu", tf32=False, cache=False)
            bd = [_np(tol.bound(j)) for j in range(len(r))]
            with torch.no_grad():
                own = irm(*s)
            for j, (o, b) in enumerate(zip(own, bd)):
                if np.asarray(r[j]).dtype.kind == "f":
                    bad = int((np.abs(_np(o).astype(np.float64) - r[j]) > b).sum())
                    if bad:
                        unsound += bad
                        bd[j] = np.full(np.shape(b), np.inf)
            bounds.append(bd)
        except Exception as exc:  # derivation needs every op to have a rule
            bounds.append([np.full(np.shape(x), np.inf) for x in r])
            if len(bounds) == 1:
                notes.append(f"per element bounds not derived ({type(exc).__name__}: {str(exc)[:160]}); "
                             "relative L2 only")
    thr = [threshold_for(torch.float32, False, n) for n in noise]
    if unsound:
        notes.append(f"the derived per element bound failed on {unsound} element(s) of Truestar's own float32 "
                     "run of the program, so those outputs are judged by relative L2 only")

    def build(dec: Sequence[str]):
        try:
            if to == "onnx":
                from .onnx_writer import write as w_onnx
                return w_onnx(low, use_opset, decompose=dec)
            return _write(to, low, list(args), recurrence)
        except LoweringError as e:
            raise DeployError("TS1412", str(e)) from None

    use_opset = None
    if to == "c":   # the probe the file carries for ts_self_check: the example, its float64 outputs, the bars
        low.meta["probe"] = {"inputs": _feeds(smp[0], to, low), "ref64": ref64[0], "thr": thr, "bounds": bounds[0]}
    if to == "onnx":
        use_opset, plan_notes = _onnx_plan(low, opset, rt_name)
        notes.extend(plan_notes)
    data = build(())
    result = _verify(to, data, low, smp, labels, ref64, bounds, thr, noise, rt_name, notes)
    if to == "onnx" and opset is None and use_opset >= 23 and result.status == "failed":
        # the runtime's own kernels for the structure ops failed: the exact decomposition at the
        # same opset is the fallback, and the evidence keeps the first attempt's numbers
        first = result
        data2 = build(("attention", "rms", "rope", "linear_attention", "causal_conv"))
        second = _verify(to, data2, low, smp, labels, ref64, bounds, thr, noise, rt_name, list(notes))
        if second.status != "failed":
            worst = max((o["rel_err"] for c in first.checks for o in c["outputs"]), default=float("nan"))
            second.notes.append(
                f"TS1780: the opset {use_opset} structure ops failed in {rt_name} ("
                + ("; ".join(m for _, m in first.issues)[:300] or "no result")
                + f", worst rel {worst:.2e}); written with exact decompositions at opset {use_opset} instead")
            data, result = data2, second
    # the example's inputs and float64 outputs, for a check of the same file elsewhere (a device)
    result.example = {"inputs": _feeds(smp[0], to, low), "reference64": ref64[0],
                      "input_names": [v.name for v in low.inputs], "output_names": [v.name for v in low.outputs]}
    if to == "onnx":
        result.used["opset"] = use_opset
        from .onnx_writer import IR_FOR
        result.used["ir_version"] = IR_FOR[use_opset]
        result.used["structure_ops"] = _onnx_structure_ops(data)
    failed = result.status == "failed"
    result.seconds = time.perf_counter() - t0
    if failed and not force:
        code = "TS1418" if result.conversion.get("passed") is False else (
            "TS1781" if any(c == "TS1781" for c, _ in result.issues) else "TS1414")
        raise DeployError(code, f"{to} file refused, nothing was written (pass force=True / --force to write it "
                                f"anyway):\n{result.to_text()}", result)
    if failed:
        result.issues.append(("TS1415", "written with --force although it failed its check; the evidence says so"))
    if output is None:
        result.data = data
        return result

    path = os.path.abspath(output)
    evidence = {"verified": result.status == "verified", "status": result.status, "target": to,
                "program_hash": res.program_hash, "model": name, "truestar_evidence": res.evidence,
                "deploy": result.as_dict(),
                "created_utc": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()}
    _put(path, data)
    _put_bytes(path + EVIDENCE_SUFFIX, json.dumps(evidence, indent=2, default=str, sort_keys=True).encode("utf-8"))
    result.path, result.written = path, True
    if result.status == "verified":
        result.issues.insert(0, ("TS1410", f"{to} file written and verified in {rt_name}"))
    result.seconds = time.perf_counter() - t0
    return result


def _onnx_structure_ops(data: bytes) -> Dict[str, int]:
    import onnx

    m = onnx.load_from_string(data)
    keep = ("Attention", "RMSNormalization", "RotaryEmbedding", "LinearAttention", "CausalConvWithState", "Scan")
    c: Dict[str, int] = {}
    for n in m.graph.node:
        if n.op_type in keep:
            c[n.op_type] = c.get(n.op_type, 0) + 1
    return c


def _verify(to: str, data, low: Lowered, smp, labels, ref64, bounds, thr, noise, rt_name: str,
            notes: List[str]) -> DeployResult:
    """Run one written file: its own math in float64 (conversion verdict) and its runtime on every
    sample, each output judged against Truestar's float64 reference."""
    from ...compare import DTYPE_FLOOR

    result = DeployResult(to, None, rt_name, "pending", False, notes=list(notes))
    feeds_all = [_feeds(s, to, low) for s in smp]

    # the file's own math in float64 (conversion verdict)
    from ...conform.core import CONVERSION_BAR

    bar = max([CONVERSION_BAR] + [2.0 * n for n in noise])
    meaning = None
    reason = ""
    try:
        if to == "coreml":
            from .coreml_writer import MODEL_PATH, decode, evaluate64

            dec = decode(data[MODEL_PATH])
            meaning = [evaluate64(dec, f) for f in feeds_all]
        elif to == "executorch":
            reason = "ExecuTorch programs have no float64 evaluator; judged by the runtime check only"
        elif to == "c":
            from .c_writer import Build, CompilerMissing
            try:
                b64 = Build(data, float64=True)
            except CompilerMissing as exc:
                b64, reason = None, f"no C compiler here ({exc})"
            if b64 is not None:
                try:
                    meaning = [b64.run(f) for f in feeds_all]
                finally:
                    b64.close()
        else:
            art = _artifact(to, data)
            names = [n for n, _, _ in art.input_specs()] if to == "onnx" else [v.name for v in low.inputs]
            meaning = [art.meaning64(dict(zip(names, f)), art.output_names()) for f in feeds_all]
            if any(m is None for m in meaning):
                why = getattr(art, "meaning_error", "")
                meaning, reason = None, ("an op of the file has no float64 rule in the installed evaluator"
                                         + (f" ({why})" if why else ""))
    except Exception as exc:
        meaning, reason = None, f"float64 evaluation failed ({type(exc).__name__}: {exc})"
    if meaning is not None:
        err = max(_rel(meaning[k][j], ref64[k][j]).rel_err for k in range(len(smp)) for j in range(len(ref64[0])))
        result.conversion = {"error": err, "bar": bar, "passed": err <= bar}
        if err > bar:
            result.issues.append(("TS1418", f"the written file computes something else than the verified program: "
                                            f"float64 evaluation of the file differs by {err:.2e} (bar {bar:.0e})"))
    else:
        result.conversion = {"error": None, "bar": bar, "passed": None, "reason": reason}

    runtime_ok = None

    def _judge(outs):
        nonlocal runtime_ok
        runtime_ok = True
        low_prec = False
        for k, s in enumerate(smp):
            c = {"name": labels[k], "shapes": [list(x.shape) for x in s], "outputs": [], "passed": True}
            for j, ref in enumerate(ref64[k]):
                got = outs[k][j] if j < len(outs[k]) else None
                if got is None:
                    c["outputs"].append({"rel_err": float("inf"), "threshold": thr[j], "beyond_bound": -1,
                                         "elements": int(np.size(ref)), "note": "output missing"})
                    c["passed"] = False
                    continue
                d = _rel(got, ref)
                beyond = -1
                if not d.shape_mismatch and np.asarray(ref).dtype.kind == "f":
                    e = np.abs(np.asarray(got, np.float64) - ref)
                    beyond = int((np.nan_to_num(e, nan=np.inf) > bounds[k][j]).sum())
                ok = (not d.shape_mismatch and not d.nonfinite_mismatch and d.rel_err <= thr[j]
                      and beyond <= 0)
                if (not d.shape_mismatch and d.rel_err > thr[j]
                        and d.rel_err <= max(DTYPE_FLOOR[torch.float16], 10 * thr[j])):
                    low_prec = True
                c["outputs"].append({"rel_err": d.rel_err, "max_abs": d.max_abs, "threshold": thr[j],
                                     "beyond_bound": beyond, "elements": int(np.size(ref)), "note": d.note})
                c["passed"] = c["passed"] and ok
            result.checks.append(c)
            runtime_ok = runtime_ok and c["passed"]
        if not runtime_ok:
            result.issues.append(("TS1414", f"the file's outputs in {rt_name} are outside the derived float32 "
                                            "tolerance of Truestar's float64 reference"))
            if low_prec:
                result.issues.append(("TS1417", "the error is what a lower precision (float16) run shows: the "
                                                "runtime does not compute in float32"))
        kinds = result.used.get("kernels", {})
        fused = sorted(k for k in kinds if k.split("@")[0] in ("FusedConv", "FusedGemm", "FusedMatMul", "Gelu",
                                                                 "BiasGelu", "SkipLayerNormalization",
                                                                 "FastGelu", "QuickGelu"))
        if fused:
            result.issues.append(("TS1417", "the runtime replaced written ops with its own fused kernels: "
                                            + ", ".join(fused)))

    if to == "c":
        if _run_c(result, data, feeds_all, _judge) is False:
            runtime_ok = False
    elif to == "coreml":
        cm = _coreml_run(data, feeds_all)
        if isinstance(cm, str):
            result.runtime = None
            result.issues.append(("TS1413", "Core ML runtime verification pending: " + cm
                                  + ". The file was checked by decoding it and evaluating its program in float64."))
        else:
            outs, result.used["coreml"] = cm
            result.runtime = "coreml:cpu"
            _judge(outs)
    else:
        from ...conform import runtimes as R

        rt = R.make(rt_name)
        why = rt.unavailable()
        if why:
            result.issues.append(("TS1413", f"{rt_name} cannot run here ({why}); the file is written, its runtime "
                                            "verification is pending"))
        else:
            art = _artifact(to, data, low)
            sess = None
            try:
                sess = rt.open(data, art)
                outs = [sess.run(f) for f in feeds_all]
            except R.RuntimeUnavailable as exc:  # the device was missing only when the runtime looked
                if sess is not None:
                    sess.close()
                result.issues.append(("TS1413", f"{rt_name} cannot run here ({exc}); the file is written, its "
                                                "runtime verification is pending"))
                outs = None
            except Exception as exc:  # the runtime refused to load or run the file
                if sess is not None:
                    sess.close()
                result.issues.append(("TS1781" if to == "onnx" else "TS1414",
                                      f"{rt_name} could not load or run the file ({type(exc).__name__}: "
                                      f"{str(exc).splitlines()[0][:300] if str(exc) else ''})"))
                runtime_ok = False
                outs = None
            if outs is not None:
                try:
                    resid = rt.residency(art, sess)
                    if to == "onnx":
                        result.used.update(_ort_used(data, rt_name, feeds_all[0], outs[0]))
                        if result.used.get("observer_changed_outputs"):
                            result.notes.append("the profiled run gave different outputs than the plain run; "
                                                "the kernel list may not describe the plain run")
                    elif to == "litert":
                        result.used.update(_tflite_used(sess, resid))
                    else:
                        result.used.update(_pte_used(art))
                finally:
                    sess.close()
                result.used["residency"] = resid.as_dict()
                if resid.off_target:
                    result.issues.append(("TS1416", f"{len(resid.off_target)} node(s) did not run on the requested "
                                                    f"{resid.requested} path ({resid.method}): " + ", ".join(
                                                        sorted({p.op for p in resid.off_target}))))
                _judge(outs)

    failed = (runtime_ok is False) or (result.conversion.get("passed") is False)
    result.status = "failed" if failed else ("verified" if runtime_ok else "pending")
    if result.status == "verified" and meaning is None and to != "executorch":
        # the runtime agreeing with the float64 program is half the evidence: without the file's own
        # float64 meaning a conversion fault and a runtime fault cannot be told apart, so the file is
        # not called verified (ExecuTorch programs never have that evaluator; their verdict is the run)
        result.status = "runtime_only"
        result.issues.append(("TS1786", f"the {to} file's own math was not evaluated in float64 ({reason}); "
                                        "it is checked by its runtime run only, not verified"))
    return result


def _run_c(result: "DeployResult", data: bytes, feeds_all, judge) -> Optional[bool]:
    """Compile the C file with the C compiler here, run it on every sample and its stored probe.
    False when it does not compile, does not run or fails its self check; None when no compiler."""
    from .c_writer import FLAGS, Build, CompilerMissing, compiler_version, find_compiler

    try:
        cmd = find_compiler()
    except CompilerMissing as exc:
        result.issues.append(("TS1413", f"c:cc cannot run here ({exc}); the file is written, its runtime "
                                        "verification is pending"))
        return None
    t0 = time.perf_counter()
    try:
        b = Build(data, cmd=cmd)
    except Exception as exc:
        result.issues.append(("TS1414", f"c:cc could not compile the file ({str(exc)[:400]})"))
        result.checks.append({"name": "compile", "shapes": [], "outputs": [], "passed": False})
        return False
    try:
        result.used["compiler"] = compiler_version(cmd)
        result.used["flags"] = list(FLAGS)
        result.used["compile_seconds"] = round(time.perf_counter() - t0, 2)
        try:
            outs = [b.run(f) for f in feeds_all]
        except Exception as exc:
            result.issues.append(("TS1414", f"c:cc: {str(exc)[:400]}"))
            result.checks.append({"name": "run", "shapes": [], "outputs": [], "passed": False})
            return False
        rc, text = b.self_check()
        result.used["self_check"] = {"exit": rc, "report": text}
        judge(outs)
        if rc != 0:
            result.issues.append(("TS1414", "the file's stored probe failed its own self check here (model "
                                            f"--self-check exit {rc}): {text[-300:]}"))
            result.checks.append({"name": "self_check", "shapes": [], "outputs": [], "passed": False})
            return False
        return True
    finally:
        b.close()


def _put_bytes(path: str, blob: bytes) -> None:
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".ts-", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    with open(path, "rb") as f:
        if f.read() != blob:
            raise ExportError(f"internal error: {path} does not hold the bytes that were written", "TS2184")


def _check_replaceable(path: str) -> None:
    """Refuse (TS1419) to replace a directory Truestar did not write: an existing directory is
    replaced only when it is empty or carries the evidence file of an earlier export
    (``path + EVIDENCE_SUFFIX``). Before 0.4 any directory at the output path was deleted with
    everything in it (DUET-530)."""
    if os.path.isdir(path) and os.listdir(path) and not os.path.isfile(path + EVIDENCE_SUFFIX):
        raise DeployError("TS1419", f"{path} is a directory that an earlier Truestar export did not write "
                                    f"(no {os.path.basename(path)}{EVIDENCE_SUFFIX} beside it); it was left as "
                                    "it is. Remove it or choose another output path")


def _put(path: str, data) -> None:
    if isinstance(data, (bytes, bytearray)):
        _put_bytes(path, bytes(data))
        return
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".ts-", dir=parent)
    try:
        for rel, blob in data.items():
            p = os.path.join(tmp, *rel.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(blob)
        if os.path.isdir(path):
            _check_replaceable(path)
            shutil.rmtree(path)
        os.replace(tmp, path)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    for rel, blob in data.items():
        with open(os.path.join(path, *rel.split("/")), "rb") as f:
            if f.read() != blob:
                raise ExportError(f"internal error: {path}/{rel} does not hold the bytes that were written", "TS2184")


__all__ = ["export_to", "DeployError", "DeployResult", "TARGETS", "LoweringError"]
