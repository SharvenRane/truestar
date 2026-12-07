"""Per device runs and the fleet verdict for the GPU health audit (see the package docstring)."""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch

DEFAULT_CASES = ("pointwise_float32", "pointwise_float16", "softmax_float32", "softmax_float16",
                 "row_sum_16384_float32", "maxpool3x3_s2_float32", "linear_1024_float32",
                 "linear_1024_tf32", "linear_1024_float16", "linear_1024_bfloat16",
                 "attention_causal_d64_float16", "conv3x3_float16")
# cases the CPU backends run in same bits mode (no portable tensor cores, no round once attention)
CPU_CASES = ("pointwise_float32", "pointwise_float16", "softmax_float32", "softmax_float16",
             "row_sum_16384_float32", "maxpool3x3_s2_float32")
# coarse sanity bars on max |y - y64| / max |y64| per case dtype (a correct kernel is far inside:
# float32 about 1e-7, tf32 about 1e-3, half types about 1e-3); the bits checks are the real test
BARS = {"float32": 1e-5, "tf32": 1e-2, "float16": 2e-2, "bfloat16": 5e-2}


def device_options(device: str) -> Dict[str, Any]:
    """Kernel compile options of the same bits mode on ``device`` (CPU: no portable tensor cores).

    Args:
        device: device string; one starting with ``cpu`` gets no ``portable_tensor_cores``.

    Returns:
        keyword options for ``truestar.kernel.compile``.
    """
    opts = dict(deterministic=True, math="round_once", order_free=True)
    if not device.startswith("cpu"):
        opts["portable_tensor_cores"] = True
    return opts


def _sha(ts: Sequence[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _kind(name: str) -> str:
    for k in ("tf32", "bfloat16", "float16", "float32"):
        if k in name:
            return k
    return "float32"


def _truestar_version() -> str:
    import truestar
    return getattr(truestar, "__version__", "?")


def run_device(device: str = "cuda:0", cases: Optional[Sequence[str]] = None, repeats: int = 3,
               fault: Optional[Dict[str, Any]] = None, label: Optional[str] = None) -> Dict[str, Any]:
    """Run the audit cases on one device. Returns a JSON ready dict: environment, and per case the
    sha256 of each repeat, run to run equality, the error against float64 and the compile and run
    seconds. ``fault`` = {"case": name, "repeat": i} flips one bit of that repeat's output (to
    prove the audit names a faulty device). An exception in a case is recorded as that case's
    ``error``; a CUDA device below sm_80 is refused before any case runs.

    Args:
        device: ``cpu`` or a CUDA device string such as ``cuda:0``.
        cases: case names from ``kernel.rocm_cases``; default ``DEFAULT_CASES`` (GPU) or the CPU subset.
        repeats: runs per case.
        fault: optional ``{"case": name, "repeat": i}`` bit flip injection.
        label: device name written in the result; defaults to ``device``.
    """
    from ..fingerprint.models import portable_normal
    from ..kernel import compile as kcompile
    from ..kernel import reference
    from ..kernel.rocm_cases import cases as all_cases

    backend = "cpu" if device.startswith("cpu") else "cuda"
    if backend == "cuda":
        torch.cuda.set_device(torch.device(device))
        # same bits mode needs portable tensor cores: a GPU below sm_80 is refused once here (TS1331),
        # not reported as every case erroring (Kaggle T4 suite 2026-12-01)
        from ..kernel import tcexact
        tcexact.check_device(torch.device(device).index)
    want = list(cases) if cases is not None else list(CPU_CASES if backend == "cpu" else DEFAULT_CASES)
    table = {n: (k, shapes, kw) for n, k, shapes, kw in all_cases()}
    try:
        import triton
        tv = triton.__version__
    except Exception:  # no Triton (CPU only installs)
        tv = None
    out: Dict[str, Any] = {"device": label or device, "backend": backend, "torch": torch.__version__, "triton": tv,
                           "truestar": _truestar_version(),
                           "gpu": torch.cuda.get_device_name(torch.device(device)) if backend == "cuda" else None,
                           "repeats": repeats, "cases": {}}
    for name in want:
        k, shapes, kw = table[name]
        dts = {b.name: getattr(torch, b.dtype) for b in k.inputs}
        xs_cpu = {n: portable_normal(0, i, tuple(shapes[n])).to(dts[n]) for i, n in enumerate(sorted(shapes))}
        rec: Dict[str, Any] = {"inputs": _sha([xs_cpu[n] for n in sorted(xs_cpu)])}
        try:
            xs = {n: v.to(device) for n, v in xs_cpu.items()}
            t0 = time.perf_counter()
            fn = kcompile(k, backend, allow_tf32=kw.get("allow_tf32", False), tune=False, **device_options(device))
            shas, first = [], None
            for r in range(repeats):
                y = fn(**xs)
                y = y if isinstance(y, dict) else {k.outputs[0].name: y}
                ys = [y[o] for o in sorted(y)]
                if fault and fault.get("case") == name and fault.get("repeat") == r:
                    t = ys[0].clone()
                    t.view(-1).view(torch.uint8)[t.numel() * t.element_size() // 2] ^= 0x10
                    ys[0] = t
                if first is None:
                    first = ys
                shas.append(_sha(ys))
            rec["seconds"] = time.perf_counter() - t0
            ref = reference.run_reference_torch(k, {n: v.double() if v.is_floating_point() else v
                                                    for n, v in xs_cpu.items()}, torch.device("cpu"))
            err = 0.0
            nonfinite = 0
            for o, yv in zip(sorted(ref), first):
                w = ref[o].double()
                y64 = yv.cpu().double()      # to the host first: a device float64 copy fails on Metal (test_metal)
                # a NaN or inf where the reference is finite is an error of its own: max(0.0, nan)
                # is 0.0 in Python, so it must never go through max()
                nonfinite += int((~torch.isfinite(y64) & torch.isfinite(w)).sum())
                e = float((y64 - w).abs().max() / w.abs().max().clamp_min(1e-30))
                err = e if not (e <= err) else err
            rec.update(shas=shas, repeatable=len(set(shas)) == 1, err64=err, nonfinite=nonfinite,
                       bar=BARS[_kind(name)])
        except Exception as e:  # recorded per case: an error is a finding, not a crash of the audit
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        out["cases"][name] = rec
    return out


@dataclass
class Finding:
    """One problem found by :func:`combine`.

    Args:
        device: device label of the run.
        case: case name, or ``"*"`` for a version warning.
        kind: ``repeat``, ``peers``, ``disagree``, ``golden``, ``float64``, ``version`` or ``error``.
        detail: readable explanation.
    """

    device: str
    case: str
    kind: str
    detail: str


def combine(runs: Sequence[Dict[str, Any]], golden: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fleet verdict over per device runs (``run_device`` results, from any machines). Returns
    {"healthy": [...], "faulty": {device: [Finding...]}, "findings": [...], "warnings": [...], "compared": n}.

    Peers are compared only without a golden file: a strict majority of at least 3 devices names the
    others ``peers``; any split without one marks every device ``disagree``. Version differences
    from the golden run are warnings, not findings.

    Args:
        runs: :func:`run_device` results; device labels must be unique (ValueError otherwise).
        golden: a known good :func:`run_device` result to check every device against, or None.
    """
    findings: List[Finding] = []
    devs = [r["device"] for r in runs]
    dup = sorted({d for d in devs if devs.count(d) > 1})
    if dup:
        raise ValueError(f"[TS021] gpuaudit: device labels used twice: {dup} (give each run its own --label)")
    warnings: List[Finding] = []
    if golden is not None:
        for r in runs:
            for k in ("torch", "triton", "truestar"):
                g, v = golden.get(k), r.get(k)
                if k == "triton" and (golden.get("backend") == "cpu" or r.get("backend") == "cpu"):
                    continue  # a CPU golden (or a CPU run) has no Triton in play: keyed by device class
                if g is None or v is None or g == v:
                    continue
                # a version difference may change bits but is not itself a fault: the bit checks decide
                warnings.append(Finding(r["device"], "*", "version", f"{k} {v} differs from the golden run's {g}: "
                                                                     "if bits differ, check this first"))
    names = sorted({c for r in runs for c in r["cases"]})
    for name in names:
        have = [(r["device"], r["cases"][name]) for r in runs if name in r["cases"]]
        for d, c in have:
            if "error" in c:
                findings.append(Finding(d, name, "error", c["error"]))
                continue
            if not c["repeatable"]:
                findings.append(Finding(d, name, "repeat", f"{len(set(c['shas']))} different results in "
                                                           f"{len(c['shas'])} identical runs"))
            e = c["err64"]
            if c.get("nonfinite", 0) or not math.isfinite(e) or e > c["bar"]:
                findings.append(Finding(d, name, "float64", f"error {e:.3g} over the sanity bar {c['bar']:g}"
                                        + (f", {c['nonfinite']} non finite values where float64 is finite"
                                           if c.get("nonfinite") else "")))
        ok = [(d, c) for d, c in have if "error" not in c]
        inputs = {c["inputs"] for _, c in ok}
        if len(inputs) > 1:
            for d, _ in ok:
                findings.append(Finding(d, name, "error", "devices ran different inputs (other Truestar versions?)"))
            continue
        if golden is not None and name in golden.get("cases", {}) and "shas" in golden["cases"][name]:
            gc = golden["cases"][name]
            if gc.get("inputs") not in (None, next(iter(inputs), None)):
                for d, _ in ok:
                    findings.append(Finding(d, name, "error", "the golden run used other inputs: not comparable"))
                continue
            g = gc["shas"][0]
            for d, c in ok:
                bad = [i for i, s in enumerate(c["shas"]) if s != g]
                if bad:
                    findings.append(Finding(d, name, "golden", f"repeats {bad} differ from the known good bits"))
        elif len(ok) >= 2:
            votes = Counter(c["shas"][0] for _, c in ok)
            top, n = votes.most_common(1)[0]
            if len(votes) > 1 and n * 2 > len(ok) and len(ok) >= 3:
                for d, c in ok:
                    if c["shas"][0] != top:
                        findings.append(Finding(d, name, "peers", f"bits differ from {n} of {len(ok)} devices"))
            elif len(votes) > 1:
                # same bits mode has one answer: any split without a strict majority (two devices that
                # disagree, three different results, two against two) leaves every device suspect
                for d, c in ok:
                    findings.append(Finding(d, name, "disagree", f"{len(votes)} different results over {len(ok)} "
                                                                 "devices and no strict majority"))
    faulty: Dict[str, List[Finding]] = {}
    for f in findings:
        faulty.setdefault(f.device, []).append(f)
    return {"healthy": [d for d in devs if d not in faulty], "faulty": faulty, "findings": findings,
            "warnings": warnings, "compared": len(names)}


def text(verdict: Dict[str, Any]) -> str:
    """Readable verdict."""
    lines = [f"gpu audit: {len(verdict['healthy'])} healthy, {len(verdict['faulty'])} faulty, "
             f"{verdict['compared']} cases"]
    for d, fs in verdict["faulty"].items():
        lines.append(f"  FAULTY {d}:")
        lines += [f"    {f.case}: {f.kind}: {f.detail}" for f in fs]
    for d in verdict["healthy"]:
        lines.append(f"  healthy {d}")
    for w in verdict.get("warnings", []):
        lines.append(f"  warning {w.device}: {w.detail}")
    return "\n".join(lines)
