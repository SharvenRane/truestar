"""Run the sentinel cases through the installed libraries and judge them against float64."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from .cases import CASES, Case, DTYPES, select

PASS, FAIL, ERROR = "pass", "fail", "error"
SEED = 20261208


def libraries(device: str = "cpu") -> Dict[str, Any]:
    """The library versions a finding names: torch, its CUDA or ROCm runtime, cuDNN or MIOpen, the
    device name, the CPU math libraries, and the installed JAX and jaxlib (read from metadata)."""
    from ..toolchain import versions

    v = versions()
    out: Dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "cudnn": None,
        "device_name": None,
        "mkl": bool(torch.backends.mkl.is_available()),
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
        "jax": v.get("jax"),
        "jaxlib": v.get("jaxlib"),
        "jax_plugins": v.get("jax_plugins"),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }
    with contextlib.suppress(Exception):
        out["cudnn"] = torch.backends.cudnn.version()
    if device.startswith("cuda") and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            out["device_name"] = torch.cuda.get_device_name(torch.device(device))
        with contextlib.suppress(Exception):
            out["driver"] = torch.cuda.driver_version() if hasattr(torch.cuda, "driver_version") else None
    return out


def user_flags() -> Dict[str, Any]:
    """The precision switches the user's process has set (the sentinel probes with its own)."""
    out: Dict[str, Any] = {"float32_matmul_precision": torch.get_float32_matmul_precision()}
    with contextlib.suppress(Exception):
        m = torch.backends.cuda.matmul
        out["cuda_matmul_allow_tf32"] = bool(m.allow_tf32)
        out["cuda_fp16_reduced_precision_reduction"] = bool(m.allow_fp16_reduced_precision_reduction)
        out["cuda_bf16_reduced_precision_reduction"] = bool(m.allow_bf16_reduced_precision_reduction)
    with contextlib.suppress(Exception):
        out["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    return out


@contextlib.contextmanager
def strict_flags(tf32: bool):
    """Run with float32 accumulation the library promises: TF32 only when the case asks for it, no
    reduced precision reductions. Every flag is put back afterwards."""
    saved: List[Callable[[], None]] = []

    def setattr_saved(obj, name, value):
        if not hasattr(obj, name):
            return
        old = getattr(obj, name)
        saved.append(lambda: setattr(obj, name, old))
        with contextlib.suppress(Exception):
            setattr(obj, name, value)

    old_prec = torch.get_float32_matmul_precision()
    saved.append(lambda: torch.set_float32_matmul_precision(old_prec))
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    m = torch.backends.cuda.matmul
    setattr_saved(m, "allow_tf32", tf32)
    setattr_saved(m, "allow_fp16_reduced_precision_reduction", False)
    setattr_saved(m, "allow_bf16_reduced_precision_reduction", False)
    setattr_saved(torch.backends.cudnn, "allow_tf32", tf32)
    try:
        yield
    finally:
        for undo in reversed(saved):
            with contextlib.suppress(Exception):
                undo()


def subnormal_floor(dt: torch.dtype) -> float:
    """The absolute error a correct result may show near zero: float32 kernels may flush subnormal
    results to zero (the smallest normal), 16 bit results round to the subnormal grid (one spacing)."""
    fi = torch.finfo(dt)
    return float(fi.tiny) if dt == torch.float32 else float(fi.tiny * fi.eps)


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def run_case(case: Case, device: str = "cpu", seed: int = SEED) -> Dict[str, Any]:
    """One case: its inputs, the library result, float64 reference, the worst ratio of error to bound."""
    dt = DTYPES[case.dtype]
    g = torch.Generator().manual_seed(seed + sum(map(ord, case.name)))
    inputs = case.build(g)
    rec: Dict[str, Any] = {"case": case.name, "op": case.op, "dtype": "tf32" if case.tf32 else case.dtype,
                           "shape": case.shape, "why": case.why, "slack": case.slack}
    t0 = time.perf_counter()
    try:
        if device == "xla":
            from .xla import call
            got = call(case, inputs)
        else:
            with strict_flags(case.tf32), torch.no_grad():
                got = case.lib(device, *[x.to(device) for x in inputs])
                _sync(device)
            got = got.detach().to("cpu")
    except Exception as e:  # noqa: BLE001  a library that raises is reported, not hidden
        rec.update(status=ERROR, code="TS2502", error=f"{type(e).__name__}: {e}"[:400],
                   seconds=time.perf_counter() - t0)
        return rec
    lib_s = time.perf_counter() - t0
    x64 = [x.to(torch.float64) for x in inputs]
    with torch.no_grad():
        want = case.ref(*x64)
        bound = case.bound(*x64, want) * case.slack + subnormal_floor(dt)
    got64 = got.to(torch.float64)
    if got.shape != want.shape:
        rec.update(status=FAIL, code="TS2501", error=f"shape {tuple(got.shape)} != {tuple(want.shape)}",
                   seconds=lib_s)
        return rec
    finite_ref = torch.isfinite(want)
    bad_nonfinite = (finite_ref & ~torch.isfinite(got64)) | (~finite_ref & (got64 != want)
                                                            & ~(torch.isnan(want) & torch.isnan(got64)))
    err = (got64 - want).abs().where(finite_ref, torch.zeros_like(want))
    # a bound of exactly 0 (an exact zero result) admits only 0
    inf = torch.full_like(err, float("inf"))
    ratio = torch.where(bound > 0, err / bound.clamp_min(1e-300), torch.where(err > 0, inf, torch.zeros_like(err)))
    # a NaN error or bound (NaN where float64 is finite was counted above) must never read as a pass
    ratio = torch.where(torch.isnan(ratio), inf, ratio)
    worst = float(ratio.max()) if ratio.numel() else 0.0
    at = int(ratio.reshape(-1).argmax()) if ratio.numel() else 0
    idx = list(map(int, torch.unravel_index(torch.tensor(at), ratio.shape))) if ratio.numel() else []
    over = int((ratio > 1).sum()) + int(bad_nonfinite.sum())
    failed = worst > 1.0 or bool(bad_nonfinite.any())
    rec.update(
        status=FAIL if failed else PASS,
        code="TS2501" if failed else "TS2500",
        worst_ratio=worst,
        worst_at=idx,
        worst_abs_err=float(err.reshape(-1)[at]) if err.numel() else 0.0,
        worst_bound=float(bound.reshape(-1)[at]) if bound.numel() else 0.0,
        elements_over=over,
        elements=int(want.numel()),
        nonfinite=int(bad_nonfinite.sum()),
        seconds=lib_s,
    )
    return rec


def run(device: str = "cpu", cases: Optional[Sequence[str]] = None, ops: Optional[Sequence[str]] = None,
        dtypes: Optional[Sequence[str]] = None, seed: int = SEED) -> Dict[str, Any]:
    """Run the sentinel once on ``device``.

    Args:
        device: "cpu", "cuda" or "cuda:N" (a ROCm build of torch also says "cuda").
        cases: run only these case names.
        ops: run only these op classes (gemm, bmm, conv2d, sdpa, softmax, sum).
        dtypes: run only these dtypes (float32, float16, bfloat16, tf32).
        seed: the input seed (the same seed gives the same inputs on every machine).

    Returns:
        The record: ``schema``, ``device``, ``libraries``, ``user_flags``, ``cases`` (one dict per
        case with status pass, fail or error), ``failed`` and ``seconds``.

    Example:
        from truestar import sentinel

        doc = sentinel.run("cpu", ops=["gemm"], dtypes=["float32"])
        assert doc["failed"] == [] and all(c["status"] == "pass" for c in doc["cases"])
        print(sentinel.to_text(doc))
    """
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"[TS2503] device {device} is not available here")
    xla_info = None
    if device == "xla":
        from . import xla
        if not xla.available():
            raise RuntimeError("[TS2503] device xla needs JAX, and JAX does not import here")
        xla_info = xla.info()
    elif not (device == "cpu" or device.startswith("cuda")):
        raise RuntimeError(f"[TS2503] device {device}: the sentinel runs on cpu, cuda[:N] (NVIDIA or ROCm) or xla")
    chosen = select(list(cases) if cases else None, list(ops) if ops else None, list(dtypes) if dtypes else None)
    if device == "xla":
        chosen = [c for c in chosen if not c.tf32]  # TF32 is a torch switch; XLA runs HIGHEST
    t0 = time.perf_counter()
    recs = [run_case(c, device, seed) for c in chosen]
    libs = libraries(device)
    if xla_info is not None:
        libs["xla"] = xla_info
    return {
        "schema": "truestar.sentinel/1",
        "device": device,
        "seed": seed,
        "libraries": libs,
        "user_flags": user_flags(),
        "cases": recs,
        "failed": [r["case"] for r in recs if r["status"] != PASS],
        "seconds": time.perf_counter() - t0,
        "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def to_text(doc: Dict[str, Any]) -> str:
    """The record as a report for people: one line per case, then each failure with its library."""
    lib = doc["libraries"]
    head = (f"truestar sentinel: {doc['device']}"
            + (f" ({lib['device_name']})" if lib.get("device_name") else "")
            + f", torch {lib['torch']}"
            + (f", CUDA {lib['cuda']}" if lib.get("cuda") else "")
            + (f", ROCm {lib['hip']}" if lib.get("hip") else "")
            + (f", cuDNN {lib['cudnn']}" if lib.get("cudnn") and doc["device"].startswith("cuda") else ""))
    lines = [head]
    for r in doc["cases"]:
        if r["status"] == ERROR:
            lines.append(f"  [ERROR] {r['case']}: {r['error']}")
            continue
        tag = "PASS" if r["status"] == PASS else "FAIL"
        lines.append(f"  [{tag}] {r['case']:<40} error/bound {r['worst_ratio']:.2e}  ({r['seconds'] * 1e3:.1f} ms)")
    for r in doc["cases"]:
        if r["status"] == FAIL:
            lines.append(f"  TS2501 {r['op']} {r['dtype']} at {r['shape']}: {r['elements_over']} of {r['elements']} "
                         f"elements over the float64 bound, worst {r['worst_abs_err']:.3e} against "
                         f"{r['worst_bound']:.3e} at index {r['worst_at']}; library {_libline(doc)}")
        elif r["status"] == ERROR:
            lines.append(f"  TS2502 {r['op']} {r['dtype']} at {r['shape']} raised; library {_libline(doc)}")
    n = len(doc["cases"])
    lines.append(f"{n - len(doc['failed'])} of {n} cases within the float64 bound in {doc['seconds']:.1f} s"
                 + ("" if not doc["failed"] else f"; FAILED: {', '.join(doc['failed'])}"))
    return "\n".join(lines)


def _libline(doc: Dict[str, Any]) -> str:
    lib = doc["libraries"]
    parts = [f"torch {lib['torch']}"]
    for k in ("cuda", "hip", "cudnn", "device_name"):
        if lib.get(k):
            parts.append(f"{k} {lib[k]}")
    return ", ".join(parts)


class Sentinel:
    """A periodic check in a background thread: every ``interval`` seconds it runs the cases on
    ``device`` and keeps the last record in ``last``; ``on_fail(record)`` is called on any failure.

    Args:
        device: the device to probe.
        interval: seconds between runs.
        on_fail: called with the record when a case fails or raises; default writes a warning.
        kwargs: passed to ``run`` (cases, ops, dtypes).

    Example:
        from truestar.sentinel import Sentinel

        s = Sentinel("cpu", interval=3600, ops=["sum"], dtypes=["float32"])
        doc = s.check()                     # one run now, in this thread
        assert doc["failed"] == [] and s.last is doc
    """

    def __init__(self, device: str = "cpu", interval: float = 3600.0,
                 on_fail: Optional[Callable[[Dict[str, Any]], None]] = None, **kwargs: Any) -> None:
        self.device, self.interval, self.kwargs = device, float(interval), kwargs
        self.on_fail = on_fail or _warn
        self.last: Optional[Dict[str, Any]] = None
        self.runs = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def check(self) -> Dict[str, Any]:
        """Run once now and return the record."""
        doc = run(self.device, **self.kwargs)
        self.last, self.runs = doc, self.runs + 1
        if doc["failed"]:
            self.on_fail(doc)
        return doc

    def start(self) -> "Sentinel":
        """Start the background thread (a daemon: it never keeps a process alive)."""
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="truestar-sentinel", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout: Optional[float] = None) -> None:
        """Stop the background thread after its current run."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            with contextlib.suppress(Exception):
                self.check()
            self._stop.wait(self.interval)


def _warn(doc: Dict[str, Any]) -> None:
    import warnings
    warnings.warn("[TS2501] truestar sentinel: " + ", ".join(doc["failed"]) + " outside the float64 bound on "
                  + doc["device"] + " (" + _libline(doc) + ")", RuntimeWarning, stacklevel=2)


def save(doc: Dict[str, Any], path: str) -> None:
    """Write the record as JSON."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
