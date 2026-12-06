"""A written LiteRT file run on a real phone through Qualcomm AI Hub, judged against Truestar's
float64 reference (docs/EXPORT.md, "Deploy targets").

The file is uploaded as written (no conversion job: AI Hub runs a ``.tflite`` model directly), so
what runs on the phone is the verified file itself. Per compute unit (``--compute_unit npu``,
``cpu``) one inference job runs the example inputs; its outputs and its per layer profile come
back. LiteRT on AI Hub always keeps a CPU fallback, so a job asked for the NPU can succeed with
some or all layers on the CPU: the profile's ``compute_unit`` per layer says where each ran.

Verdicts per run:

* TS1785: every output within the unit's bar and every layer on the requested unit;
* TS1783: an output outside the bar (the device computes something else than the file's math);
* TS1784: layers ran off the requested unit (named with their op type), whatever the numbers.

The bar is the unit's precision, never fitted to the device: Hexagon NPUs (and phone GPUs) run a
float model in float16, so ``npu`` and ``gpu`` runs are judged at the float16 threshold of
``truestar check``; ``cpu`` runs (XNNPACK, float32) at the float32 threshold. Codes TS1783 to
TS1785.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

DEFAULT_DEVICE = "Samsung Galaxy S24 (Family)"
UNITS = ("npu", "gpu", "cpu")


def unit_bar(unit: str) -> float:
    """The relative L2 bar of a device run on ``unit``: float16 for npu and gpu, float32 for cpu."""
    import torch

    from ...compare import threshold_for

    if unit not in UNITS:
        raise ValueError(f"[TS1787] unknown compute unit {unit!r}; choose from {UNITS}")
    return float(threshold_for(torch.float16 if unit in ("npu", "gpu") else torch.float32, False, None))


def rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    """||got - ref|| / ||ref|| in float64 (the absolute norm when ref is all zero)."""
    got =np.asarray(got, np.float64).reshape(np.shape(ref))
    ref = np.asarray(ref, np.float64)
    den = float(np.linalg.norm(ref))
    num = float(np.linalg.norm(got - ref))
    return num / den if den > 0 else num


@dataclass
class DeviceRun:
    """One inference job of a written file on a device: its job id, the unit's bar, each output's
    error against float64, the layers per compute unit and those that ran off the asked unit."""

    device: str
    unit: str
    job_id: str = ""
    status: str = ""
    bar: float = 0.0
    outputs: List[Dict[str, Any]] = field(default_factory=list)
    layer_units: Dict[str, int] = field(default_factory=dict)
    off_unit: List[Dict[str, str]] = field(default_factory=list)
    error: str = ""
    runtime_info: Dict[str, Any] = field(default_factory=dict)
    got: List[np.ndarray] = field(default_factory=list, repr=False)   # the device outputs (not in as_dict)

    @property
    def passed(self) -> bool:
        """Outputs came back and each is within the unit's bar."""
        return not self.error and bool(self.outputs) and all(o["rel_err"] <= self.bar for o in self.outputs)

    @property
    def codes(self) -> List[str]:
        """The verdict codes: TS1783 (outputs off or missing), TS1784 (layers off the unit), else TS1785."""
        c = []
        if self.error or not self.passed:
            c.append("TS1783")
        if self.off_unit:
            c.append("TS1784")
        if not c:
            c.append("TS1785")
        return c

    def as_dict(self) -> Dict[str, Any]:
        """The run as plain JSON values (for evidence files)."""
        return {"device": self.device, "unit": self.unit, "job_id": self.job_id, "status": self.status,
                "bar": self.bar, "outputs": self.outputs, "layer_units": self.layer_units,
                "off_unit": self.off_unit, "error": self.error, "passed": self.passed, "codes": self.codes,
                "runtime_info": self.runtime_info}

    def to_text(self) -> str:
        """One line: job id, error per output against the bar, layers per unit, codes."""
        head =f"{self.device} {self.unit} job {self.job_id or '-'}: "
        if self.error:
            return head + f"TS1783 no result ({self.error[:200]})"
        outs = ", ".join(f"out{j} rel {o['rel_err']:.2e}" for j, o in enumerate(self.outputs))
        lay = ", ".join(f"{k} {v}" for k, v in sorted(self.layer_units.items()))
        off = ""
        if self.off_unit:
            kinds = sorted({p["type"] for p in self.off_unit})
            off = f"; {len(self.off_unit)} layer(s) off {self.unit.upper()}: " + ", ".join(kinds)
        return head + f"{outs} (bar {self.bar:.0e}) layers [{lay}]{off} -> " + " ".join(self.codes)


def judge(run: DeviceRun, got: Sequence[np.ndarray], refs: Sequence[np.ndarray]) -> DeviceRun:
    """Fill ``run.outputs`` from the device outputs ``got`` (file output order) against ``refs``."""
    run.bar = unit_bar(run.unit)
    run.got = [np.asarray(g) for g in got]
    run.outputs = []
    for g, r in zip(got, refs):
        g = np.asarray(g)
        if g.size != np.size(r):
            run.outputs.append({"rel_err": float("inf"), "max_abs": float("inf"), "note": f"shape {list(g.shape)}"})
            continue
        finite = bool(np.isfinite(g).all())
        e = rel_l2(g, r) if finite else float("inf")
        run.outputs.append({"rel_err": e, "max_abs": float(np.max(np.abs(np.asarray(g, np.float64).reshape(np.shape(r))
                                                                         - np.asarray(r, np.float64))))
                            if finite else float("inf"), "note": "" if finite else "non finite values"})
    if len(got) < len(refs):
        run.outputs.append({"rel_err": float("inf"), "max_abs": float("inf"), "note": "outputs missing"})
    return run


def read_profile(run: DeviceRun, prof: Optional[Dict[str, Any]]) -> DeviceRun:
    """Per layer compute units from an AI Hub profile (``execution_detail``)."""
    if not prof:
        return run
    want = run.unit.upper()
    for layer in prof.get("execution_detail", []) or []:
        u = str(layer.get("compute_unit", "?"))
        run.layer_units[u] = run.layer_units.get(u, 0) + 1
        if u != want:
            run.off_unit.append({"name": str(layer.get("name", "")), "type": str(layer.get("type", "")), "unit": u})
    run.runtime_info = {k: v for k, v in (prof.get("execution_summary") or {}).items() if not isinstance(v, (list, dict))}
    return run


def run_on_device(client, path: str, inputs: Dict[str, np.ndarray], refs: Sequence[np.ndarray],
                  output_names: Sequence[str], device: str = DEFAULT_DEVICE, units: Sequence[str] = ("npu", "cpu"),
                  name: str = "truestar export", state_file: Optional[str] = None,
                  profiler: str = "--max_profiler_iterations 5") -> List[DeviceRun]:
    """Upload the file at ``path`` and run it on ``device`` once per unit. ``client`` is a
    ``qai_hub.Client`` (or the ``qai_hub`` module). Job ids are written to ``state_file`` the
    moment they exist, so an interrupted run resumes instead of submitting again."""
    state: Dict[str, Any] = {}
    if state_file and os.path.exists(state_file):
        with open(state_file, encoding="utf-8") as f:
            state = json.load(f)
    dev = client.get_devices(name=device)
    if not dev:
        raise RuntimeError(f"[TS1787] AI Hub has no device named {device!r}")
    dev = dev[0]
    feed = {k: [np.ascontiguousarray(v)] for k, v in inputs.items()}
    runs = []
    for unit in units:
        key = f"{os.path.basename(path)}|{device}|{unit}"
        run = DeviceRun(device, unit)
        try:
            jid = state.get(key)
            if jid is None:
                job = client.submit_inference_job(model=path, device=dev, inputs=feed, name=f"{name} {unit}",
                                                  options=f"--compute_unit {unit} {profiler}")
                jid = job.job_id
                state[key] = jid
                if state_file:
                    with open(state_file + ".tmp", "w", encoding="utf-8") as f:
                        json.dump(state, f, indent=1)
                    os.replace(state_file + ".tmp", state_file)
            job = client.get_job(jid)
            run.job_id = jid
            st = job.wait()
            run.status = getattr(st, "code", str(st))
            out = job.download_output_data()
            if out is None:
                raise RuntimeError(f"[TS1788] no output data ({getattr(st, 'message', '')})")
            got = [np.asarray(out[nm_][0]) for nm_ in output_names] if all(nm_ in out for nm_ in output_names) \
                else [np.asarray(out[k][0]) for k in out]
            judge(run, got, refs)
            read_profile(run, job.download_profile())
        except Exception as exc:  # network, quota, a job that failed on the device
            run.error = f"{type(exc).__name__}: {exc}"[:500]
        runs.append(run)
    return runs
