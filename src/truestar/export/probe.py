"""Device probes: a small input stored in the artifact with the float64 reference outputs it gave.

An artifact is verified against PyTorch once, at export. A probe lets the machine that loads it check
that this device still computes what was verified, with nothing but the file (format version 2,
``truestar.ir.serialize``). ``truestar.export.runner.Runner.verify_device`` runs it.

What a probe proves on a device, in order:

1. the stored reference outputs agree with the float64 interpreter run on this machine, within the
   bar the export used (``evidence["tolerance"]``, 1e-9 relative to the largest magnitude, measured
   agreement about 1e-15). This catches a damaged probe, another interpreter and another platform's
   float64 library that disagrees.
2. for a compiled executor (``cpu``, ``cuda``, ...), a call on the probe inputs went through the
   compiler's first call check against the float64 reference, and passed. That check's bar is the
   derived tolerance of the compiler (docs/COMPILER.md), not a constant of this module. The executor's
   outputs must also have the declared dtypes and shapes and the same NaN, inf and integer values as
   the stored ones; their relative error to the stored outputs is reported.
3. any other registered executor is compared with the stored outputs at a bar the caller gives.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..codes import CodedError
from ..ir import Program, run as _run

PROBE_MAX_BYTES = 256 * 1024     # storage budget of one probe (inputs plus float64 outputs), not a numeric bar
PROBE_NAME = "example"


def _nbytes(ts: Sequence[torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in ts)


def make_probe(program: Program, inputs: Sequence[torch.Tensor], batch_slicable: bool
               ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """The probe for ``program`` from example ``inputs`` (the artifact's inputs, in order, in their
    declared dtypes), and a record for the evidence.

    When the example is larger than ``PROBE_MAX_BYTES`` and every input's dim 0 is the batch
    (``batch_slicable``), the first two rows are used. Without a probe the record says why."""
    ins = [t.detach().cpu().contiguous() for t in inputs]
    rows = None
    for attempt in range(2):
        outs = [o.detach().cpu().contiguous() for o in _run(program, *ins)]
        total = _nbytes(ins) + _nbytes(outs)
        if total <= PROBE_MAX_BYTES:
            return ({"name": PROBE_NAME, "inputs": ins, "outputs": outs},
                    {"stored": True, "name": PROBE_NAME, "bytes": total, "rows": rows,
                     "input_shapes": [list(t.shape) for t in ins]})
        if attempt == 0 and batch_slicable and all(t.dim() and t.shape[0] > 2 for t in ins):
            ins = [t[:2].contiguous() for t in ins]
            rows = 2
            continue
        break
    return None, {"stored": False, "reason": f"the example and its outputs take {total} bytes, over the "
                                             f"{PROBE_MAX_BYTES} byte probe budget"
                                             + ("" if batch_slicable else " and the batch is not the leading dim of every input")}


PROBES_MAX_BYTES = 1024 * 1024   # storage budget of every probe of one artifact together


def make_probes(program: Program, sets: Sequence[Tuple[str, Sequence[torch.Tensor]]], batch_slicable: bool
                ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """One probe per checked size: the example (``PROBE_NAME``) and each extra check set the export
    ran (``second_batch``, ``second_T``: a symbolic dim at its second size), so a device is checked at
    two sizes of every symbolic dim, not one shape. Each probe keeps the ``PROBE_MAX_BYTES`` budget
    (an extra one that must be sliced keeps 2 rows, or 3 when 2 rows would give the example's shapes,
    so a second batch stays a different batch); together they keep ``PROBES_MAX_BYTES``. A probe whose
    shapes equal one already stored is not stored twice.

    Args:
        program: the shipped program.
        sets: (name, inputs) pairs, the example first, inputs in the artifact's order.
        batch_slicable: every input's dim 0 is the batch.

    Returns:
        (probes, record): the probes and the evidence record of the first (``stored``, ``name``,
        ``bytes``, ``rows``, ``input_shapes`` or ``reason``) with ``probes``, one record per set.
    """
    probes: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    total = 0
    for k, (name, inputs) in enumerate(sets):
        if k == 0:
            probe, rec = make_probe(program, inputs, batch_slicable)
        else:
            probe, rec = None, None
            for rows in (None, 2, 3):
                ins = [t.detach().cpu().contiguous() for t in inputs]
                if rows is not None:
                    if not (batch_slicable and all(t.dim() and t.shape[0] > rows for t in ins)):
                        continue
                    ins = [t[:rows].contiguous() for t in ins]
                shapes = [list(t.shape) for t in ins]
                if any(shapes == [list(t.shape) for t in p["inputs"]] for p in probes):
                    continue
                outs = [o.detach().cpu().contiguous() for o in _run(program, *ins)]
                nb = _nbytes(ins) + _nbytes(outs)
                if nb <= PROBE_MAX_BYTES:
                    probe = {"name": name, "inputs": ins, "outputs": outs}
                    rec = {"stored": True, "name": name, "bytes": nb, "rows": rows, "input_shapes": shapes}
                    break
            if rec is None:
                rec = {"stored": False, "name": name, "reason": f"no slice of {name} fits the {PROBE_MAX_BYTES} byte "
                                                                "probe budget with shapes unlike the stored probes"}
        if probe is not None:
            if total + rec["bytes"] > PROBES_MAX_BYTES:
                probe, rec = None, {"stored": False, "name": name,
                                    "reason": f"over the {PROBES_MAX_BYTES} byte budget of all probes"}
            else:
                total += rec["bytes"]
                probes.append(probe)
        records.append(rec)
        if k == 0 and probe is None:
            break       # no example probe: the artifact has none (version 1)
    first = dict(records[0])
    first["probes"] = records
    return probes, first


class DeviceVerificationError(CodedError, Exception):
    """TS2168: a device does not reproduce an artifact's stored probe, or the artifact has none. The
    message lists every check."""

    code = "TS2168"


class DeviceReport:
    """The result of ``Runner.verify_device``."""

    def __init__(self, executor: str, device: str, probe: str, checks: List[Dict[str, Any]]):
        self.executor, self.device, self.probe, self.checks = executor, device, probe, checks

    @property
    def passed(self) -> bool:
        """True when every check passed."""
        return all(c["passed"] for c in self.checks)

    def to_text(self) -> str:
        """The report for a terminal: the verdict, then one line per check.

        Returns:
            The text, lines joined by newlines.
        """
        head = f"device verification of {self.probe!r} on {self.executor} ({self.device}): " + \
            ("PASS" if self.passed else "FAIL")
        return "\n".join([head] + [f"  {c['name']}: {'PASS' if c['passed'] else 'FAIL'} ({c['detail']})"
                                   for c in self.checks])

    def __repr__(self) -> str:
        return self.to_text()


def device_name(executor: str) -> str:
    """A device's name for the report: the CUDA device name, ``cpu``, or the executor's prefix.

    Args:
        executor: the executor name.
    """
    if executor.startswith("cuda") and torch.cuda.is_available():
        return f"cuda: {torch.cuda.get_device_name(0)}"
    if executor.startswith("cpu") or executor == "reference":
        return "cpu"
    return executor.split(":")[0]
