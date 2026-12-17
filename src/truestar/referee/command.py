"""`truestar referee` (called from truestar.cli): record, verify, cost, demo (docs/REFEREE.md).

Exit codes: 0 every verified request agrees (or the subcommand succeeded), 1 at least one request
diverges or is not consistent with itself, 2 usage error (an unreadable log or spec, a program
that cannot be built or run here, an unknown request id).
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict


def _record(a) -> int:
    import numpy as np
    import torch

    from .log import RequestLog

    with np.load(a.inputs, allow_pickle=False) as z:
        inputs = {k: torch.from_numpy(np.ascontiguousarray(z[k])) for k in z.files}
    if a.spec.endswith(".tstar"):
        from ..ir import serialize
        from .irspec import ir_inputs

        spec, inputs = ir_inputs(serialize.load(a.spec).program, inputs, getattr(a, "tf32", False))
    else:
        with open(a.spec, encoding="utf-8") as fh:
            spec = json.load(fh)
    line = RequestLog(a.log).record(spec, inputs, a.device, a.request_id)
    print(f"recorded {line['id']} in {a.log}: root {line['root'][:16]}, {len(line['records'])} ops, "
          f"{line['seconds'] * 1e3:.1f} ms on {a.device}")
    return 0


def _verify_doc(results, device: str) -> Dict[str, Any]:
    from ..agent import _envelope

    bad = [r for r in results if r.status != "agree"]
    refused = [r for r in results if r.status == "refused"]
    code = 2 if refused else (1 if bad else 0)
    status = "error" if refused else ("divergent" if bad else "ok")
    doc = _envelope(status, code)
    doc["command"] = "referee verify"
    doc["device"] = device
    doc["requests"] = [r.as_dict() for r in results]
    doc["counts"] = {s: sum(1 for r in results if r.status == s)
                     for s in ("agree", "diverges", "log_inconsistent", "refused")}
    doc["next_actions"] = [{
        "kind": "inspect_op", "command": None,
        "description": f"request {r.request}: op {r.op_index} ({r.op}) is the first op whose bits differ; "
                       f"culprit {r.culprit}. Rerun that op on the logged inputs on the worker's device."}
        for r in results if r.status == "diverges"]
    return doc


def _verify(a) -> int:
    from ..agent import dumps
    from .verify import verify_log

    results = verify_log(a.log, a.device, a.request)
    doc = _verify_doc(results, a.device)
    if a.format == "agent":
        print(dumps(doc))
    else:
        for r in results:
            print(r.text())
        c = doc["counts"]
        print(f"{len(results)} request(s) on {a.device}: {c['agree']} agree, {c['diverges']} diverge, "
              f"{c['log_inconsistent']} inconsistent, {c['refused']} refused")
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as fh:
            fh.write(dumps(doc))
    return doc["exit_code"]


def _demo(a) -> int:
    from .log import write_demo_log

    ids = write_demo_log(a.log, a.requests, a.tamper, device=a.device)
    print(f"wrote {len(ids)} request(s) to {a.log}: {', '.join(ids)}"
          + (f" (request {a.tamper} tampered at op 2)" if a.tamper is not None else "") + f" on {a.device}")
    print(f"verify it: truestar referee verify {a.log}")
    return 0


def run(a) -> int:
    """Run `truestar referee SUBCOMMAND` from parsed arguments; returns the exit code.

    Args:
        a: the argparse namespace (``ref_cmd`` names the subcommand).
    """
    from ..agent import dumps, error_to_agent, exception_code

    try:
        if a.ref_cmd == "record":
            return _record(a)
        if a.ref_cmd == "verify":
            return _verify(a)
        if a.ref_cmd == "cost":
            from .cost import run_cost

            return run_cost(a.quick, a.repeats, not a.no_memory, a.json_path, a.device, a.verify_device)
        if a.ref_cmd == "demo":
            return _demo(a)
    except Exception as exc:  # unreadable log or spec, unknown request, bad inputs
        if getattr(a, "format", "text") == "agent":
            doc = error_to_agent(*exception_code(exc))
            doc["command"] = f"referee {a.ref_cmd}"
            print(dumps(doc))
        else:
            print("error [{}]: {}".format(*exception_code(exc)), file=sys.stderr)
        return 2
    print(f"unknown referee subcommand {a.ref_cmd!r}", file=sys.stderr)
    return 2
