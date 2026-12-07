"""Single op repro for an upgrade regression: the op, its recorded inputs and recorded output."""

from __future__ import annotations

import os

import torch

from ..repro import _slug

OP_SCRIPT = '''"""truestar diff op repro: {op} from module {module} in {model}.
Reference: {source}. Inputs: {inputs}.
Recorded with torch {torch_rec} on {device_rec}; flagged with torch {torch_cur}.
Run: python op_repro.py [device]. Exit code 1 = the op's result moved beyond {band:.1e}."""
import os, sys, torch
p = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "op_payload.pt"), weights_only=False)
dev = sys.argv[1] if len(sys.argv) > 1 else {device!r}
def mv(o):
    if isinstance(o, torch.Tensor): return o.to(dev)
    if isinstance(o, torch.device): return torch.device(dev)
    if isinstance(o, (list, tuple)): return type(o)(mv(x) for x in o)
    return {{k: mv(v) for k, v in o.items()}} if isinstance(o, dict) else o
with torch.no_grad():
    out = torch.ops.{op}(*mv(p["args"]), **mv(p["kwargs"]))
outs = [out] if isinstance(out, torch.Tensor) else [t for t in out if isinstance(t, torch.Tensor)]
def rel(a, b):
    a, b = a.detach().cpu().double(), b.double()
    if not torch.equal(a.isfinite(), b.isfinite()): return float("inf")
    m = b.isfinite(); d, n = (a - b)[m].norm().item(), b[m].norm().item()
    return 0.0 if d == 0 else (d / n if n else float("inf"))
err = max([rel(a, b) for a, b in zip(outs, p["reference"])] or [0.0])
print(f"torch {{torch.__version__}} {op} on {{dev}}: relative change {{err:.3e}} (band {band:.1e})")
sys.exit(1 if err > {band!r} else 0)
'''


def write_op_repro(repro_dir: str, rep, device: str) -> str:
    """Write a standalone repro of the blamed op: its payload and a script that replays it on ``device``.

    Args:
        repro_dir: the directory repros go under.
        rep: the diff report with a blamed op.
        device: the device the script runs on.

    Returns:
        The script's path.
    """
    op = rep.blamed_op
    out_dir = os.path.join(repro_dir, _slug(f"diff_{op.module}"))
    os.makedirs(out_dir, exist_ok=True)
    payload = {"op": op.op, "args": op.args, "kwargs": op.kwargs,
               "reference": [t.double() if t.is_floating_point() else t for t in op.reference]}
    torch.save(payload, os.path.join(out_dir, "op_payload.pt"))
    inputs = ", ".join(f"{d}{s}" for d, s in zip(op.input_dtypes, op.input_shapes)) or "none"
    source = ("the output this op gave in the recorded environment" if op.source ==
              "recorded_trace" else "float64 CPU math")
    script = OP_SCRIPT.format(op=op.op, module=op.module, model=rep.model, source=source,
                              inputs=inputs, torch_rec=rep.env_recorded.get("torch"),
                              device_rec=rep.env_recorded.get("gpu.name") or "cpu",
                              torch_cur=rep.env_current.get("torch"), band=op.band,
                              device=device)
    path = os.path.join(out_dir, "op_repro.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(script)
    return path


SPLICE_SCRIPT = '''"""One op repro from truestar splice: {op} inside layer {layer} of model {model}.

Inputs:   {inputs}, saved next to this file in op_inputs.pt (loaded with weights_only=True).
Backend:  {device}, {dtype}, where splice bisection found the divergence.
Expected: relative error below {band:.1e} against float64 math on the CPU.

Run:  python op_repro.py            (on {device})
      python op_repro.py cpu        (on the CPU; the control is a run in a known good
                                     environment, or on cpu for a GPU backend)
Reruns the op on the device in its own dtype and on the CPU in float64, both here. Exit code 1
means the divergence reproduced, 0 that the op matches float64 math. Needs only PyTorch.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OP = {op!r}
BAND = {band!r}
EXACT = {exact!r}  # bitwise comparison with run A's recorded op output, when present
FORMATS = {{"contiguous_format": torch.contiguous_format, "channels_last": torch.channels_last,
           "preserve_format": torch.preserve_format, "strided": torch.strided}}


def decode(o):
    if isinstance(o, dict) and set(o) == {{"__torch__"}}:
        return FORMATS[o["__torch__"]]
    if isinstance(o, dict):
        return {{k: decode(v) for k, v in o.items()}}
    if isinstance(o, (list, tuple)):
        return type(o)(decode(x) for x in o)
    return o


def move(o, device, wide):
    if isinstance(o, torch.Tensor):
        t = o.to(device)
        return t.double() if wide and t.is_floating_point() else t
    if isinstance(o, torch.device):
        return torch.device(device)
    if isinstance(o, torch.dtype) and wide and o.is_floating_point:
        return torch.float64
    if isinstance(o, (list, tuple)):
        return type(o)(move(x, device, wide) for x in o)
    if isinstance(o, dict):
        return {{k: move(v, device, wide) for k, v in o.items()}}
    return o


def leaves(o):
    if isinstance(o, torch.Tensor):
        return [o]
    if isinstance(o, (list, tuple)):
        return [t for x in o for t in leaves(x)]
    return []


def rel(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    if a.shape != b.shape or not torch.equal(a.isfinite(), b.isfinite()):
        return float("inf")
    m = b.isfinite()
    d, n = (a - b)[m].norm().item(), b[m].norm().item()
    return 0.0 if d == 0 else (d / n if n else float("inf"))


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else {device!r}
    p = torch.load(os.path.join(HERE, "op_inputs.pt"), weights_only=True)
    args, kwargs = decode(p["args"]), decode(p["kwargs"])
    ns, name, overload = OP.split(".")
    fn = getattr(getattr(getattr(torch.ops, ns), name), overload)
    with torch.no_grad():
        got = leaves(fn(*move(args, device, False), **move(kwargs, device, False)))
        ref = leaves(fn(*move(args, "cpu", True), **move(kwargs, "cpu", True)))
    err = max([rel(g, r) for g, r in zip(got, ref) if g.is_floating_point()] or [0.0])
    bad = err > BAND
    print(f"torch {{torch.__version__}} {{OP}} on {{device}}: relative error {{err:.3e}} against "
          f"float64 (band {{BAND:.1e}})")
    run_a = p.get("run_a")
    if run_a is not None:
        same = all(torch.equal(g.cpu(), r) for g, r in zip(got, run_a))
        print("bits " + ("equal to" if same else "differ from") + " run A's recorded output")
        bad = bad or (EXACT and not same)
    if bad:
        print("REPRODUCED: the op diverges")
        sys.exit(1)
    print("ok: the op matches")


if __name__ == "__main__":
    main()
'''


def _safe(o):
    """Op arguments in types torch.load(weights_only=True) reads back."""
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().clone()
    if isinstance(o, (torch.memory_format, torch.layout)):
        return {"__torch__": str(o).replace("torch.", "")}
    if isinstance(o, (list, tuple)):
        return type(o)(_safe(x) for x in o) if not hasattr(o, "_fields") else [_safe(x) for x in o]
    if isinstance(o, dict):
        return {k: _safe(v) for k, v in o.items()}
    return o


def write_splice_repro(repro_dir: str, rep, device: str) -> str:
    """Write op_repro.py and op_inputs.pt for the op splice bisection blamed; returns the path.

    Args:
        repro_dir: parent folder; the repro goes into a folder named after the layer.
        rep: the splice.SpliceReport with a blamed_op.
        device: the backend the script runs on by default.
    """
    op = rep.blamed_op
    out_dir = os.path.join(repro_dir, _slug(f"splice_{op.module}"))
    os.makedirs(out_dir, exist_ok=True)
    payload = {"op": op.op, "args": _safe(op.args), "kwargs": _safe(op.kwargs)}
    if op.source == "recorded_trace":
        payload["run_a"] = [t.detach().cpu() for t in op.reference]
    torch.save(payload, os.path.join(out_dir, "op_inputs.pt"))
    inputs = ", ".join(f"{d}{s}" for d, s in zip(op.input_dtypes, op.input_shapes)) or "none"
    script = SPLICE_SCRIPT.format(op=op.op, layer=op.module, model=rep.model, inputs=inputs,
                                  device=str(device), dtype=str(rep.dtype).replace("torch.", ""),
                                  band=op.band, exact=bool(rep.exact))
    path = os.path.join(out_dir, "op_repro.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(script)
    return path
