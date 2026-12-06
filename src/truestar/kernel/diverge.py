"""Where a compiled value first leaves its float64 reference, for error messages.

``first_divergence(out, ref, tol)`` names the value's shape and dtype, the first element in row major
order whose error is over the bar (and the worst one), with the device's and float64's numbers, and
how many elements are over. The error of an element is the size check's own
(``kernel.verify.compare``: ``|out - ref| / max(|ref|, floor * rms(ref))``); a NaN or an infinity
where the reference has a different value diverges whatever the bar. The scan runs on the CPU in
float64 a chunk at a time, so it never holds more than a few chunks of float64 beside its inputs.

``fix_hint(stage, info, op)`` is the one line "what to do next" every ProgramMismatchError carries.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import torch

CHUNK = 1 << 22                  # elements per float64 pass (32 MiB)
FLOOR = 1e-3                     # kernel.verify.FLOOR_DEFAULT: the element floor, a fraction of rms(ref)
DEN_FLOOR = 1e-30                # bias.DEN_FLOOR


def _index(i: int, shape: Sequence[int]) -> tuple:
    idx = []
    for size in reversed(tuple(shape)):
        idx.append(i % size if size else 0)
        i = i // size if size else 0
    return tuple(reversed(idx))


def _host64(t: torch.Tensor) -> torch.Tensor:
    # copied in its own dtype, widened on the host (verify.to_host_f64: never one combined device and
    # dtype copy, which widens on the device first and on MPS gave wrong values)
    return t.detach().cpu().to(torch.float64)


def _fmt(x: float) -> str:
    if x != x:
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.9g}"


def first_divergence(out: Any, ref: Any, tol: float, floor: float = FLOOR) -> Optional[Dict[str, Any]]:
    """The first divergent element of ``out`` against ``ref`` under the bar ``tol``, or None when the
    two cannot be laid side by side (not tensors, other shapes) or nothing is over the bar.

    Returns {"shape", "dtype", "numel", "over", "first": {"index", "got", "want", "error"},
    "worst": {...}}; ``error`` is inf for a NaN or infinity mismatch and for an integer that differs."""
    dense = getattr(ref, "dense", None)
    if callable(dense) and not isinstance(ref, torch.Tensor):   # a RowPatch KV pool
        try:
            ref = dense()
        except Exception:  # noqa: BLE001 (no dense form: nothing to scan)
            return None
    if not isinstance(out, torch.Tensor) or not isinstance(ref, torch.Tensor):
        return None
    if tuple(out.shape) != tuple(ref.shape):
        return None
    shape, n = tuple(out.shape), int(out.numel())
    info: Dict[str, Any] = {"shape": list(shape), "dtype": str(out.dtype).replace("torch.", ""), "numel": n,
                            "over": 0, "first": None, "worst": None}
    if n == 0:
        return None
    exact = not out.is_floating_point() or not ref.is_floating_point() or tol == 0.0
    o_flat = out.detach().reshape(-1)
    r_flat = ref.detach().reshape(-1)
    lo = DEN_FLOOR
    if not exact:                          # the floor of the denominators, from the finite reference values
        ss, cnt, big = 0.0, 0, 0.0
        for s in range(0, n, CHUNK):
            r = _host64(r_flat[s:s + CHUNK])
            f = r[torch.isfinite(r)]
            if f.numel():
                ss += float(torch.dot(f, f))
                cnt += int(f.numel())
                big = max(big, float(f.abs().max()))
        rms = math.sqrt(ss / cnt) if cnt else 0.0
        lo = max(min(floor * rms, big), DEN_FLOOR)
    worst_e = -1.0
    for s in range(0, n, CHUNK):
        o = _host64(o_flat[s:s + CHUNK])
        r = _host64(r_flat[s:s + CHUNK])
        if exact:
            bad = ~((o == r) | (torch.isnan(o) & torch.isnan(r)))
            err = torch.where(bad, torch.full_like(o, math.inf), torch.zeros_like(o))
        else:
            fin = torch.isfinite(o) & torch.isfinite(r)
            same_special = (torch.isnan(o) & torch.isnan(r)) | (torch.isinf(o) & torch.isinf(r) & (o == r))
            e = (o - r).abs() / r.abs().clamp_min(lo)
            err = torch.where(fin, e, torch.where(same_special, torch.zeros_like(o), torch.full_like(o, math.inf)))
            bad = err > tol
        k = int(bad.sum())
        if not k:
            continue
        info["over"] += k
        if info["first"] is None:
            j = int(bad.nonzero()[0])
            info["first"] = {"index": list(_index(s + j, shape)), "got": float(o[j]), "want": float(r[j]),
                             "error": float(err[j])}
        e_max, j = torch.max(torch.where(bad, err, torch.full_like(err, -1.0)), 0)
        if float(e_max) > worst_e:
            worst_e, jj = float(e_max), int(j)
            info["worst"] = {"index": list(_index(s + jj, shape)), "got": float(o[jj]), "want": float(r[jj]),
                             "error": float(err[jj])}
    return info if info["first"] is not None else None


def describe(name: str, info: Optional[Dict[str, Any]]) -> str:
    """One line for a message: ``value %name: shape [..], dtype; first divergent element ...``."""
    if not info:
        return ""
    f, w = info["first"], info["worst"]
    idx = lambda d: "[" + ", ".join(str(i) for i in d["index"]) + "]"   # noqa: E731
    text = (f"%{name} {info['shape']} {info['dtype']}: first divergent element {idx(f)} (row major): "
            f"got {_fmt(f['got'])}, float64 {_fmt(f['want'])}")
    if w is not None and w["index"] != f["index"]:
        text += f"; worst {idx(w)}: got {_fmt(w['got'])}, float64 {_fmt(w['want'])}"
    return text + f"; {info['over']} of {info['numel']} elements over the bar"


def fix_hint(stage: str, info: Optional[Dict[str, Any]] = None, op: str = "", mixed: bool = False,
             decisions: bool = False) -> str:
    """What to do next, by where the check failed and what the divergence looks like."""
    special = False
    if info and info.get("first"):
        g, w = info["first"]["got"], info["first"]["want"]
        special = (g != g) != (w != w) or (math.isinf(g) != math.isinf(w))
    if special:
        return ("fix: the device and float64 disagree on a NaN or infinity at the element above. If an input "
                "holds NaN or inf, check where it comes from; otherwise run with sentinels "
                "(`CompiledExecutor(..., sentinels=\"nan,div\")` or `truestar profile --sentinels nan,div`) to name "
                "the first op that makes one (docs/COMPILER.md, Sentinels).")
    if decisions:
        return ("fix: a branch, argmax, sort or route went another way than float64 on values farther apart than "
                "rounding; the value feeding it is wrong. Recompile with verify=\"all\" and read the region errors, "
                "or bisect the program at that decision (docs/COMPILER.md).")
    if stage in ("region", "kernel"):
        what = f"op {op}" if op else "the op above"
        return (f"fix: nothing in your model: {what} is a Truestar compiler bug on these inputs. Keep the inputs "
                f"(torch.save) and the program (`cp.program`) and report them. When the message says the ops match alone, "
                f"`TRUESTAR_FUSE_SKIP=cat,views,rnd,reduce_inline,rows,rowonly,rowpairs,pairs` names the fusion "
                f"part at fault (drop one name at a time); `TRUESTAR_VERIFY=0` only to debug (docs/COMPILER.md).")
    if mixed:
        return ("fix: check the casts named above: master weights and optimizer state stay float32, and the loss "
                "scale is applied once (docs/TRAINING.md, mixed precision).")
    return ("fix: every region matched alone, so the error grows across regions or a value is stored narrower than "
            "declared. Try float32 or verify=\"all\" to see the region errors; `accept_ill_conditioned=True` only "
            "when an independent float32 run is as far from float64 (docs/COMPILER.md, Ill conditioned outputs).")
