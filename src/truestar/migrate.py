"""`truestar migrate-check`: what changes when a model moves from one GPU vendor to another
(CUDA to ROCm or back), which operator changes first, by how many ULP, and whether the change is
benign (both vendors inside the float64 derived bound) or a defect (one vendor outside it).

    # on the source machine (for example NVIDIA, CUDA):
    truestar migrate-check record model.py -o nvidia.tsmig
    # copy nvidia.tsmig and model.py to the target (for example AMD, ROCm):
    truestar migrate-check compare nvidia.tsmig

model.py is the `truestar check` contract (get_model(), get_inputs(), optional get_kwargs()).
The record step writes a directory: `eager.tsrec` (a `truestar record` recording of the model in
eager PyTorch, every module call and op), `truestar_out.pt` (the outputs of the same model compiled
by Truestar with `same_bits=True` on a GPU, `deterministic=True` on a CPU) and `meta.json`.

The compare step, on the target:

* eager PyTorch: every module of the recording is replayed alone on the target with its recorded
  inputs (`truestar diff --replay`), so each module's own change is measured. The first module in
  execution order whose own output changed is named, with its ULP distance, and, when it is a leaf
  module, both vendors' outputs are judged against the per element bound `truestar.assert_derived_close`
  derives from float64 on the same inputs: inside on both sides is benign (two valid roundings),
  outside on one side is a defect on that side. The worst op inside the blamed module is named too.
* Truestar: the same compiled program on the target, compared bit for bit with the source.

Status: ok only when every module that changes on its own is a leaf judged benign (at most
MAX_JUDGED of them) and, when recorded, Truestar's bits match; divergent on a defect or different
Truestar bits; cannot_judge when a changed leaf has no derivable bound, a changed module has
children, the cap is passed or the Truestar program fails on the target. Exit 0 for ok, 1 for any
other status, 2 on an error. The model file a recording names runs only when it is a relative
path inside the recording's parent folder and its sha256 matches the recorded one; otherwise pass
--model.
Docs: docs/MIGRATE_CHECK.md.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional

import torch

from .firstdiff import compare_tensors

FORMAT = "truestar-migrate-check"
MAX_JUDGED = 32  # leaf modules judged against the derived bound per compare
VERSION = 1


def _sha(ts) -> str:
    h = hashlib.sha256()
    for t in ts:
        t = t.detach().contiguous().cpu()
        h.update(str((tuple(t.shape), str(t.dtype))).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _tensors(x) -> List[torch.Tensor]:
    from .capture import flatten_tensors

    return [t for t in flatten_tensors(x) if isinstance(t, torch.Tensor)]


def _env(device: str) -> Dict[str, Any]:
    d = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
         "cuda": torch.version.cuda, "device": device}
    if device.startswith("cuda") and torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
        d["vendor"] = "amd" if getattr(torch.version, "hip", None) else "nvidia"
    else:
        d["vendor"] = "cpu"
    return d


def _truestar_outputs(model, inputs, device: str):
    """Outputs of `model` compiled by Truestar (same_bits on a GPU, deterministic on a CPU)."""
    from . import ir
    from .compiler import compile_program
    from .check import _model_dtype

    dtype = str(_model_dtype(model)).replace("torch.", "")
    prog = ir.import_module(copy.deepcopy(model).cpu().eval(), tuple(t.cpu() for t in inputs))
    gpu = device.startswith("cuda")
    kw = dict(same_bits=True) if gpu else dict(deterministic=True)
    cp = compile_program(prog, "cuda" if gpu else "cpu", dtype, **kw)
    with torch.no_grad():
        outs = cp([t.to(device) for t in inputs])
    return [o.detach().cpu() for o in outs], ("same_bits" if gpu else "deterministic")


def _rel_model(model_file: str, out_dir: str) -> Optional[str]:
    """The model file relative to the .tsmig directory's parent, or None when it is not inside it
    (compare then needs --model)."""
    from .bits import rel_inside

    return rel_inside(model_file, os.path.dirname(os.path.abspath(out_dir)))


def record(model_file: str, out_dir: str, device: str = "cuda", truestar: bool = True,
           max_mb: float = 1024.0) -> Dict[str, Any]:
    """Record the source side into `out_dir` (created). Returns the meta document.

    Args:
        model_file: the model file (get_model(), get_inputs()).
        out_dir: the .tsmig directory to write.
        device: where the source runs ("cuda" also means an AMD GPU under ROCm).
        truestar: also record the Truestar compiled outputs.
        max_mb: size limit of the eager recording.

    Returns:
        The meta document written to meta.json.
    """
    from .cli import _load
    from .recdiff.record import record as rd_record, state_hashes

    model, inputs, kwargs = _load(model_file)
    inputs = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    os.makedirs(out_dir, exist_ok=True)
    rec = rd_record(model, inputs, kwargs, device=device, ops="all",
                    max_bytes=int(max_mb * 2**20),
                    model_name=os.path.splitext(os.path.basename(model_file))[0],
                    model_file=model_file)
    rec.save(os.path.join(out_dir, "eager.tsrec"))
    meta: Dict[str, Any] = {
        "format": FORMAT, "version": VERSION, "model_file": _rel_model(model_file, out_dir),
        "model_sha256": hashlib.sha256(open(model_file, "rb").read()).hexdigest(),
        "weights": hashlib.sha256(json.dumps(state_hashes(model), sort_keys=True)
                                  .encode()).hexdigest(),
        "inputs": _sha([t for t in inputs if isinstance(t, torch.Tensor)]),
        "source": _env(device), "truestar": None}
    if truestar:
        if kwargs or not all(isinstance(t, torch.Tensor) for t in inputs):
            meta["truestar"] = {"error": "only positional tensor inputs are compiled here"}
        else:
            try:
                outs, mode = _truestar_outputs(model, inputs, device)
                torch.save(outs, os.path.join(out_dir, "truestar_out.pt"))
                meta["truestar"] = {"mode": mode, "sha256": _sha(outs)}
            except Exception as exc:  # the eager half stays useful
                meta["truestar"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def _judge_leaf(module, args, kwargs, out_src: List[torch.Tensor],
                out_dst: List[torch.Tensor]) -> Dict[str, Any]:
    """Each side's output of one leaf module against truestar.assert_derived_close's derived bound."""
    from .tolerance import ToleranceError, assert_derived_close

    res = {}
    for side, out in (("source", out_src), ("target", out_dst)):
        try:
            assert_derived_close(copy.deepcopy(module).cpu(), args, out if len(out) > 1 else out[0],
                         kwargs=kwargs or None)
            res[side] = "inside"
        except ToleranceError as exc:
            res[side] = "outside"
            res[side + "_detail"] = str(exc).splitlines()[0][:300]
        except Exception as exc:  # the bound cannot be derived for this module
            res[side] = "unknown"
            res[side + "_detail"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    s, t = res["source"], res["target"]
    res["verdict"] = ("benign" if s == t == "inside" else "defect on target" if t == "outside"
                      and s == "inside" else "defect on source" if s == "outside" and t == "inside"
                      else "both outside" if s == t == "outside" else "unknown")
    return res


def compare(mig_dir: str, model_file: Optional[str] = None,
            device: Optional[str] = None) -> Dict[str, Any]:
    """Compare the target (this machine) with a recorded source. Returns the report document.

    Args:
        mig_dir: a directory written by `record`.
        model_file: the model file (default: the one named in meta.json).
        device: where the target runs (default: the recorded device).

    Returns:
        A dict with "eager", "truestar", "status" ("ok" or "divergent") and the environments.
    """
    from .cli import _load
    from .recdiff.diff import IDENTICAL, diff_replay
    from .recdiff.record import load as rd_load, state_hashes

    with open(os.path.join(mig_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != FORMAT:
        raise ValueError(f"[TS065] {mig_dir} was not written by truestar migrate-check record")
    explicit = model_file is not None
    if not explicit:
        from .bits import UnsafePath, recorded_model_path

        if not meta.get("model_file"):
            raise UnsafePath("[TS021] the recording names no model file inside its folder; pass --model")
        model_file = recorded_model_path(meta["model_file"],
                                         os.path.dirname(os.path.abspath(mig_dir)))
    sha = hashlib.sha256(open(model_file, "rb").read()).hexdigest()
    if sha != meta.get("model_sha256"):
        if not explicit:
            raise ValueError(f"[TS021] {model_file} is not the model file the recording was made with "
                             f"(sha256 differs); pass --model to run another file on purpose")
    rec = rd_load(os.path.join(mig_dir, "eager.tsrec"))
    device = device or rec.device
    model, inputs, kwargs = _load(model_file)
    inputs = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    doc: Dict[str, Any] = {"source": meta["source"], "target": _env(device),
                           "model_file": os.path.abspath(model_file),
                           "model_file_matches_record": sha == meta.get("model_sha256")}
    w = hashlib.sha256(json.dumps(state_hashes(model), sort_keys=True).encode()).hexdigest()
    i = _sha([t for t in inputs if isinstance(t, torch.Tensor)])
    doc["comparable"] = (w == meta["weights"]) and (i == meta["inputs"])
    if not doc["comparable"]:
        doc["status"] = "not_comparable"
        doc["note"] = ("weights or inputs differ from the recording (" + ("weights" if
                       w != meta["weights"] else "inputs") + "): seed get_model() and "
                       "get_inputs() so both machines build the same tensors")
        return doc
    # eager: the whole model, then every module alone.
    from .capture import ROOT

    root = next(c for c in rec.calls if c["name"] == ROOT)
    m = copy.deepcopy(model).to(device).eval()
    with torch.no_grad():
        cur = [t.cpu() for t in _tensors(m(*[t.to(device) if isinstance(t, torch.Tensor) else t
                                             for t in inputs], **(kwargs or {})))]
    src_out = rec.outputs(root)
    finals = [compare_tensors(f"output{k}", a, b).as_dict()
              for k, (a, b) in enumerate(zip(src_out, cur))]
    rep = diff_replay(rec, model, device=device, exact=True, repro_dir=None)
    changed = sorted([mc for mc in rep.modules if mc.own and mc.cls != IDENTICAL],
                     key=lambda mc: mc.start)
    eager: Dict[str, Any] = {"outputs": finals,
                             "outputs_identical": all(f["status"] == "identical" for f in finals),
                             "modules_changed": len(changed), "modules": len(rep.modules),
                             "first_changed": None, "blamed_op": None,
                             "classes": rep.counts()}
    def judge(mc) -> Dict[str, Any]:
        """One module's own change: ULP against the source, and for a leaf the derived bound."""
        d: Dict[str, Any] = mc.as_dict()
        call = rec.by_key[mc.key]
        try:
            args, kw = rec.inputs(call)
            sub = model if mc.name in (ROOT, "") else dict(model.named_modules())[mc.name]
            sub = copy.deepcopy(sub).to(device).eval()
            with torch.no_grad():
                dst = [t.cpu() for t in _tensors(sub(*[a.to(device) if isinstance(
                    a, torch.Tensor) else a for a in args], **{k: v.to(device) if isinstance(
                        v, torch.Tensor) else v for k, v in (kw or {}).items()}))]
            srco = rec.outputs(call)
            d["ulp"] = [compare_tensors(f"out{k}", a, b).as_dict()
                        for k, (a, b) in enumerate(zip(srco, dst))]
            if mc.leaf:
                d["bound"] = _judge_leaf(sub, args, kw, srco, dst)
        except Exception as exc:
            d["bound"] = {"verdict": "unknown", "detail": f"{type(exc).__name__}: {exc}"}
        return d

    if changed:
        eager["first_changed"] = judge(changed[0])
        # Every other leaf that changes on its own is judged too (up to MAX_JUDGED), so a defect
        # after a benign first change is not missed.
        leaves = [mc for mc in changed if mc.leaf][:MAX_JUDGED]
        verdicts: Dict[str, int] = {}
        defects = []
        for mc in leaves:
            jd = eager["first_changed"] if mc is changed[0] else judge(mc)
            v = (jd.get("bound") or {}).get("verdict", "unknown")
            verdicts[v] = verdicts.get(v, 0) + 1
            if v.startswith(("defect", "both")):
                defects.append({"name": jd["name"], "type": jd["type"], "verdict": v,
                                "max_ulp": max(((u.get("max_ulp") or 0) for u in jd.get("ulp", [])),
                                               default=None)})
        eager["leaf_verdicts"] = verdicts
        eager["unjudged"] = ([mc.name for mc in changed if not mc.leaf]
                             + [mc.name for mc in [m for m in changed if m.leaf][MAX_JUDGED:]])
        eager["leaves_judged"] = len(leaves)
        eager["leaves_changed"] = sum(mc.leaf for mc in changed)
        eager["defects"] = defects
    if rep.blamed_op is not None:
        eager["blamed_op"] = rep.blamed_op.as_dict()
    if rep.blamed is not None:
        eager["blamed_module"] = rep.blamed.as_dict()
    doc["eager"] = eager
    # Truestar compiled.
    ts = meta.get("truestar")
    tdoc: Optional[Dict[str, Any]] = None
    if ts and "sha256" in ts:
        try:
            outs, mode = _truestar_outputs(model, inputs, device)
            want = torch.load(os.path.join(mig_dir, "truestar_out.pt"), weights_only=True)
            tdoc = {"mode_source": ts["mode"], "mode_target": mode,
                    "same_bits": _sha(outs) == ts["sha256"],
                    "outputs": [compare_tensors(f"output{k}", a, b).as_dict()
                                for k, (a, b) in enumerate(zip(want, outs))]}
        except Exception as exc:
            tdoc = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    elif ts:
        tdoc = {"error": ts.get("error", "not recorded")}
    doc["truestar"] = tdoc
    defect = bool(eager.get("defects"))
    ts_bad = tdoc is not None and tdoc.get("same_bits") is False
    reasons = []
    if (eager.get("leaf_verdicts") or {}).get("unknown"):
        reasons.append(f"{eager['leaf_verdicts']['unknown']} changed leaf module(s) whose float64 "
                       f"bound could not be derived")
    if eager.get("unjudged"):
        reasons.append(f"{len(eager['unjudged'])} changed module(s) not judged (modules with "
                       f"children, or leaves past the cap of {MAX_JUDGED})")
    if changed and not eager.get("leaf_verdicts"):
        reasons.append("modules changed but none could be judged")
    if tdoc is not None and "error" in tdoc:
        reasons.append("the Truestar compiled program did not run: " + tdoc["error"][:200])
    doc["cannot_judge"] = reasons
    doc["status"] = ("divergent" if (defect or ts_bad) else "cannot_judge" if reasons else "ok")
    return doc


def to_text(doc: Dict[str, Any]) -> str:
    """Human readable report of `compare`."""
    s, t = doc["source"], doc["target"]
    lines = [f"truestar migrate-check: {doc['status'].upper()}",
             f"  source: {s.get('gpu') or s['device']} (torch {s['torch']}, "
             f"{'ROCm ' + str(s['hip']) if s.get('hip') else 'CUDA ' + str(s.get('cuda'))})",
             f"  target: {t.get('gpu') or t['device']} (torch {t['torch']}, "
             f"{'ROCm ' + str(t['hip']) if t.get('hip') else 'CUDA ' + str(t.get('cuda'))})"]
    if doc["status"] == "not_comparable":
        return "\n".join(lines + ["  " + doc["note"]])
    for r in doc.get("cannot_judge") or []:
        lines.append("  CANNOT JUDGE: " + r)
    e = doc["eager"]
    o = e["outputs"]
    if e["outputs_identical"]:
        lines.append("  eager PyTorch: outputs bit identical across the two vendors")
    else:
        worst = max((x["max_ulp"] or 0) for x in o)
        lines.append(f"  eager PyTorch: outputs differ ({sum(x['n_diff'] for x in o)} elements, "
                     f"max {worst} ulp); {e['modules_changed']} of {e['modules']} modules change "
                     f"on their own")
    f = e.get("first_changed")
    if f:
        u = f.get("ulp") or []
        mu = max(((x.get("max_ulp") or 0) for x in u), default=None)
        b = f.get("bound") or {}
        lines.append(f"  first module whose own output changed: {f['name'] or '<model>'} "
                     f"({f['type']}), class {f['class']}, max {mu} ulp"
                     + (f"; derived bound: source {b.get('source')}, target {b.get('target')} "
                        f"-> {b['verdict'].upper()}" if b.get("verdict") else ""))
    if e.get("leaf_verdicts"):
        lines.append(f"  leaf modules changed on their own: {e['leaves_changed']}, judged "
                     f"{e['leaves_judged']}: " + ", ".join(f"{k} {v}" for k, v in
                                                          sorted(e["leaf_verdicts"].items())))
        for dfx in e.get("defects", []):
            lines.append(f"    {dfx['verdict'].upper()}: {dfx['name']} ({dfx['type']}), max "
                         f"{dfx['max_ulp']} ulp")
    if e.get("blamed_op"):
        bo = e["blamed_op"]
        lines.append(f"  worst op in the blamed module: {bo['op']} in {bo['module']} "
                     f"({bo['class']}, rel {bo['rel_err']})")
    tdoc = doc.get("truestar")
    if tdoc:
        if "error" in tdoc:
            lines.append(f"  Truestar compiled: not compared ({tdoc['error']})")
        else:
            lines.append(f"  Truestar compiled ({tdoc['mode_source']} -> {tdoc['mode_target']}): "
                         + ("SAME BITS on both vendors" if tdoc["same_bits"] else
                            "bits differ: " + "; ".join(
                                f"{x['name']} {x['n_diff']} elements, max {x['max_ulp']} ulp"
                                for x in tdoc["outputs"] if x["status"] != "identical")))
    return "\n".join(lines)


def run(a) -> int:
    """`truestar migrate-check` (called from truestar.cli)."""
    from .agent import _envelope, dumps, error_to_agent, exception_code

    agent = a.format == "agent"
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    try:
        with quiet:
            if a.mig_cmd == "record":
                dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
                doc = record(a.model, a.output, dev, not a.no_truestar, a.max_mb)
                code, status = 0, "ok"
            else:
                doc = compare(a.recorded, a.model, a.device)
                code = 0 if doc["status"] == "ok" else 1  # divergent, cannot_judge, not_comparable
                status = doc["status"]
    except Exception as exc:
        if agent:
            d = error_to_agent(*exception_code(exc),
                               getattr(a, "model", None))
            d["command"] = "migrate-check"
            print(dumps(d))
        else:
            print("error [{}]: {}".format(*exception_code(exc)), file=sys.stderr)
        return 2
    env = _envelope(status, code)
    env["command"] = "migrate-check " + a.mig_cmd
    env.update(doc)
    if agent:
        print(dumps(env))
    elif a.mig_cmd == "record":
        print(f"truestar migrate-check: recorded {a.output} on {doc['source'].get('gpu') or doc['source']['device']}"
              + ("" if not doc.get("truestar") else f"; Truestar: {doc['truestar']}"))
    else:
        print(to_text(doc))
    if getattr(a, "json_path", None):
        with open(a.json_path, "w", encoding="utf-8") as fh:
            fh.write(dumps(env))
    return code
