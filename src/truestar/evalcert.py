"""`truestar evalcert`: bit exact evaluation certificates.

    truestar evalcert run eval.py -o cert.json --batch-sizes 1,7,64
    truestar evalcert check cert.json eval.py              on any other machine or GPU vendor

An evaluation score usually depends on the backend, the batch size and the GPU, so two labs that
run the same weights on the same data report different numbers and cannot tell why. A certificate
makes the score a function of the weights, the data and the harness only: the model runs compiled
by Truestar with `same_bits=True` (the cross vendor mode, docs/CROSS_VENDOR.md) on a GPU, and every
requested batch size must give the same output bits before a certificate is written. It records:

* identity: sha256 of the harness file, the weights, the data, the mode and dtype;
* the result: sha256 of all outputs (example order), one short hash per example, the metrics;
* evidence: the batch sizes that gave identical bits, the largest error of the outputs against a
  float64 CPU run, and how many argmax decisions equal float64's;
* the environment it was made in (informational: GPU, torch, CUDA or ROCm version).

`check` reruns the harness here and compares bit for bit. REPRODUCED means the same outputs and so
the same metrics; otherwise the first example whose output differs is named. `--engine eager`
makes the same document from eager PyTorch, to show what a certificate without Truestar looks like
(its bits usually move with the batch size and the GPU).

eval.py defines get_model() (an nn.Module) and get_dataset() returning (inputs, labels) tensors
with the examples along dim 0; optionally score(outputs, labels) returning a dict of floats
(outputs are float64 there). The default score is top 1 accuracy and the mean negative log
likelihood of the label for (N, classes) outputs.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

FORMAT = "truestar-eval-certificate"
VERSION = 1


def _sha_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous().cpu()
    return str((tuple(t.shape), str(t.dtype))).encode() + t.reshape(-1).view(torch.uint8) \
        .numpy().tobytes()


def _sha(*ts: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in ts:
        h.update(_sha_bytes(t))
    return h.hexdigest()


def load_harness(path: str):
    """The eval.py module (get_model, get_dataset, optional score)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found")
    name = f"truestar_eval_{abs(hash(os.path.abspath(path)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    for fn in ("get_model", "get_dataset"):
        if not hasattr(mod, fn):
            raise ValueError(f"[TS020] {path} must define {fn}()")
    return mod


def default_score(outputs: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    """Top 1 accuracy and mean negative log likelihood of the label, for (N, classes) outputs.

    Args:
        outputs: float64 logits, (N, classes).
        labels: int64 class ids, (N,).

    Returns:
        {"accuracy": ..., "nll": ...}.

    Example:
        >>> import torch
        >>> default_score(torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
        ...               torch.tensor([0, 0]))["accuracy"]
        0.5
    """
    lp = torch.log_softmax(outputs.double(), dim=-1)
    acc = (outputs.argmax(-1) == labels).double().mean().item()
    nll = -lp.gather(-1, labels.long().unsqueeze(-1)).mean().item()
    return {"accuracy": acc, "nll": nll}


def _runner(model, x0: torch.Tensor, engine: str, device: str, dtype: str) -> Tuple[Callable, str]:
    """A callable batch -> outputs on `device`, and the mode label."""
    import copy

    if engine == "eager":
        m = copy.deepcopy(model).to(device).eval()

        def eager(xb):
            with torch.no_grad():
                return m(xb.to(device))
        return eager, "eager"
    from . import ir
    from .compiler import compile_program

    B = torch.export.Dim("B", min=1, max=1 << 20)
    prog = ir.import_module(copy.deepcopy(model).cpu().eval(), (x0[:2].cpu(),),
                            dynamic_shapes=({0: B},))
    gpu = device.startswith("cuda")
    cp = compile_program(prog, "cuda" if gpu else "cpu", dtype,
                         **(dict(same_bits=True) if gpu else dict(deterministic=True)))

    def compiled(xb):
        with torch.no_grad():
            return cp([xb.to(device)])[0]
    return compiled, "same_bits" if gpu else "cpu_deterministic"


def evaluate(harness_path: str, device: str = "cuda", batch_sizes: Sequence[int] = (32,),
             engine: str = "truestar", float64: bool = True) -> Dict[str, Any]:
    """Run the harness at each batch size and build the certificate document.

    Args:
        harness_path: eval.py.
        device: cuda (an NVIDIA or AMD GPU) or cpu.
        batch_sizes: batch sizes to run; all must give the same bits for `invariant` to be true.
        engine: "truestar" (compiled, same_bits on a GPU) or "eager" (plain PyTorch, for contrast).
        float64: also compare with a float64 CPU run (error and argmax decisions).

    Returns:
        The certificate document (a dict; `write` saves it).
    """
    mod = load_harness(harness_path)
    torch.manual_seed(0)
    model = mod.get_model().eval()
    x, y = mod.get_dataset()
    from .check import _model_dtype

    dtype = str(_model_dtype(model)).replace("torch.", "")
    run, mode = _runner(model, x, engine, device, dtype)
    outs: Dict[int, torch.Tensor] = {}
    for bs in batch_sizes:
        parts = [run(x[i:i + bs]).detach().cpu() for i in range(0, x.shape[0], bs)]
        outs[bs] = torch.cat(parts, 0)
    hashes = {bs: _sha(o) for bs, o in outs.items()}
    out = outs[batch_sizes[0]]
    score = getattr(mod, "score", default_score)
    metrics = {k: float(v) for k, v in score(out.double(), y).items()}
    state = {k: _sha(v) for k, v in model.state_dict().items()}
    doc: Dict[str, Any] = {
        "format": FORMAT, "version": VERSION,
        "identity": {
            "harness_sha256": hashlib.sha256(open(harness_path, "rb").read()).hexdigest(),
            "weights_sha256": hashlib.sha256(json.dumps(state, sort_keys=True).encode())
            .hexdigest(),
            "data_sha256": _sha(x, y), "engine": engine, "mode": mode, "dtype": dtype,
            "examples": int(x.shape[0])},
        "result": {"outputs_sha256": hashes[batch_sizes[0]], "metrics": metrics,
                   "example_hashes": [hashlib.sha256(_sha_bytes(out[i])).hexdigest()[:16]
                                      for i in range(out.shape[0])]},
        "evidence": {"batch_sizes": list(batch_sizes),
                     "batch_hashes": {str(k): v for k, v in hashes.items()},
                     "invariant": len(set(hashes.values())) == 1},
        "environment": _environment(device),
    }
    from . import __version__

    doc["identity"]["truestar_version"] = __version__
    if float64:
        import copy

        m64 = copy.deepcopy(model).cpu().double()      # host first: a device float64 copy fails on Metal (test_metal)
        with torch.no_grad():
            ref = torch.cat([m64(x[i:i + 256].double()) for i in range(0, x.shape[0], 256)], 0)
        o = out.double()
        doc["evidence"]["float64"] = {
            "max_abs_error": float((o - ref).abs().max()),
            "max_rel_error": float(((o - ref).abs().max() / ref.abs().max().clamp_min(1e-300))),
            "argmax_equal": int((o.argmax(-1) == ref.argmax(-1)).sum()) if o.dim() > 1 else None,
            "metrics_float64": {k: float(v) for k, v in score(ref, y).items()}}
    doc["certificate_id"] = certificate_id(doc)
    return doc


def _environment(device: str) -> Dict[str, Any]:
    d = {"device": device, "torch": torch.__version__, "cuda": torch.version.cuda,
         "hip": getattr(torch.version, "hip", None)}
    if device.startswith("cuda") and torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
    return d


def _same_number(a, b) -> bool:
    """Equal floats, NaN equal to NaN (a NaN metric repeats bit for bit), bitwise via repr."""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    return a == b


def certificate_id(doc: Dict[str, Any]) -> str:
    """sha256 of the identity, the outputs hash and the metrics of a certificate document.

    Args:
        doc: a certificate document.

    Returns:
        A hex digest; `check` compares it with the stored certificate_id.
    """
    return hashlib.sha256(json.dumps(
        [doc["identity"], doc["result"]["outputs_sha256"], doc["result"]["metrics"]],
        sort_keys=True).encode()).hexdigest()


def check(cert: Dict[str, Any], harness_path: str, device: str = "cuda",
          batch_sizes: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Rerun the harness here and compare with a certificate.

    Args:
        cert: a certificate document.
        harness_path: eval.py.
        device: where to rerun.
        batch_sizes: batch sizes to rerun with (default: the certificate's).

    Returns:
        {"reproduced": bool, "reasons": [...], "first_example": index or None, "here": the new
        document}.
    """
    ident = cert["identity"]
    here = evaluate(harness_path, device, batch_sizes or cert["evidence"]["batch_sizes"],
                    ident["engine"], float64=False)
    reasons = []
    for k in ("harness_sha256", "weights_sha256", "data_sha256", "dtype", "examples"):
        if here["identity"][k] != ident[k]:
            reasons.append(f"{k} differs: the rerun is not of the same evaluation")
    if here["identity"]["mode"] != ident["mode"]:
        reasons.append(f"mode {here['identity']['mode']} here against {ident['mode']} in the "
                       f"certificate (same_bits needs a GPU on both sides)")
    first = None
    if here["result"]["outputs_sha256"] != cert["result"]["outputs_sha256"]:
        a, b = cert["result"]["example_hashes"], here["result"]["example_hashes"]
        first = next((i for i, (p, q) in enumerate(zip(a, b)) if p != q), None)
        n = sum(p != q for p, q in zip(a, b))
        reasons.append(f"outputs differ: {n} of {len(a)} examples, first at example {first}")
    if not here["evidence"]["invariant"]:
        reasons.append("the batch sizes give different bits here")
    cm, hm = cert["result"]["metrics"], here["result"]["metrics"]
    bad = [k for k in sorted(set(cm) | set(hm)) if not _same_number(cm.get(k), hm.get(k))]
    if bad:
        reasons.append("metrics differ: " + ", ".join(f"{k} {cm.get(k)!r} -> {hm.get(k)!r}"
                                                      for k in bad))
    if certificate_id(cert) != cert.get("certificate_id"):
        reasons.append("certificate_id does not match the certificate's own contents (edited)")
    return {"reproduced": not reasons, "reasons": reasons, "first_example": first, "here": here}


def _sizes(s: Optional[str]) -> Optional[List[int]]:
    return [int(v) for v in s.split(",") if v.strip()] if s else None


def run(a) -> int:
    """`truestar evalcert` (called from truestar.cli). run: 0 written, 1 not invariant (nothing
    written); check: 0 reproduced, 1 not; 2 on an error."""
    from .agent import _envelope, dumps, error_to_agent, exception_code

    agent = a.format == "agent"
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    quiet = contextlib.redirect_stdout(sys.stderr) if agent else contextlib.nullcontext()
    try:
        with quiet:
            if a.cert_cmd == "run":
                doc = evaluate(a.harness, dev, _sizes(a.batch_sizes), a.engine)
                ok = doc["evidence"]["invariant"] or a.allow_variant
                if ok:
                    with open(a.output, "w", encoding="utf-8") as f:
                        json.dump(doc, f, indent=1)
                res = {"written": a.output if ok else None, "certificate": doc}
                code = 0 if ok else 1
            else:
                with open(a.certificate, encoding="utf-8") as f:
                    cert = json.load(f)
                if cert.get("format") != FORMAT:
                    raise ValueError(f"{a.certificate} is not a truestar evaluation certificate")
                res = check(cert, a.harness, dev, _sizes(a.batch_sizes))
                code = 0 if res["reproduced"] else 1
    except Exception as exc:
        if agent:
            d = error_to_agent(*exception_code(exc), a.harness)
            d["command"] = "evalcert"
            print(dumps(d))
        else:
            print("error [{}]: {}".format(*exception_code(exc)), file=sys.stderr)
        return 2
    env = _envelope("ok" if code == 0 else "divergent", code)
    env["command"] = "evalcert " + a.cert_cmd
    env.update(res)
    if agent:
        print(dumps(env))
    elif a.cert_cmd == "run":
        d = res["certificate"]
        ev = d["evidence"]
        print(f"truestar evalcert: {'WRITTEN ' + a.output if res['written'] else 'NOT WRITTEN'}: "
              f"{d['identity']['examples']} examples, mode {d['identity']['mode']}, metrics "
              f"{d['result']['metrics']}")
        print(f"  batch sizes {ev['batch_sizes']}: " + ("same bits" if ev["invariant"] else
                                                       "DIFFERENT bits " + str(ev["batch_hashes"])))
        if "float64" in ev:
            f = ev["float64"]
            print(f"  vs float64: max abs error {f['max_abs_error']:.3g}, argmax equal "
                  f"{f['argmax_equal']} of {d['identity']['examples']}")
        print(f"  outputs sha256 {d['result']['outputs_sha256'][:16]}..., certificate "
              f"{d['certificate_id'][:16]}...")
    else:
        print("truestar evalcert check: " + ("REPRODUCED bit for bit" if res["reproduced"] else
                                             "NOT REPRODUCED"))
        for r in res["reasons"]:
            print("  " + r)
        e = res["here"]["environment"]
        print(f"  here: {e.get('gpu') or e['device']}, torch {e['torch']}")
    if getattr(a, "json_path", None):
        with open(a.json_path, "w", encoding="utf-8") as fh:
            fh.write(dumps(env))
    return code
