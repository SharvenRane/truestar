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
             engine: str = "truestar", float64: bool = True, runs: int = 1) -> Dict[str, Any]:
    """Run the harness at each batch size and build the certificate document.

    Args:
        harness_path: eval.py.
        device: cuda (an NVIDIA or AMD GPU) or cpu.
        batch_sizes: batch sizes to run; all must give the same bits for `invariant` to be true.
        engine: "truestar" (compiled, same_bits on a GPU) or "eager" (plain PyTorch, for contrast).
        float64: also compare with a float64 CPU run (error and argmax decisions).
        runs: above 1, also run the eval that many times at every batch size (zero spread mode, seed
            0 before every pass) and record ``evidence.spread``; `invariant` then also needs spread 0.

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
    if runs > 1:
        sp = _passes(run, x, batch_sizes, runs, 0, score, y)
        doc["evidence"]["spread"] = {k: sp[k] for k in ("runs", "seed", "spread_zero", "first_moved",
                                                        "metric_spread", "code")}
        doc["evidence"]["invariant"] = doc["evidence"]["invariant"] and sp["spread_zero"]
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
    body = [doc["identity"], doc["result"]["outputs_sha256"], doc["result"]["metrics"]]
    if "replay" in doc:     # an attached agent log digest (attach_agent_log) is part of the identity
        body.append(doc["replay"])
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def attach_agent_log(doc: Dict[str, Any], log_path: str) -> Dict[str, Any]:
    """Carry an agent log's digest in a certificate (the run whose score it certifies), and renew its id.

    Args:
        doc: a certificate document.
        log_path: an agent log (truestar.agentlog); its integrity is checked first (TS2743).

    Returns:
        ``doc`` with ``replay`` = {"agent_log_sha256", "head", "steps"} and a new ``certificate_id``.
    """
    from . import agentlog

    doc["replay"] = agentlog.digest(log_path)
    doc["certificate_id"] = certificate_id(doc)
    return doc


def _passes(run: Callable, x: torch.Tensor, batch_sizes: Sequence[int], runs: int, seed: int,
            score: Callable, y: torch.Tensor) -> Dict[str, Any]:
    """Every (run, batch size) pass of the eval, compared with the first: spread 0 or the first sample
    that moved."""
    base_hashes: Optional[List[str]] = None
    base_metrics: Dict[str, float] = {}
    lo: Dict[str, float] = {}
    hi: Dict[str, float] = {}
    moved: List[Dict[str, Any]] = []
    passes = []
    for r in range(runs):
        for bs in batch_sizes:
            torch.manual_seed(seed)
            out = torch.cat([run(x[i:i + bs]).detach().cpu() for i in range(0, x.shape[0], bs)], 0)
            hashes = [hashlib.sha256(_sha_bytes(out[i])).hexdigest()[:16] for i in range(out.shape[0])]
            metrics = {k: float(v) for k, v in score(out.double(), y).items()}
            passes.append({"run": r, "batch_size": bs, "outputs_sha256": _sha(out)})
            for k, v in metrics.items():
                lo[k], hi[k] = min(lo.get(k, v), v), max(hi.get(k, v), v)
            if base_hashes is None:
                base_hashes, base_metrics = hashes, metrics
                continue
            diff = [i for i, (p, q) in enumerate(zip(base_hashes, hashes)) if p != q]
            if diff:
                moved.append({"run": r, "batch_size": bs, "first_sample": diff[0], "samples_moved": len(diff)})
    first = min(moved, key=lambda m: (m["first_sample"], m["run"])) if moved else None
    return {"runs": runs, "batch_sizes": list(batch_sizes), "seed": seed, "passes": passes,
            "spread_zero": not moved, "first_moved": first, "moved": moved,
            "metrics": base_metrics, "metric_spread": {k: hi[k] - lo[k] for k in lo},
            "code": "TS2750" if not moved else "TS2751"}


def spread(harness_path: str, device: str = "cpu", runs: int = 3, batch_sizes: Sequence[int] = (1, 7),
           engine: str = "truestar", seed: int = 0) -> Dict[str, Any]:
    """Zero spread eval mode: run the eval ``runs`` times at every batch size and state the spread.

    Every pass reseeds torch with ``seed`` and runs the examples in their fixed order; each pass's
    per example output hashes are compared with the first pass's. The spread is exactly 0 when every
    output bit of every pass agrees, else the first sample that moved is named with its run and batch
    size (TS2751), and the metric spread is the largest minus the smallest value of each metric.

    Args:
        harness_path: eval.py (get_model, get_dataset, optional score).
        device: cpu or cuda.
        runs: passes per batch size (at least 2).
        batch_sizes: batch sizes, each run at every pass.
        engine: "truestar" (compiled, as evalcert run) or "eager" (plain PyTorch, for contrast).
        seed: the torch seed set before every pass (recorded).

    Returns:
        {"format", "identity", "spread_zero", "first_moved", "moved", "metrics", "metric_spread",
        "passes", "runs", "batch_sizes", "seed", "code"}.
    """
    if runs < 2 or not batch_sizes:
        raise ValueError(f"[TS021] spread needs at least 2 runs and one batch size, got runs={runs}, "
                         f"batch sizes {list(batch_sizes)}")
    mod = load_harness(harness_path)
    torch.manual_seed(seed)
    model = mod.get_model().eval()
    x, y = mod.get_dataset()
    from .check import _model_dtype

    dtype = str(_model_dtype(model)).replace("torch.", "")
    run, mode = _runner(model, x, engine, device, dtype)
    rep = _passes(run, x, batch_sizes, runs, seed, getattr(mod, "score", default_score), y)
    rep["format"] = "truestar-eval-spread"
    rep["identity"] = {"harness_sha256": hashlib.sha256(open(harness_path, "rb").read()).hexdigest(),
                       "data_sha256": _sha(x, y), "engine": engine, "mode": mode, "dtype": dtype,
                       "examples": int(x.shape[0])}
    rep["environment"] = _environment(device)
    return rep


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
            if a.cert_cmd == "spread":
                res = spread(a.harness, dev, a.runs, _sizes(a.batch_sizes), a.engine, a.seed)
                code = 0 if res["spread_zero"] else 1
            elif a.cert_cmd == "run":
                doc = evaluate(a.harness, dev, _sizes(a.batch_sizes), a.engine, runs=a.runs)
                if a.agent_log:
                    attach_agent_log(doc, a.agent_log)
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
    elif a.cert_cmd == "spread":
        npass = len(res["passes"])
        if res["spread_zero"]:
            print(f"truestar evalcert spread: ZERO SPREAD ({res['code']}): {npass} passes ({res['runs']} runs x "
                  f"batch sizes {res['batch_sizes']}), every output bit equal, seed {res['seed']}")
        else:
            m = res["first_moved"]
            print(f"truestar evalcert spread: NONZERO SPREAD ({res['code']}): sample {m['first_sample']} moved "
                  f"first (run {m['run']}, batch size {m['batch_size']}); {len(res['moved'])} of "
                  f"{npass - 1} passes differ from the first")
        print(f"  metrics {res['metrics']}, spread {res['metric_spread']}")
    elif a.cert_cmd == "run":
        d = res["certificate"]
        ev = d["evidence"]
        print(f"truestar evalcert: {'WRITTEN ' + a.output if res['written'] else 'NOT WRITTEN'}: "
              f"{d['identity']['examples']} examples, mode {d['identity']['mode']}, metrics "
              f"{d['result']['metrics']}")
        same = len(set(ev["batch_hashes"].values())) == 1
        print(f"  batch sizes {ev['batch_sizes']}: " + ("same bits" if same else
                                                       "DIFFERENT bits " + str(ev["batch_hashes"])))
        if "spread" in ev:
            s = ev["spread"]
            print(f"  {s['runs']} runs: " + ("spread 0" if s["spread_zero"] else
                                            f"NONZERO spread, sample {s['first_moved']['first_sample']} moved first"))
        if "replay" in d:
            print(f"  agent log {d['replay']['agent_log_sha256'][:16]}..., {d['replay']['steps']} steps")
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
