"""Run manifests and bit equality certificates.

A run manifest names everything a result depends on, so a reviewer can rebuild it: the Truestar,
torch, Triton, CUDA and driver versions, the GPU and its SM count, the kernel generator versions,
the TRUESTAR_* switches that were set, the sha256 of every input file and tensor, and the float64
receipt of each compiled program (did its first call pass the float64 check, and its largest error).

A bit equality certificate adds the evidence: the program runs several times, the sha256 of every
output's bytes is recorded per run, and the certificate says whether every run gave the same bits.
``verify_certificate`` reruns later, in any process, and compares with the recorded digest; it also
lists which manifest fields differ, because the bits are claimed only for the same environment
(docs/CROSS_CHIP.md says when other GPUs give the same bits).

    truestar manifest -o manifest.json
    truestar certify model.py --device cpu --runs 3 -o cert.json      # get_model(), get_inputs()
    truestar certify model.py --device cpu --verify cert.json          # exit 0 same bits, 1 not, 2 refused

Python:

    from truestar import manifest
    m = manifest.run_manifest(files=["data.safetensors"], programs=[cp])
    cert = manifest.certify(lambda: cp(inputs), runs=3, programs=[cp])
    manifest.verify_certificate(cert, lambda: cp(inputs))["same_bits"]
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

MANIFEST_SCHEMA = "truestar.manifest/1"
CERT_SCHEMA = "truestar.bitcert/1"
CODE_NOT_EQUAL, CODE_MISMATCH = "TS1990", "TS1991"


def _file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(p) -> str:
    """A file's path relative to the working folder, with forward slashes (its own name on another drive)."""
    p = os.fspath(p)
    try:
        r = os.path.relpath(os.path.realpath(p))
    except ValueError:
        r = os.path.basename(p)
    return r.replace(os.sep, "/")


def tensor_digest(t) -> Dict[str, Any]:
    """The sha256 of a tensor's bytes in row major order, with its dtype and shape.

    Args:
        t: a torch tensor (any device; copied to the CPU to hash).
    Returns:
        {"dtype": str, "shape": list, "sha256": hex str}.
    Example:
        import torch
        from truestar.manifest import tensor_digest

        a = tensor_digest(torch.tensor([1.0, 2.0]))
        assert a == tensor_digest(torch.tensor([1.0, 2.0])) and a["shape"] == [2]
        assert a["sha256"] != tensor_digest(torch.tensor([1.0, -2.0]))["sha256"]
        assert tensor_digest(torch.tensor([0.0]))["sha256"] != tensor_digest(torch.tensor([-0.0]))["sha256"]
    """
    import torch
    c = t.detach().to("cpu").contiguous()
    if c.dtype == torch.bool:
        c = c.to(torch.uint8)
    data = c.reshape(-1).view(torch.uint8).numpy().tobytes() if c.numel() else b""   # 0 dim too
    return {"dtype": str(t.dtype).replace("torch.", ""), "shape": list(t.shape),
            "sha256": hashlib.sha256(data).hexdigest()}


def _leaves(obj) -> List[Any]:
    import torch
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, dict):
        return [x for k in sorted(obj) for x in _leaves(obj[k])]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in _leaves(v)]
    return []


def receipts(programs: Iterable[Any]) -> List[Dict[str, Any]]:
    """The float64 receipt of compiled programs: verified on the first call, largest error, the region
    error, and the program's name.

    Args:
        programs: CompiledProgram objects (``compile_program`` results or an executor's ``programs``).
    Returns:
        a list of dicts, one per program that ran its check (``max_error`` not None).
    """
    out = []
    for cp in programs or []:
        err = getattr(cp, "max_error", None)
        if err is None:
            continue
        prog = getattr(cp, "program", None)
        out.append({"program": getattr(prog, "name", "") if prog is not None else "",
                    "verified": bool(getattr(cp, "verified", False)), "max_error": float(err),
                    "max_region_error": float(getattr(cp, "max_region_error", 0.0) or 0.0)})
    return out


def kernel_versions() -> Dict[str, Any]:
    """The versions of Truestar's kernel generators: a change in any of them can change bits.

    Returns:
        a dict name -> version.
    """
    out: Dict[str, Any] = {}
    try:
        from .kernel import compiler as kc
        out.update(codegen=kc.CODEGEN_VERSION, unroll=kc.UNROLL_VERSION, multi_output=kc.MULTI_OUTPUT_VERSION)
    except Exception as e:  # noqa: BLE001 - a backend that does not import here is named, not fatal
        out["codegen_error"] = f"{type(e).__name__}: {e}"[:200]
    try:
        from .kernel import cpu_backend
        out["cpu_tile"] = cpu_backend.TILE_VERSION
    except Exception as e:  # noqa: BLE001 - numba missing: no CPU kernels
        out["cpu_tile_error"] = f"{type(e).__name__}: {e}"[:200]
    try:
        from .kernel import tune
        out["tune"] = tune.TUNE_VERSION
    except Exception:  # noqa: BLE001
        pass
    from .ir import serialize
    out["tsx_format"] = serialize.FORMAT_VERSION
    return out


def run_manifest(*, files: Sequence[str] = (), tensors: Optional[Dict[str, Any]] = None,
                 programs: Iterable[Any] = (), seed: Optional[int] = None,
                 extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Everything a result depends on, as a JSON ready dict.

    Args:
        files: input files to hash (data, weights, configs), a sequence of str, default empty.
        tensors: input tensors to hash by name, a dict, default None.
        programs: compiled programs whose float64 receipts to record, default empty.
        seed: the run's seed, an int, default None.
        extra: more fields (for example ``lm.info.load_check``), a dict, default None.
    Returns:
        a dict with "schema", "created_utc", "environment", "settings", "switches", "kernelset"
        (truestar.kernelset.record: the kernel set ID and the bit settings gate), "kernels",
        "inputs" ({"files": {path relative to the working folder: sha256}, "tensors": {name: digest}}), "receipts", "seed", "extra".
    Example:
        import torch
        from truestar import manifest

        m = manifest.run_manifest(tensors={"x": torch.ones(2)}, seed=0)
        assert m["schema"] == "truestar.manifest/1" and m["environment"]["truestar"]
        assert m["inputs"]["tensors"]["x"]["shape"] == [2] and m["seed"] == 0
    """
    from . import kernelset, switches
    from .fingerprint.run import environment, global_settings
    env = environment()
    sw = {k: v for k, (v, _) in switches.active().items()}
    return {
        "schema": MANIFEST_SCHEMA,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": env,
        "settings": global_settings(),
        "switches": sw,
        "kernelset": kernelset.record(),
        "kernels": kernel_versions(),
        # {path relative to the working folder: sha256}: two files of one name in different folders, and
        # two files with identical bytes, stay separate entries
        "inputs": {"files": {_rel(p): _file_sha(os.fspath(p)) for p in files},
                   "tensors": {k: tensor_digest(v) for k, v in (tensors or {}).items()}},
        "receipts": receipts(programs),
        "seed": seed,
        "extra": dict(extra or {}),
    }


def _outputs_digest(outs) -> Dict[str, Any]:
    leaves = _leaves(outs)
    per = [tensor_digest(t) for t in leaves]
    h = hashlib.sha256()
    for d in per:
        h.update(json.dumps(d, sort_keys=True).encode())
    return {"outputs": per, "sha256": h.hexdigest()}


def certify(fn: Callable[[], Any], *, runs: int = 2, programs: Iterable[Any] = (), files: Sequence[str] = (),
            tensors: Optional[Dict[str, Any]] = None, seed: Optional[int] = None,
            label: str = "") -> Dict[str, Any]:
    """Run ``fn()`` ``runs`` times and certify whether every run gave the same bits.

    Args:
        fn: a function of no arguments returning a tensor or nested lists, tuples and dicts of tensors.
        runs: keyword, how many runs, an int >= 2, default 2.
        programs: keyword, compiled programs whose float64 receipts go in the manifest, default empty
            (read after the runs, so first call checks made by ``fn`` are included).
        files: keyword, input files for the manifest, default empty.
        tensors: keyword, input tensors for the manifest, default None.
        seed: keyword, the run's seed for the manifest, default None.
        label: keyword, a name for what was run, a str, default "".
    Returns:
        a certificate dict: "schema", "label", "runs" (each {"sha256", "outputs"}), "bit_equal" (bool),
        "digest" (the outputs' sha256 when bit_equal, else None), "first_difference" (None or
        {"run", "output"}), "manifest".
    Raises:
        ValueError: when runs < 2 or ``fn`` returns no tensor.
    Example:
        import torch
        from truestar import manifest

        x = torch.arange(8.0)
        cert = manifest.certify(lambda: (x * 3).sum(), runs=3, label="sum")
        assert cert["bit_equal"] and cert["digest"] == cert["runs"][0]["sha256"]
        assert manifest.verify_certificate(cert, lambda: (x * 3).sum())["same_bits"]
        state = {"n": 0}

        def drifting():
            state["n"] += 1
            return x + state["n"]

        bad = manifest.certify(drifting, runs=2)
        assert not bad["bit_equal"] and bad["first_difference"] == {"run": 1, "output": 0}
    """
    if runs < 2:
        raise ValueError("[TS021] certify needs runs >= 2 to compare")
    rec = []
    for _ in range(runs):
        d = _outputs_digest(fn())
        if not d["outputs"]:
            raise ValueError("[TS023] certify: fn() returned no tensor")
        rec.append(d)
    first = None
    for i, r in enumerate(rec[1:], 1):
        if r["sha256"] != rec[0]["sha256"]:
            j = next((k for k, (a, b) in enumerate(zip(r["outputs"], rec[0]["outputs"])) if a != b),
                     min(len(r["outputs"]), len(rec[0]["outputs"])))
            first = {"run": i, "output": j}
            break
    equal = first is None
    return {"schema": CERT_SCHEMA, "label": label, "runs": rec, "bit_equal": equal,
            "digest": rec[0]["sha256"] if equal else None, "first_difference": first,
            "manifest": run_manifest(files=files, tensors=tensors, programs=programs, seed=seed)}


_ENV_KEYS = ("truestar", "torch", "triton", "cuda_runtime", "driver", "gpu", "capability", "sm_count", "platform")


def _recompute(cert: Dict[str, Any]) -> str:
    """The certificate's digest recomputed from its runs; ValueError when the runs disagree or a run's
    sha256 is not the hash of its outputs (an edited file: the JSON is not signed)."""
    runs = cert.get("runs") or []
    if not runs:
        raise ValueError("[TS2242] the certificate holds no runs")
    shas = []
    for i, r in enumerate(runs):
        h = hashlib.sha256()
        for d in r.get("outputs", []):
            h.update(json.dumps(d, sort_keys=True).encode())
        if h.hexdigest() != r.get("sha256"):
            raise ValueError(f"TS1991 run {i} of the certificate: its sha256 is not the hash of its outputs "
                             f"(the file was edited)")
        shas.append(r["sha256"])
    if len(set(shas)) != 1:
        raise ValueError(f"TS1990 the certificate's own runs gave different bits; there is no digest to "
                         f"verify against")
    if cert.get("digest") != shas[0]:
        raise ValueError(f"TS1991 the certificate's digest is not the hash of its runs (the file was edited)")
    return shas[0]


def verify_certificate(cert: Dict[str, Any], fn: Callable[[], Any], *, files: Sequence[str] = (),
                       tensors: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rerun ``fn()`` once and compare its bits with a certificate.

    The certificate is a plain JSON file, not signed: its digest is recomputed from its runs and the runs
    must agree, so an edited file is refused, but a file rewritten as a whole is not detectable here (a
    release attests its certificate, docs/RELEASES.md).

    Args:
        cert: a certificate from ``certify`` (or read from its JSON file).
        fn: the same computation, a function of no arguments.
        files: keyword, the input files now, compared with the certificate's recorded hashes; default empty.
        tensors: keyword, the input tensors now, compared by name; default None.
    Returns:
        {"same_bits": bool, "digest": the new sha256, "expected": the certificate's digest,
        "differing_outputs": [indices], "environment_changes": {field: [certified, now]},
        "kernel_changes": {field: [certified, now]}, "input_changes": {name: [certified, now]},
        "kernelset_change": {"id" or "effective_id": [certified, now]} (empty when the certificate has no
        kernel set record)}. Bits are claimed only for the same environment:
        a difference with environment or kernel changes listed may be expected (docs/CROSS_CHIP.md).
    Raises:
        ValueError: when the certificate is not one (wrong schema) or records no common digest (its
            own runs differed, TS1990).
    """
    if cert.get("schema") != CERT_SCHEMA:
        raise ValueError(f"[TS2242] not a Truestar bit equality certificate (schema {cert.get('schema')!r})")
    if not cert.get("bit_equal"):
        raise ValueError(f"TS1990 the certificate's own runs gave different bits; there is no digest "
                         f"to verify against (first difference {cert.get('first_difference')})")
    expected = _recompute(cert)
    rec = cert.get("manifest", {}).get("inputs", {})
    inp: Dict[str, Any] = {}
    recorded = rec.get("files", {})
    now = {_rel(p): _file_sha(os.fspath(p)) for p in files}
    if now:
        for name in sorted(set(recorded) | set(now)):   # one entry per file, never merged
            old, new = recorded.get(name), now.get(name)
            if old != new:
                inp[name] = [old, new]
    for k, v in (tensors or {}).items():
        old, new = rec.get("tensors", {}).get(k), tensor_digest(v)
        if old != new:
            inp[k] = [old, new]
    now = _outputs_digest(fn())
    old = cert["runs"][0]["outputs"]
    diff = [i for i, (a, b) in enumerate(zip(now["outputs"], old)) if a != b]
    if len(now["outputs"]) != len(old):
        diff.append(min(len(now["outputs"]), len(old)))
    from .fingerprint.run import environment
    env_now = environment()
    env_old = cert.get("manifest", {}).get("environment", {})
    env_changes = {k: [env_old.get(k), env_now.get(k)] for k in _ENV_KEYS if env_old.get(k) != env_now.get(k)}
    k_old = cert.get("manifest", {}).get("kernels", {})
    k_now = kernel_versions()
    k_changes = {k: [k_old.get(k), k_now.get(k)] for k in sorted(set(k_old) | set(k_now)) if k_old.get(k) != k_now.get(k)}
    from . import kernelset
    ks_old = cert.get("manifest", {}).get("kernelset") or {}
    ks_changes: Dict[str, Any] = {}
    if ks_old:     # certificates written before the kernel set ID have none to compare
        ks_now = kernelset.record()
        ks_changes = {k: [ks_old.get(k), ks_now.get(k)] for k in ("id", "effective_id")
                      if ks_old.get(k) != ks_now.get(k)}
    return {"same_bits": now["sha256"] == expected, "digest": now["sha256"], "expected": expected,
            "input_changes": inp,
            "differing_outputs": diff, "environment_changes": env_changes, "kernel_changes": k_changes,
            "kernelset_change": ks_changes}


# --------------------------------------------------------------------------- command line


def add_parsers(sub) -> None:
    """``truestar manifest`` and ``truestar certify`` (kept apart so building the parser does not import torch).

    Args:
        sub: the argparse subparsers object.
    """
    m = sub.add_parser("manifest", help="write a run manifest: versions, GPU, kernel generators, switches, "
                                        "input hashes (docs/RELEASES.md)")
    m.add_argument("files", nargs="*", help="input files to hash")
    m.add_argument("-o", "--output", help="write the JSON here (default: print it)")
    c = sub.add_parser("certify", help="run a model file's compiled program several times and certify that "
                                       "every run gives the same bits, or --verify an earlier certificate")
    c.add_argument("model", help="python file with get_model() and get_inputs()")
    c.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    c.add_argument("--dtype", default="float32", help="the compiled program's dtype (default float32)")
    c.add_argument("--runs", type=int, default=2, help="runs to compare, at least 2 (default 2)")
    c.add_argument("-o", "--output", help="write the certificate here (default: print it)")
    c.add_argument("--verify", metavar="CERT", help="rerun once and compare with this certificate")
    from .prreceipt import add_flag

    add_flag(c)


def _model_fn(a):
    import torch

    from . import ir
    from .cli import _load
    from .compiler.executor import compile_program
    model, inputs, kwargs = _load(a.model)
    if kwargs:
        raise ValueError("[TS021] certify takes positional tensor inputs only; get_kwargs() is not supported")
    if isinstance(inputs, torch.Tensor):
        inputs = (inputs,)
    model = model.eval()
    prog = ir.import_module(model, tuple(inputs), name=os.path.splitext(os.path.basename(a.model))[0])
    cp = compile_program(prog, a.device, a.dtype, deterministic=True)
    dev = [t.to(a.device) for t in inputs]
    return cp, dev, (lambda: cp(dev))


def run_cli(a) -> int:
    """Run ``truestar manifest`` or ``truestar certify``.

    Args:
        a: the parsed arguments.
    Returns:
        the exit code: 0 done (certify: same bits), 1 bits differ, 2 usage or load error.
    """
    if a.cmd == "manifest":
        doc = run_manifest(files=a.files)
    else:
        try:
            cp, dev, fn = _model_fn(a)
            if a.verify:
                with open(a.verify, encoding="utf-8") as f:
                    cert = json.load(f)
                doc = verify_certificate(cert, fn, files=[a.model],
                                         tensors={f"input{i}": t for i, t in enumerate(dev)})
            else:
                doc = certify(fn, runs=a.runs, programs=[cp], files=[a.model],
                              tensors={f"input{i}": t for i, t in enumerate(dev)}, label=os.path.basename(a.model))
        except (ValueError, TypeError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        from .prreceipt import note

        if a.verify:
            note({"same_bits": doc["same_bits"], "digest": doc["digest"], "expected": doc["expected"],
                  "differing_outputs": doc["differing_outputs"]})
        else:
            note({"bit_equal": doc["bit_equal"], "digest": doc["digest"], "runs": len(doc["runs"]),
                  "first_difference": doc["first_difference"]})
    text = json.dumps(doc, indent=1, default=str)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    if a.cmd == "certify":
        ok = doc.get("same_bits") if a.verify else doc.get("bit_equal")
        if not ok:
            code = CODE_MISMATCH if a.verify else CODE_NOT_EQUAL
            print(f"{code} {'the rerun differs from the certificate' if a.verify else 'the runs gave different bits'}",
                  file=sys.stderr)
        return 0 if ok else 1
    return 0


__all__ = ["run_manifest", "certify", "verify_certificate", "tensor_digest", "receipts", "kernel_versions",
           "MANIFEST_SCHEMA", "CERT_SCHEMA"]
