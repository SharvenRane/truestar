"""The numerics predicate: a signed receipt for a served or compiled output (docs/ATTEST.md, "numerics v1").

It says: these output bytes were produced from this model artifact by this executor on this device,
under this contract (the Truestar version and the kernel set ID of the code that computed them), and
were checked against the float64 reference interpreter on the same inputs with this bound, and the
worst relative error was this. The in-toto statement's subjects are the output file(s) by sha256;
the predicate holds:

* ``contract``: ``truestar_version``, ``kernelset_id`` and ``effective_id`` (:mod:`truestar.kernelset`);
* ``model``: the artifact file's subject style name, its sha256 and the program hash from its header;
* ``check``: ``reference`` (``float64``), ``metric`` (``max_rel_error``: per output, the largest
  absolute difference divided by the output's largest float64 magnitude), ``bound``, ``worst_error``,
  ``per_output`` (name and error of each output), ``problem`` (why an output could not be compared,
  else empty) and ``verdict``: ``PASS`` when there is no problem and ``worst_error <= bound``, else
  ``FAIL``;
* ``executor`` and ``device``.

A FAIL is signed as it is: the receipt records what happened, and ``truestar attest numerics`` exits 1
for it. :func:`check_predicate` (run by ``verify``) refuses a predicate whose verdict does not follow
from its own numbers (TS2128). With files, ``verify`` also checks the model file's sha256 when the
file is under the root (TS2123 when it differs).

:func:`measure` runs an artifact (torch); everything else here needs only the standard library.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence

from .envelope import AttestError, PREDICATE_TYPES, _canon, _subject_name, file_sha256, sign_payload, STATEMENT_TYPE

KIND = "numerics"
METRIC = "max_rel_error"
VERDICTS = ("PASS", "FAIL")


def verdict_of(worst_error: Optional[float], bound: float, problem: str = "") -> str:
    """The verdict a check gives: PASS when nothing failed to compare and the worst error is within the bound.

    Args:
        worst_error: the largest per output relative error (None when an output could not be compared).
        bound: the bound.
        problem: why an output could not be compared, or empty.

    Returns:
        ``"PASS"`` or ``"FAIL"``.
    """
    if problem or worst_error is None:
        return "FAIL"
    return "PASS" if worst_error <= bound else "FAIL"


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_predicate(pred: Dict[str, Any]) -> Optional[str]:
    """Why a numerics predicate contradicts itself or lacks a field, or None.

    Args:
        pred: the predicate dict.

    Returns:
        The reason, or None when it holds together.
    """
    c, m, k = pred.get("contract"), pred.get("model"), pred.get("check")
    if not isinstance(c, dict) or not all(isinstance(c.get(f), str) and c.get(f) for f in ("truestar_version",
                                                                                            "kernelset_id")):
        return "the numerics predicate needs a contract with truestar_version and kernelset_id"
    if not isinstance(m, dict) or not isinstance(m.get("name"), str) or not isinstance(m.get("sha256"), str):
        return "the numerics predicate needs the model artifact's name and sha256"
    if not isinstance(k, dict):
        return "the numerics predicate needs a check object"
    if k.get("reference") != "float64" or k.get("metric") != METRIC:
        return f"the numerics check must be against float64 with metric {METRIC}"
    bound, worst, problem = k.get("bound"), k.get("worst_error"), k.get("problem", "")
    if not _finite(bound) or bound < 0:
        return f"the numerics bound {bound!r} is not a finite number at least 0"
    if worst is not None and (not _finite(worst) or worst < 0):
        return f"the numerics worst_error {worst!r} is not a finite number at least 0 or null"
    if not isinstance(problem, str):
        return "the numerics problem is not a string"
    per = k.get("per_output")
    if not isinstance(per, list) or not all(isinstance(p, dict) for p in per):
        return "the numerics check needs a per_output list"
    errs = [p.get("max_rel_error") for p in per]
    if worst is not None:
        if any(not _finite(e) for e in errs):
            return "a per_output error is not a finite number"
        if errs and max(errs) != worst:
            return f"the worst_error {worst!r} is not the largest per_output error {max(errs)!r}"
    if k.get("verdict") not in VERDICTS:
        return f"the numerics verdict {k.get('verdict')!r} is not PASS or FAIL"
    want = verdict_of(worst, bound, problem)
    if k["verdict"] != want:
        return f"the numerics verdict {k['verdict']} does not follow from worst_error {worst!r} and bound {bound!r}"
    if not isinstance(pred.get("device"), str) or not isinstance(pred.get("executor"), str):
        return "the numerics predicate needs the executor and device"
    return None


def model_mismatch(pred: Dict[str, Any], root: str) -> Optional[str]:
    """With files: why the model file named in the predicate differs from its recorded sha256, or None
    (also None when the model file is not under the root: a verifier may hold only the outputs).

    Args:
        pred: the predicate.
        root: the directory the names are relative to.
    """
    name = pred["model"]["name"]
    if os.path.isabs(name) or ".." in name.replace("\\", "/").split("/"):
        return f"model name {name!r} leaves the root directory"
    p = os.path.join(root, *name.split("/"))
    if not os.path.isfile(p):
        return None
    got = file_sha256(p)
    if got != pred["model"]["sha256"].lower():
        return f"the model {name!r} has sha256 {got[:16]}..., the predicate says {pred['model']['sha256'][:16]}..."
    return None


def predicate(model_path: str, root: str, *, bound: float, per_output: Sequence[Dict[str, Any]],
              executor: str, device: str, kernelset_id: str, effective_id: str = "", problem: str = "",
              program_hash: Optional[str] = None) -> Dict[str, Any]:
    """The numerics predicate for one check.

    Args:
        model_path: the ``.tstar`` file that produced the outputs.
        root: the directory names are relative to.
        bound: the bound on the per output relative error.
        per_output: ``[{"name", "max_rel_error"}]``, one per output.
        executor: the executor that produced the outputs (``reference``, ``cpu``, ``cuda``, ...).
        device: the device it ran on.
        kernelset_id: the kernel set ID of the code that computed them.
        effective_id: the effective kernel set ID (ID plus bit settings), optional.
        problem: why an output could not be compared, or empty.
        program_hash: the artifact's program hash (default: read from its header).

    Returns:
        The predicate dict (it passes :func:`check_predicate`).
    """
    from .. import __version__
    if program_hash is None:
        from .mlbom import read_header
        program_hash = read_header(model_path)["header"].get("program_hash")
    per = [{"name": str(p["name"]), "max_rel_error": p["max_rel_error"]} for p in per_output]
    if any(p["max_rel_error"] is None or not _finite(p["max_rel_error"]) for p in per):
        problem = problem or "an output could not be compared"
    worst = None if problem else max((p["max_rel_error"] for p in per), default=0.0)
    if problem:
        per = [{"name": p["name"], "max_rel_error": p["max_rel_error"] if _finite(p["max_rel_error"]) else None}
               for p in per]
    pred = {"kind": KIND, "truestar_version": __version__,
            "contract": {"truestar_version": __version__, "kernelset_id": kernelset_id,
                         "effective_id": effective_id or None},
            "model": {"name": _subject_name(model_path, root), "sha256": file_sha256(model_path),
                      "program_hash": program_hash},
            "check": {"reference": "float64", "metric": METRIC, "bound": float(bound), "worst_error": worst,
                      "per_output": per, "problem": problem, "verdict": verdict_of(worst, float(bound), problem)},
            "executor": executor, "device": device}
    why = check_predicate(pred)
    if why:
        raise AttestError("TS2128", why + "; nothing was signed")
    return pred


def statement(outputs: Sequence[str], pred: Dict[str, Any], root: str) -> Dict[str, Any]:
    """The in-toto statement: subjects are the output files by sha256.

    Args:
        outputs: the output files.
        pred: the predicate (:func:`predicate`).
        root: the directory names are relative to.
    """
    if not outputs:
        raise AttestError("TS2125", "a numerics receipt needs at least one output file as its subject")
    subjects, seen = [], set()
    for p in outputs:
        if not os.path.isfile(p):
            raise AttestError("TS2125", f"output {p} is not a file")
        name = _subject_name(p, root)
        if name not in seen:
            seen.add(name)
            subjects.append({"name": name, "digest": {"sha256": file_sha256(p)}})
    return {"_type": STATEMENT_TYPE, "subject": subjects, "predicateType": PREDICATE_TYPES[KIND], "predicate": pred}


def wrap_numerics(outputs: Sequence[str], pred: Dict[str, Any], key: Any, root: str,
                  key_hint: str = "") -> Dict[str, Any]:
    """Sign a numerics receipt: the DSSE envelope of :func:`statement`.

    Args:
        outputs: the output files (subjects).
        pred: the predicate.
        key: the Ed25519 private key.
        root: the directory names are relative to.
        key_hint: the signature's keyid hint.

    Returns:
        The envelope dict.
    """
    return sign_payload(_canon(statement(outputs, pred, root)), key, key_hint=key_hint)


def _device_of(executor: str) -> str:
    base = executor.split(":", 1)[0]
    return "cpu" if base == "reference" else base


def measure(model_path: str, inputs_path: str, outputs_path: str, executor: str = "reference",
            allow_pickle: bool = False) -> Dict[str, Any]:
    """Run an artifact with ``executor``, write its outputs, and compare them with the float64 reference
    interpreter on the same inputs.

    Args:
        model_path: the ``.tstar`` file.
        inputs_path: the inputs (``truestar run`` form: safetensors of a tensor, list or dict).
        outputs_path: where to write the served outputs (safetensors, a list of tensors).
        executor: the executor that serves (``reference`` casts the float64 result to the declared dtypes).
        allow_pickle: read a ``.pt`` inputs file.

    Returns:
        ``{"per_output", "problem", "executor", "device"}``.
    """
    import torch
    from ..export import load
    from ..export.exporter import _compare
    from ..interop import safeload

    x = safeload.load_structured(inputs_path, allow_pickle=allow_pickle)

    def run(r):
        if isinstance(x, dict):
            out = r.call(**x)
        else:
            out = r(*([x] if isinstance(x, torch.Tensor) else list(x)))
        from .. import pytree
        return pytree.flatten(out, lambda t: isinstance(t, torch.Tensor))[0]

    got = run(load(model_path, executor=executor))
    want = run(load(model_path, executor="reference", cast_outputs=False))
    safeload.save_structured(list(got), outputs_path)
    per: List[Dict[str, Any]] = []
    problem = ""
    if len(got) != len(want):
        problem = f"the executor gave {len(got)} outputs, the reference {len(want)}"
    else:
        for i, (g, w) in enumerate(zip(got, want)):
            _, rel, why = _compare([g], [w])
            if why:
                problem = problem or why.replace("output 0", f"output {i}")
                rel = None
            per.append({"name": f"output {i}", "max_rel_error": rel})
    return {"per_output": per, "problem": problem, "executor": executor, "device": _device_of(executor)}
