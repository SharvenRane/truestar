"""More Truestar evidence for ``truestar attest wrap`` (docs/ATTEST.md, "More evidence").

The first three kinds of :mod:`truestar.attest.envelope` (changepack, evalcert, trainchallenge) carry
their document verbatim in the predicate. This module adds the rest of the evidence Truestar writes:

* ``benchrow``: a result file of ``scripts/bench_run.py --result`` (a fair benchmark row), or any
  JSON object holding benchspec environment records (older gate scripts wrote them per row). It can be
  large (raw samples), so the predicate holds a digest of it (``digest_of``) and the facts a reader
  quotes: commits, dirty tree, GPUs, clock lock, run nonces, and the ``scripts/benchspec.py``
  verdict (QUOTABLE or PROVISIONAL with its reasons) when that validator was found.
* ``bitcert``: a bit equality certificate of ``truestar certify`` (``truestar.bitcert/1``), verbatim;
  its digest must be the hash of its runs (``truestar.manifest``).
* ``bitsgate``: a ``truestar bits record`` file (BITS.json), verbatim.
* ``kernelset``: a ``scripts/kernel_diff.py build`` manifest. The predicate holds its digest (the
  hash ``kernel_diff`` compares), recomputed here from the manifest, and its counts; with a base
  manifest it also holds the base's digest and the verdict IDENTICAL (equal digests) or CHANGED.
* ``selftest``: a ``truestar selftest --record`` file, verbatim; its seal digest must hold.
* ``qualkit``: the ``kit.json`` of ``truestar selftest --kit`` (docs/QUALIFICATION.md), verbatim;
  its seal digest must hold.

Each kind has a recognizer, a consistency check (a document that contradicts itself is never
signed, TS2128) and, for the two digest kinds, a summary that ``verify`` recomputes from the
subject file when files are checked. Nothing here imports torch.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from typing import Any, Callable, Dict, List, Optional

KERNELSET_DIGEST_LEN = 24          # kernel_diff's _sha keeps 24 hex digits
# The run nonce scripts/benchspec.py records among each environment's switches. Read from a
# recorded document, never from os.environ, so it is not a switch of the package (spelled in parts
# so the switch registry's source scan does not list it as one).
_NONCE_KEY = "_".join(("TRUESTAR", "BENCH", "RUN", "NONCE"))


def _canon(d: Any) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


def digest_of(doc: Any) -> str:
    """The sha256 of a document's canonical JSON (sorted keys, no spaces).

    Args:
        doc: any JSON value.

    Returns:
        64 hex digits.
    """
    return hashlib.sha256(_canon(doc)).hexdigest()


def _seal_ok(doc: Dict[str, Any]) -> bool:
    """The changepack seal scheme (also selftest records and kits): digest over the body without seal."""
    body = {k: v for k, v in doc.items() if k != "seal"}
    return (doc.get("seal") or {}).get("digest") == hashlib.sha256(_canon(body)).hexdigest()


# ------------------------------------------------------------------------------------------ benchrow

def _bench_envs(doc: Any) -> List[Dict[str, Any]]:
    """Every benchspec environment record in a result document (keys env, env_start, env_end)."""
    found: List[Dict[str, Any]] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for key in ("env", "env_start", "env_end"):
                if isinstance(x.get(key), dict) and x[key].get("spec_version"):
                    found.append(x[key])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(doc)
    return found


def is_benchrow(doc: Any) -> bool:
    """A bench result: one JSON object holding benchspec environment records (bench_run.py writes them,
    and so did every gate script before the harness, under each row's ``stop``)."""
    return isinstance(doc, dict) and bool(_bench_envs(doc))


def bench_summary(doc: Dict[str, Any]) -> Dict[str, Any]:
    """The facts of a bench result a reader quotes, read from its environment records.

    Args:
        doc: a ``bench_run.py --result`` document.

    Returns:
        script, spec_version, commits, dirty, gpus, clock_lock_mhz, run_nonces, environments and the
        digest of the whole document.
    """
    envs = _bench_envs(doc)
    spec = doc.get("benchspec") or {}

    def uniq(key: str) -> List[Any]:
        return sorted({json.dumps(e.get(key), sort_keys=True) for e in envs if key in e})

    nonces = sorted({str((e.get("truestar_switches") or {}).get(_NONCE_KEY))
                     for e in envs if (e.get("truestar_switches") or {}).get(_NONCE_KEY)})
    scripts = sorted({str(e["script"]) for e in envs if e.get("script")})
    return {"script": spec.get("script") or (scripts[0] if len(scripts) == 1 else None),
            "spec_version": spec.get("version") or (envs[0].get("spec_version") if envs else None),
            "commits": [json.loads(v) for v in uniq("git_commit")],
            "dirty": any(bool(e.get("git_dirty")) for e in envs),
            "gpus": [json.loads(v) for v in uniq("gpu")],
            "clock_lock_mhz": [json.loads(v) for v in uniq("clock_lock_mhz")],
            "run_nonces": nonces, "environments": len(envs), "document_sha256": digest_of(doc)}


def find_benchspec(*starts: str) -> Optional[str]:
    """The ``scripts/benchspec.py`` of a Truestar checkout at or above any of ``starts``, or None.

    Args:
        starts: directories (or files) to search upward from.

    Returns:
        The path, or None when no checkout holds one.
    """
    for s in starts:
        if not s:
            continue
        d = os.path.abspath(s if os.path.isdir(s) else os.path.dirname(os.path.abspath(s)))
        while True:
            p = os.path.join(d, "scripts", "benchspec.py")
            if os.path.isfile(p):
                return p
            up = os.path.dirname(d)
            if up == d:
                break
            d = up
    return None


def load_validator(path: str) -> Callable[[Dict[str, Any]], List[str]]:
    """``validate`` of a benchspec.py file: the reasons a result is not quotable ([] = QUOTABLE).

    Args:
        path: the benchspec.py file.

    Returns:
        The function.
    """
    spec = importlib.util.spec_from_file_location("_truestar_benchspec_for_attest", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.validate


def bench_verdict(doc: Dict[str, Any], validator: Optional[Callable[[Dict[str, Any]], List[str]]]) -> Dict[str, Any]:
    """The benchspec verdict of a result, or ``UNCHECKED`` when no validator is at hand."""
    if validator is None:
        return {"verdict": "UNCHECKED", "reasons": ["scripts/benchspec.py was not found; the verdict was not computed"]}
    why = list(validator(doc))
    return {"verdict": "QUOTABLE" if not why else "PROVISIONAL", "reasons": why}


# ------------------------------------------------------------------------------------------ bitcert, bitsgate

def is_bitcert(doc: Any) -> bool:
    """Whether ``doc`` is a bit equality certificate (schema truestar.bitcert/1).

    Args:
        doc: a parsed JSON document.
    """
    return isinstance(doc, dict) and doc.get("schema") == "truestar.bitcert/1"


def bitcert_inconsistent(doc: Dict[str, Any]) -> Optional[str]:
    """Why a bit equality certificate does not hold together (its digest recomputed), or None when it does.

    Args:
        doc: the certificate.
    """
    from ..manifest import _recompute
    if doc.get("bit_equal"):
        try:
            _recompute(doc)
        except ValueError as e:
            return f"the bit equality certificate does not hold together: {e}"
        return None
    if doc.get("digest") is not None:
        return "the bit equality certificate says bit_equal false but carries a digest"
    return None


def is_bitsgate(doc: Any) -> bool:
    """Whether ``doc`` is a ``truestar bits`` record (format truestar-bits, version 1).

    Args:
        doc: a parsed JSON document.
    """
    return isinstance(doc, dict) and doc.get("format") == "truestar-bits" and doc.get("version") == 1


def bitsgate_inconsistent(doc: Dict[str, Any]) -> Optional[str]:
    """Why a bits record is malformed (no fingerprint or outputs list), or None.

    Args:
        doc: the bits record.
    """
    if not isinstance(doc.get("fingerprint"), str) or not isinstance(doc.get("outputs"), list):
        return "the bits record has no fingerprint or outputs list"
    return None


# ------------------------------------------------------------------------------------------ kernelset

KERNELSET_FORMATS = (1, 2)   # kernel_diff.py manifest formats with this digest


def is_kernelset(doc: Any) -> bool:
    """Whether ``doc`` is a kernel manifest (``scripts/kernel_diff.py``: format 1 or 2, meta, programs, kernels, static).

    Args:
        doc: a parsed JSON document.
    """
    # format 2 (scripts/kernel_diff.py FORMAT since the canonical digest, e6a8db6da) has the same
    # fields and digest; accepting only 1 refused every manifest kernel_diff writes (TS2125, found
    # by the 0.6 doc shell checks running docs/ATTEST.md kernelset v1)
    return (isinstance(doc, dict) and doc.get("format") in KERNELSET_FORMATS and isinstance(doc.get("meta"), dict)
            and all(isinstance(doc.get(k), dict) for k in ("programs", "kernels", "static")))


def _sha24(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:KERNELSET_DIGEST_LEN]


def _program_view(man: Dict[str, Any], name: str) -> Any:
    p = man["programs"][name]
    if "error" in p:
        return {"error": p["error"]}
    steps = []
    for s in p["steps"]:
        e = {k: v for k, v in s.items() if k != "kernel"}
        if "kernel" in s:
            e["fp"] = man["kernels"][s["kernel"]]["fp"]
        steps.append(e)
    return {"dtype": p["dtype"], "options": p["options"], "steps": steps}


def kernelset_digest(man: Dict[str, Any]) -> str:
    """The digest ``scripts/kernel_diff.py`` gives a manifest, recomputed from its content: the hash
    of every program's plan (kernels by fingerprint) and every static kernel. Two manifests with
    equal digests are the IDENTICAL verdict of ``kernel_diff.py diff`` (host code aside, as there).

    Args:
        man: the manifest.

    Returns:
        24 hex digits.
    """
    body = {"programs": {n: _program_view(man, n) for n in sorted(man["programs"])}, "static": man["static"]}
    return _sha24(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str))


def kernelset_summary(man: Dict[str, Any]) -> Dict[str, Any]:
    """Commit, dirty state, set, torch, generator version, counts and the recomputed digest."""
    meta = man.get("meta") or {}
    return {"commit": meta.get("commit"), "dirty": bool(meta.get("dirty")), "set": meta.get("set"),
            "only": meta.get("only"), "torch": meta.get("torch"), "codegen_version": meta.get("codegen_version"),
            "programs": len(man["programs"]), "kernels": len(man["kernels"]), "static": len(man["static"]),
            "programs_not_compiling": sum(1 for p in man["programs"].values() if isinstance(p, dict) and "error" in p),
            "digest": kernelset_digest(man)}


def kernelset_inconsistent(man: Dict[str, Any]) -> Optional[str]:
    """Why a kernel manifest cannot be read or its digest is not the digest of its content, or None.

    Args:
        man: the kernel manifest.
    """
    try:
        d = kernelset_digest(man)
    except (KeyError, TypeError) as e:
        return f"the kernel manifest cannot be read: missing {e}"
    if man.get("digest") not in (None, d):
        return f"the kernel manifest's digest {str(man.get('digest'))[:12]}... is not the digest of its content ({d[:12]}...)"
    return None


# ------------------------------------------------------------------------------------------ selftest, qualkit

def is_selftest(doc: Any) -> bool:
    """Whether ``doc`` is a selftest record (schema truestar.selftest/1).

    Args:
        doc: a parsed JSON document.
    """
    return isinstance(doc, dict) and doc.get("schema") == "truestar.selftest/1"


def is_qualkit(doc: Any) -> bool:
    """Whether ``doc`` is a qualification kit record (schema truestar.qualkit/1).

    Args:
        doc: a parsed JSON document.
    """
    return isinstance(doc, dict) and doc.get("schema") == "truestar.qualkit/1"


def sealed_inconsistent(what: str) -> Callable[[Dict[str, Any]], Optional[str]]:
    """A consistency check for a sealed record: it returns why the record fails its own seal digest, or None.

    Args:
        what: the record's name in the message.
    """
    def check(doc: Dict[str, Any]) -> Optional[str]:
        return None if _seal_ok(doc) else f"the {what} fails its own seal digest (edited after it was written)"
    return check


# ------------------------------------------------------------------------------------------ registry

# kind: (recognizer, consistency check, carried as "summary" (True) or verbatim "manifest" (False))
KINDS: Dict[str, Any] = {
    "bitcert": (is_bitcert, bitcert_inconsistent, False),
    "bitsgate": (is_bitsgate, bitsgate_inconsistent, False),
    "kernelset": (is_kernelset, kernelset_inconsistent, True),
    "selftest": (is_selftest, sealed_inconsistent("selftest record"), False),
    "qualkit": (is_qualkit, sealed_inconsistent("qualification kit"), False),
    "benchrow": (is_benchrow, lambda d: None, True),        # last: the widest recognizer
}


def kind_of(doc: Any) -> Optional[str]:
    """The kind of this module a document is, or None."""
    for name, (rec, _, _) in KINDS.items():
        if rec(doc):
            return name
    return None


def summary(kind: str, doc: Dict[str, Any]) -> Dict[str, Any]:
    """The summary a digest kind's predicate holds (recomputed by verify from the subject file)."""
    return bench_summary(doc) if kind == "benchrow" else kernelset_summary(doc)
