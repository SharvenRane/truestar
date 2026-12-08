"""Run the selftest cases, seal the record, compare records (see the package docstring)."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch

SCHEMA = "truestar.selftest/1"
EXPECTED_PATH = Path(__file__).resolve().parent / "expected.json"
DEVICES = ("cpu", "cuda")


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    head = f"{str(t.dtype).replace('torch.', '')}{list(t.shape)}|".encode()
    if t.dtype == torch.bool:
        return head + t.to(torch.uint8).numpy().tobytes()
    if t.dtype == torch.bfloat16:
        return head + t.view(torch.int16).numpy().tobytes()
    return head + t.numpy().tobytes()


def sha256(tensors: Sequence[torch.Tensor]) -> str:
    """SHA256 over each tensor's dtype, shape and raw bytes, in order."""
    h = hashlib.sha256()
    for t in tensors:
        h.update(_bits(t))
    return h.hexdigest()


def load_expected(path: Optional[Path] = None) -> Dict[str, Any]:
    """The hashes shipped with this version: {"truestar": version, "cases": {device: {case: sha256}}}.

    Args:
        path: the hashes file (default: the one shipped in the package).
    """
    p = Path(path) if path else EXPECTED_PATH
    if not p.exists():
        return {"truestar": None, "cases": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def _rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    if not got.dtype.is_floating_point:
        return 0.0 if torch.equal(got.cpu().to(want.dtype), want.cpu()) else float("inf")
    g, w = got.cpu().double(), want.cpu().double()
    fin = torch.isfinite(w)
    if not torch.equal(torch.isfinite(g), fin) or not torch.equal(torch.isnan(g), torch.isnan(w)):
        return float("inf")
    if not bool(torch.equal(g[~fin & ~torch.isnan(w)], w[~fin & ~torch.isnan(w)])):
        return float("inf")
    if not bool(fin.any()):
        return 0.0
    d = (g[fin] - w[fin]).abs() / w[fin].abs().clamp(min=1.0)
    return float(d.max())


def _reference_like(want: torch.Tensor, got: torch.Tensor) -> torch.Tensor:
    """The float64 reference rounded into the output's dtype when that is narrower than float32."""
    if got.dtype in (torch.float16, torch.bfloat16) or not got.dtype.is_floating_point:
        return want.to(got.dtype)
    return want


def _run_case(case, device: str, dtype: str) -> Dict[str, Any]:
    import truestar
    from ..compiler import CompiledExecutor
    from ..ir import reference

    rec: Dict[str, Any] = {"name": case.name, "tier": case.tier, "rules": list(case.rules), "device": device,
                           "note": case.note, "bound": case.bound}
    t0 = time.perf_counter()
    try:
        ex = CompiledExecutor(device, dtype)
        fn = truestar.native(executor=ex)(case.fn)
        inputs = case.make_inputs()
        outs = fn(*inputs)
        outs = list(outs) if isinstance(outs, (tuple, list)) else [outs]
        again = fn(*inputs)
        again = list(again) if isinstance(again, (tuple, list)) else [again]
        ref = reference.run(fn.program, *inputs)
    except Exception as e:  # noqa: BLE001 (a refusal or a crash is a failed case, named)
        rec.update(status="fail", code="TS2102", error=f"{type(e).__name__}: {e}"[:2000],
                   seconds=round(time.perf_counter() - t0, 3))
        return rec
    err = max((_rel_err(o, _reference_like(r, o)) for o, r in zip(outs, ref)), default=0.0)
    rec.update(sha256=sha256(outs), repeat_sha256=sha256(again), max_rel_err=err,
               verified=bool(getattr(ex.last, "verified", False)), seconds=round(time.perf_counter() - t0, 3))
    return rec


def _judge(rec: Dict[str, Any], expected: Dict[str, str]) -> Dict[str, Any]:
    if rec.get("status") == "fail":
        return rec
    want = expected.get(rec["name"])
    rec["expected_sha256"] = want
    if rec["repeat_sha256"] != rec["sha256"]:
        rec.update(status="fail", code="TS2101", error="two calls on the same inputs gave other bits")
    elif not rec["verified"]:
        rec.update(status="fail", code="TS2102", error="the first call was not verified against float64")
    elif rec["max_rel_err"] > rec["bound"] and not (rec["bound"] == 0.0 and rec["max_rel_err"] == 0.0):
        rec.update(status="fail", code="TS2102",
                   error=f"{rec['max_rel_err']:.3g} from the float64 reference, bound {rec['bound']:.3g}")
    elif want is None:
        rec.update(status="pass", code="TS2100", detail="no shipped hash for this case on this device: bits recorded")
    elif want == rec["sha256"]:
        rec.update(status="pass", code="TS2100")
    elif rec["tier"] == "exact":
        rec.update(status="fail", code="TS2101", error="bits differ from the hash shipped with this version")
    else:
        rec.update(status="pass", code="TS2103",
                   detail="within bound; bits differ from the shipped hash (math library rounding)")
    return rec


def environment() -> Dict[str, Any]:
    """The stack this run used: the change pack environment plus numba and llvmlite versions."""
    from ..changepack.pack import environment as env
    e = env()
    e.pop("git", None)
    try:
        import numba
        e["numba"] = numba.__version__
    except ImportError:
        e["numba"] = None
    try:
        import llvmlite
        e["llvmlite"] = llvmlite.__version__
    except ImportError:
        e["llvmlite"] = None
    return e


def run(device: str = "cpu", dtype: str = "float32", cases: Optional[Sequence[str]] = None,
        key: Optional[bytes] = None, expected: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run the selftest cases on ``device`` and return the sealed record.

    Args:
        device: "cpu" (default) or "cuda" (every case but row_sum_spread, docs/SELFTEST.md).
        dtype: the compiled executor precision, "float32" (the shipped hashes are float32).
        cases: case names to run, default all for the device.
        key: seal the record with this HMAC key (or ``b"ed25519:" + hex`` for Ed25519); None: digest only.
        expected: the shipped hashes (default ``expected.json`` next to this module).
    Returns:
        A dict: schema, truestar, device, dtype, environment, cases (one dict per case with status,
        code, sha256, expected_sha256, max_rel_err, bound), counts, verdict ("pass" or "fail") and seal.
    """
    import truestar
    from ..changepack.pack import _sign
    from .cases import CASES

    if device not in DEVICES:
        raise ValueError(f"[TS1823] selftest device must be one of {', '.join(DEVICES)}, not {device!r}")
    from ..compiler import CompiledExecutor
    CompiledExecutor(device, dtype)     # raises before any case: TS1824 without CUDA, TS022 without numba
    exp = load_expected() if expected is None else expected
    want = (exp.get("cases") or {}).get(f"{device}:{dtype}", {})
    picked = [c for c in CASES if device in c.devices and (not cases or c.name in cases)]
    unknown = sorted(set(cases or ()) - {c.name for c in CASES})
    if unknown:
        raise ValueError(f"[TS1823] unknown selftest cases: {', '.join(unknown)}")
    results = [_judge(_run_case(c, device, dtype), want) for c in picked]
    counts: Dict[str, int] = {}
    for r in results:
        counts[r["code"]] = counts.get(r["code"], 0) + 1
    from .qualkit import stack_fingerprint
    env = environment()
    body = {"schema": SCHEMA, "truestar": truestar.__version__, "expected_for": exp.get("truestar"),
            "device": device, "dtype": dtype, "environment": env,
            "stack_fingerprint": stack_fingerprint(env, device, dtype), "cases": results,
            "counts": dict(sorted(counts.items())),
            "verdict": "pass" if results and all(r["status"] == "pass" for r in results) else "fail",
            "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    body["seal"] = _sign(body, key)
    return body


def verify_record(doc: Dict[str, Any], key: Optional[bytes] = None, public_key: Optional[str] = None) -> None:
    """Raise ``truestar.changepack.SignatureError`` unless ``doc`` is intact (and authentic with a key).

    Args:
        doc: the selftest record.
        key: the HMAC key bytes the record was sealed with, or None.
        public_key: the trusted signer's Ed25519 public key in hex, or None.
    """
    from ..changepack.pack import SignatureError, verify
    if doc.get("schema") != SCHEMA:
        raise SignatureError(f"[TS2105] not a selftest record (schema {doc.get('schema')!r}, want {SCHEMA})")
    try:
        verify(doc, key=key, public_key=public_key)
    except SignatureError as e:
        raise SignatureError(f"[TS2105] {e}") from None


def compare_records(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """What changed between two selftest records: environment keys and per case bits.

    Returns a dict with ``environment`` ({key: [old, new]}), ``cases`` (one entry per case whose bits,
    status or presence differ: name, tier, old, new), ``exact_changed`` (bool: an exact case changed
    bits, TS2104 as an error) and ``code`` (TS2104 when anything changed in a case, else TS2100).

    Args:
        old: the earlier selftest record.
        new: the later one.
    """
    eo, en = old.get("environment", {}), new.get("environment", {})
    env = {k: [eo.get(k), en.get(k)] for k in sorted(set(eo) | set(en)) if eo.get(k) != en.get(k)}
    co = {c["name"]: c for c in old.get("cases", [])}
    cn = {c["name"]: c for c in new.get("cases", [])}
    changed = []
    for name in sorted(set(co) | set(cn)):
        a, b = co.get(name), cn.get(name)
        if a is None or b is None or a.get("sha256") != b.get("sha256") or a.get("status") != b.get("status"):
            changed.append({"name": name, "tier": (b or a).get("tier"),
                            "old": None if a is None else {"sha256": a.get("sha256"), "status": a.get("status")},
                            "new": None if b is None else {"sha256": b.get("sha256"), "status": b.get("status")}})
    exact = any(c["tier"] == "exact" and c["old"] and c["new"] for c in changed)
    return {"environment": env, "cases": changed, "exact_changed": exact,
            "versions": [old.get("truestar"), new.get("truestar")], "code": "TS2104" if changed else "TS2100"}


def to_text(doc: Dict[str, Any], comparison: Optional[Dict[str, Any]] = None) -> str:
    """A selftest record (and an optional comparison) as text, one line per case.

    Args:
        doc: the selftest record.
        comparison: a ``compare_records`` result to append, or None.
    """
    lines = [f"truestar selftest {doc['truestar']} on {doc['device']} ({doc['dtype']}): {doc['verdict'].upper()}"]
    for c in doc["cases"]:
        extra = c.get("error") or c.get("detail") or ""
        err = c.get("max_rel_err")
        err_s = f" err {err:.2g}" if isinstance(err, float) else ""
        lines.append(f"  [{c['code']}] {c['status']:<4} {c['name']:<16} {c['tier']:<7}{err_s} {extra}".rstrip())
    if comparison is not None:
        lines.append(f"against {comparison['versions'][0]} record: {len(comparison['cases'])} cases changed, "
                     f"{len(comparison['environment'])} environment keys changed")
        for k, (a, b) in comparison["environment"].items():
            lines.append(f"  env {k}: {a} -> {b}")
        for c in comparison["cases"]:
            lines.append(f"  [TS2104] {c['name']} ({c['tier']}): {c['old']} -> {c['new']}")
    return "\n".join(lines)
