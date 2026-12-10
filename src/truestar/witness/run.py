"""``truestar witness``: run the outsider check, judge each case, tamper one ulp, compare records."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import torch

SCHEMA = "truestar.witness/1"
STATUSES = ("same", "within", "owed", "fail")


def recording_environment() -> Dict[str, Any]:
    """The few environment keys a corpus or a reference records (platform, CPU, versions)."""
    from ..selftest.run import environment
    e = environment()
    keep = ("platform", "cpu", "python", "torch", "numpy", "numba", "llvmlite", "gpu", "capability", "driver",
            "cuda_runtime")
    return {k: e.get(k) for k in keep if e.get(k) is not None}


# ----------------------------------------------------------------------------- judging one case

def judge(tier: str, sha: str, repeat_sha: str, verified: bool, err: float, bound: float,
          expected_sha: Optional[str]) -> Dict[str, Any]:
    """The status and code of one case.

    same (TS2520): within bound and the recorded bits; within (TS2527): a bounded case within bound
    with other bits; owed (TS2523): within bound, no bits recorded for this device to compare with;
    fail: other bits on an exact case or on a second call (TS2521), beyond bound or not verified
    (TS2522).
    """
    if repeat_sha != sha:
        return {"status": "fail", "code": "TS2521", "detail": "two calls on the same inputs gave other bits"}
    if not verified:
        return {"status": "fail", "code": "TS2522", "detail": "the first call was not verified against float64"}
    if err > bound:
        return {"status": "fail", "code": "TS2522", "detail": f"{err:.3g} from the float64 reference, bound {bound:.3g}"}
    if expected_sha is None:
        return {"status": "owed", "code": "TS2523",
                "detail": "within bound; no bits recorded for this device in this version, so bits are not checked"}
    if expected_sha == sha:
        return {"status": "same", "code": "TS2520", "detail": ""}
    if tier == "exact":
        return {"status": "fail", "code": "TS2521", "detail": "bits differ from the bits recorded for this version"}
    return {"status": "within", "code": "TS2527", "detail": "within bound; bits differ from the recorded bits"}


def first_difference(got: Sequence[torch.Tensor], want: Sequence[torch.Tensor]) -> Optional[Dict[str, Any]]:
    """Where two output lists first differ in bits: output, flat index, both bit patterns, ulps apart."""
    from .corpus import _BITS_VIEW
    for k, (g, w) in enumerate(zip(got, want)):
        g, w = g.detach().cpu().contiguous(), w.detach().cpu().contiguous()
        if g.dtype != w.dtype or g.shape != w.shape:
            return {"output": k, "index": None, "detail": f"{g.dtype}{list(g.shape)} vs {w.dtype}{list(w.shape)}"}
        view = _BITS_VIEW.get(g.dtype)
        gb = (g.view(view) if view else g).flatten().to(torch.int64)
        wb = (w.view(view) if view else w).flatten().to(torch.int64)
        diff = (gb != wb).nonzero().flatten()
        if diff.numel():
            i = int(diff[0])
            ulps = None
            if view is not None and g.dtype.is_floating_point:
                ulps = abs(_ordered(int(gb[i]), g.element_size()) - _ordered(int(wb[i]), g.element_size()))
            return {"output": k, "index": i, "count": int(diff.numel()), "got_bits": _hex(int(gb[i]), g.element_size()),
                    "want_bits": _hex(int(wb[i]), g.element_size()), "ulps": ulps}
    return None


def _hex(v: int, size: int) -> str:
    return f"0x{v & ((1 << (8 * size)) - 1):0{2 * size}x}"


def _ordered(v: int, size: int) -> int:
    """A float's bit pattern mapped to an integer line where neighbours differ by one."""
    bits = 8 * size
    v &= (1 << bits) - 1
    sign = 1 << (bits - 1)
    return -(v & (sign - 1)) if v & sign else v


# ----------------------------------------------------------------------------- the one ulp tamper

def tamper_probe(case: Dict[str, Any], outs: List[torch.Tensor], refs: List[torch.Tensor],
                 expected: Dict[str, Any]) -> Dict[str, Any]:
    """Move one element of a passing case's output by one ulp and judge it again: it must be refused.

    The element is the first one, counting from the middle of the first float32 output, with a
    magnitude in [1, 2) (one ulp there is 2**-23, the largest relative step a bound of 2**-23 still
    accepts); failing that, the first finite nonzero one. The result says whether the judge refused
    it, where the bits differ, and whether the bound alone would have let it pass.

    Args:
        case: the corpus case (its op, tier and bound are used).
        outs: the outputs this machine gave, which passed.
        refs: the published float64 reference outputs.
        expected: the recorded entry for this device (``sha256`` and ``outputs``).
    """
    from .corpus import decode, outputs_error, sha256
    k = next((i for i, o in enumerate(outs) if o.dtype == torch.float32), None)
    if k is None:
        return {"case": case["id"], "refused": False, "code": "TS2524", "detail": "no float32 output to tamper"}
    flat = outs[k].detach().cpu().contiguous().flatten().clone()
    bits = flat.view(torch.int32)
    n = flat.numel()
    order = [(n // 2 + j) % n for j in range(n)]
    mag = flat.abs()
    idx = next((j for j in order if 1.0 <= float(mag[j]) < 2.0), None)
    if idx is None:
        idx = next((j for j in order if 0.0 < float(mag[j]) < 3.0e38), None)
    if idx is None:
        return {"case": case["id"], "refused": False, "code": "TS2524", "detail": "no finite nonzero element"}
    bits[idx] = bits[idx] ^ 1
    tampered = list(outs)
    tampered[k] = flat.view(outs[k].shape)
    err = outputs_error(case["op"], tampered, refs)
    verdict = judge(case["tier"], sha256(tampered), sha256(tampered), True, err, case["bound"], expected.get("sha256"))
    want = [decode(o) for o in expected.get("outputs", [])]
    where = first_difference(tampered, want) if want else None
    refused = verdict["status"] == "fail"
    return {"case": case["id"], "output": k, "index": idx, "refused": refused,
            "code": verdict["code"] if refused else "TS2524", "err_after": err, "bound": case["bound"],
            "bound_alone_passes": err <= case["bound"], "difference": where,
            "detail": ("refused: " + verdict["detail"]) if refused else
                      "NOT refused: the check accepted an output one ulp away from the recorded bits"}


# ----------------------------------------------------------------------------- the run

def _as_list(x) -> List[torch.Tensor]:
    return list(x) if isinstance(x, (tuple, list)) else [x]


def _corpus_case(case: Dict[str, Any], ex, key: str) -> Dict[str, Any]:
    from ..ir import reference
    from .corpus import decode, outputs_error, sha256
    from .programs import build
    rec: Dict[str, Any] = {"name": case["id"], "part": "corpus", "op": case["op"], "tier": case["tier"],
                           "rules": case["rules"], "bound": case["bound"]}
    t0 = time.perf_counter()
    try:
        inputs = tuple(decode(d) for d in case["inputs"])
        fn = build(case["op"], inputs, ex)
        outs = _as_list(fn(*inputs))
        again = _as_list(fn(*inputs))
        verified = bool(getattr(ex.last, "verified", False))
        own_refs = [r.detach().cpu() for r in _as_list(reference.run(fn.program, *inputs))]
    except Exception as e:  # noqa: BLE001 (a refusal or a crash is a failed case, named)
        rec.update(status="fail", code="TS2522", detail=f"{type(e).__name__}: {e}"[:2000],
                   seconds=round(time.perf_counter() - t0, 3))
        return rec
    refs = [decode(d) for d in case["reference"]]
    from .corpus import encode
    ref_same = len(own_refs) == len(refs) and all(encode(a.to(b.dtype)) == encode(b) for a, b in zip(own_refs, refs))
    err = outputs_error(case["op"], outs, refs)
    exp = (case.get("expected") or {}).get(key) or {}
    sha = sha256(outs)
    rec.update(sha256=sha, expected_sha256=exp.get("sha256"), max_rel_err=err, verified=verified,
               seconds=round(time.perf_counter() - t0, 3),
               **judge(case["tier"], sha, sha256(again), verified, err, case["bound"], exp.get("sha256")))
    # the error is measured against the published float64 reference; whether this machine's float64
    # interpreter gives the same float64 bits (its exp and tanh come from the platform's library) is
    # recorded, not judged
    rec["reference_same_here"] = bool(ref_same)
    if rec["status"] == "fail" and exp.get("outputs"):
        rec["difference"] = first_difference(outs, [decode(o) for o in exp["outputs"]])
    rec["_outs"], rec["_refs"], rec["_exp"] = outs, refs, exp
    return rec


def _selftest_cases(device: str, dtype: str) -> List[Dict[str, Any]]:
    """The selftest cases folded into witness statuses (TS2100 with a hash -> same, without -> owed)."""
    from ..selftest import run as st_run
    doc = st_run(device=device, dtype=dtype)
    out = []
    for c in doc["cases"]:
        r = {"name": c["name"], "part": "selftest", "tier": c["tier"], "rules": c.get("rules", []),
             "bound": c.get("bound"), "sha256": c.get("sha256"), "expected_sha256": c.get("expected_sha256"),
             "max_rel_err": c.get("max_rel_err"), "seconds": c.get("seconds")}
        code = c.get("code")
        if code == "TS2100" and c.get("expected_sha256"):
            r.update(status="same", code="TS2520", detail="")
        elif code == "TS2100":
            r.update(status="owed", code="TS2523", detail="within bound; no bits recorded for this device in this version")
        elif code == "TS2103":
            r.update(status="within", code="TS2527", detail=c.get("detail", ""))
        elif code == "TS2101":
            r.update(status="fail", code="TS2521", detail=c.get("error", ""))
        else:
            r.update(status="fail", code="TS2522", detail=c.get("error", ""))
        out.append(r)
    return out


def run(device: str = "cpu", dtype: str = "float32", corpus_path=None, selftest: bool = True,
        key: Optional[bytes] = None, cases: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Run the outsider check on this machine and return the sealed witness record.

    Args:
        device: "cpu" (default) or "cuda".
        dtype: the compiled executor precision; the recorded bits are float32.
        corpus_path: a corpus file (default: the one shipped in the package; checked against its digest).
        selftest: also run the selftest cases (``truestar selftest``) and fold them in.
        key: seal the record with this HMAC key (or ``b"ed25519:" + hex``); None: digest only.
        cases: corpus case ids to run (default all).
    Returns:
        A dict: schema, truestar, device, dtype, environment, corpus (version and digest), cases (one
        dict per case: name, part, tier, status, code, sha256, expected_sha256, max_rel_err, bound),
        tamper (the one ulp probe), owed (what this run could not check), counts, verdict and seal.
    """
    import truestar
    from ..changepack.pack import _sign
    from ..compiler import CompiledExecutor
    from .corpus import load_corpus

    corpus = load_corpus(corpus_path)
    ex = CompiledExecutor(device, dtype)        # TS1823 bad device or dtype, TS1824 no CUDA, TS022 no numba
    rkey = f"{device}:{dtype}"
    picked = [c for c in corpus["cases"] if not cases or c["id"] in cases]
    unknown = sorted(set(cases or ()) - {c["id"] for c in corpus["cases"]})
    if unknown:
        raise ValueError(f"[TS2526] unknown corpus cases: {', '.join(unknown)}")
    results = [_corpus_case(c, ex, rkey) for c in picked]
    tamper = None
    for r, c in zip(results, picked):
        if r["status"] == "same" and c["tier"] == "exact" and any(o.dtype == torch.float32 for o in r["_outs"]):
            tamper = tamper_probe(c, r["_outs"], r["_refs"], r["_exp"])
            break
    if tamper is None:
        tamper = {"refused": None, "code": "TS2523",
                  "detail": "no exact case with recorded bits passed on this device, so there is nothing to tamper"}
    for r in results:
        for k in ("_outs", "_refs", "_exp"):
            r.pop(k, None)
    if selftest and not cases:
        results = _selftest_cases(device, dtype) + results
    owed = [{"name": r["name"], "part": r["part"], "reason": r["detail"]} for r in results if r["status"] == "owed"]
    if tamper.get("refused") is None:
        owed.append({"name": "tamper", "part": "tamper", "reason": tamper["detail"]})
    counts = {s: sum(1 for r in results if r["status"] == s) for s in STATUSES}
    failed = counts["fail"] > 0 or tamper.get("refused") is False
    env = recording_environment()
    body = {"schema": SCHEMA, "truestar": truestar.__version__, "device": device, "dtype": dtype,
            "environment": env, "corpus": {"truestar": corpus.get("truestar"), "digest": corpus["digest"],
                                           "recorded_on": (corpus.get("recorded_on") or {}).get(rkey)},
            "cases": results, "tamper": tamper, "owed": owed, "counts": counts,
            "verdict": "fail" if failed or not results else "pass",
            "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    body["seal"] = _sign(body, key)
    return body


def verify_record(doc: Dict[str, Any], key: Optional[bytes] = None) -> None:
    """Raise ValueError (TS2528) unless ``doc`` is a witness record matching its seal.

    Args:
        doc: the witness record.
        key: the HMAC key bytes the record was sealed with, or None.
    """
    from ..changepack.pack import SignatureError, verify
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"[TS2528] not a witness record (schema {doc.get('schema') if isinstance(doc, dict) else None!r}, "
                         f"want {SCHEMA})")
    try:
        verify(doc, key=key)
    except SignatureError as e:
        raise ValueError(f"[TS2528] {e}") from None


def compare(records: Sequence[Dict[str, Any]], labels: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Compare witness records from several machines case by case.

    An exact case whose bits differ between two records is a disagreement (TS2525); a bounded case
    with other bits is listed, not failed. Cases missing from a record are listed as absent.
    Returns {"machines": [...], "cases": [{name, tier, hashes: {label: sha}, agree}], "disagree": [...],
    "code": "TS2525" or "TS2520"}.

    Args:
        records: witness records, one per machine.
        labels: a name per record (default record0, record1, ...).
    """
    labels = list(labels) if labels else [f"record{i}" for i in range(len(records))]
    names: List[str] = []
    by: List[Dict[str, Dict[str, Any]]] = []
    for doc in records:
        m = {}
        for c in doc.get("cases", []):
            key = f"{c.get('part', 'corpus')}:{c['name']}"
            m[key] = c
            if key not in names:
                names.append(key)
        by.append(m)
    rows, disagree = [], []
    for n in names:
        hashes = {lab: (m.get(n) or {}).get("sha256") for lab, m in zip(labels, by)}
        tier = next((m[n]["tier"] for m in by if n in m), None)
        present = [h for h in hashes.values() if h is not None]
        agree = len(set(present)) <= 1
        rows.append({"name": n, "tier": tier, "hashes": hashes, "agree": agree,
                     "absent": [lab for lab, h in hashes.items() if h is None]})
        if not agree and tier == "exact":
            disagree.append(n)
    machines = [{"label": lab, "platform": d.get("environment", {}).get("platform"),
                 "cpu": d.get("environment", {}).get("cpu"), "device": d.get("device"),
                 "verdict": d.get("verdict")} for lab, d in zip(labels, records)]
    return {"machines": machines, "cases": rows, "disagree": disagree,
            "code": "TS2525" if disagree else "TS2520"}


# ----------------------------------------------------------------------------- text

def to_text(doc: Dict[str, Any]) -> str:
    """A witness record as text: one line per case, the tamper line, the owed list, the verdict.

    Args:
        doc: the witness record.
    """
    c = doc["counts"]
    lines = [f"truestar witness {doc['truestar']} on {doc['device']} ({doc['dtype']}), "
             f"{doc['environment'].get('platform')}: {doc['verdict'].upper()}",
             f"  {c['same']} same bits, {c['within']} within bound with other bits, {c['owed']} owed, {c['fail']} failed"]
    for r in doc["cases"]:
        err = r.get("max_rel_err")
        err_s = f" err {err:.2g} (bound {r['bound']:.2g})" if isinstance(err, float) and r.get("bound") is not None else ""
        lines.append(f"  [{r['code']}] {r['status'].upper():<6} {r['part']:<8} {r['name']:<28}{err_s} "
                     f"{r.get('detail') or ''}".rstrip())
        d = r.get("difference")
        if d and d.get("index") is not None:
            lines.append(f"           first difference: output {d['output']} element {d['index']} "
                         f"{d['got_bits']} vs {d['want_bits']} ({d['ulps']} ulp), {d['count']} elements differ")
    t = doc["tamper"]
    if t.get("refused") is not None:
        lines.append(f"  [{t['code']}] tamper: {t['case']} output {t['output']} element {t['index']} moved one ulp: "
                     f"{t['detail']}; the bound alone {'passes' if t['bound_alone_passes'] else 'refuses'} it "
                     f"(err {t['err_after']:.2g}, bound {t['bound']:.2g})")
    if doc["owed"]:
        lines.append("  OWED (not checked here, says why):")
        for o in doc["owed"]:
            lines.append(f"    {o['part']}:{o['name']}: {o['reason']}")
    return "\n".join(lines)


def compare_text(cmp: Dict[str, Any]) -> str:
    """A ``compare`` result as text: the machines, how many cases agree, one line per disagreement.

    Args:
        cmp: the dict ``compare`` returned.
    """
    lines = ["truestar witness --compare: " + ("DISAGREE" if cmp["disagree"] else "SAME BITS")]
    for m in cmp["machines"]:
        lines.append(f"  {m['label']}: {m['platform']} {m['cpu']} {m['device']} verdict {m['verdict']}")
    n_same = sum(1 for r in cmp["cases"] if r["agree"] and not r["absent"])
    lines.append(f"  {n_same} of {len(cmp['cases'])} cases have the same bits on every record")
    for r in cmp["cases"]:
        if not r["agree"] or r["absent"]:
            tag = "TS2525" if r["name"] in cmp["disagree"] else "note"
            lines.append(f"  [{tag}] {r['name']} ({r['tier']}): " + ", ".join(
                f"{k} {(v or 'absent')[:12]}" for k, v in r["hashes"].items()))
    return "\n".join(lines)
