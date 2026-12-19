"""A CycloneDX 1.6 ML-BOM for a Truestar artifact (docs/ATTEST.md, "ML BOM and SPDX AI").

:func:`bom` writes one BOM with one component of type ``machine-learning-model`` for a ``.tstar``
file. What it states is what Truestar can check:

* the file's SHA-256 (``hashes``) and its program hash;
* ``modelCard.modelParameters.inputs`` and ``outputs``: one ``format`` string per tensor, name,
  dtype and shape as the artifact declares them (``input: f32[B,4]``);
* ``modelCard.quantitativeAnalysis.performanceMetrics``: the relative error against float64, the
  worst over all outputs and one per output, from a signed numerics receipt
  (:mod:`truestar.attest.numerics`) when one is given, else from the export check stored in the file;
* ``modelCard.considerations.technicalLimitations``: what the check does not cover;
* ``properties`` in Truestar's own namespace ``truestar:`` (colon separated segments of letters
  and digits, per the CycloneDX property taxonomy rules): contract version, kernel set ID, verdict,
  bound, worst error, executor, device, predicate type and the sha256 of the signed statement.

The BOM holds no clock time and its ``serialNumber`` is a UUID derived from the file and receipt
digests, so the same inputs give the same bytes (:func:`dumps`). Nothing here imports torch.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import uuid
from typing import Any, Dict, List, Optional

from .envelope import AttestError, file_sha256

SPEC_VERSION = "1.6"
NS = "truestar"
_MAGIC = b"TRUESTAR"
_PREFIX = struct.Struct("<8sIIQ")
_LIMITS = ("The relative error is per output, against the output's largest float64 magnitude, on the "
           "inputs of the check only; other inputs are not covered.",
           "The verdict holds for the executor, device and kernel set ID named in the properties.")


class MlbomError(AttestError):
    """A BOM could not be written (TS2781 not a Truestar artifact, TS2782 a receipt of another model)."""


def read_header(path: str) -> Dict[str, Any]:
    """The header of a ``.tstar`` file, read without torch, after its file checksum.

    Args:
        path: the file.

    Returns:
        ``{"header", "format_version", "sha256"}``.
    """
    try:
        blob = open(path, "rb").read()
    except OSError as e:
        raise MlbomError("TS2781", f"cannot read {path}: {e}") from None
    if len(blob) < _PREFIX.size + 32 or blob[:8] != _MAGIC:
        raise MlbomError("TS2781", f"{path} is not a Truestar artifact (no TRUESTAR magic)")
    _, version, _, hlen = _PREFIX.unpack_from(blob, 0)
    if hashlib.sha256(blob[:-32]).digest() != blob[-32:]:
        raise MlbomError("TS2781", f"{path} fails its file checksum (damaged)")
    try:
        header = json.loads(blob[_PREFIX.size:_PREFIX.size + hlen].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise MlbomError("TS2781", f"{path}: the header is not JSON: {e}") from None
    if not isinstance(header, dict) or not isinstance(header.get("program"), dict):
        raise MlbomError("TS2781", f"{path}: the header holds no program")
    return {"header": header, "format_version": version, "sha256": hashlib.sha256(blob).hexdigest()}


def _expr(j: Any) -> str:
    if isinstance(j, int):
        return str(j)
    if isinstance(j, dict) and "sym" in j:
        return str(j["sym"])
    if isinstance(j, dict) and "rat" in j:
        return f"{j['rat'][0]}/{j['rat'][1]}"
    if isinstance(j, dict) and "fn" in j:
        return f"{j['fn']}({','.join(_expr(a) for a in j.get('args', []))})"
    return "?"


def _dim(d: Any) -> str:
    return _expr(d["expr"]) if isinstance(d, dict) and "expr" in d else _expr(d)


def _fmt(name: str, t: Dict[str, Any]) -> str:
    return f"{name}: {t.get('dtype')}[{','.join(_dim(d) for d in t.get('shape', []))}]"


def io_formats(program: Dict[str, Any]) -> Dict[str, List[str]]:
    """Input and output ``format`` strings (``name: dtype[dims]``) of an artifact's program JSON.

    Args:
        program: ``header["program"]``.

    Returns:
        ``{"inputs": [...], "outputs": [...]}``.
    """
    types: Dict[str, Dict[str, Any]] = {}
    for v in program.get("inputs", []) + program.get("params", []):
        types[v["name"]] = v["type"]
    for n in program.get("nodes", []):
        for v in [n.get("output")] + list(n.get("extra_outputs", [])):
            if isinstance(v, dict):
                types[v["name"]] = v["type"]
    ins = [_fmt(v["name"], v["type"]) for v in program.get("inputs", [])]
    outs = [_fmt(f"output {i}", types.get(o, {})) for i, o in enumerate(program.get("outputs", []))]
    return {"inputs": ins, "outputs": outs}


def _num(x: Any) -> str:
    return "null" if x is None else repr(float(x))


def _receipt(envelope: Dict[str, Any], pubkey: Any, sha: str) -> Dict[str, Any]:
    """The verified numerics statement of a receipt for this model, and the sha256 of its statement bytes."""
    from .envelope import PREDICATE_TYPES, open_envelope, verify
    st = verify(envelope, pubkey, predicate_type=PREDICATE_TYPES["numerics"], files=False)
    if st["predicate"]["model"]["sha256"] != sha:
        raise MlbomError("TS2782", f"the numerics receipt is for model sha256 {st['predicate']['model']['sha256'][:16]}..., "
                                   f"this artifact is {sha[:16]}...")
    body = open_envelope(envelope, pubkey)
    return {"statement": st, "statement_sha256": hashlib.sha256(body).hexdigest()}


def evidence_of(path: str, envelope: Optional[Dict[str, Any]] = None, pubkey: Any = None) -> Dict[str, Any]:
    """What a BOM or an SPDX element states about a model: its header facts and its check.

    Args:
        path: the ``.tstar`` file.
        envelope: a numerics receipt (DSSE envelope dict) for this file, optional.
        pubkey: the trusted key of the receipt (required with ``envelope``).

    Returns:
        A dict: name, sha256, program_hash, format_version, io, created, and check (source, verdict,
        bound, worst_error, per_output, executor, device, kernelset_id, contract_version,
        predicate_type, statement_sha256).
    """
    h = read_header(path)
    hdr = h["header"]
    ev = (hdr.get("metadata") or {}).get("truestar_export") or {}
    out: Dict[str, Any] = {"name": ev.get("model") or hdr["program"].get("name") or os.path.basename(path),
                           "sha256": h["sha256"], "program_hash": hdr.get("program_hash"),
                           "format_version": h["format_version"], "io": io_formats(hdr["program"]),
                           "created": ev.get("created_utc"), "truestar_version": ev.get("truestar_version")}
    if envelope is not None:
        if pubkey is None:
            raise AttestError("TS2124", "a numerics receipt is read only with the signer's public key")
        r = _receipt(envelope, pubkey, h["sha256"])
        p = r["statement"]["predicate"]
        k = p["check"]
        out["check"] = {"source": "numerics receipt", "verdict": k["verdict"], "bound": k["bound"],
                        "worst_error": k["worst_error"], "per_output": k["per_output"], "executor": p["executor"],
                        "device": p["device"], "kernelset_id": p["contract"]["kernelset_id"],
                        "contract_version": p["contract"]["truestar_version"],
                        "predicate_type": r["statement"]["predicateType"],
                        "statement_sha256": r["statement_sha256"]}
    elif ev.get("checks"):
        per = [{"name": c.get("name"), "max_rel_error": c.get("max_rel_error")} for c in ev["checks"]]
        errs = [c["max_rel_error"] for c in per if isinstance(c["max_rel_error"], (int, float))]
        out["check"] = {"source": "export check", "verdict": "PASS" if ev.get("verified") else "FAIL",
                        "bound": ev.get("tolerance"), "worst_error": max(errs) if errs else None,
                        "per_output": per, "executor": "reference", "device": "cpu", "kernelset_id": None,
                        "contract_version": ev.get("truestar_version"), "predicate_type": None,
                        "statement_sha256": None}
    else:
        out["check"] = None
    return out


def _prop(name: str, value: Any) -> Dict[str, str]:
    return {"name": f"{NS}:{name}", "value": value if isinstance(value, str) else _num(value)}


def bom(path: str, envelope: Optional[Dict[str, Any]] = None, pubkey: Any = None) -> Dict[str, Any]:
    """A CycloneDX 1.6 BOM with one ``machine-learning-model`` component for a ``.tstar`` file.

    Args:
        path: the artifact.
        envelope: a numerics receipt for it (from ``truestar attest numerics``), optional; without one
            the check is the export check stored in the file.
        pubkey: the receipt signer's public key (required with ``envelope``; the receipt is verified).

    Returns:
        The BOM dict (:func:`dumps` serializes it, same input same bytes).
    """
    from .. import __version__
    e = evidence_of(path, envelope, pubkey)
    k = e["check"]
    ref = "truestar-model-" + e["sha256"][:16]
    card: Dict[str, Any] = {"bom-ref": ref + "-card",
                            "modelParameters": {"inputs": [{"format": f} for f in e["io"]["inputs"]],
                                                "outputs": [{"format": f} for f in e["io"]["outputs"]]}}
    props = [_prop("artifact:programHash", str(e["program_hash"])),
             _prop("artifact:formatVersion", str(e["format_version"]))]
    if k is not None:
        metrics = [{"type": "max relative error against float64", "value": _num(k["worst_error"]),
                    "slice": "all outputs"}]
        metrics += [{"type": "max relative error against float64", "value": _num(p["max_rel_error"]),
                     "slice": str(p["name"])} for p in k["per_output"]]
        card["quantitativeAnalysis"] = {"performanceMetrics": metrics}
        props += [_prop("check:source", k["source"]), _prop("check:reference", "float64"),
                  _prop("check:verdict", k["verdict"]), _prop("check:bound", k["bound"]),
                  _prop("check:worstError", k["worst_error"]), _prop("check:executor", k["executor"]),
                  _prop("check:device", k["device"])]
        if k["contract_version"]:
            props.append(_prop("contract:version", str(k["contract_version"])))
        if k["kernelset_id"]:
            props.append(_prop("kernelset:id", k["kernelset_id"]))
        if k["predicate_type"]:
            props += [_prop("predicate:type", k["predicate_type"]), _prop("predicate:sha256", k["statement_sha256"])]
    card["considerations"] = {"technicalLimitations": list(_LIMITS)}
    seed = e["sha256"] + ":" + str((k or {}).get("statement_sha256"))
    comp = {"type": "machine-learning-model", "bom-ref": ref, "name": str(e["name"]),
            "hashes": [{"alg": "SHA-256", "content": e["sha256"]}], "modelCard": card, "properties": props}
    return {"bomFormat": "CycloneDX", "specVersion": SPEC_VERSION,
            "serialNumber": "urn:uuid:" + str(uuid.uuid5(uuid.NAMESPACE_URL, "truestar:mlbom:" + seed)),
            "version": 1,
            "metadata": {"tools": {"components": [{"type": "application", "name": "truestar",
                                                   "version": __version__}]},
                         "component": {"type": "machine-learning-model", "bom-ref": ref + "-subject",
                                       "name": str(e["name"])}},
            "components": [comp]}


def dumps(doc: Dict[str, Any]) -> str:
    """The BOM as JSON text: two space indent, keys in a fixed order, newline at the end.

    Args:
        doc: the BOM.
    """
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


def check_shape(doc: Any) -> List[str]:
    """What a BOM written here lacks against the parts of the CycloneDX 1.6 schema it uses, or [].

    A small local check (no network, no schema package): top level fields, the component type, the
    hash algorithm and digest form, the model card's allowed keys, the metric and property fields, and
    the property name rule (namespace segments of letters and digits, colon separated).

    Args:
        doc: the BOM dict.
    """
    import re
    bad: List[str] = []
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    if doc.get("bomFormat") != "CycloneDX" or doc.get("specVersion") != SPEC_VERSION:
        bad.append("bomFormat must be CycloneDX and specVersion 1.6")
    if not re.fullmatch(r"urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                        str(doc.get("serialNumber"))):
        bad.append("serialNumber is not urn:uuid form")
    if not isinstance(doc.get("version"), int) or doc["version"] < 1:
        bad.append("version must be an integer at least 1")
    comps = doc.get("components")
    if not isinstance(comps, list) or not comps:
        return bad + ["no components"]
    for c in comps:
        if c.get("type") != "machine-learning-model" or not isinstance(c.get("name"), str):
            bad.append("a component needs type machine-learning-model and a name")
        for h in c.get("hashes", []):
            if h.get("alg") != "SHA-256" or not re.fullmatch(r"[0-9a-f]{64}", str(h.get("content"))):
                bad.append("a hash must be SHA-256 with 64 hex digits")
        card = c.get("modelCard", {})
        extra = set(card) - {"bom-ref", "modelParameters", "quantitativeAnalysis", "considerations", "properties"}
        if extra:
            bad.append(f"modelCard has keys the schema does not allow: {sorted(extra)}")
        mp = card.get("modelParameters", {})
        for side in ("inputs", "outputs"):
            if any(set(x) != {"format"} or not isinstance(x["format"], str) for x in mp.get(side, [])):
                bad.append(f"modelParameters.{side} items hold only a format string")
        for m in card.get("quantitativeAnalysis", {}).get("performanceMetrics", []):
            if set(m) - {"type", "value", "slice", "confidenceInterval"} or \
                    not all(isinstance(m.get(f), str) for f in ("type", "value")):
                bad.append("a performance metric holds type, value and slice strings only")
        for p in c.get("properties", []):
            if set(p) - {"name", "value"} or not isinstance(p.get("name"), str) or \
                    not isinstance(p.get("value", ""), str):
                bad.append("a property holds a name and a string value only")
            elif not re.fullmatch(r"[a-z0-9]+(:[A-Za-z0-9]+)+", p["name"]):
                bad.append(f"property name {p['name']!r} breaks the namespace rule")
    return bad
