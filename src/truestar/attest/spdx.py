"""The SPDX 3.0.1 AI profile: which ``AIPackage`` fields a document fills, and one written for a Truestar
artifact (docs/ATTEST.md, "ML BOM and SPDX AI").

:func:`check` reads an SPDX 3.0.1 JSON-LD document (``@context`` the 3.0.1 context, elements in
``@graph``) or a bare ``ai_AIPackage`` element. For each AI package it reports the 15 AI profile
fields present and missing, the fields the AI profile makes required (inherited from Element,
Artifact, SoftwareArtifact and Package) that are missing, values of the wrong form (enumerations,
string lists, dictionary entries, date times), and which Truestar evidence fills which field
(:data:`EVIDENCE_FIELDS`).

:func:`aipackage` writes a minimal document for a ``.tstar`` file: a creation info, the supplier
and one ``ai_AIPackage`` with the required fields, ``verifiedUsing`` the file's sha256, and the AI
fields Truestar evidence fills. The shape rules here are a small local subset of the SPDX 3.0.1
JSON schema written for this module; nothing is fetched. Nothing here imports torch.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .envelope import AttestError

CONTEXT = "https://spdx.org/rdf/3.0.1/spdx-context.jsonld"
SPEC_VERSION = "3.0.1"
AI_TYPE = "ai_AIPackage"

# The AIPackage class's own properties (spdx.github.io/spdx-spec/v3.0.1/model/AI/Classes/AIPackage/),
# as JSON-LD keys, with the form of their values.
AI_FIELDS: Dict[str, str] = {
    "ai_autonomyType": "presence", "ai_domain": "strings", "ai_energyConsumption": "object",
    "ai_hyperparameter": "dict_entries", "ai_informationAboutApplication": "string",
    "ai_informationAboutTraining": "string", "ai_limitation": "string", "ai_metric": "dict_entries",
    "ai_metricDecisionThreshold": "dict_entries", "ai_modelDataPreprocessing": "strings",
    "ai_modelExplainability": "strings", "ai_safetyRiskAssessment": "risk", "ai_standardCompliance": "strings",
    "ai_typeOfModel": "strings", "ai_useSensitivePersonalInformation": "presence",
}
# Inherited properties the AIPackage page lists with minCount 1.
REQUIRED: Dict[str, str] = {
    "spdxId": "iri", "creationInfo": "creation", "name": "string", "releaseTime": "datetime",
    "suppliedBy": "iri", "software_downloadLocation": "string", "software_packageVersion": "string",
    "software_primaryPurpose": "purpose",
}
PRESENCE = ("yes", "no", "noAssertion")
RISK = ("serious", "high", "medium", "low")
PURPOSES = ("application", "archive", "bom", "configuration", "container", "data", "device", "deviceDriver",
            "diskImage", "documentation", "evidence", "executable", "file", "filesystemImage", "firmware",
            "framework", "install", "library", "manifest", "model", "module", "operatingSystem", "other", "patch",
            "platform", "requirement", "source", "specification", "test")
_DATETIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
_IRI = re.compile(r"(?!_:).+:.+")
_SEMVER = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?")

#: Which Truestar evidence fills which AI profile field.
EVIDENCE_FIELDS: Dict[str, str] = {
    "ai_metric": "the worst relative error against float64 over all outputs, and one entry per output",
    "ai_metricDecisionThreshold": "the bound the check compares the worst error with",
    "ai_standardCompliance": "the Truestar numerics predicate type URI (a signed receipt) or the export check",
    "ai_limitation": "what the float64 check does not cover (other inputs, other executors or devices)",
}
METRIC_KEY = "max relative error against float64"
EXPORT_CHECK = "https://github.com/SharvenRane/truestar/blob/main/docs/EXPORT.md"   # the check stored in every .tstar


class SpdxError(AttestError):
    """The input is not an SPDX 3.0.1 document or holds no AI package (TS2783)."""


def _form_problem(form: str, v: Any, graph_ids: set) -> Optional[str]:
    if form == "string":
        return None if isinstance(v, str) else "is not a string"
    if form == "strings":
        return None if isinstance(v, list) and all(isinstance(x, str) for x in v) else "is not a list of strings"
    if form == "presence":
        return None if v in PRESENCE else f"is {v!r}, not one of {', '.join(PRESENCE)}"
    if form == "risk":
        return None if v in RISK else f"is {v!r}, not one of {', '.join(RISK)}"
    if form == "purpose":
        return None if v in PURPOSES else f"is {v!r}, not a software purpose"
    if form == "datetime":
        return None if isinstance(v, str) and _DATETIME.fullmatch(v) else "is not a date time YYYY-MM-DDTHH:MM:SSZ"
    if form == "iri":
        return None if isinstance(v, str) and _IRI.fullmatch(v) else "is not an IRI"
    if form == "object":
        return None if isinstance(v, dict) else "is not an object"
    if form == "dict_entries":
        if not isinstance(v, list):
            return "is not a list of DictionaryEntry objects"
        for x in v:
            if not isinstance(x, dict) or x.get("type") != "DictionaryEntry" or not isinstance(x.get("key"), str) \
                    or not isinstance(x.get("value", ""), str) or set(x) - {"type", "key", "value"}:
                return "holds an entry that is not a DictionaryEntry with a string key and string value"
        return None
    if form == "creation":
        if isinstance(v, str):
            return None if v in graph_ids else f"names creation info {v!r}, which the document does not hold"
        return _creation_problem(v)
    return None


def _creation_problem(v: Any) -> Optional[str]:
    if not isinstance(v, dict) or v.get("type") != "CreationInfo":
        return "is not a CreationInfo object"
    if not isinstance(v.get("specVersion"), str) or not _SEMVER.fullmatch(v["specVersion"]):
        return "has no semantic version specVersion"
    if not isinstance(v.get("created"), str) or not _DATETIME.fullmatch(v["created"]):
        return "has no created date time"
    if not isinstance(v.get("createdBy"), list) or not v["createdBy"]:
        return "has no createdBy agent"
    return None


def _elements(doc: Any) -> List[Dict[str, Any]]:
    if isinstance(doc, dict) and doc.get("type") == AI_TYPE:
        return [doc]
    if not isinstance(doc, dict) or doc.get("@context") != CONTEXT or not isinstance(doc.get("@graph"), list):
        raise SpdxError("TS2783", f"not an SPDX {SPEC_VERSION} JSON-LD document (needs @context {CONTEXT} and an "
                                  "@graph list) nor an ai_AIPackage element")
    return [e for e in doc["@graph"] if isinstance(e, dict)]


def check(doc: Any) -> Dict[str, Any]:
    """Which AI profile fields each AI package of an SPDX 3.0.1 document fills.

    Args:
        doc: the parsed JSON-LD document, or one ``ai_AIPackage`` element.

    Returns:
        ``{"spec_version", "packages": [{"spdxId", "name", "present", "missing", "required_missing",
        "problems", "truestar_fields"}], "complete"}``; ``complete`` is True when no package misses a
        required field or holds a value of the wrong form.
    """
    elems = _elements(doc)
    ids = {e.get("@id") for e in elems if e.get("type") == "CreationInfo"} | \
          {e.get("spdxId") for e in elems if e.get("spdxId")}
    infos = [e for e in elems if e.get("type") == "CreationInfo"]
    spec = infos[0].get("specVersion") if infos else None
    pkgs = [e for e in elems if e.get("type") == AI_TYPE]
    if not pkgs:
        raise SpdxError("TS2783", "the document holds no ai_AIPackage element")
    out = []
    for p in pkgs:
        if spec is None and isinstance(p.get("creationInfo"), dict):
            spec = p["creationInfo"].get("specVersion")
        problems = []
        for f, form in list(AI_FIELDS.items()) + list(REQUIRED.items()):
            if f in p:
                why = _form_problem(form, p[f], ids)
                if why:
                    problems.append(f"{f} {why}")
        present = sorted(f for f in AI_FIELDS if f in p)
        filled = {}
        for f in EVIDENCE_FIELDS:
            if f in ("ai_metric", "ai_metricDecisionThreshold"):
                vals = p.get(f) if isinstance(p.get(f), list) else []
                filled[f] = any(isinstance(x, dict) and str(x.get("key", "")).startswith(METRIC_KEY) for x in vals)
            else:
                filled[f] = f in p
        out.append({"spdxId": p.get("spdxId"), "name": p.get("name"), "present": present,
                    "missing": sorted(set(AI_FIELDS) - set(present)),
                    "required_missing": sorted(f for f in REQUIRED if f not in p), "problems": problems,
                    "truestar_fields": {f: {"evidence": EVIDENCE_FIELDS[f], "filled": filled[f]}
                                        for f in EVIDENCE_FIELDS}})
    if spec is not None and spec != SPEC_VERSION:
        for o in out:
            o["problems"].append(f"creation info specVersion is {spec}, this check reads {SPEC_VERSION}")
    return {"spec_version": spec, "packages": out,
            "complete": all(not o["required_missing"] and not o["problems"] for o in out)}


def _zulu(t: Optional[str]) -> Optional[str]:
    """``2026-12-16T00:12:00+00:00`` (export evidence) as ``2026-12-16T00:12:00Z``."""
    if not isinstance(t, str):
        return None
    t = t.replace("+00:00", "Z")
    return t if _DATETIME.fullmatch(t) else None


def aipackage(path: str, envelope: Optional[Dict[str, Any]] = None, pubkey: Any = None, *,
              supplier: str = "Truestar user", download_location: str = "NOASSERTION",
              release_time: Optional[str] = None, version: Optional[str] = None) -> Dict[str, Any]:
    """A minimal SPDX 3.0.1 document with one ``ai_AIPackage`` for a ``.tstar`` file.

    Args:
        path: the artifact.
        envelope: a numerics receipt for it, optional (verified with ``pubkey``).
        pubkey: the receipt signer's public key.
        supplier: the supplying organization's name.
        download_location: where the file can be fetched (``NOASSERTION`` by default).
        release_time: ``YYYY-MM-DDTHH:MM:SSZ`` (default: the export time stored in the file).
        version: the package version (default: the first 12 digits of the program hash).

    Returns:
        The JSON-LD document dict (:func:`check` reports it complete).
    """
    from .mlbom import evidence_of
    e = evidence_of(path, envelope, pubkey)
    when = release_time or _zulu(e.get("created"))
    if not when or not _DATETIME.fullmatch(when):
        raise AttestError("TS2125", "give release_time as YYYY-MM-DDTHH:MM:SSZ (the file holds no export time)")
    base = "urn:truestar:spdx:" + e["sha256"]
    org = base + ":supplier"
    pkg: Dict[str, Any] = {
        "type": AI_TYPE, "spdxId": base + ":model", "creationInfo": "_:creationinfo", "name": str(e["name"]),
        "releaseTime": when, "suppliedBy": org, "software_downloadLocation": download_location,
        "software_packageVersion": version or str(e["program_hash"])[:12], "software_primaryPurpose": "model",
        "verifiedUsing": [{"type": "Hash", "algorithm": "sha256", "hashValue": e["sha256"]}],
        "ai_limitation": " ".join(("The relative error is per output, against the output's largest float64",
                                   "magnitude, on the inputs of the check only; it holds for the executor and",
                                   "device the check names.")),
    }
    k = e["check"]
    if k is not None:
        metrics = [{"type": "DictionaryEntry", "key": METRIC_KEY, "value": repr(float(k["worst_error"]))}] \
            if k["worst_error"] is not None else []
        metrics += [{"type": "DictionaryEntry", "key": f"{METRIC_KEY}, {p['name']}", "value": repr(float(p["max_rel_error"]))}
                    for p in k["per_output"] if isinstance(p.get("max_rel_error"), (int, float))]
        pkg["ai_metric"] = metrics
        pkg["ai_metricDecisionThreshold"] = [{"type": "DictionaryEntry", "key": METRIC_KEY,
                                              "value": repr(float(k["bound"]))}]
        pkg["ai_standardCompliance"] = [k["predicate_type"] or EXPORT_CHECK]
    return {"@context": CONTEXT, "@graph": [
        {"type": "CreationInfo", "@id": "_:creationinfo", "specVersion": SPEC_VERSION, "created": when,
         "createdBy": [org]},
        {"type": "Organization", "spdxId": org, "creationInfo": "_:creationinfo", "name": supplier},
        pkg]}
