"""Signed envelopes around Truestar evidence (docs/ATTEST.md).

The carrier is the DSSE envelope format (github.com/secure-systems-lab/dsse, protocol v1) holding
an in-toto Statement v1 (github.com/in-toto/attestation, spec/v1). Both are implemented here from
their spec text; the JSON field names below (``payloadType``, ``payload``, ``signatures``,
``keyid``, ``sig``, ``_type``, ``subject``, ``digest``, ``predicateType``, ``predicate``) are the
names those specs fix on the wire, so stock verifiers read the files.

* The signature is Ed25519 over the pre authentication encoding of the payload type and the
  serialized statement: ``"DSSEv1" SP LEN(type) SP type SP LEN(body) SP body``, LEN the byte
  length in ASCII decimal (:func:`pae`). The envelope carries the body base64 encoded.
* The statement's subjects are files by sha256: the manifest file, the outputs file it names, and
  any weights, inputs or outputs files given. Its predicate type is one of Truestar's own URIs
  (:data:`PREDICATE_TYPES`), versioned; its predicate holds the manifest itself.

:func:`verify` refuses by code: TS2120 no signature by a trusted key, TS2121 a payload type other
than in-toto's, TS2122 a statement type or predicate type it does not accept, TS2123 a subject file
missing or with another digest, TS2124 a malformed envelope, statement or key, TS2128 a predicate
whose manifest fails its own digest. It needs neither torch nor ``cryptography``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from . import ed25519
from . import evidence as _ev
from .challenge import CHALLENGE_SCHEMA, check_report as _check_challenge

PAYLOAD_TYPE = "application/vnd.in-toto+json"
STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
_BASE = "https://github.com/SharvenRane/truestar/blob/main/docs/ATTEST.md#"
PREDICATE_TYPES = {"changepack": _BASE + "changepack-v1", "evalcert": _BASE + "evalcert-v1",
                   "trainchallenge": _BASE + "trainchallenge-v1",
                   "benchrow": _BASE + "benchrow-v1", "bitcert": _BASE + "bitcert-v1",
                   "bitsgate": _BASE + "bitsgate-v1", "kernelset": _BASE + "kernelset-v1",
                   "selftest": _BASE + "selftest-v1", "qualkit": _BASE + "qualkit-v1",
                   # a served or compiled output checked against float64 with a bound (attest/numerics.py)
                   "numerics": _BASE + "numerics-v1",
                   # the build record of `truestar attest provenance`: SLSA build provenance v1 on the
                   # wire (its own predicate type URI, so stock SLSA readers take it), Truestar's buildType
                   "cirun": "https://slsa.dev/provenance/v1"}
_KIND_OF = {v: k for k, v in PREDICATE_TYPES.items()}
_CHANGEPACK_SCHEMA = "truestar.changepack/1"
_EVALCERT_FORMAT = "truestar-eval-certificate"

KeyLike = Union[bytes, str]


class AttestError(ValueError):
    """An attestation could not be written or does not verify; ``code`` is its TS code.

    Args:
        code: the TS code of the refusal.
        message: what could not be written or verified.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def pae(payload_type: str, body: bytes) -> bytes:
    """DSSE v1 pre authentication encoding: the bytes a signature covers.

    Args:
        payload_type: the envelope's payload type.
        body: the serialized payload.

    Returns:
        ``b"DSSEv1 " + len(type) + b" " + type + b" " + len(body) + b" " + body``.

    Example:
        from truestar.attest import pae
        assert pae("t", b"ab") == b"DSSEv1 1 t 2 ab"
    """
    t = payload_type.encode("utf-8")
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(body), body)


def _b64decode(s: Any, what: str) -> bytes:
    """Standard or URL safe base64, padding optional (DSSE: a verifier accepts either)."""
    if not isinstance(s, str):
        raise AttestError("TS2124", f"{what} is not a base64 string")
    t = s.strip().replace("-", "+").replace("_", "/")
    t += "=" * (-len(t) % 4)
    try:
        return base64.b64decode(t, validate=True)
    except ValueError:
        raise AttestError("TS2124", f"{what} is not valid base64") from None


def keyid(public_key: bytes) -> str:
    """Truestar's key id for an Ed25519 public key: sha256 of its 32 raw bytes, hex. DSSE treats a
    key id as an unauthenticated hint; :func:`verify` never relies on it.

    Args:
        public_key: the 32 byte public key.

    Returns:
        64 hex digits.
    """
    return hashlib.sha256(public_key).hexdigest()


def _seed(key: KeyLike) -> bytes:
    if isinstance(key, bytes) and len(key) == 32:
        return key
    try:
        return ed25519.read_private(key.decode() if isinstance(key, bytes) else key)
    except (ed25519.KeyFormatError, UnicodeDecodeError) as e:
        raise AttestError("TS2124", str(e).replace("TS2124: ", "")) from None


def _public(key: KeyLike) -> bytes:
    if isinstance(key, bytes) and len(key) == 32:
        return key
    try:
        return ed25519.read_public(key.decode() if isinstance(key, bytes) else key)
    except (ed25519.KeyFormatError, UnicodeDecodeError) as e:
        raise AttestError("TS2124", str(e).replace("TS2124: ", "")) from None


def sign_payload(body: bytes, key: KeyLike, payload_type: str = PAYLOAD_TYPE, key_hint: str = "") -> Dict[str, Any]:
    """A DSSE envelope of any payload, signed with one Ed25519 key.

    Args:
        body: the serialized payload.
        key: the private key (32 bytes, ``ed25519:<hex>`` text or PEM).
        payload_type: the envelope's payload type.
        key_hint: the signature's ``keyid`` (DSSE: optional and unauthenticated). Empty by default:
            cosign 3.1.6 skips a signature whose key id is not the one it computes for its key, and
            accepts an empty one; :func:`keyid` gives Truestar's id when a hint is wanted.

    Returns:
        The envelope as a dict.
    """
    seed = _seed(key)
    sig = ed25519.sign(seed, pae(payload_type, body))
    return {"payload": base64.b64encode(body).decode(), "payloadType": payload_type,
            "signatures": [{"keyid": key_hint, "sig": base64.b64encode(sig).decode()}]}


def open_envelope(envelope: Dict[str, Any], public_keys: Union[KeyLike, Sequence[KeyLike]]) -> bytes:
    """Check a DSSE envelope's signatures and return its payload bytes.

    Args:
        envelope: the envelope dict.
        public_keys: one trusted public key or a list; one valid signature by any of them suffices.

    Returns:
        The payload bytes (after the signature check, before any payload type check).
    """
    if not isinstance(envelope, dict) or not {"payload", "payloadType", "signatures"} <= set(envelope):
        raise AttestError("TS2124", "not a DSSE envelope (needs payload, payloadType and signatures)")
    ptype = envelope["payloadType"]
    if not isinstance(ptype, str):
        raise AttestError("TS2124", "payloadType is not a string")
    body = _b64decode(envelope["payload"], "payload")
    sigs = envelope["signatures"]
    if not isinstance(sigs, list) or not sigs:
        raise AttestError("TS2120", "the envelope carries no signature")
    keys = [public_keys] if isinstance(public_keys, (bytes, str)) else list(public_keys)
    trusted = [_public(k) for k in keys]
    if not trusted:
        raise AttestError("TS2124", "no trusted public key given")
    msg = pae(ptype, body)
    for s in sigs:
        if not isinstance(s, dict) or "sig" not in s:
            continue
        try:
            raw = _b64decode(s["sig"], "sig")
        except AttestError:
            continue
        if any(ed25519.verify(pk, msg, raw) for pk in trusted):
            return body
    raise AttestError("TS2120", f"none of the {len(sigs)} signature(s) verifies under the trusted key "
                                f"(edited payload or payload type, or signed by another key)")


def file_sha256(path: str) -> str:
    """sha256 of a file's bytes, hex.

    Args:
        path: the file.

    Returns:
        64 hex digits.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kind_of(manifest: Dict[str, Any]) -> str:
    """Which Truestar evidence a document is: changepack, evalcert or trainchallenge.

    Args:
        manifest: the document.

    Returns:
        The kind (a key of :data:`PREDICATE_TYPES`).
    """
    if not isinstance(manifest, dict):
        raise AttestError("TS2125", "the manifest is not a JSON object")
    if manifest.get("schema") == _CHANGEPACK_SCHEMA:
        return "changepack"
    if manifest.get("format") == _EVALCERT_FORMAT:
        return "evalcert"
    if manifest.get("schema") == CHALLENGE_SCHEMA:
        return "trainchallenge"
    more = _ev.kind_of(manifest)
    if more is not None:
        return more
    raise AttestError("TS2125", "not a changepack manifest, evalcert certificate, training challenge report, bench "
                                "result, bit certificate, bits record, kernel manifest, selftest record or "
                                "qualification kit")


def _subject_name(path: str, root: str) -> str:
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    if rel.startswith("..") or os.path.isabs(rel):
        raise AttestError("TS2125", f"{path} is outside {root}: a subject is named relative to the root "
                                    "directory so another machine can find it")
    return rel.replace(os.sep, "/")


def _canon(d: Any) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


def _changepack_ok(doc: Dict[str, Any]) -> bool:
    """The changepack seal digest (sha256 of the canonical body without the seal; changepack.pack)."""
    body = {k: v for k, v in doc.items() if k != "seal"}
    return (doc.get("seal") or {}).get("digest") == hashlib.sha256(_canon(body)).hexdigest()


def _evalcert_ok(doc: Dict[str, Any]) -> bool:
    """The evalcert certificate_id (truestar.evalcert.certificate_id) matches the document."""
    try:
        want = hashlib.sha256(json.dumps([doc["identity"], doc["result"]["outputs_sha256"], doc["result"]["metrics"]],
                                         sort_keys=True).encode()).hexdigest()
    except (KeyError, TypeError):
        return False
    return want == doc.get("certificate_id")


def _inconsistent(kind: str, doc: Dict[str, Any]) -> Optional[str]:
    """Why a document's own evidence does not hold together, or None."""
    if kind == "changepack" and not _changepack_ok(doc):
        return "the changepack manifest fails its own digest (edited after it was written)"
    if kind == "evalcert" and not _evalcert_ok(doc):
        return "the evalcert certificate_id does not match its contents (edited after it was written)"
    if kind == "trainchallenge":
        return _check_challenge(doc)
    if kind in _ev.KINDS:
        return _ev.KINDS[kind][1](doc)
    return None


def wrap(manifest: Union[Dict[str, Any], str], key: KeyLike, artifacts: Iterable[str] = (),
         root: Optional[str] = None, report: Optional[Dict[str, Any]] = None, key_hint: str = "",
         base: Optional[str] = None, validator: Any = None) -> Dict[str, Any]:
    """Sign Truestar evidence as an in-toto statement in a DSSE envelope: a changepack manifest,
    evalcert certificate, training challenge report, bench result, bit certificate, bits record,
    kernel manifest, selftest record or qualification kit (:func:`kind_of`).

    Args:
        manifest: the document, or the path of its JSON file (then the file is a subject, and for a
            changepack manifest so is the outputs file it names when it is beside it).
        key: Ed25519 private key (32 bytes, ``ed25519:<hex>`` text or PEM text).
        artifacts: more files to list as subjects by sha256 (weights, inputs, outputs).
        root: directory subject names are relative to (default: the manifest's directory, or the
            current directory for a dict).
        report: for a changepack manifest, a compare report (``ChangeReport.to_dict()``) to carry
            its verdict in the predicate.
        key_hint: the signature's ``keyid`` (see :func:`sign_payload`).
        base: for a kernel manifest, the base manifest file to compare with: the predicate then
            carries both digests and the verdict IDENTICAL or CHANGED, and the base is a subject.
        validator: for a bench result, ``validate`` of scripts/benchspec.py (default: found in the
            checkout above the result file or the current directory; None there: verdict UNCHECKED).

    Returns:
        The envelope dict (:func:`save` writes it).
    """
    paths: List[str] = []
    if isinstance(manifest, str):
        root = root or os.path.dirname(os.path.abspath(manifest))
        try:
            with open(manifest, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise AttestError("TS2125", f"cannot read {manifest}: {e}") from None
        paths.append(manifest)
    else:
        doc = manifest
        root = root or os.getcwd()
    kind = kind_of(doc)
    why = _inconsistent(kind, doc)
    if why:
        raise AttestError("TS2128", why + "; nothing was signed")
    if kind == "changepack" and doc.get("outputs_file"):
        side = os.path.join(root, doc["outputs_file"])
        if os.path.isfile(side):
            paths.append(side)
    summary_kind = kind in _ev.KINDS and _ev.KINDS[kind][2]
    extra: Dict[str, Any] = {}
    if summary_kind:
        if not paths:
            raise AttestError("TS2125", f"a {kind} document is attested by digest: give it as a file path, so the "
                                        "file itself is a subject")
        extra["evidence"] = _subject_name(paths[0], root)
        extra["summary"] = _ev.summary(kind, doc)
        if kind == "benchrow":
            if validator is None:
                found = _ev.find_benchspec(paths[0], os.getcwd())
                validator = _ev.load_validator(found) if found else None
            extra.update(_ev.bench_verdict(doc, validator or None))
        if base is not None and kind != "kernelset":
            raise AttestError("TS2125", "base= compares two kernel manifests; this document is " + kind)
        if base is not None:
            try:
                with open(base, encoding="utf-8") as f:
                    bdoc = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                raise AttestError("TS2125", f"cannot read {base}: {e}") from None
            if _ev.kind_of(bdoc) != "kernelset":
                raise AttestError("TS2125", f"{base} is not a kernel_diff manifest")
            why = _ev.kernelset_inconsistent(bdoc)
            if why:
                raise AttestError("TS2128", "base: " + why + "; nothing was signed")
            extra["base"] = {"evidence": _subject_name(base, root), "summary": _ev.kernelset_summary(bdoc)}
            extra["verdict"] = _kernel_verdict(extra)
            paths.append(base)
    elif base is not None:
        raise AttestError("TS2125", "base= compares two kernel manifests; this document is " + kind)
    paths += list(artifacts)
    subjects, seen = [], set()
    for p in paths:
        if not os.path.isfile(p):
            raise AttestError("TS2125", f"artifact {p} is not a file")
        name = _subject_name(p, root)
        if name in seen:
            continue
        seen.add(name)
        subjects.append({"name": name, "digest": {"sha256": file_sha256(p)}})
    if kind == "trainchallenge":
        why = _journal_mismatch(doc, paths)
        if why:
            raise AttestError("TS2128", why + "; nothing was signed")
    if not subjects:
        raise AttestError("TS2125", "no subject: give the manifest as a file path or name artifact files; a statement "
                                    "must say which files it is about")
    from .. import __version__
    predicate: Dict[str, Any] = {"kind": kind, "truestar_version": __version__}
    if summary_kind:
        predicate.update(extra)
    else:
        predicate["manifest"] = doc
    if report is not None:
        if kind != "changepack":
            raise AttestError("TS2125", "report= is a changepack compare report; this manifest is " + kind)
        predicate["report"] = report
        predicate["verdict"] = report.get("verdict")
    statement = {"_type": STATEMENT_TYPE, "subject": subjects, "predicateType": PREDICATE_TYPES[kind],
                 "predicate": predicate}
    return sign_payload(_canon(statement), key, key_hint=key_hint)


def to_bundle(envelope: Dict[str, Any]) -> Dict[str, Any]:
    """The envelope inside a Sigstore bundle v0.3 document with a public key hint and no log entry,
    the form ``cosign verify-blob-attestation --bundle FILE --key PUB --insecure-ignore-tlog``
    reads (cosign 3 takes no bare envelope). The envelope is carried unchanged.

    Args:
        envelope: the envelope dict.

    Returns:
        The bundle dict.
    """
    hint = next((s.get("keyid") for s in envelope.get("signatures", []) if s.get("keyid")), "") or "truestar"
    return {"mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
            "verificationMaterial": {"publicKey": {"hint": hint}, "tlogEntries": []},
            "dsseEnvelope": envelope}


def save(envelope: Dict[str, Any], path: str) -> str:
    """Write an envelope as one JSON line (a valid ``.dsse.json`` and ``.intoto.jsonl`` file).

    Args:
        envelope: the envelope dict.
        path: where to write.

    Returns:
        The path.
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(envelope, separators=(",", ":")) + "\n")
    return path


def load(path: str) -> Dict[str, Any]:
    """Read an envelope file: one JSON document, or the first line of a JSON lines file.

    Args:
        path: the file.

    Returns:
        The envelope dict (not verified).
    """
    try:
        text = open(path, encoding="utf-8").read()
    except OSError as e:
        raise AttestError("TS2124", f"cannot read {path}: {e}") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    lines = [ln for ln in text.splitlines() if ln.strip()]
    try:
        return json.loads(lines[0]) if lines else None
    except json.JSONDecodeError:
        raise AttestError("TS2124", f"{path} holds no JSON envelope") from None


def verify(envelope: Union[Dict[str, Any], str], public_key: Union[KeyLike, Sequence[KeyLike]],
           root: Optional[str] = None, predicate_type: Optional[str] = None, files: bool = True,
           validator: Any = None) -> Dict[str, Any]:
    """Verify an envelope written by :func:`wrap` and return its statement.

    Order: signature over the pre authentication encoding (TS2120), payload type (TS2121),
    statement type and predicate type (TS2122), statement shape (TS2124), the predicate's own
    manifest digest (TS2128), then every subject file against its sha256 (TS2123).

    Args:
        envelope: the envelope dict or its file path.
        public_key: the trusted signer's Ed25519 public key (32 bytes, hex or PEM), or a list.
        root: directory the subject names are relative to (default: the envelope file's
            directory, or the current directory for a dict).
        predicate_type: accept only this predicate type (default: any of :data:`PREDICATE_TYPES`).
        files: check the subject files (default True; False checks the signature and contents
            only, for a verifier that has the envelope and not the artifacts). With files, a bench
            result's or kernel manifest's summary is recomputed from its subject file.
        validator: for a bench result, ``validate`` of scripts/benchspec.py: the verdict is then
            recomputed too (default None: the signed verdict is reported, not recomputed).

    Returns:
        The statement dict.
    """
    if isinstance(envelope, str):
        root = root or os.path.dirname(os.path.abspath(envelope))
        envelope = load(envelope)
    root = root or os.getcwd()
    body = open_envelope(envelope, public_key)
    if envelope["payloadType"] != PAYLOAD_TYPE:
        raise AttestError("TS2121", f"payloadType is {envelope['payloadType']!r}, not {PAYLOAD_TYPE!r}")
    try:
        st = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise AttestError("TS2124", "the payload is not JSON") from None
    if not isinstance(st, dict) or st.get("_type") != STATEMENT_TYPE:
        raise AttestError("TS2122", f"the payload is not an in-toto Statement v1 (_type "
                                    f"{st.get('_type') if isinstance(st, dict) else None!r})")
    pt = st.get("predicateType")
    accept = [predicate_type] if predicate_type else list(PREDICATE_TYPES.values())
    if pt not in accept:
        raise AttestError("TS2122", f"predicateType {pt!r} is not one accepted here ({', '.join(accept)})")
    subjects, pred = st.get("subject"), st.get("predicate")
    if not isinstance(subjects, list) or not subjects or not isinstance(pred, dict):
        raise AttestError("TS2124", "the statement needs a non empty subject list and a predicate object")
    kind = _KIND_OF.get(pt)
    doc = pred.get("manifest")
    if kind == "cirun":
        from .provenance import check_predicate
        why = check_predicate(pred)
        if why:
            raise AttestError("TS2128", why)
    elif kind == "numerics":
        from .numerics import check_predicate as _numerics_ok
        why = _numerics_ok(pred)
        if why:
            raise AttestError("TS2128", why)
    elif kind is not None and _ev.KINDS.get(kind, (None, None, False))[2]:
        why = _summary_inconsistent(kind, pred)
        if why:
            raise AttestError("TS2128", why)
    elif kind is not None:
        if not isinstance(doc, dict) or kind_of_or_none(doc) != kind:
            raise AttestError("TS2128", f"the predicate does not hold a {kind} document")
        why = _inconsistent(kind, doc)
        if why:
            raise AttestError("TS2128", why)
    for s in subjects:
        if not isinstance(s, dict) or not isinstance(s.get("name"), str) or not isinstance(s.get("digest"), dict):
            raise AttestError("TS2124", "a subject needs a name and a digest object")
        want = s["digest"].get("sha256")
        if not isinstance(want, str):
            raise AttestError("TS2123", f"subject {s['name']!r} has no sha256 digest")
        if not files:
            continue
        name = s["name"]
        if os.path.isabs(name) or ".." in name.replace("\\", "/").split("/"):
            raise AttestError("TS2124", f"subject name {name!r} leaves the root directory")
        p = os.path.join(root, *name.split("/"))
        if not os.path.isfile(p):
            raise AttestError("TS2123", f"subject {name!r} is not a file under {root}")
        got = file_sha256(p)
        if got != want.lower():
            raise AttestError("TS2123", f"subject {name!r} has sha256 {got[:16]}..., the statement says {want[:16]}...")
    if files and kind == "trainchallenge":
        why = _journal_mismatch(doc, [os.path.join(root, *s["name"].split("/")) for s in subjects])
        if why:
            raise AttestError("TS2128", why)
    if files and kind == "numerics":
        from .numerics import model_mismatch
        why = model_mismatch(pred, root)
        if why:
            raise AttestError("TS2123", why)
    if files and kind is not None and _ev.KINDS.get(kind, (None, None, False))[2]:
        why = _summary_mismatch(kind, pred, root, {s["name"] for s in subjects}, validator)
        if why:
            raise AttestError("TS2128", why)
    return st


def _kernel_verdict(pred: Dict[str, Any]) -> str:
    return "IDENTICAL" if pred["summary"]["digest"] == pred["base"]["summary"]["digest"] else "CHANGED"


def _summary_inconsistent(kind: str, pred: Dict[str, Any]) -> Optional[str]:
    """Why a digest kind's predicate contradicts itself (checked without the files), or None."""
    if not isinstance(pred.get("summary"), dict) or not isinstance(pred.get("evidence"), str):
        return f"the {kind} predicate needs a summary and the evidence subject name"
    if kind == "kernelset" and "base" in pred:
        b = pred.get("base")
        if not isinstance(b, dict) or not isinstance(b.get("summary"), dict):
            return "the kernelset predicate's base needs a summary"
        if pred.get("verdict") != _kernel_verdict(pred):
            return (f"the kernelset verdict {pred.get('verdict')!r} does not follow from the digests "
                    f"{pred['summary'].get('digest')} and {b['summary'].get('digest')}")
    if kind == "benchrow" and pred.get("verdict") not in ("QUOTABLE", "PROVISIONAL", "UNCHECKED"):
        return f"the benchrow verdict {pred.get('verdict')!r} is not QUOTABLE, PROVISIONAL or UNCHECKED"
    if kind == "benchrow" and (pred.get("verdict") == "QUOTABLE") != (not pred.get("reasons")):
        return "the benchrow verdict and its reasons disagree"
    return None


def _summary_mismatch(kind: str, pred: Dict[str, Any], root: str, names: set, validator: Any) -> Optional[str]:
    """Recompute a digest kind's summary from its subject file(s); why it differs, or None."""
    def load_subject(name: str) -> Any:
        if name not in names:
            raise AttestError("TS2128", f"the evidence {name!r} is not a subject of the statement")
        with open(os.path.join(root, *name.split("/")), encoding="utf-8") as f:
            return json.load(f)
    try:
        doc = load_subject(pred["evidence"])
    except (OSError, ValueError) as e:
        return f"the evidence file {pred['evidence']!r} cannot be read: {e}"
    if _ev.kind_of(doc) != kind:
        return f"the evidence file {pred['evidence']!r} is not a {kind} document"
    got = _ev.summary(kind, doc)
    if got != pred["summary"]:
        diff = sorted(k for k in set(got) | set(pred["summary"]) if got.get(k) != pred["summary"].get(k))
        return f"the {kind} summary differs from its evidence file in {', '.join(diff)}"
    if kind == "kernelset" and "base" in pred:
        try:
            bdoc = load_subject(pred["base"]["evidence"])
        except (OSError, ValueError, KeyError) as e:
            return f"the base kernel manifest cannot be read: {e}"
        if _ev.kind_of(bdoc) != "kernelset" or _ev.kernelset_summary(bdoc) != pred["base"]["summary"]:
            return "the base summary differs from its kernel manifest"
    if kind == "benchrow" and validator is not None:
        want = _ev.bench_verdict(doc, validator)
        if want["verdict"] != pred.get("verdict") or want["reasons"] != pred.get("reasons"):
            return (f"benchspec gives {want['verdict']} for the evidence file, the predicate says "
                    f"{pred.get('verdict')}")
    return None


def _journal_mismatch(doc: Dict[str, Any], paths: Sequence[str]) -> Optional[str]:
    """For a challenge report: why a journal file among ``paths`` (a ``log.jsonl``) does not chain
    to the report's journal head, or None."""
    from .challenge import journal_head
    for p in paths:
        if os.path.basename(p) != "log.jsonl":
            continue
        try:
            with open(p, encoding="utf-8") as f:
                entries = [json.loads(ln) for ln in f if ln.strip()]
            h = journal_head(entries)
        except (OSError, ValueError, KeyError, TypeError):
            return f"the journal {p} cannot be read as a training journal"
        if h != doc.get("journal_head"):
            return (f"the journal {os.path.basename(p)} chains to {h[:16]}..., the challenge report drew its steps from "
                    f"{str(doc.get('journal_head'))[:16]}...")
    return None


def kind_of_or_none(doc: Any) -> Optional[str]:
    """:func:`kind_of`, or None for a document of no known kind.

    Args:
        doc: the document.

    Returns:
        The kind or None.
    """
    try:
        return kind_of(doc)
    except AttestError:
        return None
