"""An envelope written by Truestar verified by stock clients (docs/ATTEST.md): securesystemslib's
DSSE verifier, the in-toto-attestation Statement v1 validator, and cosign's
verify-blob-attestation with a public key file. Each test skips when its tool is not installed
(securesystemslib and in-toto-attestation importable here, cosign on PATH).

This file imports no torch, so it runs in a small venv that holds the stock tools:
``pip install "securesystemslib[crypto]" in-toto-attestation pytest`` and
``PYTHONPATH=src python -m pytest tests/test_attest_stock.py``.

Fail before (c2971d7e): truestar.attest does not exist."""

import base64
import hashlib
import json
import os
import shutil
import subprocess

import pytest

from truestar import attest
from truestar.attest import ed25519 as E

SEED = hashlib.sha256(b"stock client test key").digest()
PUB = E.public_from_seed(SEED)


def _canon(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture(params=["default", "arithmetic"])
def written(tmp_path, monkeypatch, request):
    """A changepack style manifest, a weights file, the envelope, the bundle and the PEM key. The
    envelope is signed by ``cryptography`` when installed ("default") and by Truestar's own curve
    arithmetic ("arithmetic", the path of a host without ``cryptography``)."""
    if request.param == "arithmetic":
        monkeypatch.setattr(E, "_have_cryptography", lambda: False)
    body = {"schema": "truestar.changepack/1", "name": "stock check", "runs": [], "weights": {"w": "00" * 32},
            "environment": {"torch": "n/a"}, "outputs_file": None, "bound": None}
    body["seal"] = {"digest": hashlib.sha256(_canon(body)).hexdigest()}
    (tmp_path / "manifest.json").write_text(json.dumps(body))
    (tmp_path / "weights.bin").write_bytes(b"\x00\x01weights")
    env = attest.wrap(str(tmp_path / "manifest.json"), SEED, artifacts=[str(tmp_path / "weights.bin")])
    attest.save(env, str(tmp_path / "manifest.dsse.json"))
    (tmp_path / "manifest.sigstore.json").write_text(json.dumps(attest.to_bundle(env)))
    (tmp_path / "signer.pub.pem").write_text(E.public_pem(PUB))
    return tmp_path, env


def test_securesystemslib_verifies_the_envelope(written):
    dsse = pytest.importorskip("securesystemslib.dsse")
    signer = pytest.importorskip("securesystemslib.signer")
    ser = pytest.importorskip("cryptography.hazmat.primitives.serialization")
    root, env = written
    k = signer.SSlibKey.from_crypto(ser.load_pem_public_key((root / "signer.pub.pem").read_bytes()))
    with open(root / "manifest.dsse.json") as f:
        e = dsse.Envelope.from_dict(json.load(f))
    kid = next(iter(e.signatures))              # securesystemslib pairs signatures and keys by keyid
    key = signer.SSlibKey(kid, k.keytype, k.scheme, k.keyval)
    assert set(e.verify([key], 1)) == {kid}
    assert e.payload_type == "application/vnd.in-toto+json"
    # negative control: one payload byte changed
    body = base64.b64decode(env["payload"]).replace(b"stock check", b"stock chesk")
    bad = dsse.Envelope.from_dict(dict(env, payload=base64.b64encode(body).decode()))
    with pytest.raises(Exception):
        bad.verify([key], 1)


def test_in_toto_attestation_validates_the_statement(written):
    pytest.importorskip("in_toto_attestation")
    from google.protobuf import json_format
    from in_toto_attestation.v1 import statement_pb2
    from in_toto_attestation.v1.statement import Statement
    _, env = written
    pb = json_format.Parse(base64.b64decode(env["payload"]), statement_pb2.Statement())
    Statement.copy_from_pb(pb).validate()
    assert pb.predicate_type == attest.PREDICATE_TYPES["changepack"]
    assert sorted(s.name for s in pb.subject) == ["manifest.json", "weights.bin"]


def _cosign(root, blob, bundle="manifest.sigstore.json"):
    return subprocess.run([shutil.which("cosign"), "verify-blob-attestation", "--bundle", str(root / bundle),
                           "--key", str(root / "signer.pub.pem"), "--insecure-ignore-tlog",
                           "--type", attest.PREDICATE_TYPES["changepack"], str(blob)],
                          capture_output=True, text=True, timeout=120)


@pytest.mark.skipif(shutil.which("cosign") is None, reason="cosign is not on PATH")
def test_cosign_verifies_the_attestation(written):
    root, env = written
    for blob in ("weights.bin", "manifest.json"):
        r = _cosign(root, root / blob)
        assert r.returncode == 0 and "Verified OK" in r.stdout + r.stderr, r.stderr
    # negative controls: another blob, and an envelope whose signature was changed
    (root / "other.bin").write_bytes(b"other")
    assert _cosign(root, root / "other.bin").returncode != 0
    sig = bytearray(base64.b64decode(env["signatures"][0]["sig"]))
    sig[0] ^= 1
    bad = dict(env, signatures=[dict(env["signatures"][0], sig=base64.b64encode(bytes(sig)).decode())])
    (root / "bad.sigstore.json").write_text(json.dumps(attest.to_bundle(bad)))
    assert _cosign(root, root / "weights.bin", "bad.sigstore.json").returncode != 0
    assert os.path.isfile(root / "manifest.dsse.json")
