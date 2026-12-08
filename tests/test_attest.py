"""Attestations (docs/ATTEST.md): DSSE envelopes with in-toto Statement v1 around changepack,
evalcert and training challenge evidence, Ed25519 per RFC 8032, refusals by code.

Fail before (c2971d7e): truestar.attest does not exist and `truestar attest` is not a command."""

import base64
import hashlib
import json
import os
import subprocess
import sys

import pytest
import torch

from truestar import attest
from truestar import changepack as cp
from truestar.attest import ed25519 as E
from truestar.attest import envelope as EV
from truestar.attest.challenge import report_doc, select

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = bytes.fromhex("22" * 32)
PUB = E.public_from_seed(SEED)

# RFC 8032 section 7.1, tests 1 to 3: (secret key, public key, message, signature)
RFC8032 = [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
]


# ----------------------------------------------------------------------------- Ed25519 and PAE


@pytest.mark.parametrize("sk,pk,msg,sig", RFC8032)
def test_ed25519_rfc8032_vectors(sk, pk, msg, sig):
    sk, pk, msg, sig = (bytes.fromhex(x) for x in (sk, pk, msg, sig))
    assert E.public_from_seed(sk) == pk
    assert E.sign_arith(sk, msg) == sig
    assert E.verify_arith(pk, msg, sig) and E.verify(pk, msg, sig)
    assert not E.verify_arith(pk, msg + b"x", sig)
    bad = bytearray(sig)
    bad[5] ^= 1
    assert not E.verify_arith(pk, msg, bytes(bad))
    # S >= L is refused (no malleated signature)
    s = int.from_bytes(sig[32:], "little") + E._L
    assert not E.verify_arith(pk, msg, sig[:32] + s.to_bytes(32, "little"))


def test_ed25519_arith_equals_cryptography():
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    for i in range(8):
        seed = hashlib.sha256(b"seed %d" % i).digest()
        msg = os.urandom(i * 17)
        assert E.sign_arith(seed, msg) == Ed25519PrivateKey.from_private_bytes(seed).sign(msg)


def test_key_forms_round_trip():
    assert E.read_private("ed25519:" + SEED.hex()) == SEED
    assert E.read_private(E.private_pem(SEED)) == SEED
    assert E.read_public(PUB.hex()) == PUB and E.read_public(E.public_pem(PUB)) == PUB
    with pytest.raises(E.KeyFormatError):
        E.read_private("hmac-secret")
    with pytest.raises(E.KeyFormatError):
        E.read_public("abcd")


def test_pae_is_the_dsse_encoding():
    # the DSSE protocol's worked example
    assert attest.pae("http://example.com/HelloWorld", b"hello world") == \
        b"DSSEv1 29 http://example.com/HelloWorld 11 hello world"
    assert attest.pae("", b"") == b"DSSEv1 0  0 "
    assert attest.pae("té", b"x") == b"DSSEv1 3 t\xc3\xa9 1 x"     # byte lengths, not characters


# ----------------------------------------------------------------------------- wrap and verify


def _manifest(tmp_path, outputs_file=None):
    torch.manual_seed(0)
    m = torch.nn.Linear(4, 2).double()
    doc = cp.manifest(m, [(torch.randn(3, 4, dtype=torch.float64),)], name="stack A", key=b"hmac key")
    if outputs_file:
        body = {k: v for k, v in doc.items() if k != "seal"}
        body["outputs_file"] = outputs_file
        body["seal"] = cp.pack._sign(body, b"hmac key")
        doc = body
    path = str(tmp_path / "before.json")
    cp.save(doc, path)
    return path, doc


def test_wrap_verify_round_trip_lists_files_by_sha256(tmp_path):
    (tmp_path / "out.safetensors").write_bytes(b"outputs bytes")
    (tmp_path / "w.safetensors").write_bytes(b"weights bytes")
    path, doc = _manifest(tmp_path, outputs_file="out.safetensors")
    env = attest.wrap(path, SEED, artifacts=[str(tmp_path / "w.safetensors")])
    assert set(env) == {"payload", "payloadType", "signatures"} and env["payloadType"] == attest.PAYLOAD_TYPE
    out = attest.save(env, str(tmp_path / "before.dsse.json"))
    st = attest.verify(out, PUB)
    assert st["_type"] == "https://in-toto.io/Statement/v1"
    assert st["predicateType"] == attest.PREDICATE_TYPES["changepack"]
    names = {s["name"]: s["digest"]["sha256"] for s in st["subject"]}
    assert names == {"before.json": attest.file_sha256(path),
                     "out.safetensors": hashlib.sha256(b"outputs bytes").hexdigest(),
                     "w.safetensors": hashlib.sha256(b"weights bytes").hexdigest()}
    assert st["predicate"]["manifest"] == doc and st["predicate"]["kind"] == "changepack"
    # the signature covers PAE(payloadType, payload) exactly
    body = base64.b64decode(env["payload"])
    sig = base64.b64decode(env["signatures"][0]["sig"])
    assert E.verify_arith(PUB, attest.pae(env["payloadType"], body), sig)
    # URL safe base64 without padding is accepted (DSSE: verifiers accept either)
    env2 = dict(env, payload=base64.urlsafe_b64encode(body).decode().rstrip("="))
    assert attest.verify(env2, PUB, root=str(tmp_path)) == st
    # PEM and hex public keys, a list of trusted keys
    assert attest.verify(out, E.public_pem(PUB)) == st
    assert attest.verify(out, [E.public_from_seed(bytes(32)), PUB.hex()]) == st


def _code(fn):
    with pytest.raises(attest.AttestError) as e:
        fn()
    return e.value.code


def test_refusals_name_their_code(tmp_path):
    (tmp_path / "w.bin").write_bytes(b"weights")
    path, doc = _manifest(tmp_path)
    env = attest.wrap(path, SEED, artifacts=[str(tmp_path / "w.bin")])
    root = str(tmp_path)
    other = E.public_from_seed(bytes(32))
    assert _code(lambda: attest.verify(env, other, root=root)) == "TS2120"                # another key
    body = base64.b64decode(env["payload"])
    edited = dict(env, payload=base64.b64encode(body.replace(b"stack A", b"stack B")).decode())
    assert _code(lambda: attest.verify(edited, PUB, root=root)) == "TS2120"               # edited payload
    assert _code(lambda: attest.verify(dict(env, payloadType="application/json"), PUB, root=root)) == "TS2120"
    assert _code(lambda: attest.verify(dict(env, signatures=[]), PUB, root=root)) == "TS2120"
    # validly signed, other payload type
    assert _code(lambda: attest.verify(attest.sign_payload(body, SEED, "application/json"), PUB, root=root)) == "TS2121"
    st = json.loads(body)
    resign = lambda s: attest.sign_payload(json.dumps(s).encode(), SEED)  # noqa: E731
    assert _code(lambda: attest.verify(resign(dict(st, predicateType="https://example.com/other/v1")), PUB,
                                       root=root)) == "TS2122"
    assert _code(lambda: attest.verify(resign(dict(st, _type="https://in-toto.io/Statement/v0.1")), PUB,
                                       root=root)) == "TS2122"
    assert _code(lambda: attest.verify(env, PUB, root=root,
                                       predicate_type=attest.PREDICATE_TYPES["evalcert"])) == "TS2122"
    # subject files
    (tmp_path / "w.bin").write_bytes(b"weightz")
    assert _code(lambda: attest.verify(env, PUB, root=root)) == "TS2123"
    assert attest.verify(env, PUB, root=root, files=False)["subject"]                      # content only
    os.remove(tmp_path / "w.bin")
    assert _code(lambda: attest.verify(env, PUB, root=root)) == "TS2123"
    # malformed
    assert _code(lambda: attest.verify({"payload": "x"}, PUB, root=root)) == "TS2124"
    assert _code(lambda: attest.verify(dict(env, payload="***"), PUB, root=root)) == "TS2124"
    assert _code(lambda: attest.verify(env, "not a key", root=root)) == "TS2124"
    escape = dict(st, subject=[{"name": "../etc/passwd", "digest": {"sha256": "00" * 32}}])
    assert _code(lambda: attest.verify(resign(escape), PUB, root=root)) == "TS2124"
    # the predicate's manifest edited before signing
    pred = dict(st["predicate"], manifest=dict(doc, name="stack B"))
    assert _code(lambda: attest.verify(resign(dict(st, predicate=pred)), PUB, root=root)) == "TS2128"
    assert _code(lambda: attest.wrap(dict(doc, name="stack B"), SEED, root=root,
                                     artifacts=[path])) == "TS2128"
    # nothing to wrap
    assert _code(lambda: attest.wrap({"schema": "other"}, SEED)) == "TS2125"
    assert _code(lambda: attest.wrap(doc, SEED, root=root)) == "TS2125"                    # no subject
    assert _code(lambda: attest.wrap(path, b"hmac key")) == "TS2124"                       # HMAC cannot sign


def test_checks_agree_with_changepack_and_evalcert(tmp_path):
    from truestar import evalcert
    path, doc = _manifest(tmp_path)
    cp.verify(doc)                              # changepack accepts its digest, and so does attest
    assert EV._changepack_ok(doc) and not EV._changepack_ok(dict(doc, name="x"))
    h = tmp_path / "eval.py"
    h.write_text("import torch\n"
                 "def get_model():\n    torch.manual_seed(1)\n    return torch.nn.Linear(5, 3)\n"
                 "def get_dataset():\n    g = torch.Generator().manual_seed(2)\n"
                 "    return torch.randn(12, 5, generator=g), torch.randint(0, 3, (12,), generator=g)\n")
    cert = evalcert.evaluate(str(h), "cpu", (4, 12), engine="eager")
    assert EV._evalcert_ok(cert) and cert["certificate_id"] == evalcert.certificate_id(cert)
    cpath = tmp_path / "cert.json"
    cpath.write_text(json.dumps(cert))
    env = attest.wrap(str(cpath), SEED, artifacts=[str(h)])
    st = attest.verify(env, PUB, root=str(tmp_path))
    assert st["predicateType"] == attest.PREDICATE_TYPES["evalcert"]
    assert {s["name"] for s in st["subject"]} == {"cert.json", "eval.py"}
    # the certificate's harness_sha256 is the eval.py subject's digest: one identity on both sides
    assert next(s for s in st["subject"] if s["name"] == "eval.py")["digest"]["sha256"] == \
        cert["identity"]["harness_sha256"]
    bad = dict(cert, result=dict(cert["result"], metrics={"accuracy": 1.0}))
    assert _code(lambda: attest.wrap(bad, SEED, root=str(tmp_path), artifacts=[str(h)])) == "TS2128"


def test_challenge_report_attestation(tmp_path):
    entries = [{"step": i, "state": hashlib.sha256(b"%d" % i).hexdigest()} for i in range(30)]
    head = attest.journal_head(entries)
    sel = select(head, range(30), 6)
    results = [{"step": s, "ok": True, "detail": "replayed to its recorded bits"} for s in sorted(sel)]
    doc = report_doc(head, range(30), 6, False, b"", sel, results, 0.1)
    p = tmp_path / "challenge.json"
    p.write_text(json.dumps(doc))
    log = tmp_path / "other" / "log.jsonl"
    log.parent.mkdir()
    log.write_text('{"step": 0}\n')
    # a journal that does not chain to the report's head is refused, at wrap and at verify
    assert _code(lambda: attest.wrap(str(p), SEED, artifacts=[str(log)])) == "TS2128"
    st = json.loads(base64.b64decode(attest.wrap(str(p), SEED)["payload"]))
    st["subject"].append({"name": "other/log.jsonl", "digest": {"sha256": attest.file_sha256(str(log))}})
    forged = attest.sign_payload(json.dumps(st).encode(), SEED)
    assert _code(lambda: attest.verify(forged, PUB, root=str(tmp_path))) == "TS2128"
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in entries))
    st = attest.verify(attest.wrap(str(p), SEED, artifacts=[str(log)]), PUB, root=str(tmp_path))
    assert st["predicateType"] == attest.PREDICATE_TYPES["trainchallenge"]
    assert st["predicate"]["manifest"]["miss_probability"] == pytest.approx(
        attest.miss_without_replacement(30, 3, 6))
    # a prover who claims easier steps or a smaller miss probability is refused
    easy = dict(doc, selected=sorted(sel))
    if easy["selected"] != sel:
        assert _code(lambda: attest.wrap(easy, SEED, root=str(tmp_path), artifacts=[str(log)])) == "TS2128"
    assert _code(lambda: attest.wrap(dict(doc, miss_probability=1e-9), SEED, root=str(tmp_path),
                                     artifacts=[str(log)])) == "TS2128"


# ----------------------------------------------------------------------------- command line


def test_cli_keygen_wrap_verify(tmp_path, capsys):
    from truestar.cli import main
    (tmp_path / "w.bin").write_bytes(b"weights")
    path, _ = _manifest(tmp_path)
    key = str(tmp_path / "signer")
    assert main(["attest", "keygen", "-o", key]) == 0
    if os.name == "posix":          # Windows has no owner only mode bits (os.stat reports 0o666)
        assert oct(os.stat(key).st_mode & 0o777) == "0o600"
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"verdict": "IDENTICAL", "outputs": []}))
    assert main(["attest", "wrap", path, "--key", key, "--artifact", str(tmp_path / "w.bin"), "--report",
                 str(report), "--bundle", str(tmp_path / "before.sigstore.json")]) == 0
    env_path = str(tmp_path / "before.dsse.json")
    assert os.path.isfile(env_path)
    bundle = json.load(open(tmp_path / "before.sigstore.json"))
    assert bundle["dsseEnvelope"] == attest.load(env_path)
    capsys.readouterr()
    assert main(["attest", "verify", env_path, "--pubkey", key + ".pub", "--format", "agent"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["verified"] and doc["kind"] == "changepack" and doc["verdict"] == "IDENTICAL"
    assert doc["status"] == "ok" and doc["exit_code"] == 0
    assert main(["attest", "verify", env_path, "--pubkey", key + ".pub.pem"]) == 0
    assert "VERIFIED" in capsys.readouterr().out
    (tmp_path / "w.bin").write_bytes(b"other")
    assert main(["attest", "verify", env_path, "--pubkey", key + ".pub", "--format", "agent"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["issues"][0]["code"] == "TS2123" and doc["verified"] is False and doc["next_actions"]
    assert main(["attest", "verify", env_path, "--pubkey", "zz", "--format", "agent"]) == 2
    assert json.loads(capsys.readouterr().out)["issues"][0]["code"] == "TS2124"


def test_verify_loads_neither_torch_nor_cryptography(tmp_path):
    (tmp_path / "w.bin").write_bytes(b"weights")
    path, _ = _manifest(tmp_path)
    env = attest.save(attest.wrap(path, SEED, artifacts=[str(tmp_path / "w.bin")]), str(tmp_path / "e.dsse.json"))
    code = ("import sys; sys.modules['cryptography'] = None\n"
            "from truestar import attest\n"
            f"st = attest.verify({env!r}, {PUB.hex()!r})\n"
            "assert 'torch' not in sys.modules, 'torch loaded'\n"
            "print(st['predicateType'])\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src")))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == attest.PREDICATE_TYPES["changepack"]
