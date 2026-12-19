"""More evidence in attestations (docs/ATTEST.md, "More evidence"): bench rows, bit certificates,
bits records, kernel manifests (kernel_diff digests), selftest records, and build records in the
SLSA build provenance v1 layout (`truestar attest provenance`).

Fail before (186589223f): kind_of refuses every one of these documents (TS2125), the kernelset
digest, bench summary and provenance modules do not exist, and `truestar attest provenance` is not
a command."""

import base64
import hashlib
import importlib.util
import json
import os
import sys

import pytest

from truestar import attest
from truestar.attest import envelope as EV
from truestar.attest import evidence as X
from truestar.attest import provenance as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "ed25519:" + "33" * 32


def _pub():
    from truestar.attest import ed25519
    return ed25519.public_from_seed(bytes.fromhex("33" * 32))


def _write(path, doc):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return str(path)


def _forge(env, mutate):
    """Re sign an envelope after changing its statement (a signer who signs a contradiction)."""
    st = json.loads(base64.b64decode(env["payload"]))
    mutate(st)
    return EV.sign_payload(EV._canon(st), KEY)


# ----------------------------------------------------------------------------- bench rows

def _bench_doc(commit="a" * 40, nonce="n1", dirty=False):
    env = {"spec_version": 1, "git_commit": commit, "git_dirty": dirty, "gpu": "NVIDIA L40S",
           "clock_lock_mhz": 1500.0, "truestar_switches": {"TRUESTAR_BENCH_RUN_NONCE": nonce}}
    return {"benchspec": {"version": 1, "script": "bench_x.py", "env_start": env, "env_end": env},
            "rows": [{"case": "mlp", "ms": [1.0, 1.1, 1.0], "env": env}]}


def _validator_file(tmp_path, reasons):
    d = tmp_path / "scripts"
    d.mkdir(exist_ok=True)
    (d / "benchspec.py").write_text(f"def validate(doc):\n    return {reasons!r}\n", encoding="utf-8")
    return str(d / "benchspec.py")


def test_bench_row_is_attested_by_digest_with_its_verdict(tmp_path):
    _validator_file(tmp_path, [])
    p = _write(tmp_path / "row.json", _bench_doc())
    env = attest.wrap(p, KEY)
    st = attest.verify(env, _pub(), root=str(tmp_path))
    pred = st["predicate"]
    assert st["predicateType"].endswith("#benchrow-v1") and pred["kind"] == "benchrow"
    assert pred["verdict"] == "QUOTABLE" and pred["reasons"] == []
    s = pred["summary"]
    assert s["commits"] == ["a" * 40] and s["gpus"] == ["NVIDIA L40S"] and s["clock_lock_mhz"] == [1500.0]
    assert s["run_nonces"] == ["n1"] and s["environments"] == 3 and "manifest" not in pred
    # the verdict is recomputed when a validator is given; a validator that now disagrees refuses
    attest.verify(env, _pub(), root=str(tmp_path), validator=X.load_validator(str(tmp_path / "scripts" / "benchspec.py")))
    (tmp_path / "other").mkdir()
    v2 = _validator_file(tmp_path / "other", ["no clock lock"])
    with pytest.raises(EV.AttestError, match="TS2128"):
        attest.verify(env, _pub(), root=str(tmp_path), validator=X.load_validator(v2))
    # an edited result file no longer has the attested digest
    _write(tmp_path / "row.json", _bench_doc(nonce="n2"))
    with pytest.raises(EV.AttestError, match="TS2123"):
        attest.verify(env, _pub(), root=str(tmp_path))


def test_bench_verdict_unchecked_without_validator_and_provisional_with_reasons(tmp_path):
    sub = tmp_path / "far" / "away"
    sub.mkdir(parents=True)
    p = _write(sub / "row.json", _bench_doc(dirty=True))
    cwd = os.getcwd()
    os.chdir(sub)
    try:
        env = attest.wrap(p, KEY)
    finally:
        os.chdir(cwd)
    pred = attest.verify(env, _pub(), root=str(sub))["predicate"]
    if pred["verdict"] != "UNCHECKED":          # a checkout above the temp folder: skip that half
        pytest.skip("a scripts/benchspec.py sits above the temp folder")
    assert pred["summary"]["dirty"] is True
    v = _validator_file(tmp_path, ["measured on a tree with uncommitted changes"])
    env = attest.wrap(p, KEY, validator=X.load_validator(v))
    pred = attest.verify(env, _pub(), root=str(sub))["predicate"]
    assert pred["verdict"] == "PROVISIONAL" and pred["reasons"] == ["measured on a tree with uncommitted changes"]


def test_bench_summary_must_match_and_verdict_must_match_reasons(tmp_path):
    _validator_file(tmp_path, [])
    p = _write(tmp_path / "row.json", _bench_doc())
    env = attest.wrap(p, KEY)
    forged = _forge(env, lambda st: st["predicate"]["summary"].update(gpus=["NVIDIA H100"]))
    with pytest.raises(EV.AttestError, match="TS2128.*gpus"):
        attest.verify(forged, _pub(), root=str(tmp_path))
    forged = _forge(env, lambda st: st["predicate"].update(reasons=["x"]))
    with pytest.raises(EV.AttestError, match="TS2128"):
        attest.verify(forged, _pub(), root=str(tmp_path), files=False)
    with pytest.raises(EV.AttestError, match="TS2125"):
        attest.wrap(_bench_doc(), KEY, root=str(tmp_path))       # by digest: a file is needed


def test_real_benchspec_validator_agrees_with_the_script():
    """The validator attest loads is the script's own: the same verdict as benchspec imported
    directly on every published bench row it recognizes, and it recognizes at least one."""
    spec = os.path.join(ROOT, "scripts", "benchspec.py")
    published = os.path.join(ROOT, "results", "bench")
    if not os.path.isdir(published):
        pytest.skip("no published bench rows in this checkout")
    validate = X.load_validator(spec)
    sys.path.insert(0, os.path.dirname(spec))
    try:
        import benchspec
    finally:
        sys.path.pop(0)
    seen = 0
    for d, _, fs in os.walk(published):
        for f in sorted(fs):
            if not f.endswith(".json") or f.startswith("INDEX"):
                continue
            try:
                doc = json.load(open(os.path.join(d, f), encoding="utf-8"))
            except ValueError:          # JSON lines rows: not one document, not a bench_run result
                continue
            if not X.is_benchrow(doc):
                continue
            seen += 1
            want = "QUOTABLE" if not benchspec.validate(doc) else "PROVISIONAL"
            assert X.bench_verdict(doc, validate)["verdict"] == want
    assert seen > 0


# ----------------------------------------------------------------------------- bit certificates, bits records

def test_bit_certificate_and_bits_record(tmp_path):
    torch = pytest.importorskip("torch")
    from truestar import manifest
    cert = manifest.certify(lambda: torch.arange(6.0) * 3, runs=2, label="x3")
    p = _write(tmp_path / "cert.json", cert)
    st = attest.verify(attest.wrap(p, KEY), _pub(), root=str(tmp_path))
    assert st["predicateType"].endswith("#bitcert-v1") and st["predicate"]["manifest"]["digest"] == cert["digest"]
    bad = json.loads(json.dumps(cert))
    bad["digest"] = "0" * 64
    with pytest.raises(EV.AttestError, match="TS2128"):
        attest.wrap(_write(tmp_path / "bad.json", bad), KEY)
    bits = {"format": "truestar-bits", "version": 1, "model_file": "m.py", "engine": "truestar", "device": "cpu",
            "fingerprint": "f" * 64, "outputs": [{"shape": [2], "dtype": "float32", "sha256": "e" * 64}],
            "torch": "2.x", "dump": None}
    st = attest.verify(attest.wrap(_write(tmp_path / "BITS.json", bits), KEY), _pub(), root=str(tmp_path))
    assert st["predicateType"].endswith("#bitsgate-v1")
    with pytest.raises(EV.AttestError, match="TS2128"):
        attest.wrap(_write(tmp_path / "B2.json", dict(bits, fingerprint=None)), KEY)


# ----------------------------------------------------------------------------- kernel manifests

def _kernel_manifest(src="aaa", commit="c" * 40):
    man = {"format": 1, "meta": {"commit": commit, "dirty": False, "set": "core", "only": None, "tool": "t",
                                 "torch": "2.x", "python": "3.12", "platform": "linux", "codegen_version": "7"},
           "programs": {"nn/linear": {"dtype": "float32", "options": "{}",
                                      "steps": [{"name": "%linear", "kind": "kernel", "ops": ["linear"], "kernel": "k1"},
                                                {"name": "%mm", "kind": "library", "ops": ["matmul"]}]},
                        "nn/bad": {"error": "TS2162: no lowering"}},
           "kernels": {"k1": {"fp": hashlib.sha256(src.encode()).hexdigest()[:24], "source": src, "kind": "tile",
                              "lines": 3, "opts": {}, "configs": {}, "lumen": {}}},
           "static": {"src/truestar/x.py:kern": "s1"}, "hosts": {}, "skipped": {}}
    man["digest"] = X.kernelset_digest(man)
    return man


def _kernel_diff_module():
    spec = importlib.util.spec_from_file_location("_kd_for_test", os.path.join(ROOT, "scripts", "kernel_diff.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_kd_for_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_kernelset_digest_is_kernel_diffs_digest():
    kd = _kernel_diff_module()
    for m in (_kernel_manifest(), _kernel_manifest("bbb"), _kernel_manifest(commit="d" * 40)):
        assert X.kernelset_digest(m) == kd.digest(m)
    a, b = _kernel_manifest(), _kernel_manifest(commit="d" * 40)
    assert kd.diff_manifests(a, b)["changed"] is False and X.kernelset_digest(a) == X.kernelset_digest(b)
    c = _kernel_manifest("bbb")
    assert kd.diff_manifests(a, c)["changed"] is True and X.kernelset_digest(a) != X.kernelset_digest(c)


def test_kernel_manifest_attested_with_base_verdict(tmp_path):
    base = _write(tmp_path / "base.json", _kernel_manifest(commit="b" * 40))
    same = _write(tmp_path / "head.json", _kernel_manifest(commit="d" * 40))
    st = attest.verify(attest.wrap(same, KEY, base=base), _pub(), root=str(tmp_path))
    pred = st["predicate"]
    assert pred["verdict"] == "IDENTICAL" and pred["summary"]["programs_not_compiling"] == 1
    assert {s["name"] for s in st["subject"]} == {"head.json", "base.json"}
    changed = _write(tmp_path / "head2.json", _kernel_manifest("zzz"))
    env = attest.wrap(changed, KEY, base=base)
    assert attest.verify(env, _pub(), root=str(tmp_path))["predicate"]["verdict"] == "CHANGED"
    forged = _forge(env, lambda st: st["predicate"].update(verdict="IDENTICAL"))
    with pytest.raises(EV.AttestError, match="TS2128"):
        attest.verify(forged, _pub(), files=False)
    edited = _kernel_manifest()
    edited["digest"] = "0" * 24
    with pytest.raises(EV.AttestError, match="TS2128"):
        attest.wrap(_write(tmp_path / "e.json", edited), KEY)
    with pytest.raises(EV.AttestError, match="TS2125"):
        attest.wrap(_write(tmp_path / "cert.json", {"format": "truestar-bits", "version": 1, "fingerprint": "f",
                                                    "outputs": []}), KEY, base=base)


# ----------------------------------------------------------------------------- selftest records

def test_selftest_record_attested_and_tamper_refused(tmp_path):
    body = {"schema": "truestar.selftest/1", "truestar": "0.3.0", "device": "cpu", "dtype": "float32",
            "cases": [{"name": "arith", "status": "pass", "sha256": "a" * 64}], "verdict": "pass"}
    body["seal"] = {"digest": hashlib.sha256(EV._canon(body)).hexdigest()}
    st = attest.verify(attest.wrap(_write(tmp_path / "st.json", body), KEY), _pub(), root=str(tmp_path))
    assert st["predicateType"].endswith("#selftest-v1")
    body["verdict"] = "fail"
    with pytest.raises(EV.AttestError, match="TS2128"):
        attest.wrap(_write(tmp_path / "st2.json", body), KEY)


def test_unknown_document_is_still_refused(tmp_path):
    with pytest.raises(EV.AttestError, match="TS2125"):
        attest.wrap(_write(tmp_path / "x.json", {"hello": 1}), KEY)


# ----------------------------------------------------------------------------- build records

def test_scrub_url_drops_credentials():
    assert P.scrub_url("https://user:tok@github.com/a/b.git") == "https://github.com/a/b.git"
    assert P.scrub_url("git@github.com:a/b.git") == "git@github.com:a/b.git"
    assert P.scrub_url("https://github.com/a/b") == "https://github.com/a/b"


def test_build_record_has_the_slsa_v1_layout_and_verifies(tmp_path, monkeypatch):
    for k in list(os.environ):
        if k.startswith("GITHUB_") or k == "RUNNER_ENVIRONMENT":
            monkeypatch.delenv(k)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_SHA", "e" * 40)
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_WORKFLOW_REF", "owner/repo/.github/workflows/ci.yml@refs/heads/main")
    (tmp_path / "dist").mkdir()
    whl = tmp_path / "dist" / "pkg.whl"
    whl.write_bytes(b"wheel bytes")
    lock = tmp_path / "requirements.txt"
    lock.write_bytes(b"torch==2.x\n")
    st = P.statement([str(whl)], ["python", "-m", "build"], str(tmp_path), [str(lock)])
    assert st["_type"] == "https://in-toto.io/Statement/v1"
    assert st["predicateType"] == "https://slsa.dev/provenance/v1"
    bd, rd = st["predicate"]["buildDefinition"], st["predicate"]["runDetails"]
    assert bd["buildType"] == P.BUILD_TYPE and bd["externalParameters"]["command"] == ["python", "-m", "build"]
    src = bd["externalParameters"]["source"]
    assert src == {"repository": "https://github.com/owner/repo", "ref": "refs/heads/main", "commit": "e" * 40,
                   "dirty": src["dirty"]}
    assert rd["builder"]["id"] == "https://github.com/actions/runner/github-hosted"
    assert rd["metadata"]["invocationId"] == "https://github.com/owner/repo/actions/runs/42/attempts/1"
    deps = bd["resolvedDependencies"]
    assert {"digest": {"gitCommit": "e" * 40}, "uri": "git+https://github.com/owner/repo@refs/heads/main"} in deps
    assert {"name": "requirements.txt", "digest": {"sha256": hashlib.sha256(b"torch==2.x\n").hexdigest()}} in deps
    assert st["subject"] == [{"name": "dist/pkg.whl", "digest": {"sha256": hashlib.sha256(b"wheel bytes").hexdigest()}}]
    env = EV.sign_payload(EV._canon(st), KEY)
    out = attest.verify(env, _pub(), root=str(tmp_path))
    assert out["predicate"]["buildDefinition"]["buildType"] == P.BUILD_TYPE
    forged = _forge(env, lambda s: s["predicate"]["buildDefinition"]["externalParameters"]["source"].update(
        commit="f" * 40))
    with pytest.raises(EV.AttestError, match="TS2128.*not a resolved dependency"):
        attest.verify(forged, _pub(), root=str(tmp_path))
    forged = _forge(env, lambda s: s["predicate"]["runDetails"].pop("builder"))
    with pytest.raises(EV.AttestError, match="TS2128.*builder"):
        attest.verify(forged, _pub(), root=str(tmp_path))


def test_provenance_command_runs_records_and_refuses_a_failed_run(tmp_path, capsys):
    from truestar.cli import main
    key = str(tmp_path / "k")
    assert main(["attest", "keygen", "-o", key]) == 0
    art = tmp_path / "out.bin"
    script = tmp_path / "make.py"
    script.write_text(f"open({str(art)!r}, 'wb').write(b'made')\n", encoding="utf-8")
    env_out = str(tmp_path / "build.dsse.json")
    rc = main(["attest", "provenance", "--root", str(tmp_path), "--artifact", str(art), "--key", key, "-o", env_out,
               "--", sys.executable, str(script)])
    assert rc == 0 and art.read_bytes() == b"made"
    st = attest.verify(env_out, open(key + ".pub").read())
    pred = st["predicate"]
    assert pred["buildDefinition"]["externalParameters"]["command"] == [sys.executable, str(script)]
    assert pred["buildDefinition"]["internalParameters"]["exit_status"] == 0
    assert main(["attest", "verify", env_out, "--pubkey", key + ".pub"]) == 0
    assert "VERIFIED cirun" in capsys.readouterr().out
    bad = tmp_path / "fail.py"
    bad.write_text("raise SystemExit(3)\n", encoding="utf-8")
    rc = main(["attest", "provenance", "--root", str(tmp_path), "--artifact", str(art), "--key", key, "-o",
               str(tmp_path / "x.dsse.json"), "--", sys.executable, str(bad)])
    assert rc == 2 and not (tmp_path / "x.dsse.json").exists()
    unsigned = str(tmp_path / "st.json")
    assert main(["attest", "provenance", "--root", str(tmp_path), "--artifact", str(art), "--unsigned",
                 "-o", unsigned]) == 0
    assert json.load(open(unsigned))["predicateType"] == "https://slsa.dev/provenance/v1"


def test_cli_wrap_kernel_manifest_with_base(tmp_path, capsys):
    from truestar.cli import main
    key = str(tmp_path / "k")
    assert main(["attest", "keygen", "-o", key]) == 0
    base = _write(tmp_path / "base.json", _kernel_manifest())
    head = _write(tmp_path / "head.json", _kernel_manifest(commit="9" * 40))
    assert main(["attest", "wrap", head, "--key", key, "--base", base]) == 0
    assert main(["attest", "verify", str(tmp_path / "head.dsse.json"), "--pubkey", key + ".pub"]) == 0
    assert "VERIFIED kernelset" in capsys.readouterr().out
    assert main(["attest", "verify", str(tmp_path / "head.dsse.json"), "--pubkey", key + ".pub",
                 "--format", "agent"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["verdict"] == "IDENTICAL" and doc["kind"] == "kernelset"


def test_a_manifest_in_kernel_diffs_current_format_is_a_kernel_manifest():
    """0.6 (doc shell checks, docs/ATTEST.md kernelset v1): kernel_diff writes FORMAT 2 and attest
    accepted only format 1, so `truestar attest wrap head.json` refused every real manifest."""
    kd = _kernel_diff_module()
    man = dict(_kernel_manifest(), format=kd.FORMAT)
    assert X.kind_of(man) == "kernelset" and X.kernelset_inconsistent(man) is None
    assert X.kind_of(dict(man, format=99)) is None
