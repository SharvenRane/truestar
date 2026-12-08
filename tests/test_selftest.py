"""truestar selftest (docs/SELFTEST.md): cases, verdicts, sealed records and their comparison."""

import json
import subprocess
import sys

import pytest
import torch

from truestar import codes
from truestar.selftest import EXPECTED_PATH, compare_records, load_expected, run, verify_record
from truestar.selftest import cases as C
from truestar.changepack import SignatureError

pytest.importorskip("numba")


def _cli(*args, env=None):
    import os
    e = dict(os.environ, **(env or {}))
    return subprocess.run([sys.executable, "-m", "truestar", "selftest", *args], capture_output=True, text=True,
                          env=e, timeout=1800)


@pytest.fixture(scope="module")
def full_run():
    """One full CPU run with the shipped hashes, reused by the tests below (compiles every case once)."""
    return run()


def test_codes_are_registered():
    for code in ("TS2100", "TS2101", "TS2102", "TS2103", "TS2104", "TS2105"):
        assert code in codes.CODES and codes.fix(code)


def test_inputs_are_built_from_integers_and_exact():
    a, b = C.values((8, 64), 1), C.values((8, 64), 1)
    assert torch.equal(a, b) and a.dtype == torch.float32
    assert torch.equal(a.double() * 4096, (a.double() * 4096).round())     # k / 2**12, exactly
    s = C.spread(4096, 3)
    e = torch.frexp(s.double()).exponent
    assert int(e.max() - e.min()) > 100                                     # maximum exponent spread


def test_shipped_hashes_cover_every_cpu_case():
    exp = load_expected()
    assert EXPECTED_PATH.exists()
    shipped = exp["cases"]["cpu:float32"]
    assert set(shipped) == {c.name for c in C.CASES if "cpu" in c.devices}
    assert exp["truestar"] is not None


def test_cpu_selftest_passes_with_the_shipped_hashes(full_run):
    doc = full_run
    assert doc["verdict"] == "pass", [(c["name"], c.get("error")) for c in doc["cases"]]
    for c in doc["cases"]:
        assert c["verified"] and c["sha256"] == c["repeat_sha256"]
        assert c["max_rel_err"] <= c["bound"]
        if c["tier"] == "exact":
            assert c["code"] == "TS2100" and c["sha256"] == c["expected_sha256"]
    verify_record(doc)                       # digest seal intact
    assert compare_records(doc, doc)["cases"] == []


def test_a_changed_exact_hash_fails_with_ts2101():
    exp = {"truestar": "x", "cases": {"cpu:float32": {"arith": "0" * 64}}}
    doc = run(cases=["arith"], expected=exp)
    assert doc["verdict"] == "fail" and doc["cases"][0]["code"] == "TS2101"


def test_a_changed_bounded_hash_is_reported_not_failed():
    exp = {"truestar": "x", "cases": {"cpu:float32": {"transcendental": "0" * 64}}}
    doc = run(cases=["transcendental"], expected=exp)
    assert doc["verdict"] == "pass" and doc["cases"][0]["code"] == "TS2103"


def test_a_result_beyond_its_bound_fails_with_ts2102(monkeypatch):
    case = next(c for c in C.CASES if c.name == "linear")
    monkeypatch.setattr(case, "bound", 0.0)
    doc = run(cases=["linear"], expected={"cases": {}})
    assert doc["verdict"] == "fail" and doc["cases"][0]["code"] == "TS2102"


def test_hmac_seal_and_tampering():
    doc = run(cases=["ordering_ties"], key=b"k1")
    verify_record(doc, key=b"k1")
    with pytest.raises(SignatureError, match="TS2105"):
        verify_record(doc, key=b"other")
    bad = json.loads(json.dumps(doc))
    bad["cases"][0]["sha256"] = "1" * 64
    with pytest.raises(SignatureError, match="TS2105"):
        verify_record(bad)
    with pytest.raises(SignatureError, match="TS2105"):
        verify_record({"schema": "something else"})


def test_compare_lists_environment_and_exact_changes():
    old = {"truestar": "0.3.0", "environment": {"torch": "2.14", "numba": "0.61"},
           "cases": [{"name": "arith", "tier": "exact", "sha256": "a", "status": "pass"},
                     {"name": "transcendental", "tier": "bounded", "sha256": "b", "status": "pass"}]}
    new = {"truestar": "0.4.0", "environment": {"torch": "2.15", "numba": "0.61"},
           "cases": [{"name": "arith", "tier": "exact", "sha256": "c", "status": "pass"},
                     {"name": "transcendental", "tier": "bounded", "sha256": "b", "status": "pass"}]}
    cmp = compare_records(old, new)
    assert cmp["environment"] == {"torch": ["2.14", "2.15"]}
    assert [c["name"] for c in cmp["cases"]] == ["arith"] and cmp["exact_changed"] and cmp["code"] == "TS2104"
    new["cases"][0]["sha256"] = "a"
    new["cases"][1]["sha256"] = "z"
    cmp = compare_records(old, new)
    assert not cmp["exact_changed"] and cmp["code"] == "TS2104"


def test_cli_list_record_against_and_exit_codes(tmp_path):
    r = _cli("--list", "--format", "json")
    assert r.returncode == 0, r.stderr
    assert {row["name"] for row in json.loads(r.stdout)} == {c.name for c in C.CASES}
    rec = tmp_path / "st.json"
    r = _cli("--case", "ordering_ties", "--case", "casts", "--record", str(rec))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout and rec.exists()
    r = _cli("--case", "ordering_ties", "--case", "casts", "--against", str(rec), "--format", "json")
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(r.stdout)["comparison"]["cases"] == []
    doc = json.loads(rec.read_text())
    doc["cases"][0]["sha256"] = "0" * 64
    rec.write_text(json.dumps(doc))
    r = _cli("--case", "casts", "--against", str(rec))
    assert r.returncode == 2 and "TS2105" in r.stderr
    r = _cli("--case", "nope")
    assert r.returncode == 2 and "TS1823" in r.stderr


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the refusal on a machine without CUDA")
def test_cuda_selftest_refuses_without_cuda():
    r = _cli("--device", "cuda", "--case", "arith")
    assert r.returncode == 2 and "TS1824" in r.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_shipped_hashes_cover_every_cuda_case():
    exp = load_expected()
    shipped = exp["cases"]["cuda:float32"]
    assert set(shipped) == {c.name for c in C.CASES if "cuda" in c.devices}
    assert "cuda:float32" in exp["recorded_on"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_selftest_passes_with_the_shipped_hashes():
    # integer outputs (ordering_ties, casts) are compared on the CPU, and every CUDA case is within its bound
    doc = run(device="cuda")
    assert doc["verdict"] == "pass", [(c["name"], c.get("error")) for c in doc["cases"]]
    assert {c["name"] for c in doc["cases"]} == {c.name for c in C.CASES if "cuda" in c.devices}
    for c in doc["cases"]:
        assert c["verified"] and c["sha256"] == c["repeat_sha256"]
        assert c["max_rel_err"] <= c["bound"]
        if c["tier"] == "exact":
            assert c["code"] == "TS2100" and c["sha256"] == c["expected_sha256"]


def test_every_case_names_rules_that_semantics_defines():
    import re
    from pathlib import Path
    doc = (Path(__file__).resolve().parent.parent / "docs" / "SEMANTICS.md").read_text(encoding="utf-8")
    defined = set(re.findall(r"\*\*\[(SEM-[A-Z0-9_]+-\d+)\]\*\*", doc))
    for c in C.CASES:
        assert c.rules, c.name
        assert set(c.rules) <= defined, (c.name, sorted(set(c.rules) - defined))
