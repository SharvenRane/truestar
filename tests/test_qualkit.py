"""Qualification kit record and selftest on change (docs/QUALIFICATION.md, docs/SELFTEST.md).

Fail before (186589223f): truestar.selftest.qualkit and requirements.json do not exist, and
`truestar selftest` takes neither --on-change nor --kit."""

import hashlib
import json
import os
import subprocess
import sys
import textwrap

import pytest

from truestar.selftest import qualkit as Q

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sealed(body):
    body = dict(body)
    body["seal"] = {"digest": hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
                    .hexdigest()}
    return body


def _record(device="cpu", statuses=None, fingerprint="f" * 64):
    statuses = statuses or {"arith": "pass", "casts": "pass"}
    return _sealed({"schema": "truestar.selftest/1", "truestar": "0.3.0", "device": device, "dtype": "float32",
                    "environment": {"torch": "2.x"}, "stack_fingerprint": fingerprint, "verdict":
                    "pass" if all(v == "pass" for v in statuses.values()) else "fail",
                    "cases": [{"name": n, "status": s, "code": "TS2100" if s == "pass" else "TS2101"}
                              for n, s in statuses.items()], "written": "2026-12-06T00:00:00Z"})


def test_codes_are_registered():
    from truestar.codes import CODES
    for c in ("TS2200", "TS2201", "TS2202", "TS2203", "TS2204", "TS2205"):
        assert c in CODES


def test_shipped_requirements_load_and_every_listed_test_exists():
    req = Q.load_requirements()
    ids = [r["id"] for r in req["requirements"]]
    assert ids[0] == "TOR-1" and len(ids) == len(set(ids)) >= 11
    assert Q.missing_tests(ROOT, req) == []


def test_requirements_document_is_checked(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"schema": "truestar.requirements/1", "requirements": [{"id": "A"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="TS2205"):
        Q.load_requirements(p)
    p.write_text(json.dumps({"schema": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="TS2205"):
        Q.load_requirements(p)


def _req(*rows):
    return {"schema": "truestar.requirements/1", "requirements": [
        dict({"claim": "c", "rules": [], "selftest": [], "scope": ["cpu"], "owed": {}}, **r) for r in rows]}


def test_missing_tests_names_what_is_missing(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("def test_one():\n    pass\nclass TestK:\n    def test_m(self):\n"
                                                  "        pass\n", encoding="utf-8")
    req = _req({"id": "R1", "tests": ["tests/test_a.py::test_one", "tests/test_a.py::test_one[p1]",
                                      "tests/test_a.py::TestK::test_m", "tests", "tests/test_a.py"]},
               {"id": "R2", "tests": ["tests/test_a.py::test_two", "tests/test_b.py", "tests/nope"]})
    gone = Q.missing_tests(str(tmp_path), req)
    assert [(g["requirement"], g["test"]) for g in gone] == [
        ("R2", "tests/test_a.py::test_two"), ("R2", "tests/test_b.py"), ("R2", "tests/nope")]


def test_evaluate_gives_met_failed_not_run_and_owed():
    req = _req({"id": "M", "tests": ["t.py::a"], "selftest": ["*"]},
               {"id": "F", "tests": ["t.py::b"]},
               {"id": "S", "tests": [], "selftest": ["casts"]},
               {"id": "N", "tests": ["t.py::c"]},
               {"id": "O", "tests": ["t.py::a"], "owed": {"cpu": "not yet on cpu"}},
               {"id": "G", "tests": ["t.py::gone"]},
               {"id": "X", "tests": [], "scope": ["cuda"]})
    tests = {"t.py::a": {"status": "passed"}, "t.py::b": {"status": "failed"}, "t.py::c": {"status": "skipped"}}
    rows = {r["id"]: r for r in Q.evaluate(req, _record(statuses={"arith": "pass", "casts": "fail"}), tests,
                                           [{"requirement": "G", "test": "t.py::gone", "why": "x"}])}
    assert rows["M"]["status"] == "failed"              # a selftest case of '*' failed
    assert rows["F"]["status"] == "failed" and rows["F"]["code"] == "TS2200"
    assert rows["S"]["status"] == "failed" and "casts" in rows["S"]["detail"]
    assert rows["N"]["status"] == "not_run" and rows["N"]["code"] == "TS2202"
    assert rows["O"]["status"] == "owed" and rows["O"]["code"] == "TS2201" and rows["O"]["detail"] == "not yet on cpu"
    assert rows["G"]["status"] == "failed" and rows["G"]["code"] == "TS2203"
    assert rows["X"]["status"] == "owed"
    rows = {r["id"]: r for r in Q.evaluate(req, _record(), tests)}
    assert rows["M"]["status"] == "met" and rows["S"]["status"] == "met"
    rows = {r["id"]: r for r in Q.evaluate(req, _record(), None)}
    assert rows["M"]["status"] == "not_run" and rows["S"]["status"] == "met"


def test_run_tests_reads_pytest_outcomes(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_k.py").write_text(textwrap.dedent("""
        import pytest
        def test_ok():
            pass
        def test_bad():
            assert False
        @pytest.mark.skip(reason="x")
        def test_skip():
            pass
        @pytest.mark.parametrize("v", [1, 2])
        def test_par(v):
            assert v in (1, 2)
        class TestC:
            def test_m(self):
                pass
    """), encoding="utf-8")
    ids = ["tests/test_k.py::test_ok", "tests/test_k.py::test_bad", "tests/test_k.py::test_skip",
           "tests/test_k.py::test_par", "tests/test_k.py::TestC::test_m", "tests/test_k.py", "tests"]
    out = Q.run_tests(str(tmp_path), ids, extra_args=["-p", "no:xdist", "-p", "no:randomly"])
    assert out["tests/test_k.py::test_ok"]["status"] == "passed"
    assert out["tests/test_k.py::test_bad"]["status"] == "failed"
    assert out["tests/test_k.py::test_skip"]["status"] == "skipped"
    assert out["tests/test_k.py::test_par"] == {"status": "passed", "passed": 2, "failed": 0, "skipped": 0}
    assert out["tests/test_k.py::TestC::test_m"]["status"] == "passed"
    assert out["tests/test_k.py"]["status"] == "failed" and out["tests"]["failed"] == 1


def test_kit_record_is_sealed_and_attestable(tmp_path):
    from truestar import attest
    from truestar.attest import ed25519
    from truestar.selftest import verify_record
    kit = Q.build(str(tmp_path / "kit"), _record(), key=b"kit key")
    assert kit["verdict"] == "incomplete" and not kit["tests_run"]
    assert kit["counts"].get("owed", 0) >= 1 and "failed" not in kit["counts"]
    for f in ("kit.json", "selftest.json", "requirements.json", "requirements.md"):
        assert (tmp_path / "kit" / f).is_file()
    md = (tmp_path / "kit" / "requirements.md").read_text(encoding="utf-8")
    assert "| TOR-11 |" in md and "owed" in md
    from truestar.changepack.pack import SignatureError, verify
    doc = json.loads((tmp_path / "kit" / "kit.json").read_text(encoding="utf-8"))
    verify(doc, key=b"kit key")
    with pytest.raises(SignatureError):
        verify(doc, key=b"another key")
    verify_record(json.loads((tmp_path / "kit" / "selftest.json").read_text(encoding="utf-8")))
    seed = bytes.fromhex("44" * 32)
    env = attest.wrap(str(tmp_path / "kit" / "kit.json"), "ed25519:" + seed.hex(),
                      artifacts=[str(tmp_path / "kit" / "selftest.json")])
    st = attest.verify(env, ed25519.public_from_seed(seed), root=str(tmp_path / "kit"))
    assert st["predicateType"].endswith("#qualkit-v1")
    doc["verdict"] = "all_met"
    (tmp_path / "kit" / "kit.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(attest.AttestError, match="TS2128"):
        attest.wrap(str(tmp_path / "kit" / "kit.json"), "ed25519:" + seed.hex())


def test_kit_runs_the_listed_tests_of_a_checkout(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_q.py").write_text("def test_yes():\n    pass\ndef test_no():\n    assert False\n",
                                                  encoding="utf-8")
    req = _req({"id": "A", "tests": ["tests/test_q.py::test_yes"]}, {"id": "B", "tests": ["tests/test_q.py::test_no"]},
               {"id": "C", "tests": ["tests/test_q.py::test_gone"]})
    kit = Q.build(str(tmp_path / "kit"), _record(), tests_root=str(tmp_path), requirements=req,
                  pytest_args=["-p", "no:xdist", "-p", "no:randomly"])
    rows = {r["id"]: r for r in kit["requirements"]}
    assert kit["tests_run"] and kit["verdict"] == "failed"
    assert rows["A"]["status"] == "met" and rows["B"]["code"] == "TS2200" and rows["C"]["code"] == "TS2203"


def test_on_change_runs_only_when_the_stack_changed(tmp_path, monkeypatch, capsys):
    """--on-change keeps the last passing record and reruns only when the stack fingerprint moves."""
    import truestar.selftest as S
    from truestar.cli import main
    import truestar.selftest.run  # noqa: F401  (the module, not the function of the same name)
    R = sys.modules["truestar.selftest.run"]
    calls = []

    def fake_run(device="cpu", dtype="float32", cases=None, key=None, expected=None):
        calls.append(device)
        env = R.environment()
        return _sealed({"schema": "truestar.selftest/1", "truestar": "0.3.0", "device": device, "dtype": dtype,
                        "environment": env, "stack_fingerprint": Q.stack_fingerprint(env, device, dtype),
                        "cases": [{"name": "arith", "tier": "exact", "status": "pass", "code": "TS2100",
                                   "sha256": "a" * 64}], "counts": {"TS2100": 1}, "verdict": "pass",
                        "written": "now"})
    monkeypatch.setattr(S, "run", fake_run)
    state = str(tmp_path / "state")
    assert main(["selftest", "--on-change", "--state", state]) == 0
    assert calls == ["cpu"] and os.path.isfile(os.path.join(state, "last-cpu.json"))
    assert main(["selftest", "--on-change", "--state", state]) == 0
    assert calls == ["cpu"] and "TS2204" in capsys.readouterr().out
    real_env = R.environment
    monkeypatch.setattr(R, "environment", lambda: dict(real_env(), driver="999.1"))
    assert main(["selftest", "--on-change", "--state", state]) == 0
    out = capsys.readouterr().out
    assert calls == ["cpu", "cpu"] and "env driver" in out
    assert main(["selftest", "--on-change", "--state", state]) == 0
    assert calls == ["cpu", "cpu"]
    # a kept record that was edited is not trusted: the run happens again
    p = os.path.join(state, "last-cpu.json")
    doc = json.load(open(p, encoding="utf-8"))
    doc["written"] = "edited"
    json.dump(doc, open(p, "w", encoding="utf-8"))
    assert main(["selftest", "--on-change", "--state", state]) == 0
    assert calls == ["cpu", "cpu", "cpu"]
    assert main(["selftest", "--on-change", "--against", p]) == 2


def test_selftest_records_carry_the_stack_fingerprint():
    import truestar.selftest.run  # noqa: F401  (the module, not the function of the same name)
    R = sys.modules["truestar.selftest.run"]
    env = R.environment()
    a = Q.stack_fingerprint(env, "cpu", "float32")
    assert a == Q.stack_fingerprint(dict(env), "cpu", "float32")
    assert a != Q.stack_fingerprint(dict(env, torch="0.0"), "cpu", "float32")
    assert a != Q.stack_fingerprint(env, "cuda", "float32")
    src = open(R.__file__, encoding="utf-8").read()
    assert '"stack_fingerprint": stack_fingerprint(env, device, dtype)' in src


def test_kit_command_line(tmp_path, monkeypatch):
    import truestar.selftest as S
    monkeypatch.setattr(S, "run", lambda **kw: _record())
    from truestar.cli import main
    assert main(["selftest", "--kit", str(tmp_path / "k")]) == 0
    assert json.load(open(tmp_path / "k" / "kit.json"))["verdict"] == "incomplete"
    rec = tmp_path / "st.json"
    rec.write_text(json.dumps(_record(statuses={"arith": "fail"})), encoding="utf-8")
    assert main(["selftest", "--kit", str(tmp_path / "k2"), "--selftest", str(rec)]) == 1
    bad = _record()
    bad["verdict"] = "edited"
    rec.write_text(json.dumps(bad), encoding="utf-8")
    assert main(["selftest", "--kit", str(tmp_path / "k3"), "--selftest", str(rec)]) == 2


def test_cli_help_lists_the_new_options():
    r = subprocess.run([sys.executable, "-m", "truestar", "selftest", "--help"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src")))
    for opt in ("--on-change", "--state", "--kit", "--tests", "--selftest"):
        assert opt in r.stdout


def test_qualification_page_lists_every_shipped_requirement():
    doc = open(os.path.join(ROOT, "docs", "QUALIFICATION.md"), encoding="utf-8").read()
    for r in Q.load_requirements()["requirements"]:
        assert f"| {r['id']} | {r['claim']} |" in doc, r["id"]
