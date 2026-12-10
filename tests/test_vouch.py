"""truestar vouch (docs/VOUCH.md): the CPU self check, its one JSON verdict, and its failure paths."""

import json

import pytest

from truestar import vouch
from truestar.cli import main


@pytest.fixture(scope="module")
def verdict():
    return vouch.run()


def test_vouch_passes_on_this_install(verdict):
    assert verdict["schema"] == vouch.SCHEMA and verdict["device"] == "cpu"
    assert verdict["verdict"] == "pass", json.dumps(verdict, indent=1, default=str)
    assert verdict["code"] == "TS2440" and verdict["failed_step"] is None
    names = [s["name"] for s in verdict["steps"]]
    assert names == list(vouch.STEPS) and all(s["status"] == "pass" for s in verdict["steps"])
    native, model, cert = verdict["steps"]
    assert native["case"] == "arith" and native["verified"] and native["sha256"]
    assert model["verified"] and model["max_rel_err"] <= vouch.MODEL_BOUND
    assert cert["bit_equal"] and cert["runs"] == 2 and verdict["digest"] == cert["digest"]
    assert verdict["seconds"] >= sum(s["seconds"] for s in verdict["steps"]) - 0.01
    json.dumps(verdict, allow_nan=False)


def test_the_model_is_built_from_integers():
    m1, x1 = vouch._tiny_model()
    m2, x2 = vouch._tiny_model()
    assert all(bool((a == b).all()) for a, b in zip(m1.parameters(), m2.parameters())) and bool((x1 == x2).all())
    assert all(bool(((p * 1024).round() == p * 1024).all()) for p in m1.parameters())


def test_the_cli_prints_one_json_verdict(tmp_path, capsys, monkeypatch):
    canned = {"schema": vouch.SCHEMA, "verdict": "pass", "code": "TS2440", "seconds": 1.0, "steps": [],
              "nan": float("nan")}
    monkeypatch.setattr(vouch, "run", lambda budget_seconds=40.0: dict(canned, budget_seconds=budget_seconds))
    out = tmp_path / "v.json"
    assert main(["vouch", "-o", str(out), "--budget", "30"]) == 0
    printed = json.loads(capsys.readouterr().out)          # exactly one JSON document on stdout
    assert printed["budget_seconds"] == 30.0 and printed["nan"] is None
    assert json.loads(out.read_text(encoding="utf-8")) == printed
    monkeypatch.setattr(vouch, "run", lambda budget_seconds=40.0: dict(canned, verdict="fail", code="TS2441"))
    assert main(["vouch"]) == 1


def test_a_step_that_raises_fails_with_its_error_object(monkeypatch):
    monkeypatch.setattr(vouch, "_native", lambda: {"status": "pass", "code": "TS2100"})

    def broken():
        raise ValueError("[TS023] the tiny model could not be built")

    monkeypatch.setattr(vouch, "_tiny_model", broken)
    doc = vouch.run()
    assert doc["verdict"] == "fail" and doc["code"] == "TS2441" and doc["failed_step"] == "model"
    model, cert = doc["steps"][1], doc["steps"][2]
    assert model["status"] == "fail" and model["code"] == "TS023"
    assert model["error"]["schema"] == "truestar.error/2" and model["error"]["category"] == "input"
    assert cert["status"] == "fail" and cert["code"] == "TS2441" and doc["digest"] is None


def test_runs_with_other_bits_fail_the_certify_step(monkeypatch, verdict):
    import truestar.manifest as M

    monkeypatch.setattr(vouch, "_native", lambda: {"status": "pass", "code": "TS2100"})
    monkeypatch.setattr(M, "certify", lambda fn, runs=2, label="": {
        "runs": [{}, {}], "bit_equal": False, "digest": None, "first_difference": {"run": 1, "output": 0}})
    doc = vouch.run()
    assert doc["failed_step"] == "certify" and doc["steps"][2]["code"] == "TS1990"
    assert doc["steps"][2]["first_difference"] == {"run": 1, "output": 0}


def test_a_wrong_model_result_fails_the_model_step(monkeypatch, verdict):
    monkeypatch.setattr(vouch, "_native", lambda: {"status": "pass", "code": "TS2100"})
    monkeypatch.setattr(vouch, "_rel_err", lambda got, want: 1e-3)
    doc = vouch.run()
    assert doc["failed_step"] == "model" and doc["steps"][1]["code"] == "TS2102"
    assert "bound" in doc["steps"][1]["detail"]


def test_a_failed_native_case_fails_the_verdict(monkeypatch, verdict):
    import truestar.selftest as S

    def failing(device="cpu", cases=None, **kw):
        return {"verdict": "fail", "cases": [{"name": "arith", "code": "TS2101", "status": "fail",
                                               "error": "bits differ from the hash shipped with this version"}]}

    monkeypatch.setattr(S, "run", failing)
    doc = vouch.run()
    assert doc["failed_step"] == "native" and doc["steps"][0]["code"] == "TS2101"
    assert doc["steps"][0]["detail"].startswith("bits differ")
