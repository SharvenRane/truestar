"""The referee's cross device audit suite (docs/REFEREE.md, "The audit suite"): a suite recorded on one
device verifies on another with every verdict the planted one, a planted fault in the verifier's own
replay is named as the replay's, and a verdict that is not the planted one is reported with its first
divergent op (the 06-09 answer between two vendors)."""

import json
import os
import shutil
import subprocess
import sys

import pytest
import torch

from truestar import referee as R
from truestar.referee import suite as SU

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def quick_suite(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("suite") / "cpu")
    man = R.record_suite(d, "cpu", quick=True)
    return d, man


def _copy(src, tmp_path, name="copy"):
    dst = str(tmp_path / name)
    shutil.copytree(src, dst)
    return dst


def test_quick_suite_records_every_program_and_its_manifest(quick_suite):
    d, man = quick_suite
    assert man["format"] == "truestar.referee.suite" and man["version"] == 1 and man["quick"] is True
    assert man["env"]["vendor"] == "cpu" and man["env"]["device"] == "cpu"
    names = set(man["logs"])
    assert {"demo", "chain16", "chain64", "ops_float32", "ops_float16", "ops_bfloat16", "mlp_float16",
            "mlp_bfloat16", "mlp_float32", "ir_mlp_float16", "ir_mlp_bfloat16"} == names
    for n in names:
        assert os.path.exists(os.path.join(d, n + ".jsonl"))
        planted = [e["planted"] for e in man["logs"][n].values()]
        assert planted.count(None) >= 1 and sum(p is not None for p in planted) == 1, n
    assert R.read_manifest(d)["logs"] == man["logs"]


def test_quick_suite_verifies_with_every_verdict_as_planted(quick_suite):
    d, man = quick_suite
    res = R.verify_suite(d, "cpu")
    n = sum(len(v) for v in man["logs"].values())
    assert len(res.rows) == n and res.ok == n, [r for r in res.rows if not r["ok"]]
    named = [r for r in res.rows if r["want"]["status"] == "diverges"]
    assert len(named) == len(man["logs"])
    for r in named:
        g = r["got"]
        assert g["status"] == "diverges" and g["culprit"] == "log" and g["op_index"] == r["want"]["op_index"]
        assert g["rounds"] >= 1 and g["hashes_exchanged"] > 0
    assert res.first_divergent_ops() == {}
    assert "as expected" in res.summary() and f"{n} of {n}" in res.summary()


def test_a_planted_replay_fault_is_named_as_the_replay(quick_suite):
    """The verifier's own replay is off at op 3: honest requests blame the replay at op 3, a request
    the recorder planted before op 3 still blames the log, one planted at op 3 blames both."""
    d, _ = quick_suite
    res = R.verify_suite(d, "cpu", plant_replay=3)
    assert res.ok == len(res.rows), [r for r in res.rows if not r["ok"]]
    culprits = {r["got"]["culprit"] for r in res.rows}
    assert culprits == {"log", "replay", "both"}, culprits
    by = {(r["log"], r["request"]): r["got"] for r in res.rows}
    assert (by[("demo", "d0")]["op_index"], by[("demo", "d0")]["culprit"]) == (3, "replay")
    assert (by[("demo", "d_cheat")]["op_index"], by[("demo", "d_cheat")]["culprit"]) == (2, "log")
    assert (by[("ir_mlp_float16", "i_cheat")]["op_index"], by[("ir_mlp_float16", "i_cheat")]["culprit"]) == (3, "both")
    assert (by[("chain16", "c_cheat")]["op_index"], by[("chain16", "c_cheat")]["culprit"]) == (3, "replay")


@pytest.mark.parametrize("planted, n, plant, want", [
    (None, 4, None, ("agree", None, None)),
    (2, 4, None, ("diverges", 2, "log")),
    (None, 4, 1, ("diverges", 1, "replay")),
    (0, 4, 1, ("diverges", 0, "log")),
    (1, 4, 1, ("diverges", 1, "both")),
    (3, 4, 1, ("diverges", 1, "replay")),
    (None, 4, 9, ("agree", None, None)),    # a replay fault past the program's end changes nothing
    (2, 4, 9, ("diverges", 2, "log")),
])
def test_expected_verdicts(planted, n, plant, want):
    assert SU.expected(planted, n, plant) == want


def test_a_verdict_that_is_not_the_planted_one_names_its_first_divergent_op(quick_suite, tmp_path):
    """A manifest that calls a planted request honest (as a device that differs from the recorder
    would look): the verify reports it, with the first op whose bits differ."""
    d = _copy(quick_suite[0], tmp_path)
    p = os.path.join(d, "suite.json")
    man = json.load(open(p, encoding="utf-8"))
    man["logs"]["chain16"]["c_cheat"]["planted"] = None
    json.dump(man, open(p, "w", encoding="utf-8"))
    res = R.verify_suite(d, "cpu", logs=["chain16"])
    assert len(res.rows) == 2 and res.ok == 1
    f = res.first_divergent_ops()
    assert list(f) == ["chain16"] and f["chain16"]["request"] == "c_cheat"
    assert (f["chain16"]["status"], f["chain16"]["op_index"]) == ("diverges", 8) and f["chain16"]["op"]
    assert "1 not" in res.summary()


def test_bad_suites_are_refused(quick_suite, tmp_path):
    with pytest.raises(R.LogError, match="cannot read the suite manifest"):
        R.verify_suite(str(tmp_path), "cpu")
    with pytest.raises(R.LogError, match="holds a suite already"):
        R.record_suite(quick_suite[0], "cpu", quick=True)
    with pytest.raises(R.LogError, match="no log named"):
        R.verify_suite(quick_suite[0], "cpu", logs=["nope"])
    d = _copy(quick_suite[0], tmp_path, "v2")
    p = os.path.join(d, "suite.json")
    man = json.load(open(p, encoding="utf-8"))
    man["version"] = 2
    json.dump(man, open(p, "w", encoding="utf-8"))
    with pytest.raises(R.LogError, match="suite version 2"):
        R.verify_suite(d, "cpu")


def test_auto_device_is_the_cpu_without_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert SU.resolve_device("auto") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert SU.resolve_device("auto") == "cuda:0" and SU.resolve_device("cpu") == "cpu"


# ------------------------------------------------------------------------------------------- the CLI

def _cli(*args, cwd, gpu=False):
    e = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    if not gpu:
        e["CUDA_VISIBLE_DEVICES"] = "-1"
    return subprocess.run([sys.executable, "-m", "truestar", "referee"] + list(args), capture_output=True,
                          text=True, cwd=cwd, env=e, timeout=1800)


def test_cli_suite_record_verify_and_exit_codes(quick_suite, tmp_path):
    d = str(tmp_path)
    shutil.copytree(quick_suite[0], os.path.join(d, "peer"))
    r = _cli("suite", "verify", "peer", "--format", "agent", "--plant-replay", "1", "--log", "demo", cwd=d)
    assert r.returncode == 0, r.stdout + r.stderr
    doc = json.loads(r.stdout)
    assert doc["command"] == "referee suite" and doc["exit_code"] == 0
    (res,) = doc["results"]
    assert res["plant_replay"] == 1 and res["not_as_expected"] == 0 and res["requests"] == 3
    r = _cli("suite", "record", "peer", "--quick", cwd=d)
    assert r.returncode == 2 and "TS2600" in r.stderr, r.stdout + r.stderr
    r = _cli("suite", "verify", "missing", "--format", "agent", cwd=d)
    assert r.returncode == 2 and json.loads(r.stdout)["error"]["code"] == "TS2600", r.stdout
    p = os.path.join(d, "peer", "suite.json")
    man = json.load(open(p, encoding="utf-8"))
    man["logs"]["demo"]["d0"]["planted"] = 1
    json.dump(man, open(p, "w", encoding="utf-8"))
    r = _cli("suite", "verify", "peer", "--log", "demo", "--json-out", "v.json", cwd=d)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "first divergent op of demo: request d0 agree" in r.stdout, r.stdout
    assert json.load(open(os.path.join(d, "v.json"), encoding="utf-8"))["exit_code"] == 1


def test_cli_suite_cross_on_the_cpu(quick_suite, tmp_path):
    """`suite cross` is the one command a new device runs (06-09): its own suite, the peer's verified
    here, its own verified on the CPU."""
    d = str(tmp_path)
    shutil.copytree(quick_suite[0], os.path.join(d, "peer"))
    r = _cli("suite", "cross", "peer", "--out", "mine", "--quick", "--json-out", "x.json", cwd=d)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    doc = json.load(open(os.path.join(d, "x.json"), encoding="utf-8"))
    assert [x["not_as_expected"] for x in doc["results"]] == [0, 0]
    assert os.path.exists(os.path.join(d, "mine", "suite.json"))


def test_cli_suite_records_a_tstar_model(tmp_path):
    import numpy as np

    from truestar.fingerprint.models import portable_normal
    from truestar.ir import serialize

    d = str(tmp_path)
    serialize.save(SU.ir_model(torch.float16), os.path.join(d, "m.tstar"))
    np.savez(os.path.join(d, "in.npz"), **{"x.in": portable_normal(3, 0, (8, 48)).to(torch.float16).numpy()})
    man = R.record_suite(os.path.join(d, "s"), "cpu", quick=True, model=(os.path.join(d, "m.tstar"),
                                                                          os.path.join(d, "in.npz")))
    assert man["logs"]["model"] == {"model0": {"planted": None, "ops": 10}, "model_cheat": {"planted": 5, "ops": 10}}
    res = R.verify_suite(os.path.join(d, "s"), "cpu", logs=["model"])
    assert res.ok == 2, res.rows
    r = _cli("suite", "record", "t", "--quick", "--model", "m.tstar", cwd=d)
    assert r.returncode == 2 and "--inputs" in r.stderr, r.stderr


def test_every_shell_line_of_the_referee_page_runs_on_a_cpu():
    """docs/REFEREE.md has no listed skip: every truestar line runs in the docs shell check (a GPU line
    says --device auto), and the suite and IR lines are among them."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_docs_snippets",
                                                  os.path.join(ROOT, "scripts", "check_docs_snippets.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not [s for s in mod.SKIP if s[0] == "docs/REFEREE.md"]
    assert "docs/REFEREE.md" in mod.SHELL_PAGES
    with open(os.path.join(ROOT, "docs", "REFEREE.md"), encoding="utf-8") as fh:
        lines = [ln for _, ln in mod.shell_lines(fh.read())]
    assert not [ln for ln in lines if "cuda" in ln.split("#")[0]], lines
    for want in ("suite record", "suite verify", "suite cross", "--plant-replay", "record model.tstar",
                 "record spec.json"):
        assert any(want in ln for ln in lines), want


# ------------------------------------------------------------------------------------------- GPU

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_suite_verifies_on_the_cpu_and_names_a_faulty_gpu_replay(tmp_path):
    """The full suite recorded on the GPU: the CPU verifies it with every verdict as planted, and the
    GPU's own replay with a planted fault is named as the replay."""
    d = str(tmp_path / "gpu")
    man = R.record_suite(d, "cuda:0")
    assert man["env"]["vendor"] in ("nvidia", "amd") and man["quick"] is False
    res = R.verify_suite(d, "cpu")
    assert res.ok == len(res.rows), [r for r in res.rows if not r["ok"]]
    res2 = R.verify_suite(d, "cuda:0", plant_replay=3)
    assert res2.ok == len(res2.rows), [r for r in res2.rows if not r["ok"]]
    assert {r["got"]["culprit"] for r in res2.rows} == {"log", "replay", "both"}
    print("REFEREE_SUITE_GPU", torch.cuda.get_device_name(0), res.summary(), "|", res2.summary())
