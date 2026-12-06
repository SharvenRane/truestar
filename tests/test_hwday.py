"""scripts/hwday.py: the credit day driver never runs a step past its budget and records why."""

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    spec = importlib.util.spec_from_file_location("hwday", os.path.join(HERE, "scripts", "hwday.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_plan_lists_cross_vendor_bits_first_per_platform():
    m = _load()
    for p in ("cuda", "rocm"):
        names = [s[0] for s in m.plan(p)]
        assert names.index("xvendor_bits") < names.index("dayone")
        assert "rocm_validate" in names if p == "rocm" else "fp8train" in names


def test_steps_beyond_the_budget_are_skipped_not_run(tmp_path, monkeypatch):
    m = _load()
    ran = []
    monkeypatch.setattr(m, "STEPS", [
        ("quick", ("cuda",), 0, 1, [sys.executable, "-c", "print('hi')"]),
        ("long", ("cuda",), 30, 60, [sys.executable, "-c", "open('ran_long', 'w')"]),
    ])
    out = str(tmp_path / "hw")
    rec = m.run("cuda", budget_min=1.0, out=out)
    steps = {s["step"]: s for s in rec["steps"]}
    assert steps["quick"]["exit"] == 0
    assert "skipped" in steps["long"] and "budget" in steps["long"]["skipped"]
    assert not os.path.exists(os.path.join(HERE, "ran_long"))
    assert json.load(open(os.path.join(out, "hwday.json")))["steps"][1]["skipped"]
    assert os.path.exists(out + ".tar.gz")


def test_missing_script_is_recorded_as_skipped(tmp_path, monkeypatch):
    m = _load()
    monkeypatch.setattr(m, "STEPS", [("x", ("rocm",), 0, 1, ["{py}", "scripts/no_such_script.py"])])
    rec = m.run("rocm", budget_min=5.0, out=str(tmp_path / "hw"))
    assert "not in this checkout" in rec["steps"][0]["skipped"]


def test_apple_and_arm_days_run_the_19_case_proof_first():
    m = _load()
    for p in ("metal", "arm"):
        names = [s[0] for s in m.plan(p)]
        assert names.index("samebits_cpu") < names.index("dayone_" + ("metal" if p == "metal" else "cpu"))
    assert "xvendor_metal" in [s[0] for s in m.plan("metal")]


def test_machine_check_refuses_the_wrong_platform():
    m = _load()
    import platform as pf
    if pf.machine().lower() not in ("aarch64", "arm64"):
        assert m.machine_mismatch("arm").startswith("not an ARM CPU")
        assert m.machine_mismatch("metal") == "not an Apple silicon Mac"
