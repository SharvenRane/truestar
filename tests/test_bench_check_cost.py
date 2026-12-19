"""scripts/bench_check_cost.py, the gate script for what the per call checks cost (roadmap 04-19 live checks,
04-20 checksums). Fail before: no gate script priced them, so every L40S cost number was a one run study
(PROVISIONAL by the spec). After: a wrapper gate script of kind check_cost, raw rounds per side, the
unchecked program as the required baseline, and a CPU dry run with the checked sides bit equal."""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import benchspec as B  # noqa: E402


def test_check_cost_is_a_gate_script_with_the_unchecked_baseline():
    g = B.GATE["bench_check_cost.py"]
    assert g["stamp"] == "wrapper" and g["kind"] == "check_cost" and g["group"] == "EXTRA"
    assert B.REQUIRED["check_cost"] == ("unchecked",)
    assert B.SIDES["bench_check_cost.py"]["unchecked"] == ("unchecked",)
    src = open(os.path.join(ROOT, "scripts", "bench_check_cost.py"), encoding="utf-8").read()
    assert "BS.gate_case(" in src and '"raw"' in src


def test_a_full_check_cost_doc_names_every_side():
    raw = {s: [[1.0, 1.1]] * 5 for s in ("unchecked", "checksums")}
    groups = B._side_groups({"cases": {"checksums": {"raw": raw}}}, "bench_check_cost.py")
    assert groups and set(groups[0]) == {"unchecked", "checksums"}


@pytest.mark.timeout(900)
def test_cpu_dry_run_keeps_raw_rounds_and_the_bits(tmp_path):
    import bench_check_cost as C

    out = tmp_path / "c.json"
    doc = C.run(str(out), rounds=5, reps=1, batch=8, device="cpu")
    got = json.loads(out.read_text())
    assert set(got["cases"]) == {"checksums", "live"} and got == json.loads(json.dumps(doc))
    assert set(got["cases"]["checksums"]["raw"]) == {"unchecked", "checksums"}
    assert set(got["cases"]["live"]["raw"]) == {"unchecked", "live_r1", "live_r0.1", "live_r0.01"}
    for c in got["cases"].values():
        assert all(len(r) == 5 and all(len(x) == 1 for x in r) for r in c["raw"].values())
        assert all(c["same_bits_as_unchecked"].values()), c["same_bits_as_unchecked"]
    assert got["cases"]["live"]["checked_calls"]["live_r1"] >= 5
