"""A2 memory rows in the bench gate (docs/BENCHMARKING.md, "Memory"): scripts/bench_memory.py is a
gate script, its rows carry raw rounds of peak MiB, every row has the baseline its kind requires,
a budget refusal is a row scored LOSS and any other failure keeps the file PROVISIONAL."""

import copy
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS)
import benchspec as B  # noqa: E402

PRE = {"ok": True, "util_pct": 0.0, "gpulock": {"exclusive": True}, "pc_free_mode": {"enabled": False},
       "case": "plan"}


def _env():
    return {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S",
            "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": "bench_memory.py",
            "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.11.0", "triton": "3.6.0",
            "driver": "620.70.06", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0}}


def _rows(n=5):
    return [
        {"part": "plan", "case": "MLP", "batch": 64, "row_kind": "infer",
         "raw": {"truestar_reuse": [2.0] * n, "truestar_hold": [6.0] * n, "eager_no_grad": [3.0] * n}},
        {"part": "donate", "case": "MLP SGD", "batch": 64, "row_kind": "train_step",
         "raw": {"truestar": [225.0] * n, "truestar_donate": [32.0] * n, "eager": [100.0] * n,
                 "eager_optim_in_backward": [80.0] * n},
         "bitwise_equal": {"truestar": True, "truestar_donate": True}},
        {"part": "recompute", "case": "LM", "batch": 16, "row_kind": "recompute", "budget": "75% of the peak",
         "budget_peak_mib": 132.0,
         "raw": {"truestar_recompute_75": [130.0] * n, "eager": [180.0] * n, "eager_checkpoint": [64.0] * n},
         "ms_raw": {"truestar_recompute_75": [23.0] * n, "eager": [9.0] * n, "eager_checkpoint": [17.0] * n},
         "gradients_bitwise_equal_to_no_recompute": True},
        {"part": "recompute", "case": "LM", "batch": 16, "row_kind": "recompute", "budget": "35% of the peak",
         "refused": {"code": "TS420", "message": "planned peak over the budget"},
         "raw": {"eager": [180.0] * n, "eager_checkpoint": [64.0] * n}},
    ]


def _doc(rows=None):
    env = _env()
    return {"rows": _rows() if rows is None else rows, "gate_cases": [{"case": "plan", "preflight": PRE}],
            "env": env, "env_start": env}


def test_a_memory_file_with_a_budget_refusal_has_no_other_reason_than_its_missing_rows():
    """(these four rows are a part of the spec; tests/test_bench_memory_review.py runs the whole)"""
    assert "bench_memory.py" in B.GATE and B.GATE["bench_memory.py"]["kind"] == "memory"
    why = B.validate(_doc())
    assert len(why) == 1 and "did not run every row of the A2 spec" in why[0], why


def test_a_memory_file_without_raw_rounds_is_provisional():
    rows = _rows()
    for r in rows:
        r["raw"] = {k: v[0] for k, v in r["raw"].items()}      # one number per side, no rounds
        r.pop("ms_raw", None)
    why = B.validate(_doc(rows))
    assert any("no raw samples" in w or "too few rounds" in w for w in why), why
    why = B.validate(_doc(_rows(n=3)))
    assert any("too few rounds" in w for w in why), why


@pytest.mark.parametrize("row,side,needle", [
    (0, "eager_no_grad", "eager_no_grad"),          # inference: eager under no_grad
    (1, "eager", "eager"),                          # a training step: plain eager
    (1, "eager_optim_in_backward", "eager_optim_in_backward"),   # and the optimizer fused into backward
    (2, "eager_checkpoint", "eager_checkpoint"),    # recompute: eager with checkpoint per layer
])
def test_each_memory_row_needs_the_baseline_of_its_kind(row, side, needle):
    rows = _rows()
    del rows[row]["raw"][side]
    why = B.validate(_doc(rows))
    assert any("no raw samples for required side(s)" in w and needle in w for w in why), why


def test_a_failure_that_is_not_a_budget_refusal_keeps_the_file_provisional():
    rows = _rows()
    rows[3].pop("refused")
    why = B.validate(_doc(rows))
    assert any("measured" in w for w in why), why
    rows[3]["error"] = "RuntimeError: out of memory"
    why = B.validate(_doc(rows))
    assert any("arm recorded an error" in w for w in why), why


def test_a_recompute_row_with_other_bits_is_provisional():
    rows = _rows()
    rows[2]["gradients_bitwise_equal_to_no_recompute"] = False
    assert any("not bitwise equal" in w for w in B.validate(_doc(rows)))


def test_memory_ratings_use_the_best_baseline_and_score_a_refusal_loss():
    got = {(r["case"], r["budget"]): r for r in B.memory_ratings(_doc())}
    plan = got[("MLP", None)]
    assert plan["truestar_side"] == "truestar_reuse" and plan["ratio"] == pytest.approx(1.5)
    assert plan["verdict"] == "WIN"
    donate = got[("MLP SGD", None)]
    assert donate["truestar_side"] == "truestar_donate" and donate["verdict"] == "WIN"
    rc = got[("LM", "75% of the peak")]
    assert rc["baseline_side"] == "eager_checkpoint" and rc["verdict"] == "LOSS"
    assert rc["ratio"] == pytest.approx(64.0 / 130.0)
    assert rc["ms_ratio"]["eager_checkpoint"] == pytest.approx(23.0 / 17.0, rel=1e-3)
    refused = got[("LM", "35% of the peak")]
    assert refused["verdict"] == "LOSS" and refused["ratio"] is None


def test_bench_memory_writes_rows_with_rounds_for_the_gate():
    """The script itself: every part writes row_kind rows whose sides carry --rounds raw peaks."""
    src = open(os.path.join(SCRIPTS, "bench_memory.py"), encoding="utf-8").read()
    for needle in ('"row_kind": "infer"', '"row_kind": "train"', '"row_kind": "train_step"', '"row_kind": "recompute"', "sample_rounds",
                   "BS.gate_case", '"refused"', '"--rounds"'):
        assert needle in src, needle


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA")
def test_bench_memory_donate_part_rows_pass_the_memory_rule(tmp_path):
    """Run in its own process, so this test leaves no CUDA context in the test process (the
    harness tests after it check that the GPU has no other holder)."""
    out = tmp_path / "donate.json"
    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "src"))
    p = subprocess.run([sys.executable, os.path.join(SCRIPTS, "bench_memory.py"), "--part", "donate",
                        "--rounds", "5", "--json", str(out)], capture_output=True, text=True, env=env, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 1 and set(rows[0]["raw"]) == {"truestar", "truestar_donate", "truestar_donate_nomonitor",
                                                        "eager", "eager_optim_in_backward"}
    assert all(len(v) == 5 for v in rows[0]["raw"].values())
    # an automatic CUDA graph holds the call's memory in its pool: measured with graphs on, the
    # Truestar side read 0 MiB above what was allocated before the call
    assert all(min(v) > 1.0 for v in rows[0]["raw"].values()), rows[0]["raw"]
    assert not any("row_kind" in line for line in p.stdout.splitlines()), "rows printed as JSON lines"
    doc = _doc(copy.deepcopy(rows))
    assert [w for w in B._memory_reasons(doc, "bench_memory.py") if "every row of the A2 spec" not in w] == []
    assert B.memory_ratings(doc)[0]["verdict"] in ("WIN", "TIE", "LOSS")
