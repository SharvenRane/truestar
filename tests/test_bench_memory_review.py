"""A2 review findings (docs/BENCHMARKING.md, "Memory"): memory verdicts reach --check and the
published index, a partial run is never QUOTABLE, a peak of 0 MiB is not a measurement, a recompute
row is checked against its budget by its measured peak, and a training step is rated against the
optimizer step fused into backward too."""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS)
import benchspec as B  # noqa: E402

PRE = {"ok": True, "util_pct": 0.0, "gpulock": {"exclusive": True}, "pc_free_mode": {"enabled": False},
       "case": "plan"}
N = 5


def _env():
    return {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S",
            "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": "bench_memory.py",
            "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.11.0", "triton": "3.6.0",
            "driver": "620.70.06", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0}}


def _full_rows():
    """One row for every key of benchspec.MEMORY_EXPECTED_ROWS, with plausible peaks."""
    rows = []
    for part, case, batch, budget in B.MEMORY_EXPECTED_ROWS:
        if part == "plan":
            r = {"row_kind": "infer", "raw": {"truestar_reuse": [2.0] * N, "truestar_hold": [6.0] * N,
                                               "eager_no_grad": [3.0] * N}}
        elif part == "donate":
            r = {"row_kind": "train_step", "bitwise_equal": {"truestar": True, "truestar_donate": True},
                 "raw": {"truestar": [97.0] * N, "truestar_donate": [32.0] * N, "eager": [33.0] * N,
                         "eager_optim_in_backward": [20.0] * N}}
        elif budget == "none":
            r = {"row_kind": "train", "raw": {"truestar_reuse": [179.0] * N, "truestar_hold": [505.0] * N,
                                               "eager": [181.0] * N, "eager_checkpoint": [64.0] * N}}
        else:
            frac = int(budget.split("%")[0])
            side = f"truestar_recompute_{frac}"
            r = {"row_kind": "recompute", "budget_peak_mib": 176.0 * frac / 100,
                 "gradients_bitwise_equal_to_no_recompute": True,
                 "raw": {side: [176.0 * frac / 100 - 1] * N, "eager": [181.0] * N, "eager_checkpoint": [64.0] * N}}
        r.update(part=part, case=case, batch=batch, budget=budget)
        rows.append(r)
    return rows


def _doc(rows):
    env = _env()
    return {"rows": rows, "gate_cases": [{"case": "plan", "preflight": PRE}], "env": env, "env_start": env}


def test_the_full_spec_validates():
    assert len(B.MEMORY_EXPECTED_ROWS) == 17
    assert B.validate(_doc(_full_rows())) == []


def test_a_partial_run_is_provisional():
    rows = [r for r in _full_rows() if r["part"] == "plan"]          # --part plan only
    why = B.validate(_doc(rows))
    assert any("did not run every row of the A2 spec" in w for w in why), why
    rows = _full_rows()[:-1]                                          # one recompute budget dropped
    why = B.validate(_doc(rows))
    assert any("35% of the peak" in w for w in why), why


def test_a_refused_row_counts_as_run():
    rows = _full_rows()
    r = rows[-1]
    r["raw"] = {k: v for k, v in r["raw"].items() if not k.startswith("truestar")}
    r["refused"] = {"code": "TS420", "message": "planned peak over the budget"}
    r.pop("gradients_bitwise_equal_to_no_recompute")
    assert B.validate(_doc(rows)) == []


def test_a_zero_truestar_peak_is_an_invalid_measurement_not_a_win():
    rows = _full_rows()
    rows[0]["raw"]["truestar_reuse"] = [0.0] * N
    rows[0]["raw"]["truestar_hold"] = [0.0] * N
    why = B.validate(_doc(rows))
    assert any("peak of 0 MiB" in w for w in why), why
    got = B.memory_ratings(_doc(rows))[0]
    assert got["verdict"] is None and got["ratio"] is None and "invalid" in got["note"]


def test_a_recompute_row_over_its_budget_by_measured_peak_is_loss():
    rows = _full_rows()
    r = [x for x in rows if x.get("budget") == "75% of the peak"][0]
    r["raw"]["truestar_recompute_75"] = [r["budget_peak_mib"] + 5.0] * N       # planned fit, measured not
    r["raw"]["eager_checkpoint"] = [500.0] * N                                 # would be a WIN on the ratio
    r["raw"]["eager"] = [500.0] * N
    got = [g for g in B.memory_ratings(_doc(rows)) if g["budget"] == "75% of the peak"][0]
    assert got["verdict"] == "LOSS" and "over the budget" in got["note"], got
    r.pop("budget_peak_mib")
    why = B.validate(_doc(rows))
    assert any("budget_peak_mib" in w for w in why), why


def test_a_training_step_needs_the_optimizer_in_backward_baseline_and_is_rated_on_the_best():
    assert "eager_optim_in_backward" in B.MEMORY_ROW_KINDS["train_step"]
    rows = _full_rows()
    d = [x for x in rows if x["part"] == "donate"][0]
    got = [g for g in B.memory_ratings(_doc(rows)) if g["row_kind"] == "train_step"][0]
    assert got["baseline_side"] == "eager_optim_in_backward" and got["verdict"] == "LOSS"
    del d["raw"]["eager_optim_in_backward"]
    why = B.validate(_doc(rows))
    assert any("eager_optim_in_backward" in w for w in why), why
    d["row_kind"] = "train"          # a row cannot leave the baseline out by naming another kind
    why = B.validate(_doc(rows))
    assert any("the spec says 'train_step'" in w for w in why), why


def test_check_prints_and_publish_indexes_the_memory_verdicts(tmp_path, capsys, monkeypatch):
    p = tmp_path / "a2.json"
    rows = _full_rows()
    rows[-1]["raw"] = {k: v for k, v in rows[-1]["raw"].items() if not k.startswith("truestar")}
    rows[-1]["refused"] = {"code": "TS420", "message": "planned peak over the budget"}
    p.write_text(json.dumps(_doc(rows)))
    monkeypatch.setattr(B, "_load_checked", lambda f: (json.load(open(f)), []))
    B.main(["--check", str(p)])
    out = capsys.readouterr().out
    assert "A2 memory: 17 rows" in out and "LOSS" in out and "refused TS420" in out, out
    d = B.publish("lab", [str(p)], root=str(tmp_path / "pub"))
    idx = json.load(open(os.path.join(d, "INDEX.json")))
    mem = idx["files"][0]["memory"]
    assert len(mem["rows"]) == 17 and mem["loss"] >= 1
    assert any(r["verdict"] == "LOSS" and r.get("refused") == "TS420" for r in mem["rows"])
    assert "| A2 memory |" in open(os.path.join(d, "INDEX.md")).read()


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA")
def test_bench_memory_donate_part_measures_the_optimizer_in_backward_side(tmp_path):
    import subprocess
    out = tmp_path / "donate.json"
    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "src"))
    p = subprocess.run([sys.executable, os.path.join(SCRIPTS, "bench_memory.py"), "--part", "donate",
                        "--rounds", "5", "--json", str(out)], capture_output=True, text=True, env=env, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    row = json.loads(out.read_text())["rows"][0]
    assert row["row_kind"] == "train_step"
    assert set(row["raw"]) == {"truestar", "truestar_donate", "truestar_donate_nomonitor", "eager",
                               "eager_optim_in_backward"}
    assert row["bitwise_equal"]["truestar_donate_nomonitor"] is True
    assert all(len(v) == 5 and min(v) > 1.0 for v in row["raw"].values()), row["raw"]
    # the fused step frees each gradient once its parameter is updated: it needs less than eager
    import statistics
    assert statistics.median(row["raw"]["eager_optim_in_backward"]) < statistics.median(row["raw"]["eager"])
    assert row["optim_in_backward_bitwise_equal_to_eager"] is True
