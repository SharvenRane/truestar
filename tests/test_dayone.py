"""Day one rows (truestar/dayone.py): platform probes refuse cleanly, the row and its Markdown line,
TPU verdicts mapped to a row, and one real compiled case on the CPU executor (verified against
float64, bitwise repeat, batch invariant)."""
import json

import pytest

from truestar import dayone


def test_missing_platform_is_refused_with_exit_2(tmp_path, monkeypatch):
    monkeypatch.setattr(dayone, "probe", lambda p: (False, "nothing here", {}))
    assert dayone.main(["--platform", "rocm", "--out", str(tmp_path)]) == 2
    got = json.loads((tmp_path / "dayone.json").read_text())
    assert got["refused"] == "nothing here"


def test_unknown_platform_probe():
    ok, why, _ = dayone.probe("quantum")
    assert not ok and "unknown platform" in why


def test_summary_and_row():
    rows = [dict(passed=True, verified=True, bitwise_repeat=True, batch_invariant=True, fallbacks=0,
                 speedup_vs_eager=2.0),
            dict(passed=False, verified=True, bitwise_repeat=True, batch_invariant=False, fallbacks=1,
                 speedup_vs_eager=0.5)]
    s = dayone.summarize("cuda", {"device": "H100", "arch": "sm_90"}, rows, {"commit": "abcdef123456", "dirty": False})
    assert (s["passed"], s["cases"], s["batch_invariant"], s["fallbacks"]) == (1, 2, 1, 1)
    assert s["speedup_geomean"] == 1.0
    line = dayone.row_markdown(s)
    assert "| cuda | H100 | sm_90 | 1/2 |" in line and "abcdef1234" in line
    assert line.count("|") == dayone.ROW_HEADER.splitlines()[0].count("|")


def test_tpu_rows_report_reduced_precision_and_fail_unstable():
    vs = [{"backend": "jax_tpu", "case": "mm_f32_default", "verdict": "reduced_precision",
           "metrics": {"bitwise_stable": True}, "issues": [{"code": "TS902", "message": ""}]},
          {"backend": "jax_tpu", "case": "softmax", "verdict": "unstable_ok",
           "metrics": {"bitwise_stable": False}, "issues": []},
          {"backend": "jax_tpu", "case": "exp", "verdict": "divergent", "metrics": {"bitwise_stable": True},
           "issues": []}]
    rows = dayone.tpu_rows(vs, [("TS904", "bad hash")])
    assert [r["passed"] for r in rows] == [True, False, False, False]
    s = dayone.summarize("tpu", {"device_kind": "TPU v5 lite"}, rows, {})
    assert s["batch_invariant"] is None and "| n/a |" in dayone.row_markdown(s)


def test_cpu_case_is_verified_bitwise_and_batch_invariant():
    pytest.importorskip("numba")
    name, model, shape = next(m for m in dayone.models() if m[0] == "mlp")
    r = dayone.run_case("cpu", name, model, shape, "float32", reps=1, bench_batch=4)
    assert r["verified"] and r["verify_s"] > 0
    assert r["bitwise_repeat"] and r["batch_invariant"] and r["passed"]
    assert r["fallbacks"] == 0
