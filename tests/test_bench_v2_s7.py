"""Scoring v2 group S7 inside the gate (scripts/bench_v2_s7.py, CPU): a complete gate pass on a CPU
machine (no GPU: every preflight says gpu False) is QUOTABLE, a row without torch eager, torch.compile
default or its Truestar side is named, and the thread and row helpers. CPU only.
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_run as R  # noqa: E402
import bench_v2_s7 as S7  # noqa: E402

OFF = {"matmul.allow_tf32": False, "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}
SCRIPT = "bench_v2_s7.py"


def env(**over):
    """A CPU box: no gpu, no clock lock (nothing to lock), torch flags pinned by the harness."""
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "flags": dict(OFF), "script": SCRIPT,
         "clock_lock_mhz": None, "verify_mode": "first", "torch": "2.15.0", "triton": None, "driver": None,
         "gpu_sample": {}, "truestar_switches": {B.NONCE_ENV: "n1"}}
    e.update(over)
    return e


def line(set_, row, fw, side, rounds=(1.0, 1.1, 1.0, 1.05, 1.02), **over):
    r = {"group": "S7", "set": set_, "row": row, "class": "default", "framework": fw, "side": side, "unit": "ms",
         "ms": 1.0, "rounds": list(rounds), "raw": list(rounds), "inner": 10, "reps": 5,
         "preflight": {"ok": True, "gpu": False, "case": "v2 side", "flags": None if fw == "jax" else dict(OFF)},
         "versions": {"framework": fw}}
    r.update(over)
    return r


def doc(lines):
    e = env()
    for ln in lines:
        ln["gate_env"] = R.compact_env(e)
    return {"rows": lines, "benchspec": {"script": SCRIPT, "env_start": e, "env_end": e,
                                         "preflight": {"ok": True, "gpu": False}, "exit_status": 0,
                                         "run_nonce": "n1", "result_written_this_run": True,
                                         "end_check": {"ok": True, "gpu": False}}}


TS = [("truestar", "truestar_cpu"), ("torch", "eager"), ("torch", "compile_default"), ("jax", "xla_cpu_jit")]
PT = [("truestar", "truestar_cpu"), ("torch", "eager"), ("torch", "compile_default"),
      ("torch", "compile_max_autotune"), ("jax", "xla_cpu_jit_nhwc")]


def full():
    return ([line("ts", "cpu mlp_fwd", fw, s) for fw, s in TS]
            + [line("pt", "S7_pt cpu resnet18 B1 224 fp32", fw, s) for fw, s in PT])


def test_a_complete_cpu_gate_pass_is_quotable():
    assert B.validate(doc(full())) == []


@pytest.mark.parametrize("drop,needle", [(("torch", "eager"), "eager"),
                                         (("torch", "compile_default"), "compile_default"),
                                         (("truestar", "truestar_cpu"), "measured")])
def test_a_row_without_a_required_side_names_it(drop, needle):
    ls = [ln for ln in full() if (ln["framework"], ln["side"]) != drop]
    why = B.validate(doc(ls))
    assert any("required side" in w and needle in w for w in why), why


def test_max_autotune_alone_does_not_stand_in_for_compile_default():
    ls = [ln for ln in full() if not (ln["set"] == "pt" and ln["side"] == "compile_default")]
    why = B.validate(doc(ls))
    assert any("compile_default" in w for w in why), why


def test_a_failed_torch_compile_side_is_an_error_row():
    ls = full()
    ls[2] = line("ts", "cpu mlp_fwd", "torch", "compile_default", error="bench_cpu.py could not build 'torch.compile'")
    ls[2]["raw"] = ls[2]["rounds"] = None
    assert any("an arm recorded an error" in w for w in B.validate(doc(ls)))


def test_rows_and_arms():
    assert [r[1] for r in S7.rows_of(["ts"], "")] == ["cpu mlp_fwd", "cpu mlp_train", "cpu decode", "cpu resnet18"]
    assert len(S7.rows_of(["pt", "jx"], "")) == 4
    assert [r[1] for r in S7.rows_of(["ts", "pt"], "decode,resnet18 B1")] == ["cpu decode", "S7_pt cpu resnet18 B1 224 fp32"]
    with open(os.path.join(SCRIPTS, "bench_cpu.py"), encoding="utf-8") as f:
        src = f.read()
    for r in S7.ROWS:
        if r[0] == "ts":
            assert f'"{r[4]}": case_' in src, r
    for arms in S7.TS_ARMS.values():
        for arm, _side in arms:
            assert f'arms["{arm}"]' in src or f'"{arm}" if tile' in src, arm


def test_choose_cpus():
    assert S7.choose_cpus("", {5, 3, 9, 1}) == [1, 3]
    assert S7.choose_cpus("8, 9", {0, 1}) == [8, 9]
    assert S7.choose_cpus("", {4}) == [4]
