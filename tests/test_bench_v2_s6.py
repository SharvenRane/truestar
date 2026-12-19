"""Scoring v2 group S6 with every set in the gate (scripts/bench_v2_s6.py): the ts rows (bench_hostpath.py
pipelined rows, bench_launchpath.py rows) carry their Truestar and PyTorch sides next to JAX, and the two
loop rows carry compile_reduce_overhead (missing in the 0.5 data). CPU only.
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_v2_s6 as S6  # noqa: E402

SCRIPT = "bench_v2_s6.py"
PREFLIGHT = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": [], "case": "v2 side",
             "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}}
ROWS = {
    "decode": ("ts", "hostpath pipelined decode B8 N4096",
               [("truestar", "ts_graphed_ring"), ("truestar", "ts_auto"), ("torch", "eager"), ("torch", "eager_graph"),
                ("torch", "compile_reduce_overhead"), ("jax", "jit_xla")]),
    "mlp": ("ts", "hostpath pipelined mlp B3",
            [("truestar", "ts_auto"), ("truestar", "ts_graphs_off"), ("torch", "eager"), ("torch", "eager_graph"),
             ("torch", "compile_reduce_overhead"), ("torch", "compile_max_autotune"), ("jax", "jit")]),
    "launch": ("ts", "launchpath B1",
               [("truestar", "ts_graphs_off"), ("truestar", "ts_auto_graph"), ("torch", "eager"),
                ("torch", "compile_reduce_overhead"), ("jax", "jit_aot")]),
    "optloop": ("pt", "pt optloop100 adamw cuda_graph mlp256 B64",
                [("truestar", "ts_graph_step_x100"), ("truestar", "ts_graph_repeat100"), ("torch", "cuda_graph_100"), ("torch", "eager_loop_100"),
                 ("torch", "compile_reduce_overhead"), ("jax", "jit_fori_loop")]),
    "fori": ("jx", "jx fori100 sgd mlp256 B64",
             [("truestar", "ts_graph_step_x100"), ("truestar", "ts_graph_repeat100"), ("torch", "cuda_graph_100"), ("torch", "eager_loop_100"),
              ("torch", "compile_reduce_overhead"), ("jax", "jit_fori_loop")]),
}


def _env():
    return {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S",
            "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": SCRIPT,
            "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.15.0", "triton": "3.9.0",
            "driver": "620.70", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0},
            "truestar_switches": {B.NONCE_ENV: "n1"}}


def _lines(key, drop=()):
    set_, row, sides = ROWS[key]
    return [{"group": "S6", "set": set_, "row": row, "class": "default", "framework": fw, "side": side,
             "unit": "us", "ms": 20.0, "rounds": [20.0, 21.0, 20.5, 20.1, 20.2], "raw": [20.0, 21.0, 20.5, 20.1, 20.2],
             "inner": 100, "reps": 5, "preflight": dict(PREFLIGHT), "versions": {"framework": fw}}
            for fw, side in sides if (fw, side) not in drop]


def _doc(lines):
    env = _env()
    for ln in lines:
        ln["gate_env"] = env
    harness = {k: v for k, v in PREFLIGHT.items() if k != "case"}
    return {"rows": lines, "benchspec": {"script": SCRIPT, "env_start": env, "env_end": env, "preflight": harness,
                                         "exit_status": 0, "run_nonce": "n1", "result_written_this_run": True,
                                         "end_check": {"ok": True, "gpu": True, "util_pct": 0.0,
                                                       "other_holders": []}}}


@pytest.mark.parametrize("key", sorted(ROWS))
def test_a_complete_s6_row_is_quotable(key):
    assert B.validate(_doc(_lines(key))) == []


def test_every_s6_row_in_one_file_is_quotable():
    assert B.validate(_doc([ln for k in ROWS for ln in _lines(k)])) == []


@pytest.mark.parametrize("key", ["decode", "mlp", "launch", "optloop", "fori"])
@pytest.mark.parametrize("cls,side", [("eager", None), ("compile_reduce_overhead", "compile_reduce_overhead")])
def test_a_row_missing_a_required_class_names_it(key, cls, side):
    side = side or ("eager_loop_100" if key in ("optloop", "fori") else "eager")
    why = B.validate(_doc(_lines(key, drop=[("torch", side)])))
    assert any("required side" in w and cls in w for w in why), why


@pytest.mark.parametrize("key", ["decode", "launch", "optloop"])
def test_a_ts_or_loop_row_without_truestar_names_measured(key):
    why = B.validate(_doc([ln for ln in _lines(key) if ln["framework"] != "truestar"]))
    assert any("required side" in w and "measured" in w for w in why), why


def test_the_05_ts_shape_jax_only_stays_provisional():
    why = B.validate(_doc([ln for ln in _lines("decode") if ln["framework"] == "jax"]))
    assert any("measured" in w for w in why), why


def test_default_sets_and_the_source_reuses_the_v1_builders():
    assert S6.with_default_sets(["--out", "x"]) == ["--sets", "ts,pt,jx", "--out", "x"]
    assert S6.with_default_sets(["--sets", "pt", "--out", "x"]) == ["--sets", "pt", "--out", "x"]
    with open(os.path.join(SCRIPTS, SCRIPT), encoding="utf-8") as f:
        src = f.read()
    assert "import bench_hostpath as H" in src and "import bench_launchpath as LP" in src
    assert "H.graphed_variants(" in src and "H.decode_program(" in src and "LP.small_mlp" in src
    assert 'side_us(out, set_, row, "compile_reduce_overhead"' in src
    assert "except BaseException" not in src


def test_the_loop_rows_carry_the_repeat_side():
    """Both loop rows time CompiledTrainStep(repeat=100) (100 steps in one captured graph, as the torch
    cuda_graph_100 and the JAX fori_loop sides run them), beside the 100 calls side."""
    assert S6.TS_REPEAT_SIDE == f"ts_graph_repeat{S6.STEPS}"
    with open(S6.__file__, encoding="utf-8") as f:
        src = f.read()
    assert "repeat=STEPS" in src and "side_us(out, set_, row, TS_REPEAT_SIDE, build_rep" in src


@pytest.mark.parametrize("key", ["optloop", "fori"])
def test_a_loop_row_with_only_the_repeat_side_is_quotable(key):
    assert B.validate(_doc(_lines(key, drop=[("truestar", "ts_graph_step_x100")]))) == []
