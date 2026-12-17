"""The scoring v2 benches inside the gate (scripts/bench_v2_common.py, bench_v2_s4.py, s5, s6).

Before this, every v2 result was a JSON lines file of one framework, written outside bench_run.py:
benchspec --check rated all 101 of them PROVISIONAL (not one JSON object, no environment record, no
preflight, no clock lock, scripts not in GATE). These tests pin what the gate pass now writes: one
bench_run.py object per group holding every framework's sides of a row, each side with its own
preflight and raw rounds, checked against the baselines its kind requires. --check is not relaxed:
a row missing a required PyTorch baseline, or a file with JAX sides only, stays PROVISIONAL.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_v2_common as C  # noqa: E402

V2 = ("bench_v2_s4.py", "bench_v2_s5.py", "bench_v2_s6.py")
PREFLIGHT = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": [], "case": "v2 side",
             "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}}
# per script: the sides of one complete row (Truestar, every PyTorch baseline class of its kind, JAX)
SIDES = {
    "bench_v2_s4.py": ("S4", "pt", "pt flexpaged attn bfloat16 B8",
                       [("truestar", "truestar_graph"), ("torch", "eager_graph"), ("torch", "flex_maxat"),
                        ("torch", "flex_ro"), ("torch", "flex_compile"), ("jax", "jit_gather_xla")]),
    "bench_v2_s5.py": ("S5", "jx", "jx bf16 4096",
                       [("truestar", "truestar"), ("torch", "cublas"), ("torch", "compile_max_autotune"),
                        ("jax", "jit")]),
    "bench_v2_s6.py": ("S6", "pt", "pt tiny_mlp B1 fp32 512x3",
                       [("truestar", "ts_graphed"), ("torch", "eager"), ("torch", "eager_graph"),
                        ("torch", "compile_reduce_overhead"), ("jax", "jit")]),
}


def _env(script, **over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S",
         "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": script,
         "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.15.0", "triton": "3.7.0",
         "driver": "590.48", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0},
         "truestar_switches": {B.NONCE_ENV: "n1"}}
    e.update(over)
    return e


def _line(group, set_, row, fw, side, rounds=(1.0, 1.1, 1.0, 1.05, 1.02), **over):
    r = {"group": group, "set": set_, "row": row, "class": "default", "framework": fw, "side": side,
         "unit": "ms", "ms": 1.0, "rounds": rounds and list(rounds), "raw": rounds and list(rounds),
         "inner": 10, "reps": 5, "preflight": dict(PREFLIGHT), "versions": {"framework": fw}}
    r.update(over)
    return r


def _doc(script, lines=None, **env_over):
    """A bench_run.py result of a v2 gate pass: rows tagged with gate_env, one benchspec record."""
    g, s, row, sides = SIDES[script]
    lines = lines if lines is not None else [_line(g, s, row, fw, side) for fw, side in sides]
    env = _env(script, **env_over)
    for ln in lines:
        ln["gate_env"] = env
    harness = {k: v for k, v in PREFLIGHT.items() if k != "case"}     # bench_run.py's own, no case
    return {"rows": lines, "benchspec": {"script": script, "env_start": env, "env_end": env,
                                         "preflight": harness, "exit_status": 0, "run_nonce": "n1",
                                         "result_written_this_run": True,
                                         "end_check": {"ok": True, "gpu": True, "util_pct": 0.0,
                                                       "other_holders": []}}}


@pytest.mark.parametrize("script", V2)
def test_a_complete_v2_gate_pass_is_quotable(script):
    assert B.validate(_doc(script)) == []


@pytest.mark.parametrize("script,drop,needle", [
    ("bench_v2_s4.py", ("torch", "eager_graph"), "eager_cuda_graph"),
    ("bench_v2_s4.py", ("torch", "flex_ro"), "compile_reduce_overhead"),
    ("bench_v2_s5.py", ("torch", "cublas"), "cublas"),
    ("bench_v2_s6.py", ("torch", "compile_reduce_overhead"), "compile_reduce_overhead"),
    ("bench_v2_s6.py", ("truestar", "ts_graphed"), "measured"),
])
def test_a_row_missing_a_required_side_stays_provisional(script, drop, needle):
    g, s, row, sides = SIDES[script]
    lines = [_line(g, s, row, fw, side) for fw, side in sides if (fw, side) != drop]
    why = B.validate(_doc(script, lines))
    assert any("required side" in w and needle in w for w in why), why


@pytest.mark.parametrize("script", V2)
def test_a_jax_only_file_stays_provisional(script):
    """What every v2 file was before: one framework's rows. JAX sides are neither Truestar's measured
    side nor a PyTorch baseline."""
    g, s, row, _ = SIDES[script]
    why = B.validate(_doc(script, [_line(g, s, row, "jax", "jit")]))
    assert any("measured" in w for w in why), why


def test_the_old_json_lines_shape_is_not_quotable(tmp_path):
    p = tmp_path / "S5_jax.jsonl"
    p.write_text("\n".join(json.dumps(_line("S5", "jx", "jx bf16 4096", "jax", "jit")) for _ in range(2)) + "\n")
    doc, why = B._load_checked(str(p))
    assert why and "not one JSON object" in why[0]


def test_a_failed_side_a_short_row_and_an_unlocked_clock_stay_provisional():
    g, s, row, sides = SIDES["bench_v2_s6.py"]
    lines = [_line(g, s, row, fw, side) for fw, side in sides]
    lines[1] = _line(g, s, row, "torch", "eager", ms=None, rounds=None, raw=None, error="RuntimeError: x")
    assert any("an arm recorded an error" in w for w in B.validate(_doc("bench_v2_s6.py", lines)))
    lines = [_line(g, s, row, fw, side, rounds=(1.0, 1.0, 1.0)) for fw, side in sides]
    assert any("too few rounds" in w for w in B.validate(_doc("bench_v2_s6.py", lines)))
    assert any("not the locked" in w for w in B.validate(_doc("bench_v2_s6.py", gpu_sample={"sm_mhz": 2520.0,
                                                                                          "util_pct": 0.0})))
    assert any("clock lock not declared" in w for w in B.validate(_doc("bench_v2_s6.py", clock_lock_mhz=None)))


def test_a_side_without_its_preflight_is_named():
    """The wrapper rule: the v2 scripts time sides without Row, so a file with no per case preflight
    (benchspec.gate_case) is PROVISIONAL."""
    g, s, row, sides = SIDES["bench_v2_s5.py"]
    lines = [_line(g, s, row, fw, side) for fw, side in sides]
    for ln in lines:
        ln.pop("preflight")
    why = B.validate(_doc("bench_v2_s5.py", lines))
    assert any("per case preflight" in w for w in why), why


# the harness pieces ---------------------------------------------------------------------------------

def test_timed_runs_the_gate_case_first_and_the_row_keeps_it(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(B, "gate_case", lambda label, tf32=None: order.append("gate") or dict(PREFLIGHT))
    monkeypatch.setattr(C, "ROUNDS", 5)
    monkeypatch.setattr(C, "REPS", 2)
    monkeypatch.setattr(C, "WARMUP", 1)
    monkeypatch.setattr(C, "MIN_REP_MS", 0.0)
    out = C.Out(str(tmp_path / "x.jsonl"), "S6", "torch")
    monkeypatch.setattr(out, "v", lambda: {"framework": "torch"})
    rec = out.run("pt", "row", "default", "eager", lambda: (lambda: order.append("call")), lambda o: None)
    assert order[0] == "gate" and "call" in order[1:]
    assert rec["preflight"]["ok"] is True and rec["raw"] == rec["rounds"] and len(rec["raw"]) == 5
    rec2 = out.row("pt", "row", "default", "eager_graph", ms=1.0, rounds=[1.0] * 5, inner=1)
    assert "preflight" not in rec2          # one preflight belongs to one side only


def test_a_gate_refusal_inside_a_side_is_not_turned_into_a_failed_row(monkeypatch, tmp_path):
    def refuse(label, tf32=None):
        raise B.GpuBusy("[benchgate] REFUSED (test)")
    monkeypatch.setattr(B, "gate_case", refuse)
    out = C.Out(str(tmp_path / "x.jsonl"), "S6", "torch")
    with pytest.raises(B.GpuBusy):
        out.run("pt", "row", "default", "eager", lambda: (lambda: None), lambda o: None)
    assert not (tmp_path / "x.jsonl").read_text().strip()


def test_orchestrating_means_no_framework_argument():
    assert C.orchestrating(["s.py", "--out", "x"])
    assert not C.orchestrating(["s.py", "--framework", "jax", "--out", "x"])
    assert not C.orchestrating(["s.py", "--framework=torch"])


def test_orchestrate_runs_each_framework_and_merges_their_rows(tmp_path, monkeypatch):
    monkeypatch.delenv(B.GATE_ENV, raising=False)
    calls = []

    def run(cmd):
        calls.append(cmd)
        fw = cmd[cmd.index("--framework") + 1]
        with open(cmd[cmd.index("--out") + 1], "w") as f:
            f.write(json.dumps({"framework": fw}) + "\n")
        return 0
    out = tmp_path / "merged.jsonl"
    rc = C.orchestrate("/x/bench_v2_s6.py", ["--out", str(out), "--jax-python", "/venvjax/bin/python",
                                             "--rows", "tiny"], run=run)
    assert rc == 0
    assert [c[0] for c in calls] == [sys.executable, sys.executable, "/venvjax/bin/python"]
    assert all(c[1] == "/x/bench_v2_s6.py" and c[c.index("--rows") + 1] == "tiny" for c in calls)
    assert [json.loads(ln)["framework"] for ln in out.read_text().splitlines()] == ["truestar", "torch", "jax"]
    assert not os.path.exists(os.path.dirname(calls[0][calls[0].index("--out") + 1]))   # temp parts removed


def test_orchestrate_refuses_when_a_child_was_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(B.GATE_ENV, "1")
    monkeypatch.setenv(B.GATE_PIDS_ENV, str(os.getpid()))
    with pytest.raises(B.GpuBusy):
        C.orchestrate("/x/bench_v2_s5.py", ["--out", str(tmp_path / "o.jsonl")], run=lambda cmd: B.REFUSE_EXIT)


def test_a_failed_child_fails_the_pass(tmp_path, monkeypatch):
    monkeypatch.delenv(B.GATE_ENV, raising=False)

    def run(cmd):
        fw = cmd[cmd.index("--framework") + 1]
        if fw != "jax":
            with open(cmd[cmd.index("--out") + 1], "w") as f:
                f.write("{}\n")
        return 1 if fw == "jax" else 0
    assert C.orchestrate("/x/bench_v2_s4.py", ["--out", str(tmp_path / "o.jsonl")], run=run) == 1


@pytest.mark.parametrize("script", V2)
def test_v2_scripts_are_gate_scripts_with_sides(script):
    assert script in B.GATE and script in B.SIDES
    with open(os.path.join(SCRIPTS, script), encoding="utf-8") as f:
        src = f.read()
    assert "C.orchestrate(" in src and "/home/ubuntu" not in src


def test_a_timed_row_carries_its_variance_and_check_does_not_gate_on_it(monkeypatch, tmp_path):
    out = C.Out(str(tmp_path / "x.jsonl"), "S6", "torch")
    monkeypatch.setattr(out, "v", lambda: {"framework": "torch"})
    rec = out.row("pt", "row", "default", "eager", ms=2.0, rounds=[1.0, 2.0, 2.0, 2.0, 3.0], inner=1)
    v = rec["variance"]
    assert v["n"] == 5 and v["median"] == 2.0 and v["rel_range"] == pytest.approx(1.0)
    assert v["cv"] == pytest.approx(0.7071067811865476 / 2.0)
    assert C.variance([]) is None and C.variance(None) is None
    assert "variance" not in out.row("pt", "row", "default", "x", error="RuntimeError: y")
    # a wide spread alone never makes a file PROVISIONAL (--check has no variance rule)
    g, s, row, sides = SIDES["bench_v2_s6.py"]
    lines = [_line(g, s, row, fw, side, rounds=(1.0, 9.0, 1.0, 9.0, 1.0)) for fw, side in sides]
    for ln in lines:
        ln["variance"] = C.variance(ln["raw"])
    assert B.validate(_doc("bench_v2_s6.py", lines)) == []
