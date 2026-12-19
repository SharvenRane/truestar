"""Scoring v2 group S8 (routed MoE) in the gate, and the S5 ts rows with all three frameworks.

scripts/bench_v2_s8.py times every S8 row (ts, pt, jx) for Truestar, PyTorch and JAX in one gate pass;
every row carries the classes REQUIRED["moe"] names: eager (the transformers block, hf_eager), grouped_mm
(hf_grouped_mm or the routed torch._grouped_mm MoE) and compile_max_autotune. scripts/bench_v2_s5.py now
times the ts rows' Truestar (Lumen) and PyTorch (cublas, compile_max_autotune) sides next to JAX. These
tests pin that a complete gate pass of each is QUOTABLE and that a row missing any required side, or
the Truestar side, names it. CPU only.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_v2_common as C  # noqa: E402
import bench_v2_s5 as S5  # noqa: E402
import bench_v2_s8 as S8  # noqa: E402

OFF = {"matmul.allow_tf32": False, "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}
ON = {"matmul.allow_tf32": True, "cudnn.allow_tf32": False, "float32_matmul_precision": "high"}
PREFLIGHT = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": [], "case": "v2 side", "flags": OFF}

S8_TS = ("ts", "qwen3 T512 bfloat16 forward")
S8_SIDES = [("truestar", "ts_compiled"), ("truestar", "ts_kernel"), ("torch", "hf_eager"),
            ("torch", "hf_grouped_mm"), ("torch", "grouped_mm_eager"), ("torch", "compile_max_autotune"),
            ("jax", "jit"), ("jax", "jit_dense_gated")]
S5_TS = ("ts", "C/S5_gemm_half_900.json square 4096x4096x4096 float16 kn")
S5_SIDES = [("truestar", "lumen"), ("torch", "cublas"), ("torch", "compile_max_autotune"), ("jax", "jit")]


def _env(script, **over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S", "flags": OFF,
         "script": script, "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.15.0",
         "triton": "3.9.0", "driver": "620.70", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0},
         "truestar_switches": {B.NONCE_ENV: "n1"}}
    e.update(over)
    return e


def _line(group, set_, row, fw, side, rounds=(1.0, 1.1, 1.0, 1.05, 1.02), flags=OFF, **over):
    pre = dict(PREFLIGHT, flags=dict(flags)) if fw != "jax" else dict(PREFLIGHT, flags=None)
    r = {"group": group, "set": set_, "row": row, "class": "default", "framework": fw, "side": side,
         "unit": "ms", "ms": 1.0, "rounds": rounds and list(rounds), "raw": rounds and list(rounds),
         "inner": 10, "reps": 5, "preflight": pre, "versions": {"framework": fw}}
    r.update(over)
    return r


def _doc(script, lines):
    env = _env(script)
    for ln in lines:
        ln["gate_env"] = env
    harness = {k: v for k, v in PREFLIGHT.items() if k != "case"}
    return {"rows": lines, "benchspec": {"script": script, "env_start": env, "env_end": env,
                                         "preflight": harness, "exit_status": 0, "run_nonce": "n1",
                                         "result_written_this_run": True,
                                         "end_check": {"ok": True, "gpu": True, "util_pct": 0.0,
                                                       "other_holders": []}}}


def _s8(sides=S8_SIDES, row=S8_TS, **over):
    return [_line("S8", row[0], row[1], fw, side, **over) for fw, side in sides]


def _s5(sides=S5_SIDES, row=S5_TS, **over):
    return [_line("S5", row[0], row[1], fw, side, **over) for fw, side in sides]


# the gate: complete rows are quotable, a missing side is named ----------------------------------------

@pytest.mark.parametrize("row", [S8_TS, ("ts", "mixtral T8192 float32 train"),
                                 ("pt", "moe_pt qwen3 T16384 bfloat16 train"),
                                 ("jx", "moe_jx mixtral T1024 bfloat16 forward")])
def test_a_complete_s8_gate_pass_is_quotable(row):
    assert B.validate(_doc("bench_v2_s8.py", _s8(row=row))) == []


def test_several_s8_rows_in_one_file_are_quotable():
    lines = _s8() + _s8(row=("pt", "moe_pt mixtral T4096 bfloat16 forward"))
    assert B.validate(_doc("bench_v2_s8.py", lines)) == []


@pytest.mark.parametrize("drop,needle", [
    ({("torch", "hf_eager")}, "eager"),
    ({("torch", "hf_grouped_mm"), ("torch", "grouped_mm_eager")}, "grouped_mm"),
    ({("torch", "compile_max_autotune")}, "compile_max_autotune"),
    ({("truestar", "ts_compiled"), ("truestar", "ts_kernel")}, "measured"),
])
def test_an_s8_row_missing_a_required_side_names_it(drop, needle):
    why = B.validate(_doc("bench_v2_s8.py", _s8([s for s in S8_SIDES if s not in drop])))
    assert any("required side" in w and needle in w for w in why), why


@pytest.mark.parametrize("keep", ["hf_grouped_mm", "grouped_mm_eager"])
def test_either_grouped_mm_side_carries_the_class(keep):
    other = {"hf_grouped_mm", "grouped_mm_eager"} - {keep}
    assert B.validate(_doc("bench_v2_s8.py", _s8([s for s in S8_SIDES if s[1] not in other]))) == []


def test_the_tf32_eager_side_is_not_the_eager_class():
    """hf_eager_tf32 is an extra float32 side; the eager class needs the strict float32 block."""
    sides = [s for s in S8_SIDES if s[1] != "hf_eager"] + [("torch", "hf_eager_tf32")]
    lines = _s8(sides, row=("ts", "mixtral T512 float32 forward"))
    for ln in lines:
        if ln["side"] == "hf_eager_tf32":
            ln["preflight"]["flags"] = dict(ON)
            ln["tf32"] = True
    why = B.validate(_doc("bench_v2_s8.py", lines))
    assert any("required side" in w and "eager" in w for w in why), why


def test_a_jax_only_s8_file_stays_provisional():
    why = B.validate(_doc("bench_v2_s8.py", _s8([("jax", "jit")])))
    assert any("measured" in w for w in why), why


def test_the_compile_choice_in_the_notes_is_not_an_arm_error():
    """0.5 wrote the rejected CUDA graph mode as an error row of compile_max_autotune (16 rows); now the
    side is the mode that runs, the rejected ones are notes."""
    lines = _s8()
    for ln in lines:
        if ln["side"] == "compile_max_autotune":
            ln["notes"] = {"forward_routed_grouped_mm_mode": "max-autotune-no-cudagraphs",
                           "forward_routed_grouped_mm_rejected": {
                               "max-autotune": "RuntimeError: Cannot copy between CPU and CUDA tensors during "
                                               "CUDA graph capture unless the CPU tensor is pinned"}}
    assert B.validate(_doc("bench_v2_s8.py", lines)) == []


def test_a_failed_side_or_a_failed_check_stays_provisional():
    lines = _s8()
    lines[5] = _line("S8", *S8_TS, "torch", "compile_max_autotune", ms=None, rounds=None, raw=None,
                     error="RuntimeError: no mode runs")
    assert any("an arm recorded an error" in w for w in B.validate(_doc("bench_v2_s8.py", lines)))
    lines = _s8()
    lines[6]["check"] = {"error": "JaxRuntimeError('RESOURCE_EXHAUSTED: Out of memory')"}
    assert any("an arm recorded an error" in w for w in B.validate(_doc("bench_v2_s8.py", lines)))


def test_tf32_sides_must_be_labelled_and_on():
    sides = S8_SIDES + [("truestar", "ts_kernel_tf32"), ("torch", "hf_eager_tf32")]
    row = ("ts", "qwen3 T2048 float32 train")
    lines = _s8(sides, row=row)
    for ln in lines[-2:]:
        ln["preflight"]["flags"] = dict(ON)
        ln["tf32"] = True
    assert B.validate(_doc("bench_v2_s8.py", lines)) == []
    lines[-1].pop("tf32")
    assert any("not labelled tf32" in w for w in B.validate(_doc("bench_v2_s8.py", lines)))


# S5 ts rows ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("row", [S5_TS, ("ts", "B/S5_gemm_fp32_900.json mlp 4096x4096x1024 float32 nk"),
                                 ("ts", "C/S5_gemm_half_900.json decode 1x11008x4096 float16 nk")])
def test_a_complete_s5_ts_row_is_quotable(row):
    assert B.validate(_doc("bench_v2_s5.py", _s5(row=row))) == []


@pytest.mark.parametrize("drop,needle", [(("torch", "cublas"), "cublas"),
                                         (("torch", "compile_max_autotune"), "compile_max_autotune"),
                                         (("truestar", "lumen"), "measured")])
def test_an_s5_ts_row_missing_a_side_names_it(drop, needle):
    why = B.validate(_doc("bench_v2_s5.py", _s5([s for s in S5_SIDES if s != drop])))
    assert any("required side" in w and needle in w for w in why), why


def test_an_s5_tf32_row_runs_torch_with_tf32_on_and_says_so():
    row = ("ts", "C/S5_gemm_tf32_1200.json square 1024x1024x1024 float32 kn")
    lines = _s5(row=row)
    for ln in lines:
        if ln["framework"] != "jax":
            ln["preflight"]["flags"] = dict(ON)
            ln["tf32"] = True
    assert B.validate(_doc("bench_v2_s5.py", lines)) == []
    off = _s5(row=row)
    for ln in off:
        ln["tf32"] = True
    assert any("ran with TF32 off" in w for w in B.validate(_doc("bench_v2_s5.py", off)))


# helpers ----------------------------------------------------------------------------------------------

def test_s8_row_lists():
    ts = S8.ts_rows()
    assert len(ts) == 12 and len({r[4] for r in ts}) == 12     # 24 rows: forward and train each
    assert {r[3] for r in ts} == {"bfloat16", "float32"} and {r[2] for r in ts} == {512, 2048, 8192}
    assert [r[2] for r in S8.set_rows("pt")] == [4096, 16384, 4096, 16384]
    assert [r[2] for r in S8.set_rows("jx")] == [1024, 3072, 1024, 3072]
    rows = S8.all_rows({"ts", "pt", "jx"})
    assert len(rows) == 20 and [r[0] for r in rows] == ["ts"] * 12 + ["pt"] * 4 + ["jx"] * 4
    assert S8.all_rows({"jx"}) == S8.set_rows("jx")
    assert [r[4] for r in S8.selected(rows, "mixtral T512 ")] == ["mixtral T512 bfloat16", "mixtral T512 float32"]
    assert S8.selected(rows, "") == rows


def test_s8_inputs_are_fixed_and_shaped_as_transformers():
    S8._W.clear()
    wr, gu, dn = S8.np_weights("mixtral")
    assert wr.shape == (8, 1024) and gu.shape == (8, 2 * 3584, 1024) and dn.shape == (8, 1024, 3584)
    S8._W.clear()
    assert np.array_equal(S8.np_weights("mixtral")[0], wr)
    x, cot = S8.np_inputs(16, 1024)
    x2, cot2 = S8.np_inputs(16, 1024)
    assert x.shape == (16, 1024) and np.array_equal(x, x2) and np.array_equal(cot, cot2)
    assert not np.array_equal(S8.np_inputs(32, 1024)[0][:16], x)
    S8._W.clear()


def test_ref_f64_is_a_routed_moe():
    rng = np.random.default_rng(3)
    E, k, H, I, T = 4, 2, 8, 6, 5
    wr = rng.standard_normal((E, H))
    gu = rng.standard_normal((E, 2 * I, H))
    dn = rng.standard_normal((E, H, I))
    x = rng.standard_normal((T, H))
    out, idx = S8.ref_f64(x, wr, gu, dn, k, "mixtral")
    want = np.zeros((T, H))
    for t in range(T):
        lg = wr @ x[t]
        p = np.exp(lg - lg.max())
        p /= p.sum()
        top = np.argsort(-p, kind="stable")[:k]
        assert list(idx[t]) == list(top)
        w = p[top] / p[top].sum()
        for e, we in zip(top, w):
            h = gu[e] @ x[t]
            a = h[:I] / (1 + np.exp(-h[:I])) * h[I:]
            want[t] += we * (dn[e] @ a)
    assert np.allclose(out, want)
    forced = np.zeros_like(idx)
    forced[:, 1] = 1
    o2, _ = S8.ref_f64(x, wr, gu, dn, k, "mixtral", idx=forced)
    assert not np.allclose(o2, out)
    assert S8.row_err(out, want) < 1e-12 and S8.row_err(out + 1.0, want) > 0


def test_jax_memory_fraction_default_and_override(monkeypatch):
    for n in C.JAX_MEM_NAMES:
        monkeypatch.delenv(n, raising=False)
    assert S8.jax_env() == S8.JAX_MEM_FRACTION == C.JAX_MEM_FRACTION == "0.95"
    assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.95" and "XLA_CLIENT_MEM_FRACTION" not in os.environ
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
    assert S8.jax_env() == "0.5"


def test_every_framework_runs_each_long_s8_row_in_its_own_process():
    for fw in ("torch", "truestar", "jax"):
        cmds = S8.framework_commands("/p", "/x/bench_v2_s8.py", fw, {"pt", "jx"}, "o.jsonl")
        assert all(c[:4] == ["/p", "/x/bench_v2_s8.py", "--framework", fw] for c in cmds)
        assert cmds[0][-2:] == ["--span", "short"] and sum("--span" in c for c in cmds) == 1
        keys = [c[c.index("--row-key") + 1] for c in cmds if "--row-key" in c]
        assert keys == [r[4] for r in S8.set_rows("pt")]          # T 4096 and 16384, one process each
    ts = S8.framework_commands("/p", "s", "jax", {"ts"}, "o")
    assert [c[c.index("--row-key") + 1] for c in ts[1:]] == [r[4] for r in S8.ts_rows() if r[2] == 8192]
    only = S8.framework_commands("/p", "s", "torch", {"pt"}, "o", rows="T16384")
    assert len(only) == 2 and all("--span" not in c and c[c.index("--rows") + 1] == "T16384" for c in only)
    rows = S8.all_rows({"ts", "pt", "jx"})
    assert all(r[2] < S8.LONG_T for r in S8.selected(rows, "", "short"))
    assert [r[4] for r in S8.selected(rows, "", None, "moe_pt qwen3 T4096 bfloat16")] == ["moe_pt qwen3 T4096 bfloat16"]


def test_the_scripts_import_without_torch_for_the_jax_child():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import bench_v2_s8, bench_v2_s5; "
            "print('torch' in sys.modules, 'jax' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code, SCRIPTS], capture_output=True, text=True, check=True)
    assert r.stdout.split() == ["False", "False"]


@pytest.mark.parametrize("script", ["bench_v2_s8.py", "bench_v2_s5.py"])
def test_gate_entries_and_source(script):
    assert script in B.GATE and script in B.SIDES and B.GATE[script]["stamp"] == "wrapper"
    with open(os.path.join(SCRIPTS, script), encoding="utf-8") as f:
        src = f.read()
    assert "C.orchestrate(" in src and "/home/ubuntu" not in src
    for c in B.REQUIRED[B.GATE[script]["kind"]]:
        assert B.GATE[script]["covers"][c] in src
    assert B.GATE["bench_v2_s8.py"]["kind"] == "moe" and B.GATE["bench_v2_s8.py"]["group"] == "S8"


def test_s8_reuses_the_v1_moe_script_and_s5_the_lumen_script():
    with open(os.path.join(SCRIPTS, "bench_v2_s8.py"), encoding="utf-8") as f:
        s8 = f.read()
    with open(os.path.join(SCRIPTS, "bench_v2_s5.py"), encoding="utf-8") as f:
        s5 = f.read()
    for name in ("import moe_routed_bench as MB", "MB.build_block", "MB.ts_programs", "MB.patch_routed",
                 "MB.compiled_side"):
        assert name in s8
    for name in ("import bench_lumen_gemm as BLG", "BLG.lumen_tune(", "BLG.lumen_tune32("):
        assert name in s5


def test_s5_ts_rows_are_the_official_42():
    rows = S5.ts_rows()
    assert len(rows) == 42 and len({r[0] for r in rows}) == 42
    assert sum(r[1] == "tf32" for r in rows) == 12 and sum(r[1] == "fp32" for r in rows) == 12


# torch pieces on the CPU ------------------------------------------------------------------------------

@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_rows_agree_counts_tokens_off(torch):
    want = torch.ones(10, 4)
    got = want.clone()
    got[0] += 1.0
    err, off = S8.rows_agree(got, want)
    assert err == 0.0 and off == pytest.approx(0.1)
    got = want + 1e-3
    err, off = S8.rows_agree(got, want)
    assert err == pytest.approx(1e-3, rel=1e-3) and off == 0.0


def test_hf_train_returns_dx_and_every_parameter_gradient(torch):
    m = torch.nn.Linear(3, 2)
    x3, cot3 = torch.randn(1, 4, 3), torch.randn(1, 4, 2)
    g = S8.hf_train(m, x3, cot3)()
    assert len(g) == 3 and g[0].shape == x3.shape and g[1].shape == m.weight.shape


def test_segments_sets_the_method_for_one_call_only(monkeypatch):
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    seen = []
    S8.segments(lambda: seen.append(os.environ.get("TRUESTAR_MOE_METHOD")))()
    assert seen == ["segments"] and "TRUESTAR_MOE_METHOD" not in os.environ


class _FakeMB:
    @staticmethod
    def first(o):
        return o[0] if isinstance(o, (tuple, list)) else o

    @staticmethod
    def warm(call):
        call()


def test_run_side_checks_labels_tf32_and_turns_it_off(torch, monkeypatch, tmp_path):
    monkeypatch.setattr(C, "ROUNDS", 5)
    monkeypatch.setattr(C, "REPS", 2)
    monkeypatch.setattr(C, "WARMUP", 1)
    monkeypatch.setattr(C, "MIN_REP_MS", 0.0)
    out = C.Out(str(tmp_path / "x.jsonl"), "S8", "torch")
    monkeypatch.setattr(out, "v", lambda: {"framework": "torch"})
    want = torch.ones(1, 4, 3)
    flags_at_build = []

    def build():
        flags_at_build.append(torch.backends.cuda.matmul.allow_tf32)
        return lambda: [torch.ones(1, 4, 3)]
    notes = {"forward_routed_grouped_mm_mode": "max-autotune-no-cudagraphs", "train_x": 1}
    torch.backends.cuda.matmul.allow_tf32 = False
    S8.run_side(torch, _FakeMB, out, "ts", "mixtral T512 float32 forward", "forward", "hf_eager_tf32",
                S8.tf32_build(torch, build), want, [want], "torch", notes)
    rec = __import__("json").loads((tmp_path / "x.jsonl").read_text().splitlines()[-1])
    assert flags_at_build == [True] and torch.backends.cuda.matmul.allow_tf32 is False
    assert rec["tf32"] is True and rec["check"]["tokens_off"] == 0.0 and len(rec["raw"]) == 5
    assert rec["notes"] == {"forward_routed_grouped_mm_mode": "max-autotune-no-cudagraphs"}
    S8.run_side(torch, _FakeMB, out, "ts", "mixtral T512 float32 forward", "forward", "hf_eager",
                lambda: (_ for _ in ()).throw(RuntimeError("boom")), want, [want], "torch", {})
    rec = __import__("json").loads((tmp_path / "x.jsonl").read_text().splitlines()[-1])
    assert rec["error"].startswith("RuntimeError: boom") and "tf32" not in rec


def test_time_sides_times_plain_and_compiled_sides(torch, monkeypatch):
    runs = []

    class _Out:
        def run(self, set_, row, cls, side, build, sync, **extra):
            runs.append((side, build(), extra))
    monkeypatch.setattr(torch, "compile", lambda fn, mode=None, dynamic=None: fn)
    a = torch.ones(2, 2)
    sides = {"cublas": (lambda: a @ a, "torch.matmul"), "compile_max_autotune": ("compile", torch.matmul)}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    S5.time_sides(torch, _Out(), "ts", "row", sides, lambda o: 0.0, (a, a), tf32=True)
    assert [r[0] for r in runs] == ["cublas", "compile_max_autotune"]
    assert all(r[2]["tf32"] is True and r[2]["check"]["rel_fro_f64_first_rows"] == 0.0 for r in runs)
    assert torch.equal(runs[1][1](), a @ a)
