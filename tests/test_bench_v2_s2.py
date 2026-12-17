"""Scoring v2 group S2 inside the gate (scripts/bench_v2_s2_train.py, bench_v2_s2_infer.py,
bench_v2_s2_conv.py): a complete gate pass of every script is QUOTABLE, a row without a required
PyTorch baseline class or without its Truestar side is named, and the tf32 conv rows are labelled so
their TF32 flag records are judged as TF32 rows. Plus the shared tables and the prep helpers. CPU only.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_run as R  # noqa: E402
import bench_v2_s2s7a8_common as K  # noqa: E402
import bench_v2_s2s7a8_prep as P  # noqa: E402

OFF = {"matmul.allow_tf32": False, "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}
ON = {"matmul.allow_tf32": True, "cudnn.allow_tf32": True, "float32_matmul_precision": "highest"}


def env(script, **over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S", "flags": dict(OFF),
         "script": script, "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.15.0", "triton": "3.9.0",
         "driver": "620.70", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0},
         "truestar_switches": {B.NONCE_ENV: "n1"}}
    e.update(over)
    return e


def preflight(flags):
    """What gate_case records: a torch child's flags; the JAX child has no torch (flags None)."""
    return {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": [], "case": "v2 side", "flags": flags}


def line(group, set_, row, fw, side, flags=OFF, rounds=(1.0, 1.1, 1.0, 1.05, 1.02), **over):
    r = {"group": group, "set": set_, "row": row, "class": "default", "framework": fw, "side": side,
         "unit": "ms", "ms": 1.0, "rounds": list(rounds), "raw": list(rounds), "inner": 10, "reps": 5,
         "preflight": preflight(None if fw == "jax" else dict(flags)), "versions": {"framework": fw}}
    r.update(over)
    return r


def doc(script, lines):
    """A bench_run.py result of a gate pass: the rows tagged with bench_run's compact gate_env."""
    e = env(script)
    for ln in lines:
        ln["gate_env"] = R.compact_env(e)
    harness = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": []}
    return {"rows": lines, "benchspec": {"script": script, "env_start": e, "env_end": e, "preflight": harness,
                                         "exit_status": 0, "run_nonce": "n1", "result_written_this_run": True,
                                         "end_check": dict(harness)}}


# one complete row per script: (group, set, row, [(framework, side)], extra fields of every line)
ROWS = {
    "bench_v2_s2_train.py": [
        ("ts", K.TRAIN_TS, [("truestar", "truestar"), ("truestar", "graph"), ("torch", "eager"),
                            ("torch", "eager_graph"), ("torch", "compile"), ("torch", "autotune"), ("jax", "jit_donate")]),
        ("pt", "S2_pt resnet50 train bf16 B32 224",
         [("truestar", "truestar"), ("truestar", "truestar_graph"), ("torch", "eager_cl"), ("torch", "eager_graph_cl"),
          ("torch", "compile_default_cl"), ("torch", "compile_max_autotune_cl"), ("jax", "jit_donate")]),
    ],
    "bench_v2_s2_infer.py": [
        ("ts", "S2_gapinfer mlp infer_fp32", [("truestar", "truestar"), ("truestar", "truestar_graph"), ("torch", "eager"),
                                              ("torch", "eager_graph"), ("torch", "compile_maxat"), ("jax", "jit")]),
        ("jx", "S2_jx convnext_tiny infer bf16 B64 224",
         [("truestar", "truestar"), ("truestar", "truestar_graph"), ("torch", "eager_cl"), ("torch", "eager_graph_cl"),
          ("torch", "compile_default_cl"), ("torch", "compile_max_autotune_cl"),
          ("torch", "compile_max_autotune_no_cudagraphs_cl"), ("jax", "jit")]),
    ],
    "bench_v2_s2_conv.py": [
        ("ts", "conv fp32 wgrad l1_3x3", [("truestar", "truestar"), ("torch", "cudnn"), ("torch", "cudnn_bench"),
                                          ("torch", "cudnn_det"), ("jax", "jit_nhwc"), ("jax", "jit_nchw")]),
    ],
}
SCRIPTS_S2 = tuple(ROWS)
# per script and row: the side whose removal must name the class
DROPS = [
    ("bench_v2_s2_train.py", 0, ("torch", "eager"), "eager"),
    ("bench_v2_s2_train.py", 0, ("torch", "eager_graph"), "eager_cuda_graph"),
    ("bench_v2_s2_train.py", 0, ("torch", "compile"), "compile_default"),
    ("bench_v2_s2_train.py", 0, ("torch", "autotune"), "compile_max_autotune"),
    ("bench_v2_s2_train.py", 1, ("torch", "eager_cl"), "eager"),
    ("bench_v2_s2_train.py", 1, ("torch", "eager_graph_cl"), "eager_cuda_graph"),
    ("bench_v2_s2_train.py", 1, ("torch", "compile_default_cl"), "compile_default"),
    ("bench_v2_s2_train.py", 1, ("torch", "compile_max_autotune_cl"), "compile_max_autotune"),
    ("bench_v2_s2_infer.py", 0, ("torch", "eager"), "eager"),
    ("bench_v2_s2_infer.py", 0, ("torch", "eager_graph"), "eager_cuda_graph"),
    ("bench_v2_s2_infer.py", 0, ("torch", "compile_maxat"), "compile_max_autotune"),
    ("bench_v2_s2_infer.py", 1, ("torch", "eager_cl"), "eager"),
    ("bench_v2_s2_infer.py", 1, ("torch", "eager_graph_cl"), "eager_cuda_graph"),
    ("bench_v2_s2_infer.py", 1, ("torch", "compile_max_autotune_cl"), "compile_max_autotune"),
]


def lines_of(script, i=None, drop=None, **over):
    out = []
    for k, (set_, row, sides) in enumerate(ROWS[script]):
        if i is not None and k != i:
            continue
        out += [line("S2", set_, row, fw, side, **over) for fw, side in sides if (fw, side) != drop]
    return out


@pytest.mark.parametrize("script", SCRIPTS_S2)
def test_a_complete_gate_pass_is_quotable(script):
    assert B.validate(doc(script, lines_of(script))) == []


@pytest.mark.parametrize("script,i,drop,needle", DROPS)
def test_a_row_without_a_required_torch_class_names_it(script, i, drop, needle):
    why = B.validate(doc(script, lines_of(script, i, drop)))
    assert any("required side" in w and needle in w for w in why), why


@pytest.mark.parametrize("script", SCRIPTS_S2)
def test_a_row_without_its_truestar_sides_names_measured(script):
    ls = [ln for ln in lines_of(script, 0) if ln["framework"] != "truestar"]
    why = B.validate(doc(script, ls))
    assert any("required side" in w and "measured" in w for w in why), why


def test_a_conv_row_without_cudnn_names_it():
    ls = [ln for ln in lines_of("bench_v2_s2_conv.py") if not ln["side"].startswith("cudnn")]
    why = B.validate(doc("bench_v2_s2_conv.py", ls))
    assert any("required side" in w and "cudnn" in w for w in why), why


def test_tf32_conv_rows_are_labelled_by_their_mode():
    """A tf32 row runs with TF32 on in the torch and Truestar children (bench_conv_bwd.flags) and every
    line carries mode "tf32": quotable. The same records without the label are named."""
    row = "conv tf32 dgrad l2_3x3"
    sides = ROWS["bench_v2_s2_conv.py"][0][2]
    labelled = [line("S2", "ts", row, fw, side, flags=ON, mode="tf32") for fw, side in sides]
    assert B.validate(doc("bench_v2_s2_conv.py", labelled)) == []
    plain = [line("S2", "ts", row, fw, side, flags=ON) for fw, side in sides]
    why = B.validate(doc("bench_v2_s2_conv.py", plain))
    assert any("TF32 was on" in w for w in why), why
    fp32 = [line("S2", "ts", "conv fp32 dgrad l2_3x3", fw, side, mode="fp32") for fw, side in sides]
    assert B.validate(doc("bench_v2_s2_conv.py", fp32)) == []


def test_an_error_side_stays_provisional():
    ls = lines_of("bench_v2_s2_train.py", 1)
    ls[0] = line("S2", "pt", ls[0]["row"], "truestar", "truestar", rounds=(), error="IRError: x")
    ls[0]["raw"] = ls[0]["rounds"] = None
    why = B.validate(doc("bench_v2_s2_train.py", ls))
    assert any("an arm recorded an error" in w for w in why), why


# ----------------------------------------------------------------------------- tables and helpers

def _source(name):
    with open(os.path.join(SCRIPTS, name), encoding="utf-8") as f:
        return f.read()


def test_conv_layers_are_bench_conv_bwd_layers_and_make_63_rows():
    tree = ast.parse(_source("bench_conv_bwd.py"))
    layers = next(ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LAYERS" for t in n.targets))
    assert [tuple(x) for x in layers] == [tuple(x) for x in K.LAYERS]
    rows = K.conv_rows()
    assert len(rows) == 63 and len({r[0] for r in rows}) == 63
    assert not any(r[2] == "dgrad" and r[3][0].startswith("stem") for r in rows)


def test_rows_selection_and_default_sets():
    assert K.want("", "anything") and K.want("mlp,resnet50", "S2_pt resnet50 train bf16 B32 224")
    assert not K.want("convnext", "S2_pt resnet50 train bf16 B32 224")
    assert K.with_all_sets(["--out", "x"]) == ["--out", "x", "--sets", "ts,pt,jx"]
    assert K.with_all_sets(["--out", "x", "--sets", "pt"]) == ["--out", "x", "--sets", "pt"]
    assert [r[1] for r in K.model_rows("train", ["jx"], "")] == ["S2_jx resnet50 train bf16 B64 224"]
    assert len(K.model_rows("infer", ["pt", "jx"], "")) == 3


@pytest.mark.parametrize("script", SCRIPTS_S2 + ("bench_v2_s7.py", "bench_v2_a8.py"))
def test_scripts_are_gate_scripts_that_orchestrate_every_set(script):
    assert script in B.GATE and script in B.SIDES
    src = _source(script)
    assert "C.orchestrate(" in src and "K.with_all_sets(" in src and "/home/ubuntu" not in src
    for cls in B.REQUIRED[B.GATE[script]["kind"]]:
        assert B.SIDES[script].get(cls), (script, cls)


def test_the_jax_children_import_no_torch():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import bench_v2_s2_train, bench_v2_s2_infer, "
            "bench_v2_s2_conv, bench_v2_s7, bench_v2_a8; assert 'torch' not in sys.modules, 'torch imported'")
    r = subprocess.run([sys.executable, "-c", code, SCRIPTS], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_prep_ensure_writes_only_missing_groups(tmp_path):
    made = []

    def maker(group):
        def make(work):
            made.append(group)
            for n in P.FILES[group]:
                np.savez(os.path.join(work, n + ".npz"), a=np.zeros(1))
        return make
    makers = {g: maker(g) for g in P.FILES}
    assert P.ensure(["gap", "s2ts"], str(tmp_path), makers) == ["gap", "s2ts"]
    assert P.ensure(["gap", "s2ts", "pt"], str(tmp_path), makers) == ["pt"]
    os.remove(P.path_of("s2_resnet50_b64", str(tmp_path)))
    assert P.missing(["pt", "gap"], str(tmp_path)) == ["pt"]
    assert made == ["gap", "s2ts", "pt"]


def test_prep_load_names_the_command_when_a_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="bench_v2_s2s7a8_prep.py --prep"):
        P.load("s2_convnext_b32", str(tmp_path))


def test_prep_work_dir_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(P.WORK_ENV, str(tmp_path))
    assert P.work_dir() == str(tmp_path)
    assert P.work_dir("/x") == "/x"
