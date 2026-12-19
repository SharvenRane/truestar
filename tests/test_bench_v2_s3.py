"""S3 attention through the v2 gate (scripts/bench_v2_s3.py): every row carries Truestar, the three
PyTorch baselines REQUIRED["attention"] names and JAX in one bench_run.py result.

The 0.5 data lacked deterministic_baseline and flex_attention_autotuned on the 20 sdpa rows and
sdpa_best_available and deterministic_baseline on the 4 mask rows, and its ts rows had JAX sides only.
These tests pin that a complete gate pass of each row type is QUOTABLE, that dropping any required
side names it, that a side which cannot exist (cuDNN for float32, the Hopper only Pallas kernel) is a
reason and not an arm error, and the helpers (JAX phases, the per label record, the checks). CPU only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_v2_common as C  # noqa: E402
import bench_v2_s3 as S3  # noqa: E402

SCRIPT = "bench_v2_s3.py"
PREFLIGHT = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": [], "case": "v2 side",
             "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}}
# (set, row, class): the sides of one complete row of each type
ROWS = {
    "ts": ("ts", "bfloat16 B4 S4096 H16 D64 causal", "deterministic",
           [("truestar", "truestar_step"), ("truestar", "truestar"), ("torch", "sdpa_best"), ("torch", "sdpa_det"),
            ("torch", "flex"), ("jax", "jit_cudnn"), ("jax", "jit_xla")]),
    "pt": ("pt", "pt sdpa bfloat16 B4 S4096 H16 D64 causal", "default",
           [("truestar", "truestar_step"), ("torch", "sdpa_best"), ("torch", "sdpa_det"), ("torch", "flex"),
            ("torch", "sdpa_flash"), ("jax", "jit_cudnn")]),
    "jx": ("jx", "jx dpa bfloat16 B2 S8192 H8 D128 causal", "default",
           [("truestar", "truestar"), ("torch", "sdpa_best"), ("torch", "sdpa_det"), ("torch", "flex"),
            ("jax", "jit_cudnn"), ("jax", "jit_xla")]),
    "mask": ("pt", "pt flex doc bfloat16 B2 S8192 H8 D128", "default",
             [("truestar", "truestar_step_mask"), ("torch", "sdpa_best_mask"), ("torch", "sdpa_det_mask"),
              ("torch", "flex_max_autotune_no_cudagraphs"), ("torch", "flex_default"), ("jax", "jit_cudnn_mask")]),
}
REQUIRED_OF = {"truestar": "measured", "sdpa_best": "sdpa_best_available", "sdpa_best_mask": "sdpa_best_available",
               "sdpa_det": "deterministic_baseline", "sdpa_det_mask": "deterministic_baseline",
               "flex": "flex_attention_autotuned", "flex_max_autotune_no_cudagraphs": "flex_attention_autotuned"}


def _env(**over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S",
         "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": SCRIPT,
         "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.15.0", "triton": "3.9.0",
         "driver": "620.70", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0},
         "truestar_switches": {B.NONCE_ENV: "n1"}}
    e.update(over)
    return e


def _line(set_, row, cls, fw, side, rounds=(1.0, 1.1, 1.0, 1.05, 1.02), **over):
    r = {"group": "S3", "set": set_, "row": row, "class": cls, "framework": fw, "side": side, "unit": "ms",
         "ms": 1.0, "rounds": rounds and list(rounds), "raw": rounds and list(rounds), "inner": 10, "reps": 5,
         "preflight": dict(PREFLIGHT), "versions": {"framework": fw}}
    r.update(over)
    return r


def _lines(kind, drop=None):
    s, row, cls, sides = ROWS[kind]
    return [_line(s, row, cls, fw, side) for fw, side in sides if (fw, side) != drop]


def _doc(lines):
    env = _env()
    for ln in lines:
        ln["gate_env"] = env
    harness = {k: v for k, v in PREFLIGHT.items() if k != "case"}
    return {"rows": lines, "benchspec": {"script": SCRIPT, "env_start": env, "env_end": env, "preflight": harness,
                                         "exit_status": 0, "run_nonce": "n1", "result_written_this_run": True,
                                         "end_check": {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": []}}}


def test_s3_is_an_attention_gate_script_with_sides():
    assert B.GATE[SCRIPT]["kind"] == "attention" and B.GATE[SCRIPT]["stamp"] == "wrapper"
    sp = B.SIDES[SCRIPT]
    assert all(sp.get(c) for c in B.REQUIRED["attention"]) and sp["row_side"] == ("framework", "side")
    with open(os.path.join(SCRIPTS, SCRIPT), encoding="utf-8") as f:
        src = f.read()
    assert "C.orchestrate(" in src and "/home/ubuntu" not in src
    assert all(how in src for how in B.GATE[SCRIPT]["covers"].values())


def test_every_row_type_complete_is_quotable():
    lines = [ln for k in ROWS for ln in _lines(k)]
    assert B.validate(_doc(lines)) == []


@pytest.mark.parametrize("kind,drop", [(k, s) for k in ROWS for s in ROWS[k][3]
                                       if s[0] == "torch" and s[1] in REQUIRED_OF])
def test_a_row_without_a_required_torch_side_names_it(kind, drop):
    why = B.validate(_doc(_lines(kind, drop)))
    assert any("required side" in w and REQUIRED_OF[drop[1]] in w for w in why), why


@pytest.mark.parametrize("kind", list(ROWS))
def test_a_row_without_truestar_names_the_measured_side(kind):
    lines = [ln for ln in _lines(kind) if ln["framework"] != "truestar"]
    why = B.validate(_doc(lines))
    assert any("required side" in w and "measured" in w for w in why), why


def test_the_0_5_shape_of_a_ts_row_jax_only_stays_provisional():
    s, row, cls, _ = ROWS["ts"]
    why = B.validate(_doc([_line(s, row, cls, "jax", "jit_cudnn"), _line(s, row, cls, "jax", "jit_xla")]))
    assert any("measured" in w and "deterministic_baseline" in w for w in why), why


def test_the_0_5_pt_row_without_det_and_flex_stays_provisional():
    lines = [ln for ln in _lines("pt") if ln["side"] not in ("sdpa_det", "flex")]
    why = B.validate(_doc(lines))
    assert any("deterministic_baseline" in w and "flex_attention_autotuned" in w for w in why), why


def test_a_side_that_cannot_exist_is_a_reason_not_an_arm_error():
    s, row, cls, _ = ROWS["ts"]
    fp32 = "float32 B4 S4096 H16 D64 causal"
    lines = [ln for k in ("ts", "jx") for ln in _lines(k)]
    lines += [dict(ln, row=fp32) for ln in _lines("ts") if ln["side"] != "jit_cudnn"]
    lines.append(_line(s, fp32, cls, "jax", "jit_cudnn", ms=None, rounds=None, raw=None, preflight=None,
                       not_available=S3.cudnn_reason("float32"), notes=S3.cudnn_reason("float32")))
    jx = ROWS["jx"]
    lines.append(_line(jx[0], jx[1], jx[2], "jax", "pallas_flash", ms=None, rounds=None, raw=None, preflight=None,
                       not_available=S3.pallas_reason("bfloat16", "8.9")))
    for ln in lines:
        if ln.get("preflight") is None:
            ln.pop("preflight")
    assert B.validate(_doc(lines)) == []


def test_a_jax_out_of_memory_stays_an_error():
    s, row, cls, _ = ROWS["ts"]
    lines = _lines("ts")
    lines[-1] = _line(s, row, cls, "jax", "jit_xla", ms=None, rounds=None, raw=None,
                      error="JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 48.00GiB",
                      device_memory={"bytes_limit": 48 << 30})
    assert any(w.startswith("an arm recorded an error") for w in B.validate(_doc(lines)))


# helpers ------------------------------------------------------------------------------------------

def test_the_row_sets_match_the_0_5_rows():
    ts = [S3.label(*x) for x in S3.ts_shapes()]
    pt = [S3.label(*x) for x in S3.pt_shapes()]
    flex = [S3.flex_label(k, *f) for f in S3.FLEX_SHAPES for k in ("swa", "doc")]
    assert len(ts) == len(set(ts)) == 50 and len(pt) == 10 and len(flex) == 4
    assert sum(r.startswith("float32") for r in ts) == 10
    assert "bfloat16 B1 S16384 H16 D64 full" in ts and "bfloat16 B2 S8192 H8 D128 causal" in pt
    assert flex == ["pt flex swa bfloat16 B4 S4096 H16 D64", "pt flex doc bfloat16 B4 S4096 H16 D64",
                    "pt flex swa bfloat16 B2 S8192 H8 D128", "pt flex doc bfloat16 B2 S8192 H8 D128"]


def test_the_sides_each_framework_times():
    assert set(S3.TS_TORCH) == {"sdpa_best", "sdpa_det", "flex"}
    assert set(S3.TS_TORCH) <= set(S3.PT_TORCH) and S3.TRUESTAR == ("truestar_step", "truestar")
    assert {"sdpa_best_mask", "sdpa_det_mask"} <= set(S3.MASK_SDPA)


def test_cudnn_and_pallas_reasons():
    assert S3.cudnn_reason("float32").startswith("not attempted") and "float32" in S3.cudnn_reason("float32")
    assert S3.cudnn_reason("bfloat16") is None and S3.cudnn_reason("float16") is None
    r = S3.pallas_reason("bfloat16", "8.9")
    assert r.startswith("not attempted") and "float16 shared memory" in r and "bfloat16" in r
    r = S3.pallas_reason("float16", "8.9")
    assert "wgmma" in r and "8.9" in r
    assert S3.pallas_reason("float16", "9.0") is None


def test_masks_and_the_float64_check():
    import numpy as np
    m = S3.mask_np("swa", 2048)
    assert m[2047, 2047 - 1023] and not m[2047, 2047 - 1024] and not m[0, 1]
    d = S3.mask_np("doc", 1024)
    lens = S3.doc_lengths(1024)
    assert sum(lens) == 1024 and d[lens[0], lens[0]] and not d[lens[0], lens[0] - 1]
    q, k, v, do = S3.inputs_np(1, 64, 1, 8, 3)
    o, dq = S3.ref_check(q, k, v, do, "causal", rows=16)
    qq, kk, vv, dd = (x[0, :, 0].astype(np.float64) for x in (q, k, v, do))
    s = qq @ kk.T * 8 ** -0.5
    s = np.where(np.tril(np.ones((64, 64), bool)), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    assert np.allclose(o, (p @ vv)[-16:])
    dp = dd @ vv.T
    assert np.allclose(dq, ((p * (dp - (dp * p).sum(-1, keepdims=True))) @ kk * 8 ** -0.5)[-16:])
    assert S3.rel(o, o) == 0.0


def test_jax_phases_run_the_deterministic_ts_sides_first():
    cmds = S3.jax_phase_commands("/vj/python", "/x/bench_v2_s3.py", ["ts", "pt", "jx"], "o.jsonl", rows="S4096")
    assert [c[c.index("--det") + 1] for c in cmds] == ["1", "0"]
    assert [c[c.index("--sets") + 1] for c in cmds] == ["ts", "ts,pt,jx"]
    assert all(c[0] == "/vj/python" and c[c.index("--framework") + 1] == "jax" and c[-2:] == ["--rows", "S4096"]
               for c in cmds)
    one = S3.jax_phase_commands("p", "s", ["pt", "jx"], "o")
    assert len(one) == 1 and one[0][one[0].index("--det") + 1] == "0"


PT_LONG = ["ptjx bfloat16 B2 S8192 H16 D64 causal", "ptjx bfloat16 B1 S16384 H16 D64 causal",
           "ptjx bfloat16 B2 S8192 H8 D128 causal", "ptjx bfloat16 B1 S16384 H8 D128 causal",
           "pt flex swa bfloat16 B2 S8192 H8 D128", "pt flex doc bfloat16 B2 S8192 H8 D128"]


def test_every_framework_runs_each_long_row_in_its_own_process():
    for fw in ("torch", "truestar", "jax"):
        cmds = S3.framework_commands("/p", "/x/bench_v2_s3.py", fw, ["pt", "jx"], "o.jsonl")
        assert all(c[:4] == ["/p", "/x/bench_v2_s3.py", "--framework", fw] for c in cmds)
        assert cmds[0][-2:] == ["--span", "short"] and sum("--span" in c for c in cmds) == 1
        assert [c[c.index("--row-key") + 1] for c in cmds[1:]] == PT_LONG
    cmds = S3.framework_commands("/p", "s", "jax", ["ts", "pt", "jx"], "o")
    det = [c[c.index("--det") + 1] for c in cmds]
    ts_long = ["ts " + S3.label(*s) for s in S3.ts_shapes() if s[2] >= S3.LONG_S]
    assert len(ts_long) == 20 and det == ["1"] * 21 + ["0"] * 27
    assert [c[c.index("--row-key") + 1] for c in cmds if "--row-key" in c] == ts_long + ts_long + PT_LONG
    assert len(S3.framework_commands("/p", "s", "jax", ["ts", "pt"], "o", det=0)) == 27
    only = S3.framework_commands("/p", "s", "torch", ["pt", "jx"], "o", rows="S16384")
    assert [c[c.index("--row-key") + 1] for c in only] == [PT_LONG[1], PT_LONG[3]]


def test_a_row_process_takes_only_its_rows():
    import argparse
    short = argparse.Namespace(span="short", row_key=None)
    assert S3.wanted(short, "ts x", 4096) and not S3.wanted(short, "ts x", 8192)
    one = argparse.Namespace(span=None, row_key=PT_LONG[0])
    assert S3.wanted(one, PT_LONG[0], 8192) and not S3.wanted(one, PT_LONG[2], 8192)
    assert S3.wanted(argparse.Namespace(span="all", row_key=None), "ts x", 16384)
    assert S3.process_note(one) == C.LONG_ROW_NOTE and S3.process_note(short) == C.SHORT_ROWS_NOTE
    assert {k for k, _ in S3.row_plan(["ts", "pt", "jx"])} >= set(PT_LONG)


def test_the_jax_pool_is_0_95_under_one_name_unless_the_caller_set_it(monkeypatch):
    for n in C.JAX_ALLOCATOR_NAMES:
        monkeypatch.delenv(n, raising=False)
    assert C.jax_memory_env() == "0.95"
    assert C.jax_memory_flags() == {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.95"}   # never both: jax 0.12.1 drops to CPU
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION")
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "0.6")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    assert C.jax_memory_env() == "0.6" and "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ
    assert C.jax_memory_flags() == {"XLA_CLIENT_MEM_FRACTION": "0.6", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}


def test_a_jax_child_off_the_gpu_writes_no_row():
    import types
    on = lambda p: types.SimpleNamespace(devices=lambda: [types.SimpleNamespace(platform=p)])  # noqa: E731
    assert C.jax_on_gpu(on("gpu")).platform == "gpu"
    with pytest.raises(SystemExit, match="not the GPU"):
        C.jax_on_gpu(on("cpu"))


def test_row_processes_pass_a_refusal_up(monkeypatch):
    monkeypatch.delenv(B.GATE_ENV, raising=False)
    seen = []
    assert C.run_row_processes([["p", "s", "a"], ["p", "s", "b"]], run=lambda c: seen.append(c) or 0) == 0
    assert len(seen) == 2 and C.run_row_processes([["p", "s"], ["p", "s"]], run=lambda c: 3) == 3
    monkeypatch.setenv(B.GATE_ENV, "1")
    monkeypatch.setenv(B.GATE_PIDS_ENV, str(os.getpid()))
    with pytest.raises(B.GpuBusy):
        C.run_row_processes([["p", "s"]], run=lambda c: B.REFUSE_EXIT)


def test_jax_phases_pass_a_refusal_up(monkeypatch):
    import argparse
    a = argparse.Namespace(sets=["ts", "pt"], out="o.jsonl", rows="S4096")   # no long row: one process a phase
    seen = []
    monkeypatch.delenv(B.GATE_ENV, raising=False)
    assert S3.run_jax_phases(a, run=lambda cmd: seen.append(cmd) or 0) == 0 and len(seen) == 2
    assert S3.run_jax_phases(a, run=lambda cmd: 1) == 1
    monkeypatch.setenv(B.GATE_ENV, "1")
    monkeypatch.setenv(B.GATE_PIDS_ENV, str(os.getpid()))
    with pytest.raises(B.GpuBusy):
        S3.run_jax_phases(a, run=lambda cmd: B.REFUSE_EXIT)


def test_one_measurement_under_two_rows_keeps_the_preflight_on_both(tmp_path, monkeypatch):
    out = C.Out(str(tmp_path / "x.jsonl"), "S3", "jax")
    monkeypatch.setattr(out, "v", lambda: {"framework": "jax"})
    monkeypatch.setitem(C._PENDING, "preflight", dict(PREFLIGHT))
    recs = S3.emit(out, [("pt", "pt sdpa r"), ("jx", "jx dpa r")], "default", "jit_cudnn", ms=1.0,
                   rounds=[1.0] * 5, inner=1)
    assert [r["set"] for r in recs] == ["pt", "jx"] and all(r["preflight"]["ok"] for r in recs)
    assert C._PENDING["preflight"] is None


def test_the_script_imports_neither_torch_nor_jax():
    """The JAX child runs in a venv without torch: importing the script must not need either."""
    code = ("import sys; sys.path.insert(0, %r); import bench_v2_s3; "
            "print('torch' in sys.modules, 'jax' in sys.modules)" % SCRIPTS)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert r.stdout.split() == ["False", "False"]


# the PyTorch side runner on CPU ---------------------------------------------------------------------

@pytest.fixture
def cpu_side(monkeypatch, tmp_path):
    import torch
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(B, "gate_case", lambda label, tf32=None: dict(PREFLIGHT))
    for k, v in (("ROUNDS", 5), ("REPS", 2), ("WARMUP", 1), ("MIN_REP_MS", 0.0)):
        monkeypatch.setattr(C, k, v)
    out = C.Out(str(tmp_path / "x.jsonl"), "S3", "torch")
    monkeypatch.setattr(out, "v", lambda: {"framework": "torch"})
    return out


def _attn_out():
    import torch
    q, k, v, do = (torch.from_numpy(x).transpose(1, 2).contiguous() for x in S3.inputs_np(1, 256, 2, 8, 5))
    p = torch.softmax(q @ k.transpose(-1, -2) * 8 ** -0.5, -1)
    o = p @ v
    npx = [x.transpose(1, 2).numpy() for x in (q, k, v, do)]
    return (o, o, o, o), S3.ref_check(*npx, "full")


def test_a_timed_torch_side_writes_raw_rounds_and_its_check(cpu_side):
    r, refs = _attn_out()
    recs = S3.run_torch_side(cpu_side, [("pt", "pt sdpa x"), ("jx", "jx dpa x")], "default", "sdpa_best",
                             lambda: ((lambda: r), {"backend": "MATH"}), refs, {"f": 1}, lambda n, e: {"error": "x"})
    for rec in recs:
        assert len(rec["raw"]) == 5 and rec["preflight"]["ok"] and rec["backend"] == "MATH"
        assert rec["check"]["o_rel_f64"] < 1e-5 and rec["check"]["bitwise_repeat"] is True
        assert "error" not in rec


def test_a_failed_torch_side_is_an_error_and_no_kernel_is_not_available(cpu_side):
    import bench_attention_fwdbwd as OB
    _, refs = _attn_out()

    def boom(msg):
        def build():
            raise RuntimeError(msg)
        return build
    rec = S3.run_torch_side(cpu_side, [("pt", "r")], "default", "sdpa_flash", boom("No available kernel. Aborting"),
                            refs, {}, OB.side_failure)[0]
    assert "error" not in rec and rec["not_available"].startswith("not available") and rec["notes"]
    rec = S3.run_torch_side(cpu_side, [("pt", "r")], "default", "sdpa_det", boom("CUDA error: x"), refs, {},
                            OB.side_failure)[0]
    assert rec["error"].startswith("RuntimeError") and rec["ms"] is None


def test_a_gate_refusal_inside_a_torch_side_is_not_a_row(cpu_side, monkeypatch):
    def refuse(label, tf32=None):
        raise B.GpuBusy("[benchgate] REFUSED (test)")
    monkeypatch.setattr(B, "gate_case", refuse)
    r, refs = _attn_out()
    with pytest.raises(B.GpuBusy):
        S3.run_torch_side(cpu_side, [("pt", "r")], "default", "sdpa_best", lambda: ((lambda: r), {}), refs, {},
                          lambda n, e: {"error": "x"})
    assert not open(cpu_side.path).read().strip()


def test_check_of_reads_batch_0_head_0_last_256_rows():
    import torch
    r, refs = _attn_out()
    got = S3.check_of(r, refs)
    assert set(got) == {"o_rel_f64", "dq_rel_f64"} and got["o_rel_f64"] < 1e-5
    bad = (torch.zeros_like(r[0]),) * 4
    assert S3.check_of(bad, refs)["o_rel_f64"] == pytest.approx(1.0)


def test_a_synthetic_file_round_trips_as_json():
    doc = _doc([ln for k in ROWS for ln in _lines(k)])
    assert B.validate(json.loads(json.dumps(doc))) == []
