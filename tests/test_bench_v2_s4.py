"""S4 ts rows through the v2 gate (scripts/bench_v2_s4.py): the 40 rows of bench_decode_gap.py now get
their Truestar and PyTorch sides in the v2 script (the cases and helpers of bench_decode_gap.py,
imported), next to the JAX side, so one bench_run.py result holds every side of a ts row. CPU only.
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_v2_common as C  # noqa: E402
import bench_v2_s4 as S4  # noqa: E402

SCRIPT = "bench_v2_s4.py"
PREFLIGHT = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": [], "case": "v2 side",
             "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}}
ATTN = [("truestar", "truestar"), ("truestar", "truestar_graph"), ("truestar", "truestar_det"),
        ("torch", "sdpa_flash"), ("torch", "sdpa_default"), ("torch", "eager_graph"), ("torch", "compile_maxat"),
        ("torch", "compile_ro"), ("jax", "jit_cudnn"), ("jax", "jit_xla"), ("jax", "jit_einsum")]
BLOCK = [("truestar", "truestar_graph"), ("truestar", "truestar_det"), ("torch", "eager_graph"),
         ("torch", "compile_maxat"), ("torch", "compile_ro"), ("jax", "jit_xla")]
REQ = {"eager_graph": "eager_cuda_graph", "compile_maxat": "compile_max_autotune", "compile_ro": "compile_reduce_overhead"}


def _env():
    return {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S",
            "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": SCRIPT,
            "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.15.0", "triton": "3.9.0",
            "driver": "620.70", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0},
            "truestar_switches": {B.NONCE_ENV: "n1"}}


def _line(row, fw, side):
    r = [1.0, 1.1, 1.0, 1.05, 1.02]
    return {"group": "S4", "set": "ts", "row": row, "class": "default", "framework": fw, "side": side, "unit": "ms",
            "ms": 1.0, "rounds": r, "raw": r, "inner": 10, "reps": 5, "preflight": dict(PREFLIGHT)}


def _doc(lines):
    env = _env()
    for ln in lines:
        ln["gate_env"] = env
    return {"rows": lines, "benchspec": {"script": SCRIPT, "env_start": env, "env_end": env,
                                         "preflight": {k: v for k, v in PREFLIGHT.items() if k != "case"},
                                         "exit_status": 0, "run_nonce": "n1", "result_written_this_run": True,
                                         "end_check": {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": []}}}


def _rows(drop=None):
    return ([_line("attn bfloat16 B8 N4096", fw, s) for fw, s in ATTN if (fw, s) != drop]
            + [_line("block float16 B1 N16384", fw, s) for fw, s in BLOCK if (fw, s) != drop])


def test_a_complete_ts_gate_pass_is_quotable():
    assert B.validate(_doc(_rows())) == []


@pytest.mark.parametrize("drop", [("torch", s) for s in REQ])
def test_a_ts_row_without_a_required_torch_side_names_it(drop):
    why = B.validate(_doc(_rows(drop)))
    assert any("required side" in w and REQ[drop[1]] in w for w in why), why


def test_a_ts_row_with_jax_only_is_provisional():
    """What the 0.5 ts rows were: JAX sides only."""
    why = B.validate(_doc([ln for ln in _rows() if ln["framework"] == "jax"]))
    assert any("measured" in w and "eager_cuda_graph" in w for w in why), why


def test_the_ts_set_now_runs_torch_and_truestar_sides():
    with open(os.path.join(SCRIPTS, SCRIPT), encoding="utf-8") as f:
        src = f.read()
    assert "nothing to run" not in src and "ts_torch(a, out, fw)" in src
    assert "import bench_decode_gap as DG" in src and "/home/ubuntu" not in src
    rows = list(S4.ts_rows())
    assert len(rows) == 40 and ("block", "float16", 8, 16384) in rows


def _old_attn(dt, B, N):
    """The JAX ts input code as it was before ts_attn_inputs (the refactor must not move a value)."""
    import numpy as np
    rng = np.random.default_rng(1234 + B * 7 + N)
    qn = rng.standard_normal((B, 1, S4.H, S4.HD), dtype=np.float32)
    kn = rng.standard_normal((B, N, S4.KV, S4.HD), dtype=np.float32)
    vn = rng.standard_normal((B, N, S4.KV, S4.HD), dtype=np.float32)
    return qn, kn, vn, S4.ref_attn(*(S4.round_to(t.astype(np.float64), dt) for t in (qn, kn, vn)))


def _old_block(dt, B, N):
    import numpy as np
    rng = np.random.default_rng(1234 + B * 7 + N)
    w = S4.block_weights(rng)
    w = {k: S4.round_to(v.astype(np.float64), dt) for k, v in w.items()}
    xn = rng.standard_normal((B, 1, S4.DIM))
    cos, sin = S4.rope_np([N - 1])
    kn = rng.standard_normal((B, N, S4.KV, S4.HD))
    vn = rng.standard_normal((B, N, S4.KV, S4.HD))
    xn, cos, sin, kn, vn = (S4.round_to(t, dt) for t in (xn, cos, sin, kn, vn))
    return w, xn, cos, sin, kn, vn, S4.ref_block(w, xn, cos, sin, N - 1, kn, vn)


def test_ts_inputs_are_the_values_the_jax_side_used():
    import numpy as np
    for a, b in zip(S4.ts_attn_inputs("float16", 1, 1024), _old_attn("float16", 1, 1024)):
        assert np.array_equal(a, b)
    new, old = S4.ts_block_inputs("bfloat16", 1, 1024), _old_block("bfloat16", 1, 1024)
    assert all(np.array_equal(new[0][k], old[0][k]) for k in old[0])
    for a, b in zip(new[1:], old[1:]):
        assert np.array_equal(a, b)
    q, k, v, ref = S4.ts_attn_inputs("bfloat16", 8, 1024)
    assert q.shape == (8, 1, 16, 128) and k.shape == (8, 1024, 4, 128) and ref.shape == q.shape


def test_the_torch_decode_block_on_ts_inputs_matches_the_float64_reference():
    """The state dict the torch and Truestar sides load (nn.Linear [out, in]) and the cache layout
    [B, KV, N, D]: bench_decode_gap.DecodeBlock in float64 gives the numpy reference."""
    import numpy as np
    import torch
    import bench_decode_gap as DG
    w, xn, cos, sin, kn, vn, ref = S4.ts_block_inputs("float16", 1, 64)
    sd = {"n1.weight": w["n1"], "n2.weight": w["n2"], **{f"{k}.weight": w[k].T for k in
                                                         ("wq", "wk", "wv", "wo", "w1", "w3", "w2")}}
    m = DG.DecodeBlock().double()
    m.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()})
    ex = [torch.from_numpy(xn), torch.from_numpy(cos), torch.from_numpy(sin), torch.tensor([63]),
          torch.from_numpy(np.ascontiguousarray(kn.transpose(0, 2, 1, 3))),
          torch.from_numpy(np.ascontiguousarray(vn.transpose(0, 2, 1, 3)))]
    with torch.no_grad():
        o = m(*ex)[0]
    assert S4.relmax(o.numpy(), ref) < 1e-9
    q, k, v, ref = S4.ts_attn_inputs("float16", 1, 64)
    qr, kr, vr = (torch.from_numpy(S4.round_to(t.astype(np.float64), "float16")).transpose(1, 2) for t in (q, k, v))
    o = DG.DecodeAttn()(qr, kr, vr).transpose(1, 2)
    assert S4.relmax(o.numpy(), ref) < 1e-9


@pytest.fixture
def cpu_out(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "gate_case", lambda label, tf32=None: dict(PREFLIGHT))
    for k, v in (("ROUNDS", 5), ("REPS", 2), ("WARMUP", 1), ("MIN_REP_MS", 0.0)):
        monkeypatch.setattr(C, k, v)
    out = C.Out(str(tmp_path / "x.jsonl"), "S4", "torch")
    monkeypatch.setattr(out, "v", lambda: {"framework": "torch"})
    return out


def test_ts_side_times_and_records(cpu_out):
    rec, call = S4.ts_side(cpu_out, "attn bfloat16 B1 N1024", "eager_graph", lambda: ((lambda: 1), {"rel_max_f64": 0.0}),
                           {"f": 1})
    assert call is not None and len(rec["raw"]) == 5 and rec["preflight"]["ok"] and rec["set"] == "ts"


def test_ts_side_no_kernel_is_not_available_and_others_are_errors(cpu_out):
    def boom(msg):
        def build():
            raise RuntimeError(msg)
        return build
    rec, call = S4.ts_side(cpu_out, "r", "sdpa_flash", boom("No available kernel. Aborting execution."), {}, forced=True)
    assert call is None and "error" not in rec and rec["not_available"].startswith("not available")
    rec, _ = S4.ts_side(cpu_out, "r", "sdpa_cudnn", boom("cuDNN error: x"), {}, forced=True)
    assert rec["error"].startswith("RuntimeError")
    rec, _ = S4.ts_side(cpu_out, "r", "compile_ro", boom("No available kernel"), {}, compiled=True)
    assert "error" in rec                  # only a forced backend may be "not available"


def test_ts_side_lets_a_gate_refusal_through(cpu_out, monkeypatch):
    def refuse(label, tf32=None):
        raise B.GpuBusy("[benchgate] REFUSED (test)")
    monkeypatch.setattr(B, "gate_case", refuse)
    with pytest.raises(B.GpuBusy):
        S4.ts_side(cpu_out, "r", "eager_graph", lambda: ((lambda: 1), {}), {})
