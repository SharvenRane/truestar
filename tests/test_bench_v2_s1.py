"""Scoring v2 group S1 inside the gate (scripts/bench_v2_s1.py): one gate pass holds every framework's
sides of a train row, the ts rows included (their Truestar and PyTorch sides come from
bench_train_amp.py's builders), and every row carries the four PyTorch classes REQUIRED["train"] names.
The 0.5 gaps (no eager_cuda_graph on 6 pt/jx rows, no eager on the flex row) stay PROVISIONAL when a
side is missing. CPU only.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_v2_common as C  # noqa: E402
import bench_v2_s1 as S1  # noqa: E402

SCRIPT = "bench_v2_s1.py"
PREFLIGHT = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": [], "case": "v2 side",
             "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}}
TS = ("ts", S1.ts_row("adamw", "llama", "float16"),
      [("truestar", "truestar"), ("truestar", "graph"), ("torch", "eager"), ("torch", "eager_graph"),
       ("torch", "compile"), ("torch", "compile_max_autotune"), ("jax", "jit_xla"), ("jax", "jit_cudnn")])
PT = ("pt", "pt llama1b_block bf16 fused_adamw B4 T1024",
      [("truestar", "graph"), ("torch", "eager"), ("torch", "eager_graph"), ("torch", "compile"),
       ("torch", "compile_max_autotune"), ("jax", "jit_xla"), ("jax", "jit_cudnn")])
FLEX = ("pt", "pt gpt124m flex causal bf16 adamw B8 T1024",
        [("truestar", "graph"), ("torch", "eager_sdpa"), ("torch", "eager_graph_sdpa"), ("torch", "compile_flex"),
         ("torch", "compile_flex_max_autotune"), ("jax", "jit_scan_xla")])
VIT = ("pt", "pt vit_b16 bf16 adamw B32",
       [("truestar", "graph"), ("torch", "eager"), ("torch", "eager_graph"), ("torch", "compile"),
        ("torch", "compile_max_autotune"), ("jax", "jit_xla")])
ROWS = {"ts": TS, "pt": PT, "flex": FLEX, "vit": VIT}
CLASS_SIDE = {"ts": {"eager": "eager", "eager_cuda_graph": "eager_graph", "compile_default": "compile",
                     "compile_max_autotune": "compile_max_autotune"},
              "flex": {"eager": "eager_sdpa", "eager_cuda_graph": "eager_graph_sdpa",
                       "compile_default": "compile_flex", "compile_max_autotune": "compile_flex_max_autotune"}}
CLASS_SIDE["pt"] = CLASS_SIDE["ts"]


def _env(**over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S",
         "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": SCRIPT,
         "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.15.0", "triton": "3.9.0",
         "driver": "620.70", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0},
         "truestar_switches": {B.NONCE_ENV: "n1"}}
    e.update(over)
    return e


def _line(set_, row, fw, side, **over):
    r = {"group": "S1", "set": set_, "row": row, "class": "default", "framework": fw, "side": side,
         "unit": "ms", "ms": 1.0, "rounds": [1.0, 1.1, 1.0, 1.05, 1.02], "raw": [1.0, 1.1, 1.0, 1.05, 1.02],
         "inner": 10, "reps": 5, "preflight": dict(PREFLIGHT), "versions": {"framework": fw}}
    r.update(over)
    return r


def _lines(key, drop=None):
    set_, row, sides = ROWS[key]
    return [_line(set_, row, fw, side) for fw, side in sides if (fw, side) != drop]


def _doc(lines):
    env = _env()
    for ln in lines:
        ln["gate_env"] = env
    harness = {k: v for k, v in PREFLIGHT.items() if k != "case"}
    return {"rows": lines, "benchspec": {"script": SCRIPT, "env_start": env, "env_end": env, "preflight": harness,
                                         "exit_status": 0, "run_nonce": "n1", "result_written_this_run": True,
                                         "end_check": {"ok": True, "gpu": True, "util_pct": 0.0,
                                                       "other_holders": []}}}


def test_s1_is_a_train_gate_script_with_sides():
    assert B.GATE[SCRIPT]["kind"] == "train" and B.GATE[SCRIPT]["group"] == "S1"
    assert B.GATE[SCRIPT]["stamp"] == "wrapper" and SCRIPT in B.SIDES
    with open(os.path.join(SCRIPTS, SCRIPT), encoding="utf-8") as f:
        src = f.read()
    for how in B.GATE[SCRIPT]["covers"].values():
        assert how in src
    assert "C.orchestrate(" in src and "/home/ubuntu" not in src
    assert "import bench_train_amp as A" in src          # the ts sides reuse the v1 builders


@pytest.mark.parametrize("key", sorted(ROWS))
def test_a_complete_s1_gate_pass_is_quotable(key):
    assert B.validate(_doc(_lines(key))) == []


def test_every_row_kind_in_one_file_is_quotable():
    assert B.validate(_doc(_lines("ts") + _lines("pt") + _lines("flex") + _lines("vit"))) == []


@pytest.mark.parametrize("key", ["ts", "pt", "flex"])
@pytest.mark.parametrize("cls", B.REQUIRED["train"])
def test_a_row_missing_a_required_torch_class_names_it(key, cls):
    why = B.validate(_doc(_lines(key, drop=("torch", CLASS_SIDE[key][cls]))))
    assert any("required side" in w and cls in w for w in why), why


@pytest.mark.parametrize("key", ["ts", "pt", "flex"])
def test_a_row_without_its_truestar_side_names_measured(key):
    lines = [ln for ln in _lines(key) if ln["framework"] != "truestar"]
    why = B.validate(_doc(lines))
    assert any("required side" in w and "measured" in w for w in why), why


def test_the_old_s1_shape_stays_provisional():
    """0.5: the pt rows had eager, compile, compile_max_autotune and no eager_cuda_graph; the flex row
    had no eager class at all."""
    why = B.validate(_doc(_lines("pt", drop=("torch", "eager_graph"))))
    assert any("eager_cuda_graph" in w for w in why), why
    lines = [ln for ln in _lines("flex") if ln["side"] not in ("eager_sdpa", "eager_graph_sdpa")]
    why = B.validate(_doc(lines))
    assert any("eager" in w and "eager_cuda_graph" in w for w in why), why


def test_a_not_attempted_side_is_a_note_not_an_error():
    lines = _lines("vit")
    lines[-1]["notes"] = S1.cudnn_attention_unsupported(197, 197)
    assert B.validate(_doc(lines)) == []
    lines[-1]["error"] = "NotImplementedError: Unsupported sequence length Q 197, KV 197."
    assert any("an arm recorded an error" in w for w in B.validate(_doc(lines)))


# helpers ----------------------------------------------------------------------------------------------

def test_cudnn_rule_and_the_vit_sequence_length():
    assert S1.seq_len("vit", {"B": 32}) == 197
    assert S1.seq_len("gpt", {"B": 8, "T": 1024}) == 1024 and S1.seq_len("mmlp", {"B": 4096}) is None
    why = S1.cudnn_attention_unsupported(197, 197)
    assert why and "197" in why and "jit_xla" in why
    assert S1.cudnn_attention_unsupported(1024, 1024) is None
    assert S1.cudnn_attention_unsupported(256, 256) is None          # the ts tel and llama rows
    assert S1.cudnn_attention_unsupported(197, 197, training=False) is None


def test_row_filter_and_names():
    assert S1.wanted("anything", "") and S1.wanted("pt vit_b16 bf16 adamw B32", "vit|gpt")
    assert not S1.wanted("pt vit_b16 bf16 adamw B32", "llama|gpt")
    assert S1.ts_row("sgd", "mlp", "bfloat16") == "S1_train_sgd.json mlp bfloat16"
    assert len({S1.npz_name(m, c) for _, _, m, c in S1.PJ_ROWS}) == 6      # the two gpt rows share one file
    assert len(S1.PJ_ROWS) == 7 and len(S1.TS_MODELS) * len(S1.TS_DTYPES) * len(S1.TS_OPTS) == 16


def test_default_sets_are_every_set():
    assert S1.with_default_sets(["--out", "x"]) == ["--sets", "ts,pt,jx", "--out", "x"]
    assert S1.with_default_sets(["--sets", "pt", "--out", "x"]) == ["--sets", "pt", "--out", "x"]
    assert S1.with_default_sets(["--sets=jx"]) == ["--sets=jx"]


def test_prep_writes_each_file_once_and_keeps_existing(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    def tiny(model, cfg, device="cuda"):
        torch.manual_seed(0)
        return torch.nn.Linear(4, 3).eval(), (torch.randn(2, 4), torch.randn(2, 3)), None, "MSE"
    monkeypatch.setattr(S1, "torch_case", tiny)
    assert S1.missing_data(str(tmp_path)) and len(S1.missing_data(str(tmp_path))) == 6
    got = S1.prep(str(tmp_path))
    assert len(got) == 6 and S1.missing_data(str(tmp_path)) == []
    assert not [p for p in os.listdir(tmp_path) if ".part" in p]
    import numpy as np
    z = np.load(tmp_path / S1.npz_name("vit", {"B": 32}))
    assert set(z.files) == {"p:weight", "p:bias", "x", "y"}
    calls = []
    monkeypatch.setattr(S1, "torch_case", lambda *a, **k: calls.append(a))
    S1.prep(str(tmp_path))
    assert calls == []           # every file was there


def _fake_run(tmp_path, calls, prep_ok=True):
    import json

    def run(cmd):
        calls.append(cmd)
        if "--prep" in cmd:
            d = cmd[cmd.index("--prep") + 1]
            if prep_ok:
                os.makedirs(d, exist_ok=True)
                for n in S1.missing_data(d):
                    open(os.path.join(d, n), "w").close()
            return 0 if prep_ok else 1
        fw = cmd[cmd.index("--framework") + 1]
        with open(cmd[cmd.index("--out") + 1], "w") as f:
            f.write(json.dumps({"framework": fw}) + "\n")
        return 0
    return run


def test_gate_pass_preps_then_runs_every_framework(tmp_path, monkeypatch):
    monkeypatch.delenv(B.GATE_ENV, raising=False)
    monkeypatch.setenv(S1.DATA_ENV, str(tmp_path / "data"))
    calls = []
    rc = S1.gate_pass(["--out", str(tmp_path / "o.jsonl"), "--jax-python", "/venvjax/bin/python"],
                      run=_fake_run(tmp_path, calls))
    assert rc == 0
    assert calls[0][-2:] == ["--prep", str(tmp_path / "data")] and calls[0][0] == sys.executable
    fws = [c[c.index("--framework") + 1] for c in calls[1:]]
    assert fws == ["truestar", "torch", "jax"]
    assert all(c[c.index("--sets") + 1] == "ts,pt,jx" for c in calls[1:])
    calls.clear()                # data present now: no second prep
    S1.gate_pass(["--out", str(tmp_path / "o.jsonl")], run=_fake_run(tmp_path, calls))
    assert not any("--prep" in c for c in calls)


def test_gate_pass_without_pt_jx_or_jax_needs_no_prep(tmp_path, monkeypatch):
    monkeypatch.delenv(B.GATE_ENV, raising=False)
    monkeypatch.setenv(S1.DATA_ENV, str(tmp_path / "none"))
    calls = []
    S1.gate_pass(["--sets", "ts", "--out", str(tmp_path / "o.jsonl")], run=_fake_run(tmp_path, calls))
    S1.gate_pass(["--frameworks", "truestar,torch", "--out", str(tmp_path / "o.jsonl")], run=_fake_run(tmp_path, calls))
    assert not any("--prep" in c for c in calls)


def test_a_failed_prep_stops_the_gate_pass(tmp_path, monkeypatch):
    monkeypatch.delenv(B.GATE_ENV, raising=False)
    monkeypatch.setenv(S1.DATA_ENV, str(tmp_path / "data"))
    calls = []
    with pytest.raises(SystemExit):
        S1.gate_pass(["--out", str(tmp_path / "o.jsonl")], run=_fake_run(tmp_path, calls, prep_ok=False))
    assert len(calls) == 1           # no framework child ran


def test_the_shared_gpt_measurement_keeps_its_preflight(tmp_path, monkeypatch):
    """The two GPT rows are one Truestar step: the second row repeats the first one's samples, and
    its preflight with them."""
    pytest.importorskip("torch")
    out = C.Out(str(tmp_path / "x.jsonl"), "S1", "truestar")
    monkeypatch.setattr(out, "v", lambda: {"framework": "truestar"})

    def fake_side(out, set_, row, side, build, sync, flags="", **kw):
        return out.row(set_, row, "default", side, ms=1.0, rounds=[1.0] * 5, inner=1, flags=flags,
                       preflight=dict(PREFLIGHT))
    monkeypatch.setattr(S1, "side_run", fake_side)
    S1.run_truestar(out, "gpt124m", ["pt", "jx"])
    import json
    recs = [json.loads(ln) for ln in (tmp_path / "x.jsonl").read_text().splitlines()]
    assert [r["set"] for r in recs] == ["pt", "jx"]
    assert recs[1]["preflight"] == recs[0]["preflight"] and recs[1]["raw"] == recs[0]["raw"]
    assert "same measurement" in recs[1]["notes"]


def test_side_run_writes_a_failure_and_lets_a_refusal_through(tmp_path, monkeypatch):
    out = C.Out(str(tmp_path / "x.jsonl"), "S1", "jax")
    monkeypatch.setattr(out, "v", lambda: {"framework": "jax"})

    def boom():
        raise RuntimeError("x")
    rec = S1.side_run(out, "pt", "r", "jit", boom, lambda o: None, notes="n")
    assert rec["error"] == "RuntimeError: x" and rec["notes"] == "n"

    def refuse():
        raise B.GpuBusy("[benchgate] REFUSED (test)")
    with pytest.raises(B.GpuBusy):
        S1.side_run(out, "pt", "r", "jit", refuse, lambda o: None)


def test_the_script_imports_no_torch_at_module_level():
    """The JAX child runs in a venv without torch."""
    code = ("import sys; sys.modules['torch'] = None; sys.path.insert(0, %r); import bench_v2_s1 as S; "
            "S._host((None, 1.5)); print('ok')" % SCRIPTS)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0 and "ok" in p.stdout, p.stderr
