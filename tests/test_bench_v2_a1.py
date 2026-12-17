"""Scoring v2 group A1 inside the gate (scripts/bench_v2_a1.py): one gate pass writes every framework's
sides of a row, every row carries the compile_time baselines (cold torch.compile default and
max-autotune, a warm cache side), the cold processes start on new, empty caches as
bench_compile_cold.py's do, and the aot_compile package is saved and loaded with its module tree as
external data. CPU only: the measuring processes are replaced by a fake runner."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_v2_common as C  # noqa: E402
import bench_compile_cold as BCC  # noqa: E402
import bench_v2_a1 as A1  # noqa: E402

SCRIPT = "bench_v2_a1.py"
PREFLIGHT = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": [], "case": "v2 side",
             "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}}


def _env(**over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA L40S",
         "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": SCRIPT,
         "clock_lock_mhz": 1500.0, "verify_mode": "first", "torch": "2.15.0", "triton": "3.9.0",
         "driver": "620.70", "gpu_sample": {"sm_mhz": 1500.0, "util_pct": 0.0},
         "truestar_switches": {B.NONCE_ENV: "n1"}}
    e.update(over)
    return e


def _doc(lines):
    env = _env()
    for ln in lines:
        ln["gate_env"] = env
    harness = {k: v for k, v in PREFLIGHT.items() if k != "case"}
    return {"rows": lines, "benchspec": {"script": SCRIPT, "env_start": env, "env_end": env, "preflight": harness,
                                         "exit_status": 0, "run_nonce": "n1", "result_written_this_run": True,
                                         "end_check": {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": []}}}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Every measuring process of the pass replaced: bench_compile_cold.py --one children and this
    script's --child children write a result; the cache folders each cold process saw are recorded."""
    seen = {"one": [], "child": [], "gates": 0}

    def gate_case(label, tf32=None):
        seen["gates"] += 1
        return dict(PREFLIGHT, case=label)

    def run(cmd, env, lock=True):
        if "--one" in cmd:
            out = cmd[cmd.index("--out") + 1]
            mode = cmd[cmd.index("--torch-mode") + 1] if "--torch-mode" in cmd else None
            ph = os.path.basename(out)[1:].split(".")[0]
            cache = env["TORCHINDUCTOR_CACHE_DIR"] if mode else env["TRUESTAR_CACHE_DIR"]
            entries = os.listdir(cache) if os.path.isdir(cache) else []
            seen["one"].append({"w": cmd[cmd.index("--one") + 1], "mode": mode, "phase": ph, "cache": cache,
                                "entries_before": [e for e in entries if not e.startswith("_")],
                                "triton": env.get("TRITON_CACHE_DIR")})
            os.makedirs(cache, exist_ok=True)
            open(os.path.join(cache, "filled"), "w").close()      # the cold process fills its caches
            with open(out, "w") as f:
                json.dump({"first_result_s": 2.0 if ph == "cold" else 0.5, "out_sha256": "ab",
                           "max_abs_diff_vs_eager": 1e-7 if mode else None}, f)
        else:
            c = json.loads(cmd[cmd.index("--child") + 1])
            seen["child"].append(c)
            with open(c["result"], "w") as f:
                json.dump({"first_result_s": 0.3, "rel_err_vs_f64": 1e-7}, f)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(B, "gate_case", gate_case)
    monkeypatch.setattr(BCC, "_run", run)
    monkeypatch.setattr(C.Out, "v", lambda self: {"framework": self.framework})
    monkeypatch.setattr(C, "ROUNDS", 5)
    data = tmp_path / "data"
    data.mkdir()
    (data / "MANIFEST.json").write_text(json.dumps({"version": "x", "files": []}))
    monkeypatch.setenv(A1.DATA_ENV, str(data))
    monkeypatch.delenv(B.GATE_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "bench_v2_a12", types.SimpleNamespace(ensure_prep=lambda d: d))
    return seen


def _pass(tmp_path, rows="mlp", sets="ts,pt,jx"):
    """The three framework children of one gate pass, merged in order."""
    lines = []
    for fw in ("truestar", "torch", "jax"):
        out = tmp_path / f"{fw}.jsonl"
        A1.run_framework(types.SimpleNamespace(framework=fw, sets=sets, out=str(out), rows=rows))
        lines += [json.loads(s) for s in out.read_text().splitlines() if s.strip()]
    return lines


def test_a_complete_gate_pass_of_one_workload_is_quotable(fake, tmp_path):
    lines = _pass(tmp_path)
    rows = {ln["row"] for ln in lines}
    assert rows == {"mlp cold", "mlp warm", "mlp package load", "mlp export load"}
    assert B.validate(_doc(lines)) == []
    for ln in lines:
        assert ln["preflight"]["ok"] is True and len(ln["raw"]) == 5 and not ln.get("error")


def test_every_row_carries_every_compile_time_class(fake, tmp_path):
    by_row = {}
    for ln in _pass(tmp_path):
        by_row.setdefault(ln["row"], {})[f"{ln['framework']}@{ln['side']}"] = ln
    spec = B.SIDES[SCRIPT]
    for row, sides in by_row.items():
        for cls in B.REQUIRED["compile_time"]:
            assert any(B._match(s, spec[cls]) for s in sides), (row, cls)
        assert any(s.startswith("truestar@") for s in sides), row
        assert any(s.startswith("jax@") for s in sides), row
    # the quantity of each row is scored, the other baselines are information for the scorer
    cold, warm = by_row["mlp cold"], by_row["mlp warm"]
    assert not cold["torch@compile_default"].get("info") and cold["torch@compile_default_warm_cache"]["info"]
    assert not warm["torch@compile_default_warm_cache"].get("info") and warm["torch@compile_max_autotune"]["info"]
    pt = by_row["mlp package load"]
    assert pt["torch@compile_default"]["info"] and not pt["torch@aot_compile_package"].get("info")
    assert cold["torch@compile_default"]["raw"] == pt["torch@compile_default"]["raw"]   # one measurement


@pytest.mark.parametrize("drop,needle", [
    (("torch", "compile_default"), "compile_default"),
    (("torch", "compile_max_autotune"), "compile_max_autotune"),
    (None, "compile_warm_cache"),
    (("truestar", None), "measured"),
])
def test_a_row_missing_a_required_side_stays_provisional(fake, tmp_path, drop, needle):
    lines = _pass(tmp_path)
    if drop is None:
        lines = [ln for ln in lines if not (ln["framework"] == "torch" and ln["side"].endswith("warm_cache"))]
    else:
        lines = [ln for ln in lines if not (ln["framework"] == drop[0] and (drop[1] is None or ln["side"] == drop[1]))]
    why = B.validate(_doc(lines))
    assert any("required side" in w and needle in w for w in why), why


def test_cold_processes_start_on_new_empty_caches_and_warm_reads_them(fake, tmp_path):
    _pass(tmp_path, sets="ts")
    one = fake["one"]
    torch_cold = [r for r in one if r["mode"] and r["phase"] == "cold"]
    ts_cold = [r for r in one if r["mode"] is None and r["phase"] == "cold"]
    assert len(torch_cold) == 10 and len(ts_cold) == 5          # 2 modes x 5 rounds, Truestar 5 rounds
    for r in torch_cold + ts_cold:
        assert r["entries_before"] == [], r                       # nothing in the cache before a cold process
    assert len({r["cache"] for r in torch_cold + ts_cold}) == 15   # a new folder every round and arm
    for r in [r for r in one if r["mode"]]:
        assert r["triton"] and r["triton"].startswith(os.path.dirname(r["cache"]))   # Triton's cache private too
    warm = [r for r in one if r["phase"] == "warm"]
    assert {r["cache"] for r in warm} == {r["cache"] for r in torch_cold + ts_cold}
    assert all(r["entries_before"] == ["filled"] for r in warm)
    assert fake["gates"] >= len(one)                              # a preflight before every timed process


def test_a_failed_side_is_an_error_row_and_a_refused_child_refuses_the_pass(fake, tmp_path, monkeypatch):
    def fail(cmd, env, lock=True):
        return subprocess.CompletedProcess(cmd, 1, "", "RuntimeError: boom")
    monkeypatch.setattr(BCC, "_run", fail)
    out = tmp_path / "t.jsonl"
    A1.run_framework(types.SimpleNamespace(framework="torch", sets="ts", out=str(out), rows="mlp cold"))
    lines = [json.loads(s) for s in out.read_text().splitlines()]
    assert lines and all("boom" in ln["error"] for ln in lines)
    assert any("an arm recorded an error" in w for w in B.validate(_doc(lines)))
    monkeypatch.setenv(B.GATE_ENV, "1")
    monkeypatch.setattr(BCC, "_run", lambda cmd, env, lock=True: subprocess.CompletedProcess(cmd, B.REFUSE_EXIT, "", ""))
    with pytest.raises(B.GpuBusy):
        A1.run_framework(types.SimpleNamespace(framework="torch", sets="ts", out=str(out), rows="mlp cold"))


def test_the_aot_compile_package_side_compiles_the_step_with_external_data():
    """0.5 error rows (encoder, resnet18 package load): the bound forward was saved without external
    data and the pickler refused the module tree. The side now compiles the module level step with the
    model as an argument and passes the module tree as external data at save and at load."""
    src = open(os.path.join(SCRIPTS, SCRIPT), encoding="utf-8").read()
    assert "torch.compile(M.a1_step, fullgraph=True).aot_compile(((m, *xs), {}))" in src
    assert "save_compiled_function(path, external_data=M.module_table(m))" in src
    assert "load_compiled_function(fh, external_data=M.module_table(m))" in src
    assert ".forward.aot_compile" not in src


def test_module_table_names_every_module_of_the_tree():
    torch = pytest.importorskip("torch")
    sys.modules.pop("bench_v2_a12", None)
    import bench_v2_a12 as M
    m = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Sequential(torch.nn.ReLU()))
    t = M.module_table(m)
    assert list(t) == ["model", "model.0", "model.1", "model.1.0"] and t["model.1.0"] is m[1][0]


def test_gate_argv_runs_every_set_by_default():
    assert A1.gate_argv(["--out", "x"])[-2:] == ["--sets", "ts,pt,jx"]
    assert A1.gate_argv(["--out", "x", "--sets", "pt"]) == ["--out", "x", "--sets", "pt"]
    assert A1.row_names("decode")["pt"] == "decode package load"


def test_the_script_is_a_gate_script_with_sides():
    assert SCRIPT in B.GATE and B.GATE[SCRIPT]["kind"] == "compile_time" and SCRIPT in B.SIDES
    src = open(os.path.join(SCRIPTS, SCRIPT), encoding="utf-8").read()
    assert "C.orchestrate(" in src and "/home/ubuntu" not in src


def test_the_jax_child_modules_do_not_import_torch():
    """The JAX child runs in the JAX venv (no torch): importing the group scripts and the JAX models
    must not load torch."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import bench_v2_a1, bench_v2_a2; "
            "print('torch' in sys.modules)")
    p = subprocess.run([sys.executable, "-c", code, SCRIPTS], capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == "False", p.stderr[-2000:]
    jsrc = open(os.path.join(SCRIPTS, "bench_v2_a12_jax.py"), encoding="utf-8").read()
    assert "import torch" not in jsrc
