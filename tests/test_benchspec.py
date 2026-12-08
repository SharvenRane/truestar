"""The fair benchmark spec (scripts/benchspec.py, docs/BENCHMARKING.md) is enforced, not just written.

* every gate script covers every baseline its kind requires, or states why not;
* every gate script records the spec's environment: its rows are truestar_bench_stop.Row (which
  attaches it) or the bench pass runs it through scripts/bench_run.py (a sidecar);
* a result file is QUOTABLE only with environment, samples, flags, an idle GPU, a confirmed clock
  lock and the default verification mode; each missing piece is named.
"""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import truestar_bench_stop as ST  # noqa: E402


def _src(name):
    with open(os.path.join(SCRIPTS, name), encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("name", sorted(B.GATE))
def test_gate_script_covers_every_required_baseline_or_says_why(name):
    g = B.GATE[name]
    assert os.path.exists(os.path.join(SCRIPTS, name)), name
    covers = g["covers"]
    missing = [c for c in B.REQUIRED[g["kind"]] if c not in covers]
    assert not missing, f"{name}: required baselines with no entry: {missing}"
    src = _src(name)
    for cls, how in covers.items():
        if isinstance(how, B.GAP):
            assert len(how) > 20, f"{name}: {cls} gap needs a stated reason"
        else:
            assert how in src, f"{name}: {cls} is said to run as {how!r}, which is not in the script"


@pytest.mark.parametrize("name", sorted(B.GATE))
def test_gate_script_records_the_environment(name):
    g = B.GATE[name]
    src = _src(name)
    if g["stamp"] == "row":
        assert "truestar_bench_stop" in src and "Row(" in src, name
    else:
        assert g["stamp"] == "wrapper", name


def test_every_adaptive_row_carries_the_environment():
    row = ST.Row(["truestar", "eager"], truestar=["truestar"], max_rounds=2, min_rounds=2, adaptive=False)
    for order in row.rounds(seed=0):
        row.add_round({n: [1.0 if n == "truestar" else 1.2] * 3 for n in order})
    res = row.result()
    for key in ("env", "env_start"):
        e = res[key]
        assert e["spec_version"] == B.SPEC_VERSION and "flags" in e and "git_commit" in e, e


def _good_env(**over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA GeForce RTX 5070 Ti",
         "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": "bench_train_amp.py",
         "clock_lock_mhz": 2400.0, "verify_mode": "first", "torch": "2.11.0", "triton": "3.7.1",
         "driver": "591.44", "chicago_time": "2026-12-01T01:30:00-06:00",
         "gpu_sample": {"sm_mhz": 2392.0, "util_pct": 0.0}}
    e.update(over)
    return e


def _doc(env, start=None):
    stop = {"raw": {s: [[1.0]] * 5 for s in ("truestar", "eager", "eager_graph", "compile", "autotune")}, "env": env, "preflight": {"ok": True, "util_pct": 0.0, "gpulock": {"exclusive": True}, "pc_free_mode": {"enabled": False}}}
    # the run's start record (the harness's env_start) at document level; a row's own records are
    # never read as the start of a row (only its preflight is)
    return {"rows": [{"stop": stop}], "env_start": start if start is not None else env}


def test_a_complete_file_is_quotable():
    assert B.validate(_doc(_good_env())) == []


@pytest.mark.parametrize("over,needle", [
    ({"git_dirty": True}, "uncommitted"),
    ({"clock_lock_mhz": None}, "clock lock not declared"),
    ({"gpu_sample": {"sm_mhz": 1537.0, "util_pct": 0.0}}, "not the locked"),
    # review 03 M4: an unlocked boost within 5% of the declared lock passed before
    ({"gpu_sample": {"sm_mhz": 2515.0, "util_pct": 0.0}}, "not the locked"),
    ({"clock_lock_mhz": 2500.0, "gpu_sample": {"sm_mhz": 2500.0, "util_pct": 0.0}}, "reference lock"),
    ({"gpu_sample": {"sm_mhz": 2392.0, "util_pct": 55.0}}, "busy"),
    ({"verify_mode": "0"}, "TRUESTAR_VERIFY"),
    ({"flags": {}}, "flags not recorded"),
    # review 03 M5: TF32 allowed in a file that declares no TF32 rows
    ({"flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": True}}, "TF32 was on"),
    # R21-H2: the torch 2.11 record of TF32 on (no label anywhere in the rows)
    ({"flags": {"matmul.allow_tf32": True, "float32_matmul_precision": "high", "matmul.fp32_precision": "tf32",
                "cudnn.allow_tf32": False}}, "TF32 was on"),
    # review 03 M2: a script not in GATE
    ({"script": "bench_study.py"}, "not a gate script"),
    ({"script": None}, "no script recorded"),
])
def test_each_missing_piece_makes_a_file_provisional(over, needle):
    why = B.validate(_doc(_good_env(**over)))
    assert any(needle in w for w in why), why


def test_a_script_with_a_baseline_gap_makes_its_file_provisional(monkeypatch):
    """review 03 M1: a gate script that does not run a required baseline gives PROVISIONAL files."""
    gate = dict(B.GATE)
    g = dict(gate["bench_train.py"])
    g["covers"] = dict(g["covers"], eager_cuda_graph=B.GAP("a stated reason why this side is not run here"))
    gate["bench_train.py"] = g
    monkeypatch.setattr(B, "GATE", gate)
    why = B.validate(_doc(_good_env(script="bench_train.py")))
    assert any("does not run required baselines" in w for w in why), why


def test_no_gate_script_has_a_baseline_gap():
    """backlog 11 (OD1): every gate script runs every baseline its kind requires (FlexAttention in the
    attention row, reduce-overhead decode, eager CUDA graph training step, torch.compile on the CPU
    box, torch.compile cold and warm next to Truestar's cold compile)."""
    gaps = {n: [k for k, v in g["covers"].items() if isinstance(v, B.GAP)] for n, g in B.GATE.items()}
    assert not {n: v for n, v in gaps.items() if v}, gaps


def test_a_tf32_file_that_says_so_is_not_refused_for_it():
    doc = _doc(_good_env(flags={"matmul.allow_tf32": True, "cudnn.allow_tf32": True}))
    doc["rows"][0]["precision"] = "tf32"
    assert B.validate(doc) == []


def test_the_idle_check_reads_the_start_of_the_row():
    """review 03 M6: the end of a row is busy right after its own burst; the start of the run must be
    idle (and each row's preflight, test_benchgate)."""
    busy_start = _good_env(gpu_sample={"sm_mhz": 2392.0, "util_pct": 80.0})
    busy_end = _good_env(gpu_sample={"sm_mhz": 2392.0, "util_pct": 80.0})
    assert B.validate(_doc(busy_end, start=_good_env())) == []
    assert any("busy at the start" in w for w in B.validate(_doc(_good_env(), start=busy_start)))


def test_empty_raw_samples_are_no_samples():
    doc = {"rows": [{"stop": {"raw": {"truestar": []}, "env": _good_env()}}]}
    assert any("no raw samples" in w for w in B.validate(doc))


def test_there_is_no_switch_that_turns_the_idle_check_off():
    doc = _doc(_good_env(gpu_sample={"sm_mhz": 2392.0, "util_pct": 55.0}))
    doc["benchspec_busy_ok"] = True
    assert any("busy" in w for w in B.validate(doc))
    assert "busy_ok" not in open(os.path.join(SCRIPTS, "benchspec.py"), encoding="utf-8").read()


def test_no_environment_and_no_samples_are_named():
    assert "no environment record" in B.validate({"rows": [{"median_ms": 1.0}]})[0]
    why = B.validate({"rows": [{"median_ms": 1.0, "env": _good_env()}]})
    assert any("no raw samples" in w for w in why), why


def test_rows_from_two_commits_are_not_one_result():
    doc = {"a": {"raw": [1], "env": _good_env()}, "b": {"raw": [1], "env": _good_env(git_commit="def")},
           "preflight": {"ok": True, "util_pct": 0.0, "gpulock": {"exclusive": True}, "pc_free_mode": {"enabled": False}}}
    assert any("more than one commit" in w for w in B.validate(doc))


def test_wrapper_sidecar_and_publish(tmp_path):
    script = tmp_path / "bench_toy.py"
    out = tmp_path / "toy.json"
    script.write_text("import json, sys\nprint(json.dumps({'row': 1, 'median_ms': 2.0}))\n"
                      f"json.dump({{'rows': [{{'samples_ms': [2.0, 2.1]}}]}}, open(r'{out}', 'w'))\n")
    side = tmp_path / "toy.spec.json"
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    if os.name == "posix":
        # The wrapper's plumbing is under test, not the GPU gate: the child sees an nvidia-smi without a
        # driver (a host with no GPU to gate). On a GPU box under pytest -n the other worker held the GPU
        # and the gate refused this row (L40S GPU suite, 12-06); the gate's own tests cover refusals.
        fake = tmp_path / "bin"
        fake.mkdir()
        (fake / "nvidia-smi").write_text("#!/bin/sh\necho 'NVIDIA-SMI has failed because it could not "
                                         "communicate with the NVIDIA driver.'\nexit 9\n")
        os.chmod(fake / "nvidia-smi", 0o755)
        env["PATH"] = str(fake) + os.pathsep + env.get("PATH", "")
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "bench_run.py"), "--out", str(side),
                        "--", str(script)], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    sc = json.loads(side.read_text())
    assert sc["printed_rows"] == [{"row": 1, "median_ms": 2.0}]
    assert sc["benchspec"]["env"]["spec_version"] == B.SPEC_VERSION
    # review 03 M5: the wrapper's own flags are not the script's
    # the script's own process records its flags (TF32 pinned off by the gate), not the wrapper's
    assert sc["benchspec"]["env"]["script"] == "bench_toy.py" and "flags" in sc["benchspec"]["env"]
    assert sc["benchspec"]["preflight"]["ok"] is True
    merged = B._load(str(out))
    assert "benchspec" in merged and merged["rows"][0]["samples_ms"] == [2.0, 2.1]
    pub = B.publish("toy", [str(out)], root=str(tmp_path / "pub"))
    idx = json.loads(open(os.path.join(pub, "INDEX.json")).read())
    assert idx["files"][0]["verdict"] in ("QUOTABLE", "PROVISIONAL")
    assert os.path.exists(os.path.join(pub, "toy.json")) and os.path.exists(os.path.join(pub, "INDEX.md"))


def test_environment_names_no_desktop_programs():
    e = B.environment()
    assert "host" not in e
    s = e.get("gpu_sample") or {}
    assert "compute_procs" not in s
    assert all("python" in p.lower() for p in s.get("python_gpu_procs", []))


def _dist_doc(sides):
    env = _good_env(script="bench_dist_scaling.py", gpu="NVIDIA A10G", clock_lock_mhz=1410.0,
                    gpu_sample={"sm_mhz": 1410.0, "util_pct": 0.0})
    row = {"world": 2, "raw": {s: [10.0] * 5 for s in sides}, "env": env,
           "preflight": {"ok": True, "util_pct": 0.0, "case": "dist scaling W=2"}}
    return {"rows": [row], "env_start": env}


def test_data_parallel_scaling_rows_need_ddp_and_fsdp():
    """The data parallel scaling bench (scripts/bench_dist_scaling.py) is a gate script of its own
    kind: a row is QUOTABLE only with raw samples on PyTorch DDP and FSDP next to the Truestar side."""
    g = B.GATE["bench_dist_scaling.py"]
    assert g["kind"] == "dist_train" and set(B.REQUIRED["dist_train"]) == {"torch_ddp", "torch_fsdp"}
    assert B.validate(_dist_doc(["ddp", "fsdp", "truestar_u8_native"])) == []
    for drop in ("ddp", "fsdp"):
        why = B.validate(_dist_doc([s for s in ("ddp", "fsdp", "truestar_u8_native") if s != drop]))
        assert any("required side" in w and f"torch_{drop}" in w for w in why), why
    why = B.validate(_dist_doc(["ddp", "fsdp"]))
    assert any("measured" in w for w in why), why


# 04-35 (WATCH-14): SGLang 1.0 changed the seed behaviour, so a row timed against SGLang says which one.

def _sglang_doc(env, row_extra=None):
    doc = _doc(env)
    doc["rows"][0]["stop"]["raw"]["sglang"] = [[1.0]] * 5
    doc["rows"][0].update(row_extra or {})
    return doc


def test_an_sglang_side_without_its_version_is_provisional():
    why = B.validate(_sglang_doc(_good_env()))
    assert any("sglang baseline side without the sglang version" in w for w in why), why
    # named as a method field rather than a sample key
    doc = _doc(_good_env())
    doc["rows"][0]["method"] = "sglang-det:bfloat16:triton"
    assert any("sglang version" in w for w in B.validate(doc))


def test_an_sglang_side_with_its_version_is_quotable():
    assert B.validate(_sglang_doc(_good_env(sglang="1.0.0"))) == []                     # environment()
    assert B.validate(_sglang_doc(_good_env(), {"sglang_version": "0.5.23"})) == []     # the row's own
    assert any("sglang version" in w for w in B.validate(_sglang_doc(_good_env(sglang=""))))
    # a file with no SGLang side needs no SGLang version
    assert B.validate(_doc(_good_env())) == []


def test_environment_records_the_sglang_version_only_when_loaded(monkeypatch):
    import types
    monkeypatch.delitem(sys.modules, "sglang", raising=False)
    assert "sglang" not in B.engine_versions() and "sglang" not in B.environment()
    monkeypatch.setitem(sys.modules, "sglang", types.SimpleNamespace(__version__="1.0.0"))
    assert B.engine_versions() == {"sglang": "1.0.0"}
    assert B.environment()["sglang"] == "1.0.0"     # read on every call, after the cached part


def test_the_harness_row_env_carries_the_sglang_version():
    import bench_run as R
    assert R.compact_env({"sglang": "1.0.0", "torch": "2.11.0"})["sglang"] == "1.0.0"
    assert "sglang" not in R.compact_env({"torch": "2.11.0"})


def test_the_determinism_bench_records_the_sglang_version_even_when_the_engine_fails(monkeypatch, tmp_path):
    import bench_determinism as D
    monkeypatch.setattr(D, "installed_version", lambda dist: "1.0.0" if dist == "sglang" else None)
    monkeypatch.setattr(D, "make_method", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no engine")))
    rec = D.decode_one("sglang-det:bfloat16:triton", [1], 4, 2, 1, str(tmp_path), log=lambda *a, **k: None)
    assert rec["sglang_version"] == "1.0.0" and "error" in rec
    rec = D.decode_one("eager:float32", [1], 4, 2, 1, str(tmp_path), log=lambda *a, **k: None)
    assert "sglang_version" not in rec
