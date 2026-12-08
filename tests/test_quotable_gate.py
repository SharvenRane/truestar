"""The nightly quotable gate (roadmap 04-31, scripts/quotable_gate.py): a bench group that was QUOTABLE in
the last recorded pass and is PROVISIONAL (or missing) now fails the gate. Small fixture records only;
nothing here needs a GPU.

Fail before: scripts/quotable_gate.py and .github/workflows/quotable-gate.yml do not exist."""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import quotable_gate as Q  # noqa: E402

WORKFLOW = os.path.join(ROOT, ".github", "workflows", "quotable-gate.yml")


def _entry(file, script, verdict="QUOTABLE", reasons=()):
    return {"file": file, "script": script, "verdict": verdict, "reasons": list(reasons)}


ALL_QUOTABLE = [
    _entry("S1_train_sgd.json", "bench_train_amp.py"),
    _entry("S1_train_adamw.json", "bench_train_amp.py"),
    _entry("S4_decode.json", "bench_decode_gap.py"),
    _entry("S7_cpu.json", "bench_cpu.py"),
    _entry("A2_memory.json", "bench_memory.py"),
]


def _index(folder, entries, label=None):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, Q.INDEX), "w", encoding="utf-8") as f:
        json.dump({"spec_version": 1, "label": label or os.path.basename(folder), "files": entries}, f)
    return str(folder)


def _with(entries, file, **over):
    return [dict(e, **over) if e["file"] == file else dict(e) for e in entries]


def _good_env(**over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA GeForce RTX 5070 Ti",
         "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": "bench_train_amp.py",
         "clock_lock_mhz": 2400.0, "verify_mode": "first", "torch": "2.11.0", "triton": "3.7.1",
         "driver": "591.44", "gpu_sample": {"sm_mhz": 2392.0, "util_pct": 0.0}}
    e.update(over)
    return e


def _raw_doc(env, argv=("--model", "llama")):
    """A small result file of bench_train_amp.py that benchspec rates QUOTABLE as written."""
    stop = {"raw": {s: [[1.0]] * 5 for s in ("truestar", "eager", "eager_graph", "compile", "autotune")},
            "env": env, "preflight": {"ok": True, "util_pct": 0.0, "gpulock": {"exclusive": True},
                                      "pc_free_mode": {"enabled": False}}}
    return {"rows": [{"stop": stop}], "env_start": env,
            "benchspec": {"script": "bench_train_amp.py", "argv": list(argv)}}


def test_the_raw_fixture_is_quotable():
    assert B.validate(_raw_doc(_good_env())) == []


def test_groups_come_from_the_gate_table_then_the_file_name():
    assert Q.group_of({"file": "x.json", "script": "bench_decode_gap.py"}) == "S4"
    assert Q.group_of({"file": "S3_bfhf_r2.json", "script": "bench_study.py"}) == "S3"
    assert Q.group_of({"file": "A2_memory_v2.json", "script": None}) == "A2"
    assert Q.group_of({"file": "POST_P_decode_2.json", "script": None}) is None
    # every gated script names a rubric group or EXTRA, so the gate can place each file
    assert all(g["group"] for g in B.GATE.values())


def test_a_group_is_quotable_only_when_every_file_is():
    g = Q.group_verdicts(_with(ALL_QUOTABLE, "S1_train_adamw.json", verdict="PROVISIONAL",
                               reasons=["too few rounds"]))
    assert g["S1"]["verdict"] == "PROVISIONAL" and g["S4"]["verdict"] == "QUOTABLE"
    assert any("S1_train_adamw.json: too few rounds" in r for r in g["S1"]["reasons"])


def test_the_same_pass_passes(tmp_path):
    base = Q.load_pass(_index(tmp_path / "2026-12-07_aaa", ALL_QUOTABLE))
    res = Q.compare(base, base)
    assert res["ok"] and not res["drops"] and res["kept"] == ["A2", "S1", "S4", "S7"]


def test_a_group_that_drops_to_provisional_fails(tmp_path):
    root = tmp_path / "bench"
    _index(root / "2026-12-07_aaa", ALL_QUOTABLE)
    cur = _index(tmp_path / "pass", _with(ALL_QUOTABLE, "S4_decode.json", verdict="PROVISIONAL",
                                          reasons=["measured on a tree with uncommitted changes"]))
    res = Q.compare(Q.load_pass(str(root / "2026-12-07_aaa")), Q.load_pass(cur))
    assert not res["ok"]
    assert [(d["group"], d["now"]) for d in res["drops"]] == [("S4", "PROVISIONAL")]
    assert "uncommitted" in res["drops"][0]["reasons"][0]
    out = tmp_path / "verdict.json"
    assert Q.main(["check", cur, "--root", str(root), "--json", str(out)]) == 1
    assert json.loads(out.read_text())["drops"][0]["group"] == "S4"


def test_a_missing_group_fails_unless_allowed_or_skipped(tmp_path):
    root = tmp_path / "bench"
    _index(root / "2026-12-07_aaa", ALL_QUOTABLE)
    cur = _index(tmp_path / "pass", [e for e in ALL_QUOTABLE if not e["file"].startswith("A2")])
    assert Q.main(["check", cur, "--root", str(root)]) == 1
    assert Q.main(["check", cur, "--root", str(root), "--allow-missing"]) == 0
    with open(os.path.join(cur, Q.SKIPPED), "w", encoding="utf-8") as f:
        json.dump({"A2": "needs an NVIDIA GPU; this runner has none"}, f)
    res = Q.compare(Q.load_pass(str(root / "2026-12-07_aaa")), Q.load_pass(cur))
    assert res["ok"] and res["skipped"] == [{"group": "A2", "why": "needs an NVIDIA GPU; this runner has none"}]


def test_gains_and_new_groups_never_fail(tmp_path):
    base = _with(ALL_QUOTABLE, "S4_decode.json", verdict="PROVISIONAL", reasons=["x"])
    cur = ALL_QUOTABLE + [_entry("S8_moe.json", "moe_routed_bench.py", "PROVISIONAL", ["y"]),
                          _entry("X_extra.json", "bench_dist_scaling.py")]
    res = Q.compare(Q.load_pass(_index(tmp_path / "b", base)), Q.load_pass(_index(tmp_path / "c", cur)))
    assert res["ok"] and res["gains"] == ["S4"] and res["new"] == ["EXTRA", "S8"]


def test_a_group_provisional_in_the_baseline_is_not_gated(tmp_path):
    base = _with(ALL_QUOTABLE, "S7_cpu.json", verdict="PROVISIONAL", reasons=["x"])
    cur = [e for e in ALL_QUOTABLE if e["file"] != "S7_cpu.json"]
    res = Q.compare(Q.load_pass(_index(tmp_path / "b", base)), Q.load_pass(_index(tmp_path / "c", cur)))
    assert res["ok"]


def test_the_baseline_is_the_newest_recorded_pass_other_than_the_one_checked(tmp_path):
    root = tmp_path / "bench"
    old = _index(root / "2026-12-06_aaa", ALL_QUOTABLE)
    new = _index(root / "2026-12-07_bbb", ALL_QUOTABLE)
    (root / "2026-12-08_ccc_provisional").mkdir()            # no INDEX.json: not a recorded pass
    assert Q.recorded_passes(str(root)) == [old, new]
    assert Q.last_recorded(str(root)) == new
    assert Q.last_recorded(str(root), exclude=new) == old
    assert Q.last_recorded(str(tmp_path / "none")) is None
    assert Q.main(["check", "latest", "--root", str(tmp_path / "none")]) == 2


def test_a_fresh_pass_folder_is_rated_by_benchspec(tmp_path):
    root = tmp_path / "bench"
    _index(root / "2026-12-07_aaa", [_entry("S1_train_amp.json", "bench_train_amp.py")])
    fresh = tmp_path / "out"
    fresh.mkdir()
    (fresh / "S1_train_amp.json").write_text(json.dumps(_raw_doc(_good_env())))
    assert Q.main(["check", str(fresh), "--root", str(root)]) == 0
    (fresh / "S1_train_amp.json").write_text(json.dumps(_raw_doc(_good_env(git_dirty=True))))
    assert Q.main(["check", str(fresh), "--root", str(root)]) == 1


def test_revalidate_catches_a_recorded_quotable_file_the_rules_now_reject(tmp_path):
    """--revalidate --baseline self: the published INDEX says QUOTABLE, the raw file under this
    checkout's rules does not, so the gate fails."""
    root = tmp_path / "bench"
    folder = root / "2026-12-07_aaa"
    _index(folder, [_entry("S1_train_amp.json", "bench_train_amp.py")])
    (folder / "S1_train_amp.json").write_text(json.dumps(_raw_doc(_good_env(verify_mode="0"))))
    assert Q.main(["check", "latest", "--root", str(root), "--baseline", "self"]) == 0
    assert Q.main(["check", "latest", "--root", str(root), "--baseline", "self", "--revalidate"]) == 1


def test_replay_reruns_recorded_arguments_and_skips_gpu_files_without_a_gpu(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    gpu_doc = _raw_doc(_good_env(), argv=("--json", Q.LOCAL_PATH, "--rounds", "5"))
    gpu_doc["benchspec"]["script"] = "bench_decode_gap.py"
    cpu_doc = _raw_doc(_good_env(script="bench_cpu.py"), argv=("--threads", "2", "--json", Q.LOCAL_PATH))
    cpu_doc["benchspec"]["script"] = "bench_cpu.py"
    (base / "S4_decode.json").write_text(json.dumps(gpu_doc))
    (base / "S7_cpu.json").write_text(json.dumps(cpu_doc))
    _index(base, [_entry("S4_decode.json", "bench_decode_gap.py"), _entry("S7_cpu.json", "bench_cpu.py")])
    out = tmp_path / "out"
    ran = []
    assert Q.replay(str(base), str(out), gpu=False, runner=lambda cmd, **kw: ran.append(cmd) or 0) == 0
    assert len(ran) == 1
    cmd = ran[0]
    target = os.path.join(str(out), "S7_cpu.json")
    assert os.path.basename(cmd[1]) == "bench_run.py" and cmd[2:4] == ["--result", target]
    assert os.path.basename(cmd[5]) == "bench_cpu.py" and cmd[6:] == ["--threads", "2", "--json", target]
    skipped = json.loads((out / Q.SKIPPED).read_text())
    assert list(skipped) == ["S4"] and "GPU" in skipped["S4"]
    # with a GPU both run; --only leaves the rest out and says so
    ran.clear()
    assert Q.replay(str(base), str(tmp_path / "out2"), only=["S4"], gpu=True,
                    runner=lambda cmd, **kw: ran.append(cmd) or 0) == 0
    assert [os.path.basename(c[5]) for c in ran] == ["bench_decode_gap.py"]
    assert "not selected" in json.loads((tmp_path / "out2" / Q.SKIPPED).read_text())["S7"]
    # a failing bench command is counted
    assert Q.replay(str(base), str(tmp_path / "out3"), gpu=True, runner=lambda cmd, **kw: 3) == 2


def test_hidden_devices_mean_no_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert Q.has_gpu() is False
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert Q.has_gpu() is False


def test_the_recorded_passes_in_this_tree_pass_the_gate():
    """The real records: the newest pass, rated again under this checkout's rules, keeps every group
    its INDEX called QUOTABLE, and against the pass before it loses none."""
    if len(Q.recorded_passes()) < 2:
        pytest.skip("fewer than two recorded passes in results/bench")
    assert Q.main(["check", "latest", "--revalidate", "--baseline", "self"]) == 0
    assert Q.main(["check", "latest", "--revalidate"]) == 0


def test_the_workflow_runs_the_gate_on_free_runners_only():
    text = open(WORKFLOW, encoding="utf-8").read()
    assert "scripts/quotable_gate.py check latest --revalidate" in text
    assert "tests/test_quotable_gate.py" in text
    assert "schedule:" in text and "workflow_dispatch:" in text
    runs_on = [line.split("runs-on:", 1)[1].strip() for line in text.splitlines() if "runs-on:" in line]
    # GitHub hosted standard runners or the owner's own self hosted machine; never a paid larger runner
    assert runs_on and all(r == "ubuntu-latest" or r.startswith("[self-hosted") for r in runs_on), runs_on
    # the GPU job only runs when asked for (an input or a repository variable), and skips without a GPU
    assert "inputs.gpu" in text and "vars.TRUESTAR_GPU_GATE" in text
    assert "scripts/quotable_gate.py replay" in text
