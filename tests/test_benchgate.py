"""The bench gate (scripts/benchspec.py preflight / pin_fp32 / gate_row, scripts/bench_run.py --result):

* a row refuses to start on a GPU above benchspec.IDLE_UTIL percent busy or held by another process
  (the bench's own processes excluded): clear message, exit status REFUSE_EXIT, nothing written;
* TF32 is pinned off ONCE in the script's process; a gated Row or case never changes the flags, it
  records them (per side for a Row) against what the row declares, and validate() judges TF32 from the
  real flag values per row;
* a result file older than the run is moved aside, never restamped (run nonce, file time); a refusal
  in a case child refuses the run; the end of the run is checked for a busy or shared GPU;
* every result file the harness writes is one JSON object with the rows in a list field, each row
  carrying the clock lock and versions; a JSON lines file or a bare list is named as not quotable.

nvidia-smi is mocked: in process through benchspec._run, end to end through a fake nvidia-smi on PATH.
"""

import json
import os
import stat
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import benchspec as B  # noqa: E402
import bench_run as R  # noqa: E402
import truestar_bench_stop as ST  # noqa: E402


def _table(rows):
    head = ["+---+", "| Processes: |", "|  GPU   GI   CI  PID   Type   Process name   GPU Memory |", "|===|"]
    return "\n".join(head + [f"|    0   N/A  N/A  {pid}  {kind}   {name}   N/A |" for pid, kind, name in rows])


class FakeSmi:
    """Answers the nvidia-smi calls benchspec makes. ``utils`` is consumed one value per read (the
    last one repeats); ``procs`` is [(pid, type, name, used_mib or None)]."""

    def __init__(self, utils=(0.0,), procs=()):
        self.utils = list(utils)
        self.procs = list(procs)

    def __call__(self, cmd, timeout=10.0):
        args = cmd[1:]
        if args == ["-L"]:
            return "GPU 0: Fake GPU (UUID: GPU-0)"
        if not args:
            return _table([(p, k, n) for p, k, n, _ in self.procs])
        a = args[0]
        if a.startswith("--query-gpu=utilization.gpu"):
            u = self.utils.pop(0) if len(self.utils) > 1 else self.utils[0]
            return f"{u:g}"
        if a.startswith("--query-gpu=clocks.sm"):
            return f"2392, 14001, 60.0, 40, {self.utils[0]:g}"
        if a.startswith("--query-gpu=driver_version"):
            return "591.44"
        if a.startswith("--query-compute-apps=pid,process_name,used_memory"):
            return "\n".join(f"{p}, C:\\x\\{n}, {'[N/A]' if m is None else m}" for p, _, n, m in self.procs)
        if a.startswith("--query-compute-apps"):
            return "\n".join(f"{p}, {n}" for p, _, n, _ in self.procs)
        return ""


def _clear_gate_env(monkeypatch):
    """Unset the gate's variables for one test and give their old values back after it, also when the
    test sets them in process (benchspec.register_gate_process, called by every gated Row). A bare
    delenv of an unset name records nothing to undo, so a value set later in the test outlived it and
    reached every later test of the worker (an unknown TRUESTAR_ name for `truestar switches --strict`)."""
    for k in (B.GATE_ENV, B.GATE_PIDS_ENV, B.GATE_SCRIPT_ENV, B.PINNED_PID_ENV, B.NONCE_ENV):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)


@pytest.fixture
def smi(monkeypatch):
    _clear_gate_env(monkeypatch)

    def install(**kw):
        fake = FakeSmi(**kw)
        monkeypatch.setattr(B, "_run", fake)
        return fake
    return install


def test_an_idle_unshared_gpu_starts_the_row(smi):
    smi(utils=[1.0], procs=[(4242, "C+G", "dwm.exe", None), (4243, "C+G", "chrome.exe", None)])
    rec = B.preflight(settle_s=0, poll_s=0)
    assert rec["ok"] is True and rec["util_pct"] == 1.0 and rec["other_holders"] == []
    assert rec["desktop_holders"] == 2
    assert "dwm.exe" not in json.dumps(rec)   # desktop programs are counted, never named


def test_a_busy_gpu_refuses_with_a_clear_reason_and_exit_status(smi):
    smi(utils=[37.0])
    with pytest.raises(B.GpuBusy) as e:
        B.preflight(settle_s=0, poll_s=0)
    assert e.value.code == B.REFUSE_EXIT != 0
    assert "37% busy" in e.value.reason and "Nothing was written" in e.value.reason


def test_the_busy_line_is_five_percent():
    assert B.IDLE_UTIL == 5


def test_six_percent_refuses_five_percent_starts(smi):
    smi(utils=[6.0])
    with pytest.raises(B.GpuBusy):
        B.preflight(settle_s=0, poll_s=0)
    smi(utils=[5.0])
    assert B.preflight(settle_s=0, poll_s=0)["ok"]


@pytest.mark.parametrize("proc", [
    (777001, "C", "trainer.exe", None),          # a pure compute context
    (777002, "C+G", "python.exe", None),         # any Python process
    (777003, None, "worker", 812.0),             # memory in use, type unknown (not in the table)
])
def test_another_process_holding_the_gpu_refuses(smi, proc):
    smi(utils=[0.0], procs=[proc])
    with pytest.raises(B.GpuBusy) as e:
        B.preflight(settle_s=0, poll_s=0)
    assert "another process holds the GPU" in e.value.reason and str(proc[0]) in e.value.reason


def test_the_bench_itself_and_its_parent_gate_process_are_excluded(smi, monkeypatch):
    parent = 999123
    monkeypatch.setenv(B.GATE_PIDS_ENV, str(parent))
    smi(utils=[0.0], procs=[(os.getpid(), "C", "python.exe", 300.0), (parent, "C", "python.exe", 200.0)])
    rec = B.preflight(settle_s=0, poll_s=0)
    assert rec["ok"] and set(rec["own_pids"]) >= {os.getpid(), parent}


def test_a_row_waits_for_the_gpu_to_settle_then_starts(smi):
    smi(utils=[60.0, 30.0, 2.0])
    rec = B.preflight(settle_s=30, poll_s=0)
    assert rec["ok"] and rec["util_pct"] == 2.0


def test_no_gpu_means_no_refusal(monkeypatch):
    monkeypatch.setattr(B, "_run", lambda cmd, timeout=10.0: "")
    rec = B.preflight(settle_s=0, poll_s=0)
    assert rec["ok"] is True and rec["gpu"] is False


NO_DRIVER = ("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure "
             "that the latest NVIDIA driver is installed and running.")


def test_an_nvidia_smi_without_a_driver_is_no_gpu(monkeypatch):
    """A GPU machine image on a CPU host: nvidia-smi prints its driver error on stdout for every
    query (and exits 9). Fails before: preflight took the text of ``-L`` for a GPU and refused with
    "GPU utilization unreadable" (tests/test_benchspec.py::test_wrapper_sidecar_and_publish on the
    shared CPU test box and on CPU boxes built from the GPU image)."""
    monkeypatch.delenv(B.GATE_PIDS_ENV, raising=False)
    monkeypatch.setattr(B, "_run", lambda cmd, timeout=10.0: NO_DRIVER if cmd[0] == "nvidia-smi" else "")
    rec = B.preflight(settle_s=0, poll_s=0)
    assert rec["ok"] is True and rec["gpu"] is False
    assert B.end_check(settle_s=0, poll_s=0)["gpu"] is False


def test_a_listed_gpu_whose_utilization_is_unreadable_still_refuses(monkeypatch):
    monkeypatch.delenv(B.GATE_PIDS_ENV, raising=False)
    monkeypatch.setattr(B, "_run", lambda cmd, timeout=10.0:
                        "GPU 0: Fake GPU (UUID: GPU-0)" if cmd[1:] == ["-L"] else "")
    with pytest.raises(B.GpuBusy) as e:
        B.preflight(settle_s=0, poll_s=0)
    assert "GPU utilization unreadable" in e.value.reason


def test_the_refusal_is_not_swallowed_by_a_script_that_catches_exceptions(smi):
    smi(utils=[90.0])
    with pytest.raises(SystemExit):
        try:
            B.preflight(settle_s=0, poll_s=0)
        except Exception:          # bench_train_amp.py style per case handler
            pytest.fail("the refusal was caught as an ordinary failure")


def test_a_gated_row_refuses_before_its_first_sample(smi, monkeypatch):
    monkeypatch.setenv(B.GATE_ENV, "1")
    monkeypatch.setenv(B.SETTLE_ENV, "0")
    smi(utils=[50.0])
    with pytest.raises(B.GpuBusy):
        ST.Row(["truestar", "eager"], truestar=["truestar"], max_rounds=2, min_rounds=2, adaptive=False)


def test_a_gated_row_test_gives_the_gate_variables_back():
    """A gated Row registers its process in os.environ (GATE_ENV, GATE_PIDS_ENV). Fails before: the smi
    fixture deleted the unset names with delenv, which records no undo, so TRUESTAR_BENCH_GATE_PIDS
    outlived the test and `truestar switches --id --strict` in tests/test_doc_shell_blocks.py later in
    the same worker refused with TS2402."""
    names = (B.GATE_ENV, B.GATE_PIDS_ENV)
    before = {k: os.environ.get(k) for k in names}
    with pytest.MonkeyPatch.context() as mp:
        _clear_gate_env(mp)
        B.register_gate_process()
        assert os.environ.get(B.GATE_PIDS_ENV)
    assert {k: os.environ.get(k) for k in names} == before


def _tf32(torch, on):
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on
    torch.set_float32_matmul_precision("high" if on else "highest")


def _row_run(**kw):
    row = ST.Row(["truestar", "cublas"], truestar=["truestar"], max_rounds=2, min_rounds=2, adaptive=False, **kw)
    for order in row.rounds(seed=0):
        row.add_round({n: [1.0] for n in order})
    return row.result()


def test_a_gated_tf32_row_keeps_tf32_on_and_records_it_per_side(smi, monkeypatch):
    """R21-H1: the Row never turns TF32 off; a declared TF32 row records TF32 on for every side
    (the cuBLAS baseline ran under the same setting as the Truestar side)."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv(B.GATE_ENV, "1")
    monkeypatch.setenv(B.SETTLE_ENV, "0")
    smi(utils=[0.0])
    _tf32(torch, True)
    try:
        res = _row_run(tf32=True, side_precision={"truestar": "tf32"})
        assert torch.backends.cuda.matmul.allow_tf32 is True and torch.backends.cudnn.allow_tf32 is True
        assert res["preflight"]["ok"] is True and res["preflight"]["tf32"]["matmul"] is True
        assert res["preflight"]["tf32_declared"] is True
        p = res["precision"]
        assert p["tf32_declared"] is True and p["tf32_matches"] is True
        assert p["sides"]["cublas"]["tf32_matmul_cudnn"] == [[True, True]]
        assert p["sides"]["truestar"]["own_precision"] == "tf32"
    finally:
        _tf32(torch, False)
        torch.backends.cudnn.allow_tf32 = True   # torch's default, for the tests after this one


def test_a_float32_row_under_tf32_is_recorded_as_a_mismatch_and_named(smi, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv(B.GATE_ENV, "1")
    monkeypatch.setenv(B.SETTLE_ENV, "0")
    smi(utils=[0.0])
    _tf32(torch, True)
    try:
        res = _row_run()
    finally:
        _tf32(torch, False)
        torch.backends.cudnn.allow_tf32 = True
    assert res["precision"]["tf32_matches"] is False
    doc = _gated(_env())
    doc["rows"] = [{"samples_ms": [1.0], "stop": res}]
    why = B.validate(doc)
    assert any("not labelled tf32" in w for w in why) and any("does not match its declaration" in w for w in why), why


def test_a_float32_row_with_tf32_off_matches(smi, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv(B.GATE_ENV, "1")
    monkeypatch.setenv(B.SETTLE_ENV, "0")
    smi(utils=[0.0])
    _tf32(torch, False)
    try:
        res = _row_run()
    finally:
        torch.backends.cudnn.allow_tf32 = True
    assert res["precision"]["tf32_matches"] is True
    assert res["precision"]["sides"]["cublas"]["tf32_matmul_cudnn"] == [[False, False]]


def test_tf32_state_reads_real_torch_flag_values():
    """R21-H2: judged from the values torch reports, whichever API set them."""
    torch = pytest.importorskip("torch")
    try:
        _tf32(torch, False)
        st = B.tf32_state(B._flags())
        assert st == {"matmul": False, "cudnn": False, "on": False}, B._flags()
        torch.backends.cuda.matmul.allow_tf32 = True
        assert B.tf32_state(B._flags())["matmul"] is True, B._flags()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("high")
        assert B.tf32_state(B._flags())["matmul"] is True, B._flags()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = True
        assert B.tf32_state(B._flags()) == {"matmul": False, "cudnn": True, "on": True}, B._flags()
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            assert B.tf32_state(B._flags())["matmul"] is True, B._flags()
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            assert B.tf32_state(B._flags())["matmul"] is False, B._flags()
    finally:
        _tf32(torch, False)
        torch.backends.cudnn.allow_tf32 = True


@pytest.mark.parametrize("flags,on", [
    ({"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, False),
    ({"matmul.allow_tf32": False, "float32_matmul_precision": "high", "cudnn.allow_tf32": False}, True),
    ({"matmul.allow_tf32": "unreadable: RuntimeError", "matmul.fp32_precision": "tf32", "cudnn.allow_tf32": False}, True),
    ({"matmul.allow_tf32": False, "matmul.fp32_precision": "none", "fp32_precision": "tf32",
      "cudnn.allow_tf32": False}, True),
    ({"matmul.allow_tf32": False, "cudnn.allow_tf32": False, "cudnn.conv.fp32_precision": "tf32"}, True),
    ({"matmul.allow_tf32": "unreadable: RuntimeError", "cudnn.allow_tf32": False}, None),
])
def test_tf32_state_from_recorded_values(flags, on):
    assert B.tf32_state(flags)["on"] is on


def test_a_tf32_string_in_argv_or_flags_is_not_a_label():
    env = _env(flags={"matmul.allow_tf32": True, "cudnn.allow_tf32": False, "matmul.fp32_precision": "tf32"})
    doc = _gated(env)
    doc["benchspec"]["argv"] = ["--precision", "tf32"]
    assert any("TF32" in w for w in B.validate(doc))


def test_a_row_label_excuses_only_its_own_records():
    on = {"matmul.allow_tf32": True, "cudnn.allow_tf32": True, "float32_matmul_precision": "high"}
    doc = _gated(_env())
    doc["rows"] = [{"precision": "tf32", "samples_ms": [1.0], "preflight": dict(PREFLIGHT_OK, flags=on)},
                   {"precision": "fp32", "samples_ms": [1.0], "preflight": dict(PREFLIGHT_OK, flags=on)}]
    why = B.validate(doc)
    assert any("not labelled tf32" in w for w in why), why
    doc["rows"] = doc["rows"][:1]
    assert not any("TF32" in w for w in B.validate(doc)), B.validate(doc)


def test_a_row_labelled_tf32_that_ran_torch_with_tf32_off_is_named():
    off = {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}
    doc = _gated(_env())
    doc["rows"] = [{"mode": "tf32", "samples_ms": [1.0], "precision_state": {"flags": off}}]
    assert any("labelled tf32 ran with TF32 off" in w for w in B.validate(doc))


def test_a_file_level_tf32_record_needs_every_row_labelled():
    on = {"matmul.allow_tf32": True, "cudnn.allow_tf32": True}
    doc = _gated(_env(flags=on))
    doc["rows"] = [{"precision": "tf32", "samples_ms": [1.0]}]
    assert not any("TF32" in w for w in B.validate(doc)), B.validate(doc)
    doc["rows"].append({"precision": "fp32", "samples_ms": [1.0]})
    assert any("file's environment" in w for w in B.validate(doc))


def test_a_child_process_on_torch_defaults_is_pinned_once_and_a_tf32_setting_is_left_alone(smi, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv(B.GATE_ENV, "1")
    monkeypatch.setenv(B.SETTLE_ENV, "0")
    monkeypatch.setenv(B.PINNED_PID_ENV, str(os.getpid() + 1))   # pinned in another (the parent) process
    smi(utils=[0.0])
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        monkeypatch.setitem(B._PIN_DONE, "pid", None)
        rec = B.gate_row()
        assert rec["pinned_in_child"] is False and torch.backends.cuda.matmul.allow_tf32 is True
        _tf32(torch, False)
        torch.backends.cudnn.allow_tf32 = True                     # torch's defaults
        monkeypatch.setitem(B._PIN_DONE, "pid", None)
        rec = B.gate_row(tf32=True)
        assert rec["pinned_in_child"] is False and torch.backends.cudnn.allow_tf32 is True
        monkeypatch.setitem(B._PIN_DONE, "pid", None)
        rec = B.gate_row()
        assert rec["pinned_in_child"] is True and torch.backends.cudnn.allow_tf32 is False
        assert rec["tf32"]["on"] is False
        torch.backends.cudnn.allow_tf32 = True
        assert B.gate_row()["pinned_in_child"] is False             # once per process
    finally:
        _tf32(torch, False)
        torch.backends.cudnn.allow_tf32 = True


def test_check_child_refuses_inside_the_gate_only(monkeypatch):
    monkeypatch.delenv(B.GATE_ENV, raising=False)
    B.check_child(B.REFUSE_EXIT, "case x")
    monkeypatch.setenv(B.GATE_ENV, "1")
    B.check_child(0, "case x")
    B.check_child(1, "case x")
    with pytest.raises(B.GpuBusy):
        B.check_child(B.REFUSE_EXIT, "case x")


def test_a_row_recording_a_refused_child_is_named():
    doc = _gated(_env())
    doc["rows"].append({"case": "bfloat16,64,1024,1", "failed": "exit code 69"})
    assert any("refused case" in w for w in B.validate(doc))


def test_the_end_of_the_run_is_checked():
    doc = _gated(_env())
    doc["benchspec"]["env_end"] = _env(gpu_sample={"sm_mhz": 2392.0, "util_pct": 97.0})
    assert any("busy at the end of the run" in w for w in B.validate(doc))
    doc = _gated(_env())
    doc["benchspec"]["end_check"] = {"ok": False, "gpu": True, "util_pct": 3.0,
                                     "other_holders": [{"name": "python.exe", "pid": 7, "type": "C"}]}
    assert any("end of the run the GPU was busy or shared" in w and "python.exe" in w for w in B.validate(doc))
    doc = _gated(_env())
    del doc["benchspec"]["end_check"]
    assert any("no end of run check" in w for w in B.validate(doc))


def test_a_stamp_without_this_runs_nonce_is_named():
    doc = _gated(_env())
    del doc["benchspec"]["run_nonce"]
    assert any("stale or older file" in w for w in B.validate(doc))
    doc = _gated(_env(truestar_switches={B.NONCE_ENV: "another"}))
    assert any("another harness run" in w for w in B.validate(doc))


def test_a_script_timing_rows_without_row_needs_a_case_preflight():
    doc = _gated(_env(script="bench_conv_bwd.py"))
    doc["benchspec"]["script"] = "bench_conv_bwd.py"
    assert any("no per case preflight" in w for w in B.validate(doc))
    doc["rows"][0]["preflight"] = dict(PREFLIGHT_OK, case="fp32 wgrad l1_3x3", flags={
        "matmul.allow_tf32": False, "cudnn.allow_tf32": False})
    assert not any("per case" in w for w in B.validate(doc)), B.validate(doc)


@pytest.mark.parametrize("script", ["bench_compile_cold.py", "bench_conv_bwd.py", "bench_dataloader.py",
                                    "bench_hostpath.py", "bench_train.py", "moe_routed_bench.py"])
def test_every_gate_script_without_row_calls_gate_case(script):
    """R21-M1: each gate script that times rows without truestar_bench_stop.Row checks per case."""
    assert B.GATE[script]["stamp"] == "wrapper"
    with open(os.path.join(SCRIPTS, script), encoding="utf-8") as f:
        assert "BS.gate_case(" in f.read()


def test_outside_the_gate_a_row_does_not_check(monkeypatch):
    monkeypatch.delenv(B.GATE_ENV, raising=False)
    # the gate's own checks must not run; the row's environment record (git, a GPU sample) still
    # reads its tools. Trapping every B._run made this pass only after an earlier test in the same
    # worker had filled benchspec's environment cache and its 2 s GPU sample (alone it failed in _git)
    for name in ("gate_row", "preflight"):
        monkeypatch.setattr(B, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} ran outside the gate"))
    row = ST.Row(["truestar", "eager"], truestar=["truestar"], max_rounds=2, min_rounds=2, adaptive=False)
    assert row.preflight is None


# validate: one object, versions, preflight -------------------------------------------------------

def _env(**over):
    e = {"spec_version": 1, "git_commit": "abc", "git_dirty": False, "gpu": "NVIDIA GeForce RTX 5070 Ti",
         "flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}, "script": "bench_train_amp.py",
         "clock_lock_mhz": 2400.0, "verify_mode": "first", "chicago_time": "2026-12-01T01:30:00-06:00",
         "torch": "2.11.0", "triton": "3.7.1", "driver": "591.44",
         "gpu_sample": {"sm_mhz": 2392.0, "util_pct": 0.0}}
    e.update(over)
    return e


def _gated(env):
    return {"rows": [{"samples_ms": [1.0, 1.1, 1.0, 1.2, 1.1]}], "benchspec": {"script": env["script"], "env_start": env,
            "preflight": dict(PREFLIGHT_OK), "exit_status": 0, "run_nonce": "n1",
            "result_written_this_run": True, "end_check": {"ok": True, "gpu": True, "util_pct": 0.0,
                                                           "other_holders": []}}}


PREFLIGHT_OK = {"ok": True, "gpu": True, "util_pct": 1.0, "other_holders": [],
                "gpulock": {"held": True, "exclusive": True}, "pc_free_mode": {"enabled": False}}


def test_a_gated_file_is_quotable():
    assert B.validate(_gated(_env())) == []


@pytest.mark.parametrize("key", ["torch", "triton", "driver"])
def test_a_missing_version_is_named(key):
    assert any(f"versions not recorded: {key}" in w for w in B.validate(_gated(_env(**{key: None}))))


def test_a_file_without_a_preflight_record_is_provisional():
    doc = _gated(_env())
    del doc["benchspec"]["preflight"]
    assert any("no GPU preflight record" in w for w in B.validate(doc))


def test_a_failed_script_is_provisional():
    doc = _gated(_env())
    doc["benchspec"]["exit_status"] = 1
    assert any("exited with status 1" in w for w in B.validate(doc))


def test_a_bare_list_and_json_lines_are_not_one_object(tmp_path):
    assert "not one JSON object" in B.validate([{"env": _env()}])[0]
    lst = tmp_path / "list.json"
    lst.write_text(json.dumps([{"samples_ms": [1.0]}]))
    jl = tmp_path / "lines.json"
    jl.write_text('{"a": 1}\n{"b": 2}\n')
    for p in (lst, jl):
        doc, why = B._load_checked(str(p))
        assert why and "not one JSON object" in why[0], why
    assert B.main(["--check", str(jl)]) == 1


# the harness end to end, with a fake nvidia-smi on PATH -----------------------------------------

FAKE = """#!/bin/sh
case "$1" in
  -L) echo "GPU 0: Fake GPU (UUID: GPU-0)";;
  --query-gpu=utilization.gpu*) echo "${FAKE_UTIL:-0}";;
  --query-gpu=clocks.sm*) echo "2392, 14001, 60.0, 40, ${FAKE_UTIL:-0}";;
  --query-gpu=driver_version*) echo "591.44";;
  --query-compute-apps=*) [ -n "$FAKE_APPS" ] && printf '%s\\n' "$FAKE_APPS";;
  "") [ -n "$FAKE_TABLE" ] && printf '%s\\n' "$FAKE_TABLE";;
esac
exit 0
"""


@pytest.fixture
def harness(tmp_path):
    if os.name == "nt":
        pytest.skip("the fake nvidia-smi is a POSIX shell script (these run on the Linux box)")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    smi = bindir / "nvidia-smi"
    smi.write_text(FAKE)
    smi.chmod(smi.stat().st_mode | stat.S_IEXEC)

    def run(script_src, result, extra_env=None, name="bench_toy.py"):
        script = tmp_path / name
        script.write_text(script_src)
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"),
                   PATH=str(bindir) + os.pathsep + os.environ.get("PATH", ""), TRUESTAR_BENCH_SETTLE_S="0")
        for k in (B.GATE_ENV, B.GATE_PIDS_ENV, B.GATE_SCRIPT_ENV):
            env.pop(k, None)
        env.update(extra_env or {})
        return subprocess.run([sys.executable, os.path.join(SCRIPTS, "bench_run.py"), "--result", str(result),
                               "--", str(script)], capture_output=True, text=True, env=env, timeout=300)
    return run


def test_harness_refuses_a_busy_gpu_and_writes_nothing(harness, tmp_path):
    out = tmp_path / "busy.json"
    r = harness(f"open(r'{out}', 'w').write('{{}}')\n", out, {"FAKE_UTIL": "42"})
    assert r.returncode == B.REFUSE_EXIT, r.stdout + r.stderr
    assert "REFUSED" in r.stderr and "42% busy" in r.stderr
    assert not out.exists(), "a refused row wrote a result"


def test_harness_refuses_when_another_process_holds_the_gpu(harness, tmp_path):
    out = tmp_path / "shared.json"
    r = harness("print('ran')\n", out, {"FAKE_APPS": "424242, /usr/bin/python3, 900",
                                        "FAKE_TABLE": "|    0   N/A  N/A    424242      C   python3   900MiB |"})
    assert r.returncode == B.REFUSE_EXIT and "424242" in r.stderr and "ran" not in r.stdout
    assert not out.exists()


def test_a_row_refused_mid_run_removes_what_the_script_wrote(harness, tmp_path):
    out = tmp_path / "mid.json"
    src = (f"import json, benchspec\njson.dump({{'rows': [1]}}, open(r'{out}', 'w'))\n"
           "raise benchspec.GpuBusy('[benchgate] REFUSED (test)')\n")
    r = harness(src, out)
    assert r.returncode == B.REFUSE_EXIT, r.stdout + r.stderr
    assert not out.exists()


@pytest.mark.parametrize("kind", ["list", "lines", "printed", "object"])
def test_harness_writes_one_json_object_with_rows_in_a_list(harness, tmp_path, kind):
    out = tmp_path / f"{kind}.json"
    write = {
        "list": f"json.dump([{{'samples_ms': [1.0, 1.1]}}, {{'samples_ms': [2.0]}}], open(r'{out}', 'w'))",
        "lines": f"open(r'{out}', 'w').write(json.dumps({{'samples_ms': [1.0]}}) + '\\n' + json.dumps({{'samples_ms': [2.0]}}) + '\\n')",
        "printed": "print(json.dumps({'samples_ms': [1.0]})); print('RESULT ' + json.dumps({'samples_ms': [2.0]}))",
        "object": f"json.dump({{'gpu': 'x', 'rows': [{{'samples_ms': [1.0]}}, {{'samples_ms': [2.0]}}]}}, open(r'{out}', 'w'))",
    }[kind]
    src = ("import json, torch\n"
           "flags = {'mm': torch.backends.cuda.matmul.allow_tf32, 'cudnn': torch.backends.cudnn.allow_tf32,\n"
           "         'prec': torch.get_float32_matmul_precision()}\n"
           f"print('FLAGS ' + json.dumps(flags))\n{write}\n")
    r = harness(src, out, {"TRUESTAR_BENCH_CLOCK_LOCK_MHZ": "2400"})
    assert r.returncode == 0, r.stdout + r.stderr
    doc = json.loads(out.read_text())
    assert isinstance(doc, dict) and isinstance(doc["rows"], list) and len(doc["rows"]) == 2, doc
    for row in doc["rows"]:
        g = row["gate_env"]
        assert g["clock_lock_mhz"] == 2400.0 and g["torch"] and "triton" in g and g["driver"] == "591.44"
        assert g["matmul.allow_tf32"] is False and g["cudnn.allow_tf32"] is False
    spec = doc["benchspec"]
    assert spec["preflight"]["ok"] is True and spec["exit_status"] == 0 and spec["tf32_pinned_off"] is True
    assert spec["result_written_this_run"] is True and spec["end_check"]["ok"] is True
    assert spec["run_nonce"] and all(r["gate_env"]["run_nonce"] == spec["run_nonce"] for r in doc["rows"])
    assert spec["env_start"]["truestar_switches"][B.NONCE_ENV] == spec["run_nonce"]
    assert spec["env_start"]["clock_lock_mhz"] == 2400.0 and spec["env_start"]["script"] == "bench_toy.py"
    flags = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("FLAGS "))[6:])
    assert flags == {"mm": False, "cudnn": False, "prec": "highest"}   # pinned in the script's process
    doc2, why = B._load_checked(str(out))
    assert not any("not one JSON object" in w or "preflight" in w or "versions" in w for w in why), why


def test_bench_script_name_skips_runners():
    assert R.bench_script(["D:/t/tools/fpstrict_run.py", "on", "scripts/bench_lumen_gemm.py", "--json", "a.py"]) \
        == "bench_lumen_gemm.py"
    assert R.bench_script(["scripts/bench_cpu.py", "--json", "x.json"]) == "bench_cpu.py"


# the reference PC: valid at any hour under the exclusive lock with PC free mode off -------------------

def test_a_daytime_row_meeting_all_four_conditions_is_quotable():
    for t in ("2026-12-03T14:05:00-06:00", "2026-12-03T09:30:00-06:00", None):
        assert B.validate(_gated(_env(chicago_time=t))) == [], t


@pytest.mark.parametrize("change,needle", [
    (lambda d: d["benchspec"]["preflight"].update(gpulock={"held": True, "exclusive": False}), "lock exclusively"),
    (lambda d: d["benchspec"]["preflight"].pop("gpulock"), "lock exclusively"),
    (lambda d: d["benchspec"]["preflight"].update(pc_free_mode={"enabled": True}), "PC free mode"),
    (lambda d: d["benchspec"]["preflight"].update(pc_free_mode={"enabled": None}), "PC free mode"),
    (lambda d: d["benchspec"]["preflight"].update(util_pct=7.0), "idle GPU"),
    (lambda d: d["benchspec"]["preflight"].update(other_holders=[{"pid": 5, "name": "python.exe"}]), "idle GPU"),
    (lambda d: d["benchspec"].pop("preflight"), "no GPU preflight record"),
    (lambda d: d["benchspec"]["env_start"].update(clock_lock_mhz=None), "clock lock not declared"),
    (lambda d: d["benchspec"]["env_start"].update(gpu_sample={"sm_mhz": 2602.0, "util_pct": 0.0}), "not the locked"),
])
def test_a_daytime_row_missing_one_condition_is_provisional_with_that_reason(change, needle):
    doc = _gated(_env(chicago_time="2026-12-03T14:05:00-06:00"))
    change(doc)
    why = B.validate(doc)
    assert any(needle in w for w in why), why


def test_a_row_without_its_own_preflight_inside_a_gated_file_is_provisional():
    doc = _gated(_env())
    doc["rows"][0]["stop"] = {"env_start": _env(), "raw": {s: [[1.0]] * 5 for s in ("truestar", "eager", "eager_graph", "compile", "autotune")}, "rounds_used": 5}
    assert any("without its own preflight" in w for w in B.validate(doc))
    doc["rows"][0]["stop"]["preflight"] = dict(PREFLIGHT_OK)
    assert B.validate(doc) == []


def test_off_the_reference_pc_the_lock_and_free_mode_are_not_required():
    doc = _gated(_env(gpu="NVIDIA GeForce RTX 5060 Laptop GPU", clock_lock_mhz=2000.0,
                      gpu_sample={"sm_mhz": 2000.0, "util_pct": 0.0}))
    doc["benchspec"]["preflight"] = {"ok": True, "gpu": True, "util_pct": 0.0, "other_holders": []}
    assert B.validate(doc) == []


def test_lock_and_free_mode_are_read_from_gpulock_files(tmp_path, monkeypatch):
    lock = tmp_path / "gpu.lock"
    lock.write_text("4242 extra")
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "pc_free_mode.json").write_text(json.dumps({"enabled": False}))
    monkeypatch.setenv("GPULOCK_FILE", str(lock))
    monkeypatch.setenv("GPULOCK_TOKEN", "4242/777")
    monkeypatch.setenv("GPULOCK_PY", str(tools / "gpulock.py"))
    monkeypatch.delenv("GPULOCK_SLOT", raising=False)
    monkeypatch.delenv("GPULOCK_PC_FREE_FILE", raising=False)
    assert B.gpulock_state()["exclusive"] is True and B.pc_free_state()["enabled"] is False
    (tmp_path / "gpu.lock.open").write_text("x")          # the holder lets test slots in: not exclusive
    assert B.gpulock_state()["exclusive"] is False
    os.remove(tmp_path / "gpu.lock.open")
    monkeypatch.setenv("GPULOCK_SLOT", "2")                # a shared test slot
    assert B.gpulock_state()["exclusive"] is False
    monkeypatch.delenv("GPULOCK_SLOT")
    lock.write_text("9999")                                # another job holds the lock
    assert B.gpulock_state()["exclusive"] is False
    monkeypatch.delenv("GPULOCK_TOKEN")                    # not under gpulock at all
    st = B.gpulock_state()
    assert st["held"] is False and st["exclusive"] is False
    (tools / "pc_free_mode.json").write_text(json.dumps({"enabled": True}))
    assert B.pc_free_state()["enabled"] is True


def test_the_preflight_record_carries_lock_and_free_mode(smi, monkeypatch):
    smi(utils=[0.0])
    for k in ("GPULOCK_TOKEN", "GPULOCK_PY", "GPULOCK_PC_FREE_FILE", "GPULOCK_FILE"):
        monkeypatch.delenv(k, raising=False)
    rec = B.preflight(settle_s=0, poll_s=0)
    assert rec["gpulock"]["exclusive"] is False and rec["pc_free_mode"]["enabled"] is None


def test_night_is_only_a_schedule():
    body = open(os.path.join(SCRIPTS, "benchspec.py"), encoding="utf-8").read().split("def validate(")[1]
    body = body.split("\ndef ")[0]
    assert "_in_night(" not in body and "night window" not in body


def test_harness_moves_a_stale_result_aside_and_does_not_restamp_it(harness, tmp_path):
    """R21-M2: a rerun whose script writes nothing leaves no result; the old file is kept aside."""
    out = tmp_path / "stale.json"
    out.write_text(json.dumps({"rows": [{"stale_row": True, "samples_ms": [9.9]}]}))
    r = harness("print('script skipped everything')\n", out)
    assert r.returncode != 0 and not out.exists(), (r.returncode, r.stderr)
    kept = list(tmp_path.glob("stale.prev-*.json"))
    assert len(kept) == 1 and "stale_row" in kept[0].read_text() and "benchspec" not in kept[0].read_text()


def test_harness_appending_script_gets_only_this_runs_rows(harness, tmp_path):
    out = tmp_path / "lines.json"
    out.write_text(json.dumps({"old": True, "samples_ms": [9.9]}) + "\n")
    line = "json.dumps({'samples_ms': [1.0]}) + '\\n'"
    r = harness(f"import json\nf = open(r'{out}', 'a')\nf.write({line})\nf.write({line})\nf.close()\n", out)
    assert r.returncode == 0, r.stderr
    doc = json.loads(out.read_text())
    assert [x.get("old") for x in doc["rows"]] == [None, None] and doc["benchspec"]["rows_from"] == "file"


def test_harness_refuses_when_a_case_child_was_refused(harness, tmp_path):
    """R21-M3: a script that records a refused case child and carries on: no result, exit 69."""
    out = tmp_path / "iso.json"
    src = ("import json, subprocess, sys\n"
           "c = subprocess.run([sys.executable, '-c', 'import benchspec; raise benchspec.GpuBusy(\"x\")'])\n"
           f"json.dump({{'rows': [{{'case': 'refused', 'failed': 'exit code %d' % c.returncode}}, "
           f"{{'case': 'ok', 'samples_ms': [1.0]}}]}}, open(r'{out}', 'w'))\n")
    r = harness(src, out, {"PYTHONPATH": os.path.join(ROOT, "src") + os.pathsep + SCRIPTS})
    assert r.returncode == B.REFUSE_EXIT and not out.exists(), (r.returncode, r.stderr)


def test_harness_refuses_when_a_child_printed_a_refusal(harness, tmp_path):
    out = tmp_path / "grand.json"
    src = ("import json, subprocess, sys\n"
           "subprocess.run([sys.executable, '-c', 'import sys; print(\"[benchgate] REFUSED to start the row\", file=sys.stderr); sys.exit(69)'])\n"
           f"json.dump({{'rows': [{{'samples_ms': [1.0]}}]}}, open(r'{out}', 'w'))\n")
    r = harness(src, out)
    assert r.returncode == B.REFUSE_EXIT and not out.exists(), (r.returncode, r.stderr)


# bench_train.py: raw per step samples (its rows were PROVISIONAL for "no raw samples") ------------

def _bench_train():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bench_train_under_test", os.path.join(SCRIPTS, "bench_train.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cpu_timer():
    import time as _t

    def timer(f):
        t0 = _t.perf_counter()
        f()
        return (_t.perf_counter() - t0) * 1e3
    return timer


def _train_doc(rows):
    env = _env(script="bench_train.py")
    doc = R.one_object(None, rows + [{"flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False},
                                      "gpu": env["gpu"], "torch": env["torch"]}])
    doc["benchspec"] = _gated(env)["benchspec"]
    doc["benchspec"]["script"] = "bench_train.py"
    return doc


def test_bench_train_rows_carry_raw_per_step_samples_and_are_quotable():
    BT = _bench_train()
    raw = BT.time_sides({"truestar": lambda: sum(range(200)), "eager": lambda: sum(range(400)),
                         "eager_graph": lambda: sum(range(300)), "compile": lambda: sum(range(250)),
                         "autotune": lambda: sum(range(220))}, rounds=5, reps=4, timer=_cpu_timer())
    assert set(raw) == {"truestar", "eager", "eager_graph", "compile", "autotune"}
    assert all(len(r) == 5 and all(len(x) == 4 for x in r) for r in raw.values())
    pre = dict(PREFLIGHT_OK, case="mlp b64 sgd", flags={"matmul.allow_tf32": False, "cudnn.allow_tf32": False})
    gate = {"preflight": pre, "precision_state": {"flags": {"matmul.allow_tf32": False, "cudnn.allow_tf32": False}}}
    rows = BT.side_rows(raw, {"model": "mlp", "batch": 64, "opt": "sgd", "tf32": False, "group": False},
                        gate=gate)
    for row in rows:
        flat = [v for r in raw[row["side"]] for v in r]
        assert row["raw"] == raw[row["side"]] and row["raw_unit"] == "ms" and row["n"] == 20
        assert row["median_ms"] == round(BT.statistics.median(flat), 3) and row["min_ms"] == round(min(flat), 3)
    doc = json.loads(json.dumps(_train_doc(rows)))     # as bench_run.py writes it
    assert B.validate(doc) == [], B.validate(doc)
    # the rows as bench_train.py printed them before (summary only): PROVISIONAL for that one reason
    old = json.loads(json.dumps(doc))
    for row in old["rows"]:
        row.pop("raw", None)
    assert B.validate(old) == ["no raw samples or rounds in the file"], B.validate(old)


def test_bench_train_raw_samples_through_the_harness(harness, tmp_path):
    """CPU dry run: bench_train's own time_sides / side_rows inside scripts/bench_run.py (fake
    nvidia-smi), per case preflight from benchspec.gate_case; the file has the raw samples and no
    raw sample, preflight or per case reason."""
    out = tmp_path / "train.json"
    src = ("import importlib.util, json, time, benchspec as BS\n"
           f"spec = importlib.util.spec_from_file_location('bt', r'{os.path.join(SCRIPTS, 'bench_train.py')}')\n"
           "BT = importlib.util.module_from_spec(spec); spec.loader.exec_module(BT)\n"
           "def timer(f):\n    t0 = time.perf_counter(); f(); return (time.perf_counter() - t0) * 1e3\n"
           "pre = BS.gate_case('mlp b8 sgd', tf32=False)\n"
           "raw = BT.time_sides({'truestar': lambda: sum(range(300)), 'eager': lambda: sum(range(600)), 'eager_graph': lambda: sum(range(500)), 'compile': lambda: sum(range(400)), 'autotune': lambda: sum(range(350))}, 2, 3, timer=timer)\n"
           "gate = {'preflight': pre, 'precision_state': BS.precision_state()}\n"
           "for row in BT.side_rows(raw, {'model': 'mlp', 'batch': 8, 'opt': 'sgd', 'tf32': False, 'group': False}, gate=gate):\n"
           "    print(json.dumps(row), flush=True)\n")
    r = harness(src, out, {"TRUESTAR_BENCH_CLOCK_LOCK_MHZ": "2392"}, name="bench_train_dry.py")
    assert r.returncode == 0, r.stdout + r.stderr
    doc = json.loads(out.read_text())
    rows = [x for x in doc["rows"] if "side" in x]
    assert {x["side"] for x in rows} == {"truestar", "eager", "eager_graph", "compile", "autotune"}
    for x in rows:
        assert len(x["raw"]) == 2 and all(len(rr) == 3 for rr in x["raw"]) and x["n"] == 6
        assert x["preflight"]["ok"] is True and x["preflight"]["case"] == "mlp b8 sgd"
    doc["benchspec"]["script"] = "bench_train.py"   # judged as the gate script it stands in for
    why = B.validate(doc)
    assert not any("raw samples" in w or "preflight" in w or "per case" in w or "TF32" in w or "required side" in w
                   for w in why), why


# R21-L16: fewer than MIN_ROUNDS raw rounds in any row is PROVISIONAL, for every bench kind --------

def _full_sides(script):
    """One measured side and one side of every required baseline class of the script (SIDES)."""
    sp = B.SIDES[script]
    other = "truestar_x@cold" if len(sp.get("row_side", ())) > 1 else "truestar_x"
    pick = [(sp["measured"][0] if sp["measured"][0] != "@other" else other)]
    pick += [sp[c][0] for c in B.REQUIRED[B.GATE[script]["kind"]]]
    return [n.replace("*", "x") for n in pick]


def _per_side_rows(script, n):
    sp = B.SIDES.get(script, {})
    keys, grp = sp.get("row_side", ("side",)), sp.get("row_group", ())
    rows = []
    for side in _full_sides(script):
        r = {k: "g" for k in grp}
        r.update(zip(keys, side.split("@")) if len(keys) > 1 else {keys[0]: side})
        r["raw"] = [[1.0, 1.1]] * n
        rows.append(r)
    return rows


def _rows_with_rounds(layout, n, script="bench_train.py"):
    if layout == "bench_train":         # one row per side, one list of steps per round
        return _per_side_rows(script, n)
    if layout == "row":                 # truestar_bench_stop.Row result
        return [{"stop": {"env_start": _env(script=script), "raw": {s: [[1.0]] * n for s in _full_sides(script)},
                          "rounds_used": n, "preflight": dict(PREFLIGHT_OK)}}]
    if layout == "flat":                # samples_ms, one sample per round
        return [{"samples_ms": [1.0] * n}]
    if layout == "count":               # a per row median with its count
        return [{"median_ms": 1.0, "samples": n}]
    raise AssertionError(layout)


@pytest.mark.parametrize("layout", ["bench_train", "row", "flat", "count"])
@pytest.mark.parametrize("script", sorted(B.GATE))
def test_a_one_round_file_is_provisional_and_a_five_round_file_can_be_quotable(layout, script):
    assert B.MIN_ROUNDS == 5
    for n, ok in ((1, False), (4, False), (5, True), (8, True)):
        env = _env(script=script, gpu=None) if B.GATE[script]["kind"] == "cpu" else _env(script=script)
        doc = _gated(env)
        doc["rows"] = _rows_with_rounds(layout, n, script)
        for r in doc["rows"]:
            r["preflight"] = dict(PREFLIGHT_OK, case="c", flags={"matmul.allow_tf32": False, "cudnn.allow_tf32": False})
        why = B.validate(json.loads(json.dumps(doc)))
        named = [w for w in why if w.startswith("too few rounds")]
        assert bool(named) is (not ok), (n, why)
        if not ok:
            assert f"{n} raw rounds" in named[0]
        else:
            assert why == [], (n, why)


def test_one_short_row_among_full_ones_makes_the_file_provisional():
    doc = _gated(_env())
    doc["rows"] = _rows_with_rounds("bench_train", 6) + _rows_with_rounds("bench_train", 1)
    assert any("too few rounds: a row has 1 raw rounds" in w for w in B.validate(doc))


def test_bench_train_rounds_1_through_the_harness_is_provisional(harness, tmp_path):
    """bench_train's own time_sides / side_rows with --rounds 1 inside scripts/bench_run.py."""
    out = tmp_path / "r1.json"
    src = ("import importlib.util, json, time, benchspec as BS\n"
           f"spec = importlib.util.spec_from_file_location('bt', r'{os.path.join(SCRIPTS, 'bench_train.py')}')\n"
           "BT = importlib.util.module_from_spec(spec); spec.loader.exec_module(BT)\n"
           "def timer(f):\n    t0 = time.perf_counter(); f(); return (time.perf_counter() - t0) * 1e3\n"
           "pre = BS.gate_case('mlp b8 sgd', tf32=False)\n"
           "raw = BT.time_sides({'truestar': lambda: sum(range(300)), 'eager': lambda: sum(range(600))}, 1, 3, timer=timer)\n"
           "for row in BT.side_rows(raw, {'model': 'mlp'}, gate={'preflight': pre}):\n"
           "    print(json.dumps(row), flush=True)\n")
    r = harness(src, out, {"TRUESTAR_BENCH_CLOCK_LOCK_MHZ": "2392"}, name="bench_train_r1.py")
    assert r.returncode == 0, r.stdout + r.stderr
    doc = json.loads(out.read_text())
    assert any(w.startswith("too few rounds: a row has 1 raw rounds") for w in B.validate(doc)), B.validate(doc)


# every wrapper gate script writes raw samples in the Row layout (one list per round) -----------------

class _FakeEvent:
    """torch.cuda.Event stand in on a CPU box: perf_counter stamps, elapsed in ms."""

    def __init__(self, enable_timing=True):
        self.t = None

    def record(self, *a):
        import time as _t
        self.t = _t.perf_counter()

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return (other.t - self.t) * 1e3


@pytest.fixture
def fake_cuda(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: None)


def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"raw_{name[:-3]}", os.path.join(SCRIPTS, name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _functions_of(name, funcs, ns):
    """Only the named top level functions of a script (moe_routed_bench.py installs transformers at
    import, so its timing functions are taken from the source)."""
    import ast
    with open(os.path.join(SCRIPTS, name), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    mod = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in funcs],
                     type_ignores=[])
    exec(compile(mod, name, "exec"), ns)
    return ns


def _rounds_layout(raw, rounds, per_round):
    assert isinstance(raw, list) and len(raw) == rounds, raw
    assert all(isinstance(r, list) and len(r) == per_round and all(isinstance(v, float) for v in r)
               for r in raw), raw


def _judge(script, rows):
    kind = B.GATE[script]["kind"]
    env = _env(script=script, gpu=None) if kind == "cpu" else _env(script=script)
    doc = _gated(env)
    for r in rows:
        r["preflight"] = dict(PREFLIGHT_OK, case="c", flags={"matmul.allow_tf32": False, "cudnn.allow_tf32": False})
    doc["rows"] = rows
    return B.validate(json.loads(json.dumps(doc, default=str)))


def _work(n):
    return lambda: sum(range(n))


def test_bench_conv_bwd_records_raw_rounds(fake_cuda):
    CV = _load_script("bench_conv_bwd.py")
    for rounds, ok in ((5, True), (1, False)):
        raw = {}
        res = CV.time_sides({"truestar": _work(200), "cudnn": _work(400)}, rounds, 3, raw=raw)
        for k in ("truestar", "cudnn"):
            _rounds_layout(raw[k], rounds, 3)
            assert res[k][0] == CV.statistics.median([v for r in raw[k] for v in r])
        why = _judge("bench_conv_bwd.py", [{"mode": "fp32", "kind": "wgrad", "raw": raw, "raw_unit": "ms",
                                             "ms": {k: list(v) for k, v in res.items()}}])
        assert (why == []) is ok and (ok or any(w.startswith("too few rounds") for w in why)), (rounds, why)
    assert "raw" not in CV.time_sides({"t": _work(10)}, 1, 1)      # no raw dict asked: the old return


def test_moe_routed_bench_records_raw_rounds(fake_cuda):
    import random
    import statistics
    import time
    import torch
    ns = _functions_of("moe_routed_bench.py", {"timed", "warm", "measure"},
                       {"torch": torch, "random": random, "statistics": statistics, "time": time})
    sides = {"ts_kernel": _work(200), "hf_eager": _work(300), "hf_grouped_mm": _work(250), "hf_compile": _work(220)}
    res = ns["measure"](dict(sides, bad=lambda: 1 / 0), 5, 4)
    assert "error" in res["bad"] and "raw" not in res["bad"]
    for k in sides:
        _rounds_layout(res[k]["raw"], 5, 4)
        assert res[k]["n"] == 20 and res[k]["raw_unit"] == "ms"
        assert res[k]["median"] == statistics.median([v for r in res[k]["raw"] for v in r])
    assert any(w.startswith("an arm recorded an error") and "ZeroDivisionError" in w
               for w in _judge("moe_routed_bench.py", [{"family": "mixtral", "train": res}]))
    del res["bad"]
    assert _judge("moe_routed_bench.py", [{"family": "mixtral", "train": res}]) == []
    res3 = ns["measure"]({"ts_eager": _work(200)}, 3, 2)          # the S8 commands' --rounds 3
    assert any(w.startswith("too few rounds: a row has 3") for w in
               _judge("moe_routed_bench.py", [{"family": "mixtral", "train": res3}]))


def test_bench_hostpath_stats_keep_raw_rounds():
    HP = _load_script("bench_hostpath.py")
    s = HP.stats([3.0, 1.0, 2.0, 5.0, 4.0])
    _rounds_layout(s["raw"], 5, 1)
    assert s["raw"] == [[3.0], [1.0], [2.0], [5.0], [4.0]] and s["samples"] == 5 and s["median_us"] == 3.0
    full = {"eager": s, "compile_reduce_overhead": s, "ts_graphed_ring": s}
    assert _judge("bench_hostpath.py", [{"row": "mlp", "times": {"pipelined": full}}]) == []
    assert any("required side(s): measured, compile_reduce_overhead" in w for w in
               _judge("bench_hostpath.py", [{"row": "ladder", "times": {"pipelined": {"eager": s}}}]))
    assert any(w.startswith("too few rounds") for w in
               _judge("bench_hostpath.py", [{"times": {"pipelined": {"eager": HP.stats([1.0, 2.0])}}}]))


def test_bench_cpu_rows_keep_raw_rounds(monkeypatch):
    import torch
    CPU = _load_script("bench_cpu.py")
    x = torch.ones(8)

    def toy(ab):
        return (8,), {"torch eager": lambda: x * 2, "torch.compile": lambda: x * 3, "truestar": lambda: x + x,
                      "skipped arm": "not built"}, None
    monkeypatch.setitem(CPU.CASES, "toy", toy)
    monkeypatch.setattr(CPU, "_fresh_compile", lambda: None)
    rows, _ = CPU.run_case("toy", 6, 2, False)
    timed = [r for r in rows if r["ms"] is not None]
    assert {r["arm"] for r in timed} == {"torch eager", "torch.compile", "truestar"}
    for r in timed:
        _rounds_layout(r["raw"], 6, 1)
        assert r["raw_unit"] == "ms"
        assert abs(r["ms"] - CPU.statistics.median(v for rr in r["raw"] for v in rr)) < 1e-9
    assert "raw" not in next(r for r in rows if r["ms"] is None)
    assert _judge("bench_cpu.py", rows) == []
    no_compile = [r for r in rows if r["arm"] != "torch.compile"] + [
        {"case": "toy", "shape": [8], "arm": "torch.compile", "ms": None, "note": "no C compiler"}]
    assert any("required side(s): compile_default" in w for w in _judge("bench_cpu.py", no_compile))


def test_bench_compile_cold_and_dataloader_raw_rounds():
    CC = _load_script("bench_compile_cold.py")
    xs = [{"first_result_s": 1.5 + i, "verify_s": 0.1, "out_sha256": "a"} for i in range(5)]
    raw = CC.raw_rounds(xs)
    _rounds_layout(raw, 5, 1)
    assert raw[0] == [1.5]
    arms = [("new", "cold"), ("new", "warm"), ("torch_default", "cold"), ("torch_max-autotune", "cold"),
            ("torch_default", "warm")]
    rows = [{"workload": "mlp", "src": a, "phase": ph, "runs": xs, "raw": raw} for a, ph in arms]
    assert _judge("bench_compile_cold.py", rows) == []
    assert any("required side(s): compile_warm_cache" in w
               for w in _judge("bench_compile_cold.py", [r for r in rows if r["phase"] == "cold"]))
    assert any(w.startswith("too few rounds: a row has 3") for w in
               _judge("bench_compile_cold.py", [{"workload": "mlp", "raw": CC.raw_rounds(xs[:3])}]))
    DL = _load_script("bench_dataloader.py")
    rd = DL.raw_rounds({("ts", "numeric", 2): [1e5, 1.1e5, 0.9e5, 1e5, 1.2e5], ("torch", "numeric", 2): [5e4] * 5})
    assert set(rd) == {"numeric/2"} and set(rd["numeric/2"]) == {"ts", "torch"}
    for v in rd["numeric/2"].values():
        _rounds_layout(v, 5, 1)
    assert _judge("bench_dataloader.py", [{"raw": rd, "raw_unit": "samples/s"}]) == []


@pytest.mark.parametrize("script", sorted(s for s, g in B.GATE.items() if g["stamp"] == "wrapper"))
def test_every_wrapper_gate_script_writes_raw_samples(script):
    """Each gate script that times without truestar_bench_stop.Row writes a ``raw`` field."""
    with open(os.path.join(SCRIPTS, script), encoding="utf-8") as f:
        src = f.read()
    assert "raw" in src and ('"raw"' in src or "raw=" in src), script


# scripts/xvendor_programs.py (same bits vs det): a gate script with raw rounds ----------------------

XV = os.path.join(SCRIPTS, "xvendor_programs.py")


def test_xvendor_programs_is_a_strict_gate_script():
    g = B.GATE["xvendor_programs.py"]
    assert g["stamp"] == "wrapper" and g["kind"] == "same_bits"
    assert set(B.REQUIRED["same_bits"]) == set(g["covers"]) and not any(isinstance(v, B.GAP) for v in g["covers"].values())
    with open(XV, encoding="utf-8") as f:
        src = f.read()
    assert "BS.gate_case(" in src


def test_xvendor_time_rounds_keeps_raw_rounds():
    import xvendor_programs as X
    calls = []
    raw = X.time_rounds({"det": lambda: calls.append("d"), "same_bits": lambda: calls.append("s"),
                         "eager": lambda: calls.append("e")}, 5, 4, sync=lambda: None)
    assert set(raw) == {"det", "same_bits", "eager"}
    for v in raw.values():
        assert len(v) == 5 and all(len(r) == 4 and all(isinstance(x, float) for x in r) for r in v)
    assert len(calls) == 3 * (3 + 5 * 4)                       # 3 warm up calls per side, then the rounds
    assert X.median_ms([[1.0, 3.0], [2.0]]) == 2.0


def _xv_doc(rounds):
    raw = {s: [[1.0, 1.1]] * rounds for s in ("det", "same_bits", "eager")}
    pre = dict(PREFLIGHT_OK, case="mlp_float32", flags={"matmul.allow_tf32": False, "cudnn.allow_tf32": False})
    env = _env(script="xvendor_programs.py")
    doc = {"gpu": env["gpu"], "cases": {"mlp_float32": {"det": {"sha": "a", "ms_b32": 1.0}, "same_bits": {"sha": "b"},
                                                         "eager_ms_b32": 1.0, "raw": raw, "raw_unit": "ms",
                                                         "rounds": rounds, "reps": 2, "preflight": pre}}}
    doc["benchspec"] = _gated(env)["benchspec"]
    return doc


def test_xvendor_rows_are_judged_like_every_gate_row():
    assert B.validate(_xv_doc(5)) == []
    assert any(w.startswith("too few rounds: a row has 1") for w in B.validate(_xv_doc(1)))
    doc = _xv_doc(5)                                            # the strict conditions apply as everywhere
    doc["benchspec"]["preflight"] = dict(PREFLIGHT_OK, gpulock={"held": True, "exclusive": False})
    assert any("GPU lock exclusively" in w for w in B.validate(doc))
    doc = _xv_doc(5)
    del doc["cases"]["mlp_float32"]["preflight"]
    assert any("no per case preflight" in w for w in B.validate(doc))
    doc = _xv_doc(5)
    doc["benchspec"]["env_start"] = _env(script="xvendor_programs.py", clock_lock_mhz=None)
    assert any("clock lock not declared" in w for w in B.validate(doc))
    doc = _xv_doc(5)
    doc["benchspec"]["run_nonce"] = None
    assert any("stale or older file" in w for w in B.validate(doc))
    doc = _xv_doc(5)
    doc["benchspec"]["env_start"] = _env(script="xvendor_programs.py", triton=None)
    assert any("versions not recorded: triton" in w for w in B.validate(doc))


def test_xvendor_programs_cpu_dry_run_through_the_harness(harness, tmp_path):
    """The real run() (device cpu, the mlp model, 5 rounds of 1 call) inside scripts/bench_run.py with
    a fake nvidia-smi: one JSON object with every case's raw rounds and per case preflight, the bits
    fields as before, and no raw / rounds / preflight / gate script / TF32 reason."""
    out = tmp_path / "xv.json"
    src = ("import runpy, sys\n"
           f"sys.argv = [r'{XV}', 'run', r'{out}', '--only', 'mlp', '--reps', '1', '--rounds', '5', '--device', 'cpu']\n"
           f"runpy.run_path(r'{XV}', run_name='__main__')\n")
    r = harness(src, out, {"TRUESTAR_BENCH_CLOCK_LOCK_MHZ": "2392"}, name="xvendor_programs.py")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    doc = json.loads(out.read_text())
    assert doc["benchspec"]["script"] == "xvendor_programs.py" and doc["benchspec"]["gate"]["kind"] == "same_bits"
    assert set(doc["cases"]) == {"mlp_float32", "mlp_float16", "mlp_bfloat16"}
    for key, rec in doc["cases"].items():
        assert rec["preflight"]["ok"] is True and rec["preflight"]["case"] == key
        assert set(rec["raw"]) >= {"eager"} and all(len(v) == 5 and all(len(x) == 1 for x in v)
                                                     for v in rec["raw"].values())
        assert rec["eager_ms_b32"] == round(__import__("statistics").median(
            x for rr in rec["raw"]["eager"] for x in rr), 4)
        for arm in ("det", "same_bits"):
            a = rec[arm]
            assert ("error" in a) or (set(a) >= {"sha", "err64", "run_to_run", "fallbacks", "ms_b32"}
                                      and arm in rec["raw"]), (key, arm, a)
    assert any("sha" in rec["det"] for rec in doc["cases"].values()), doc["cases"]
    why = B.validate(doc)
    assert not any(n in w for w in why for n in ("no raw samples or rounds", "too few rounds", "preflight",
                                                  "per case", "not a gate script", "TF32", "required baselines")), why
    # R21-M11: on a CPU the same bits arm cannot run (portable tensor cores need a GPU): it records the
    # error, so those rows lack the measured side and the file reads PROVISIONAL for exactly that
    errored = [k for k, rec in doc["cases"].items() if "error" in rec["same_bits"]]
    if errored:
        assert any(w.startswith("an arm recorded an error") for w in why), why
        assert any("required side(s): measured (xvendor_programs.py" in w for w in why), why
    else:
        assert not any("required side" in w or "arm recorded" in w for w in why), why


# R21-M11: raw samples on every required side of each row; an arm error is PROVISIONAL --------------

def test_every_gate_script_names_the_sides_of_each_required_baseline():
    assert set(B.SIDES) == set(B.GATE)
    for script, sp in B.SIDES.items():
        for cls in B.REQUIRED[B.GATE[script]["kind"]]:
            assert sp.get(cls), (script, cls)
        assert sp.get("measured"), script


@pytest.mark.parametrize("script", sorted(B.GATE))
def test_a_row_missing_a_required_side_is_provisional(script):
    sides = _full_sides(script)
    for drop in sides:                       # every side in turn: the measured one and each baseline
        doc = _gated(_env(script=script, gpu=None) if B.GATE[script]["kind"] == "cpu" else _env(script=script))
        doc["rows"] = [{"stop": {"env_start": _env(script=script), "raw": {s: [[1.0]] * 5 for s in sides if s != drop},
                                 "rounds_used": 5, "preflight": dict(PREFLIGHT_OK, case="c")}}]
        why = B.validate(doc)
        assert any(w.startswith("a row has no raw samples for required side(s)") for w in why), (script, drop, why)


def test_xvendor_without_the_det_side_is_provisional():
    doc = _xv_doc(5)
    del doc["cases"]["mlp_float32"]["raw"]["det"]
    why = B.validate(doc)
    assert any("required side(s): deterministic_baseline" in w for w in why), why
    doc = _xv_doc(5)
    doc["cases"]["mlp_float32"]["raw"]["det"] = []          # recorded but empty
    assert any("required side(s): deterministic_baseline" in w for w in B.validate(doc))


def test_xvendor_with_an_arm_error_is_provisional():
    doc = _xv_doc(5)
    doc["cases"]["mlp_float32"]["same_bits"] = {"error": "ShapeError: d64xB"}
    why = B.validate(doc)
    assert any(w.startswith("an arm recorded an error") and "ShapeError" in w for w in why), why
    doc = _xv_doc(5)
    doc["cases"]["mlp_float16"] = dict(doc["cases"]["mlp_float32"], det={"error": "TS1330: not supported"})
    assert any(w.startswith("an arm recorded an error") for w in B.validate(doc))


def test_an_arm_error_in_any_kind_is_provisional():
    for script in sorted(B.GATE):
        doc = _gated(_env(script=script))
        doc["rows"] = [{"stop": {"env_start": _env(script=script), "raw": {s: [[1.0]] * 5 for s in _full_sides(script)},
                                 "rounds_used": 5, "preflight": dict(PREFLIGHT_OK, case="c")},
                        "side_x": {"failed": "RuntimeError: out of memory"}}]
        assert any(w.startswith("an arm recorded an error") for w in B.validate(doc)), script


# R21-M12: bench_train_amp's eager CUDA graph baseline is a real eager_graph side ---------------------

def test_bench_train_amp_eager_cuda_graph_is_the_eager_graph_side():
    assert B.GATE["bench_train_amp.py"]["covers"]["eager_cuda_graph"] == "eager_graph"
    sp = B.SIDES["bench_train_amp.py"]
    assert sp["eager_cuda_graph"] == ("eager_graph",) and "graph" in sp["measured"] and "truestar" in sp["measured"]
    with open(os.path.join(SCRIPTS, "bench_train_amp.py"), encoding="utf-8") as f:
        src = f.read()
    import re
    default = re.search(r'add_argument\("--tools", default="([^"]+)"', src).group(1).split(",")
    req = [n for c in B.REQUIRED["train"] for n in sp[c][:1]]
    assert set(req) <= set(default) and "eager_graph" in default, default


def _amp_doc(sides):
    env = _env(script="bench_train_amp.py")
    doc = _gated(env)
    doc["rows"] = [{"stop": {"env_start": env, "raw": {s: [[1.0]] * 5 for s in sides}, "rounds_used": 5,
                             "preflight": dict(PREFLIGHT_OK, case="c")}}]
    return doc


def test_an_amp_row_with_only_truestars_graph_lacks_the_eager_cuda_graph_baseline():
    # before R21-M12 Truestar's own graph side stood in for the eager CUDA graph baseline
    why = B.validate(_amp_doc(("truestar", "graph", "eager", "compile", "autotune")))
    assert any("required side(s): eager_cuda_graph" in w for w in why), why
    assert B.validate(_amp_doc(("truestar", "graph", "eager", "eager_graph", "compile", "autotune"))) == []
    assert B.validate(_amp_doc(("graph", "eager", "eager_graph", "compile", "autotune"))) == []   # graph is measured


def _amp_toy():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    x, y = torch.randn(8, 16), torch.randint(0, 4, (8,))
    return model, x, y, (lambda out, y: F.cross_entropy(out, y))


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_amp_eager_graph_step_is_the_eager_amp_step(dtype, opt):
    """The eager_graph body (run uncaptured on the CPU) takes the same steps as the eager AMP side
    (GradScaler for float16, none for bfloat16); float16 keeps its scale on device, unchanged
    without an inf, as GradScaler's."""
    import torch
    AMP = _load_script("bench_train_amp.py")
    dt = getattr(torch, dtype)
    model, x, y, loss_fn = _amp_toy()
    g, mg = AMP.eager_graph_step(model, loss_fn, dt, x, y, opt_kind=opt, device="cpu")
    e, me = AMP.torch_step(model, loss_fn, dt, None, device="cpu", opt_kind=opt)
    for _ in range(3):
        lg, le = g(x, y), e(x, y)
        assert torch.isfinite(lg) and torch.isfinite(le)
    for pg, pe in zip(mg.parameters(), me.parameters()):
        assert torch.allclose(pg, pe, rtol=1e-5, atol=1e-6), opt
    if dtype == "float16":
        amp = g.amp
        assert amp["scale"].device.type == "cpu" and amp["scale"].dtype == torch.float32
        assert float(amp["scale"]) == AMP.SCALE_INIT and int(amp["growth_tracker"]) == 3
        assert float(amp["found_inf"]) == 0.0
    else:
        assert g.amp is None


@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_amp_eager_graph_float16_skips_an_inf_step_and_backs_off(opt):
    """An overflowing loss scale: found_inf set on device, the fused step skips the update (weights
    and optimizer unchanged), the scale halves and the growth tracker resets, as GradScaler."""
    import torch
    AMP = _load_script("bench_train_amp.py")
    model, x, y, loss_fn = _amp_toy()
    g, mg = AMP.eager_graph_step(model, loss_fn, torch.float16, x, y, opt_kind=opt, device="cpu",
                                 init_scale=2.0 ** 100)
    before = [p.detach().clone() for p in mg.parameters()]
    g(x, y)
    assert float(g.amp["found_inf"]) == 1.0
    assert float(g.amp["scale"]) == 2.0 ** 99 and int(g.amp["growth_tracker"]) == 0
    assert all(torch.equal(a, b) for a, b in zip(before, mg.parameters()))


def test_amp_eager_graph_float16_scale_grows_after_the_interval():
    import torch
    AMP = _load_script("bench_train_amp.py")
    model, x, y, loss_fn = _amp_toy()
    g, _ = AMP.eager_graph_step(model, loss_fn, torch.float16, x, y, device="cpu", init_scale=8.0,
                                growth_interval=2)
    g(x, y)
    assert float(g.amp["scale"]) == 8.0 and int(g.amp["growth_tracker"]) == 1
    g(x, y)
    assert float(g.amp["scale"]) == 16.0 and int(g.amp["growth_tracker"]) == 0


def test_amp_float16_eager_graph_row_records_dynamic_on_device_scaling():
    AMP = _load_script("bench_train_amp.py")
    assert AMP.EAGER_GRAPH_LOSS_SCALE == "dynamic loss scale, on device"
    with open(os.path.join(SCRIPTS, "bench_train_amp.py"), encoding="utf-8") as f:
        src = f.read()
    assert '"loss_scale": EAGER_GRAPH_LOSS_SCALE if dtype == torch.float16 else None' in src
    for call in ("_amp_foreach_non_finite_check_and_unscale_(", "_amp_update_scale_(", "opt.found_inf"):
        assert call in src, call


# S3A: a row's own env_start records are not the start of a row; the attention gate's SDPA baseline is
# torch's default dispatch choice (not timed), FlashAttention 2 optional ------------------------------------------------

S3A = os.path.join(ROOT, "tests", "data", "benchgate", "s3a_bfloat16_2rows.json")


def _s3a():
    with open(S3A, encoding="utf-8") as f:
        return json.load(f)


def test_s3a_rows_own_env_start_records_are_not_read_as_a_busy_row_start():
    """The real S3A file (bench pass aec312c3, two rows): each case's bwd Row samples env_start right
    after its fwdbwd Row (96 to 100% busy, the bench's own work) while that Row's gate preflight shows
    1 to 4%. Before the fix validate read those as 'GPU 96% busy at the start of a row'."""
    doc = _s3a()
    nested = [r["stop"]["bwd"]["env_start"]["gpu_sample"]["util_pct"] for r in doc["rows"]]
    pre = [r["stop"]["bwd"]["preflight"]["util_pct"] for r in doc["rows"]]
    assert min(nested) > 90 and max(pre) <= B.IDLE_UTIL, (nested, pre)
    why = B.validate(doc)
    assert not any("busy at the start" in w for w in why), why
    assert not any("preflight record does not show an idle GPU" in w for w in why), why
    busy = _s3a()                           # a row whose own preflight was busy is still named
    busy["rows"][0]["stop"]["bwd"]["preflight"]["util_pct"] = 96.0
    assert any("preflight record does not show an idle GPU" in w for w in B.validate(busy))
    busy = _s3a()                           # and a busy start of the run (the harness record)
    busy["benchspec"]["env_start"]["gpu_sample"]["util_pct"] = 96.0
    assert any("GPU 96% busy at the start of a row" in w for w in B.validate(busy))


def test_attention_gate_requires_sdpa_best_available_and_fa2_is_optional():
    req = B.REQUIRED["attention"]
    assert "sdpa_best_available" in req and "flash_attention_2" not in req and "sdpa_named_backends" not in req
    g = B.GATE["bench_attention_fwdbwd.py"]
    assert g["covers"]["sdpa_best_available"] == "sdpa_best" and g["optional"]["flash_attention_2"] == "fa2"
    assert B._gate_json("bench_attention_fwdbwd.py")["optional"]["flash_attention_2"] == "fa2"
    assert B.SIDES["bench_attention_fwdbwd.py"]["sdpa_best_available"] == ("sdpa_best",)


def _attn():
    import importlib.util
    spec = importlib.util.spec_from_file_location("attn_under_test", os.path.join(SCRIPTS, "bench_attention_fwdbwd.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_unavailable_optional_sides_are_recorded_not_available_and_others_stay_errors():
    A = _attn()
    no_kernel = RuntimeError("No available kernel. Aborting execution.")
    for name in ("sdpa_flash", "sdpa_flash_det", "sdpa_cudnn_det", "fa2", "fa2_det"):
        rec = A.side_failure(name, no_kernel)
        assert rec == {"not_available": "not available on this GPU: RuntimeError: No available kernel. Aborting execution."}
    assert "not_available" in A.side_failure("fa2", ImportError("flash_attn is not installed"))
    assert "error" in A.side_failure("sdpa_det", no_kernel)           # a required side: an error
    assert "error" in A.side_failure("sdpa_best", no_kernel)
    assert "error" in A.side_failure("truestar", no_kernel)
    assert "error" in A.side_failure("sdpa_flash", RuntimeError("CUDA error: an illegal memory access"))


def test_sdpa_best_records_the_backend_torch_picks():
    import torch
    A = _attn()
    q, k, v = (torch.randn(1, 2, 8, 4) for _ in range(3))
    name = A.sdpa_backend_choice(q, k, v, True, 0.5)
    assert isinstance(name, str) and name and name != "unknown"
    assert "sdpa_best" in A.OPTIONAL_SIDES + ("sdpa_best",) and "sdpa_best" not in A.OPTIONAL_SIDES
    with open(os.path.join(SCRIPTS, "bench_attention_fwdbwd.py"), encoding="utf-8") as f:
        src = f.read()
    assert 'd["backend"] = s.backend' in src and "sdpa_best," in src     # recorded, and in the default sides


def test_s3a_after_a_rerun_with_sdpa_best_and_unavailable_sides_recorded_is_quotable():
    """The real S3A rows as the rerun writes them: sdpa_best timed (its raw rounds), the three sides
    with no kernel on sm_120 recorded not available. Before: PROVISIONAL for flash_attention_2 and
    for the arm errors; now no reason is left."""
    A = _attn()
    doc = _s3a()
    old = B.validate(_s3a())
    assert any("required side(s): sdpa_best_available" in w for w in old), old    # this run had no sdpa_best
    assert not any("flash_attention_2" in w for w in old), old
    for r in doc["rows"]:
        for name, rec in list(r["sides"].items()):
            if "error" in rec and "No available kernel" in rec["error"]:
                r["sides"][name] = A.side_failure(name, RuntimeError(rec["error"].split(": ", 1)[1]))
        for what in ("fwdbwd", "bwd"):
            raw = r["stop"][what]["raw"]
            raw["sdpa_best"] = [list(x) for x in raw["sdpa_efficient"]]
        r["sides"]["sdpa_best"] = {"backend": "EFFICIENT_ATTENTION", "note": "torch SDPA default dispatch choice (not timed)"}
    why = B.validate(doc)
    assert why == [], why


def test_only_an_import_error_or_no_available_kernel_marks_fa2_unavailable():
    """R21-L21: FlashAttention 2 is "not available on this GPU" only for an ImportError or torch's
    "No available kernel"; any other FA2 failure, even one naming flash_attn, is an arm error."""
    A = _attn()
    for name in ("fa2", "fa2_det"):
        assert "not_available" in A.side_failure(name, ImportError("No module named 'flash_attn'"))
        assert "not_available" in A.side_failure(name, RuntimeError("No available kernel. Aborting execution."))
        for exc in (RuntimeError("flash_attn: CUDA error: an illegal memory access was encountered"),
                    ValueError("flash_attn_func: head dim 256 not supported"),
                    AssertionError("flash_attn output mismatch")):
            rec = A.side_failure(name, exc)
            assert set(rec) == {"error"}, (name, exc, rec)
    doc = _s3a()                             # such an error on a real row reads PROVISIONAL
    for r in doc["rows"]:                    # (its sm_120 no kernel sides recorded as the rerun does)
        for n, rec in list(r["sides"].items()):
            if "error" in rec and "No available kernel" in rec["error"]:
                r["sides"][n] = A.side_failure(n, RuntimeError("No available kernel. Aborting execution."))
    assert not any(w.startswith("an arm recorded an error") for w in B.validate(doc))
    doc["rows"][0]["sides"]["fa2"] = A.side_failure("fa2", RuntimeError("flash_attn: CUDA error"))
    assert any(w.startswith("an arm recorded an error") and "flash_attn" in w for w in B.validate(doc))


def test_the_sdpa_baseline_is_worded_as_the_default_dispatch_choice():
    """R21-L20: nowhere is it called the best available backend."""
    for rel in ("scripts/bench_attention_fwdbwd.py", "scripts/benchspec.py", "docs/BENCHMARKING.md", "README.md"):
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            src = f.read()
        assert "best available" not in src, rel
    with open(os.path.join(ROOT, "docs", "BENCHMARKING.md"), encoding="utf-8") as f:
        assert "default dispatch choice (not timed" in f.read()


# the 6 non quotable ranking rows of the aec312c3 pass: fa2 header, host cap, decode eager graph ------

def test_a_missing_flash_attn_package_is_not_available_in_the_run_header():
    A = _attn()
    miss = "ModuleNotFoundError(\"No module named 'flash_attn'\")"
    assert A.fa2_record(miss) == {"fa2_not_available": f"not available on this GPU: {miss}"}
    assert A.fa2_record("ImportError('libcudart.so.13')") .keys() == {"fa2_not_available"}
    assert A.fa2_record("RuntimeError('flash_attn: CUDA error')") == {"fa2_error": "RuntimeError('flash_attn: CUDA error')"}
    assert A.fa2_record(None) == {}
    # the S3A rerun files carry the old header field: missing package / no kernel is not an arm error
    doc = _s3a()
    for r in doc["rows"]:
        for n, rec in list(r["sides"].items()):
            if "error" in rec and "No available kernel" in rec["error"]:
                r["sides"][n] = A.side_failure(n, RuntimeError("No available kernel. Aborting execution."))
    for head, bad in (({"fa2": None, "fa2_error": miss}, False), ({"fa2": None, **A.fa2_record(miss)}, False),
                      ({"fa2": None, "fa2_error": "RuntimeError('flash_attn: CUDA error')"}, True)):
        d = json.loads(json.dumps(doc))
        d["printed_rows"] = [head]
        named = any(w.startswith("an arm recorded an error") for w in B.validate(d))
        assert named is bad, (head, B.validate(d))


def test_attention_host_cap_goes_up_to_20_gb_and_is_recorded():
    A = _attn()
    assert A.MAX_CAP_GB == 20.0
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "bench_attention_fwdbwd.py"), "--cap-gb", "25"],
                       capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src")))
    assert r.returncode == 2 and "--cap-gb must be in (0, 20] GB" in r.stderr, r.stderr[-500:]
    with open(os.path.join(SCRIPTS, "bench_attention_fwdbwd.py"), encoding="utf-8") as f:
        src = f.read()
    assert src.count('"host_cap_gb": a.cap_gb') == 2


def _decode():
    import importlib.util
    spec = importlib.util.spec_from_file_location("decode_under_test", os.path.join(SCRIPTS, "bench_decode_gap.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_decode_forced_backend_without_a_kernel_is_not_available():
    D = _decode()
    assert D.forced_failure(RuntimeError("No available kernel. Aborting execution.")) == {
        "not_available": "not available on this GPU: No available kernel. Aborting execution."}
    assert D.forced_failure(RuntimeError("CUDA error: misaligned address")) == {"failed": "CUDA error: misaligned address"}


def test_decode_block_rows_get_an_eager_cuda_graph_side(monkeypatch):
    """The S4 block rows had no eager CUDA graph side at all (only the attention rows replay SDPA from
    a graph): block_case now captures the eager in place block whole (eager_graph)."""
    import torch
    D = _decode()
    graphed = []
    monkeypatch.setattr(D, "graph_of", lambda fn: (graphed.append(fn), fn)[1])
    monkeypatch.setattr(D, "sync", lambda: None)
    lin = torch.nn.Linear(4, 4)
    x = torch.randn(2, 4)
    tools, info = {}, {}
    D.eager_graph_side(lambda: lin, [x], lin(x).detach(), info, tools)
    assert "eager_graph" in tools and len(graphed) == 1 and info["eager_graph"]["err"] == 0.0
    with open(os.path.join(SCRIPTS, "bench_decode_gap.py"), encoding="utf-8") as f:
        src = f.read()
    blk = src[src.index("def block_case"):src.index("def main")]
    assert "eager_graph_side(inplace_block, dev_in(), ref, info, tools)" in blk
    assert "eager_graph" in B.SIDES["bench_decode_gap.py"]["eager_cuda_graph"]
    env = _env(script="bench_decode_gap.py")
    doc = _gated(env)
    sides = ("truestar_graph", "truestar_det", "compile_maxat", "compile_ro")
    doc["rows"] = [{"stop": {"env_start": env, "raw": {s: [[1.0]] * 5 for s in sides}, "rounds_used": 5,
                             "preflight": dict(PREFLIGHT_OK, case="c")}}]
    assert any("required side(s): eager_cuda_graph" in w for w in B.validate(doc))     # the S4 rerun's rows
    doc["rows"][0]["stop"]["raw"]["eager_graph"] = [[1.0]] * 5
    assert B.validate(doc) == [], B.validate(doc)


def test_flex_shared_memory_is_not_available_not_error():
    """A flex side that fails with NoValidChoicesError (Triton shared memory too small for the
    config at this dtype and head dim) records not_available, not error."""
    sys.path.insert(0, SCRIPTS)
    from bench_attention_fwdbwd import side_failure
    exc = RuntimeError("NoValidChoicesError: all Triton autotune configs exceed shared memory")
    rec = side_failure("flex", exc)
    assert "not_available" in rec, f"flex NoValidChoicesError should be not_available, got {rec}"
    assert "error" not in rec
    exc2 = RuntimeError("out of resource: shared memory")
    rec2 = side_failure("flex", exc2)
    assert "not_available" in rec2
    rec3 = side_failure("sdpa_flash", RuntimeError("No available kernel"))
    assert "not_available" in rec3
