"""scripts/truestar_bench_lock.py and scripts/truestar_bench_det.py: the benchmark scripts' use of
the PC GPU lock (open it to test slots for CPU phases, never time without it) and the deterministic baseline
helpers. CPU only; the lock lives in a temporary folder, never the real one. The lock program
itself (gpulock.py) is kept outside the repository: the lock tests skip on a machine without it."""

import contextlib
import importlib.util
import os
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
GPULOCK = os.environ.get("TRUESTAR_TEST_GPULOCK") or "D:/dev/truestar-research/tools/gpulock.py"

needs_lock = pytest.mark.skipif(not os.path.isfile(GPULOCK), reason="gpulock.py is not on this machine")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fast(m):
    m.POLL_S = 0.02
    m.IDLE_S = 0          # no nvidia-smi in a unit test: the idle wait returns at once
    return m


@pytest.fixture
def lockdir(tmp_path, monkeypatch):
    monkeypatch.setenv("GPULOCK_FILE", str(tmp_path / "gpu.lock"))
    monkeypatch.setenv("GPULOCK_QDIR", str(tmp_path / "queue"))
    monkeypatch.setenv("GPULOCK_PY", GPULOCK)
    monkeypatch.delenv("GPULOCK_TOKEN", raising=False)
    monkeypatch.delenv("TRUESTAR_VERIFY_DEVICE", raising=False)
    return tmp_path


def _helper():
    bl = _load("truestar_bench_lock_under_test", os.path.join(SCRIPTS, "truestar_bench_lock.py"))
    bl.IDLE_S = 0
    bl.WARM_S = 0.01
    _fast(bl._lock())
    return bl


@needs_lock
def test_release_only_by_the_holder(lockdir):
    g = _fast(_load("gpulock_a", GPULOCK))
    g.acquire(1, "A", "job a")
    assert g.holder() == "A" and g.held("A") and not g.held("B")
    assert g.release("B") is False and g.holder() == "A"       # another job never removes it
    assert g.release("A") is True and g.holder() is None
    assert g.release("A") is False                              # nothing to release: no error


@needs_lock
def test_wrapper_keeps_a_lock_taken_after_its_command_gave_it_up(lockdir, monkeypatch):
    g = _fast(_load("gpulock_b", GPULOCK))
    # the command gives the lock up and another job (token X) takes it before the command ends
    code = ("import os; p = os.environ['GPULOCK_FILE']; assert open(p).read().split()[0] == os.environ['GPULOCK_TOKEN']; "
            "os.remove(p); open(p, 'w').write('X 0 another job')")
    monkeypatch.setattr(sys, "argv", ["gpulock.py", "--", sys.executable, "-c", code])
    assert g.main() == 0
    assert g.holder() == "X"


@needs_lock
def test_benchmark_goes_before_tests_that_arrived_earlier(lockdir):
    g = _fast(_load("gpulock_c", GPULOCK))
    g.acquire(0, "holder", "first")
    order = []

    def wait(prio, token):
        g.acquire(prio, token, token)
        order.append(token)
        time.sleep(0.05)
        g.release(token)
    ts = []
    for prio, token in ((1, "test1"), (1, "test2"), (0, "bench")):
        t = threading.Thread(target=wait, args=(prio, token))
        t.start()
        ts.append(t)
        time.sleep(0.1)                                          # arrival order: test1, test2, bench
    g.release("holder")
    for t in ts:
        t.join(20)
    assert order == ["bench", "test1", "test2"]


@needs_lock
def test_cpu_phase_keeps_the_lock_open_and_closes_it_again(lockdir, monkeypatch):
    monkeypatch.setenv("GPULOCK_TOKEN", "W")                     # as under gpulock.py
    bl = _helper()
    g = bl._lock()
    g.acquire(1, "W", "the wrapper's turn")
    assert bl.held()
    with bl.cpu_phase("verify"):
        assert g.holder() == "W" and g.is_open("W") and not bl.held()   # kept: it still launches GPU work
        assert bl.phase() == "lock held, open to test slots"
        assert os.environ["TRUESTAR_VERIFY_DEVICE"] == "cpu"     # float64 references leave the GPU
        with pytest.raises(RuntimeError, match="without the GPU lock"):
            bl.require("a time")
        with bl.timed_region("a profile inside the phase"):
            assert bl.held()
        assert not bl.held() and g.is_open("W")                  # open again for the rest of the phase
    assert not g.is_open("W") and bl.phase() == "lock held, exclusive"
    assert bl.held() and "TRUESTAR_VERIFY_DEVICE" not in os.environ
    with bl.timed_region("timing"):
        bl.require("a time")
    assert bl.held()                                             # the wrapper's turn goes on
    s = bl.summary()
    assert s["releases"] == 2 and s["timed_regions"] == 2 and s["verify_device"] == "cpu" and s["under_gpulock"]


@needs_lock
def test_cpu_phase_keeps_a_verify_device_the_caller_set(lockdir, monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY_DEVICE", "gpu")
    bl = _helper()
    with bl.cpu_phase("verify"):
        assert os.environ["TRUESTAR_VERIFY_DEVICE"] == "gpu"
    assert os.environ["TRUESTAR_VERIFY_DEVICE"] == "gpu"


@needs_lock
def test_timed_region_takes_the_lock_for_a_script_started_without_the_wrapper(lockdir):
    bl = _helper()
    g = bl._lock()
    assert not bl.under_wrapper() and bl.available() and not bl.held()
    with pytest.raises(RuntimeError, match="without the GPU lock"):
        bl.require("a time")
    warmed = []
    with bl.timed_region("timing", warm=lambda: warmed.append(1)):
        assert bl.held() and g.holder().endswith("-self") and warmed
    assert g.holder() is None                                    # nothing else of this process needs it


@needs_lock
def test_timed_region_waits_for_the_current_holder(lockdir):
    bl = _helper()
    g = bl._lock()
    g.acquire(0, "other", "another benchmark")
    got = []

    def later():
        time.sleep(0.3)
        got.append("released")
        g.release("other")
    t = threading.Thread(target=later)
    t.start()
    with bl.timed_region("timing"):
        got.append("timed")
    t.join(5)
    assert got == ["released", "timed"]


def _bg(fn):
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    return t


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _age(path, seconds):
    t = time.time() - seconds
    os.utime(path, (t, t))


def _final(g, token):
    """The wrapper's give up at the end of its command (older gpulock.py: plain release)."""
    try:
        return g.release(token, final=True)
    except TypeError:
        return g.release(token)


@needs_lock
def test_h1_no_other_benchmark_takes_the_gpu_during_a_cpu_phase(lockdir, monkeypatch):
    monkeypatch.setenv("GPULOCK_TOKEN", "W")
    bl = _helper()
    g = bl._lock()
    g.acquire(0, "W", "job A")
    other = []
    with bl.cpu_phase("compile and the verified first call"):
        t = _bg(lambda: (g.acquire(0, "B", "job B"), other.append(time.time())))
        time.sleep(0.5)
        during = list(other)                                     # A may launch kernels here
    end_of_a = time.time()
    _final(g, "W")
    t.join(10)
    assert not during and other and other[0] >= end_of_a
    _final(g, "B")


@needs_lock
def test_h1_cpu_phase_without_the_wrapper_waits_for_the_timing_job(lockdir):
    bl = _helper()
    g = bl._lock()
    g.acquire(0, "B", "job B is timing")
    order = []
    _bg(lambda: (time.sleep(0.4), order.append("B done"), _final(g, "B")))
    with bl.cpu_phase("compile and the verified first call"):
        order.append("A launches GPU work")
    assert order == ["B done", "A launches GPU work"]
    assert g.holder() is None                                    # taken for the phase only
    with bl.cpu_phase("a CPU run", gpu=False):
        assert g.holder() is None                                # no GPU work: no turn taken


@needs_lock
def test_h1_test_slots_run_in_an_open_phase_and_drain_before_timing(lockdir, monkeypatch):
    monkeypatch.setenv("GPULOCK_TOKEN", "W")
    bl = _helper()
    g = bl._lock()
    g.acquire(0, "W", "job A")
    assert g._try_slot("T0", "a test", 3) is None                # closed: no slot
    order = []
    with bl.cpu_phase("compile"):
        assert g._try_slot("T1", "a test", 3) == "slot_0"
        _bg(lambda: (time.sleep(0.4), order.append("test done"), g.release("T1")))
    order.append("A may time")
    assert order == ["test done", "A may time"] and bl.held()
    assert g._try_slot("T2", "a test", 3) is None
    _final(g, "W")


@needs_lock
def test_h1_an_older_helper_gets_the_open_phase_too(lockdir, monkeypatch):
    # other branches still call release(GPULOCK_TOKEN) and acquire(0, GPULOCK_TOKEN)
    monkeypatch.setenv("GPULOCK_TOKEN", "W")
    g = _fast(_load("gpulock_old_helper", GPULOCK))
    g.acquire(0, "W", "job A")
    assert g.release("W") is True
    assert g.holder() == "W" and not g.held("W")
    g.acquire(0, "W", "after the phase")
    assert g.held("W")
    assert _final(g, "W") and g.holder() is None


@needs_lock
def test_h2_a_live_holder_keeps_a_lock_older_than_three_hours(lockdir):
    g = _fast(_load("gpulock_h2a", GPULOCK))
    g.SLOT_REFRESH_S = 1000                                      # a holder without a heartbeat (older wrapper)
    me = str(os.getpid())
    g.acquire(0, me, "a long sweep")
    _age(g.LOCK, 3 * 3600 + 1)
    got = []
    t = _bg(lambda: (g.acquire(0, "other", "thief"), got.append(1)))
    time.sleep(0.5)
    assert not got and g.holder() == me
    _final(g, me)
    t.join(10)
    assert got and g.holder() == "other"
    _final(g, "other")


@needs_lock
def test_h2_the_holder_refreshes_the_lock(lockdir):
    g = _fast(_load("gpulock_h2b", GPULOCK))
    g.SLOT_REFRESH_S = 0.05
    g.acquire(0, "A", "job")
    _age(g.LOCK, 1000)
    time.sleep(0.5)
    assert time.time() - os.path.getmtime(g.LOCK) < 100
    _final(g, "A")


@needs_lock
def test_h2_a_dead_holder_with_an_old_heartbeat_is_removed_a_fresh_one_is_not(lockdir):
    g = _fast(_load("gpulock_h2c", GPULOCK))
    with open(g.LOCK, "w") as f:
        f.write(f"{_dead_pid()} 0 killed")
    g._clear_orphan_lock()
    assert g.holder() is not None                                # heartbeat still fresh
    _age(g.LOCK, 120)
    g.acquire(0, "next", "job")
    assert g.holder() == "next"
    _final(g, "next")
    assert [n for n in os.listdir(lockdir) if ".tomb." in n or ".new." in n] == []


@needs_lock
def test_h2_a_fresh_lock_created_after_the_judgment_survives(lockdir, monkeypatch):
    g = _fast(_load("gpulock_h2d", GPULOCK))
    with open(g.LOCK, "w") as f:
        f.write(f"{_dead_pid()} 0 killed")
    _age(g.LOCK, 120)
    alive, fresh = g._pid_alive, f"{os.getpid()}-self"

    def judged_then_replaced(pid):                               # another waiter wins in between
        monkeypatch.setattr(g, "_pid_alive", alive)
        os.remove(g.LOCK)
        with open(g.LOCK, "w") as f:
            f.write(f"{fresh} 0 fresh")
        return False
    monkeypatch.setattr(g, "_pid_alive", judged_then_replaced)
    g._clear_orphan_lock()
    assert g.holder() == fresh


@needs_lock
def test_release_is_not_lost_while_a_waiter_reads_the_lock(lockdir):
    # Windows refuses to delete a file another process has open: the lock stayed held forever
    g = _fast(_load("gpulock_rel", GPULOCK))
    g.acquire(0, "A", "job")
    f = open(g.LOCK)
    _bg(lambda: (time.sleep(0.3), f.close()))
    assert g.release("A") is True and g.holder() is None


CHILD = """
import importlib.util, json, os, sys, time
spec = importlib.util.spec_from_file_location("truestar_bench_lock", sys.argv[1])
bl = importlib.util.module_from_spec(spec); spec.loader.exec_module(bl)
bl.IDLE_S = 0; g = bl._lock(); g.POLL_S = 0.02; g.IDLE_S = 0
open(sys.argv[2] + ".up", "w").close()
with bl.timed_region("child"):
    t0 = time.time(); open(sys.argv[2] + ".in", "w").close(); time.sleep(1.0); t1 = time.time()
json.dump([t0, t1], open(sys.argv[2], "w"))
"""


def _wait_for(path, seconds=30):
    end = time.time() + seconds
    while not os.path.exists(path):
        assert time.time() < end, path
        time.sleep(0.02)


def _child(tmp):
    out = str(tmp / "child.json")
    p = subprocess.Popen([sys.executable, "-c", CHILD, os.path.join(SCRIPTS, "truestar_bench_lock.py"), out])
    _wait_for(out + ".up")
    return p, out


@needs_lock
def test_token_parent_and_child_never_both_hold_the_gpu(lockdir, monkeypatch):
    import json
    monkeypatch.setenv("GPULOCK_TOKEN", str(os.getpid()))
    bl = _helper()
    g = bl._lock()
    g.acquire(0, str(os.getpid()), "the wrapper's turn")
    t0 = time.time()
    with bl.cpu_phase("the parent compiles"):
        p, out = _child(lockdir)
        time.sleep(0.5)                                          # an older child is inside its region now
    with bl.timed_region("the parent times"):
        time.sleep(0.3)
    t1 = time.time()                                             # the parent used the GPU from t0 to t1
    with getattr(bl, "hand_over", contextlib.nullcontext)():
        assert p.wait(30) == 0
    c0, c1 = json.load(open(out))
    assert c0 >= t1 or c1 <= t0
    assert bl.held()                                             # the parent's turn goes on
    _final(g, str(os.getpid()))


@needs_lock
def test_token_parent_waits_for_a_child_that_is_timing(lockdir, monkeypatch):
    import json
    monkeypatch.setenv("GPULOCK_TOKEN", str(os.getpid()))
    bl = _helper()
    g = bl._lock()
    g.acquire(0, str(os.getpid()), "the wrapper's turn")
    p, out = _child(lockdir)
    _wait_for(out + ".in")
    assert not bl.held()                                         # the child holds it, not the parent
    with bl.timed_region("the parent times"):
        t0 = time.time()
    assert p.wait(30) == 0
    assert json.load(open(out))[1] <= t0
    _final(g, str(os.getpid()))


def test_no_lock_on_the_machine_is_an_idle_check_only(tmp_path, monkeypatch):
    monkeypatch.setenv("GPULOCK_PY", str(tmp_path / "missing.py"))
    monkeypatch.delenv("GPULOCK_TOKEN", raising=False)
    monkeypatch.delenv("TRUESTAR_VERIFY_DEVICE", raising=False)
    bl = _load("truestar_bench_lock_nolock", os.path.join(SCRIPTS, "truestar_bench_lock.py"))
    polled = []
    monkeypatch.setattr(bl, "_gpu_busy", lambda: polled.append(1) or 0)
    monkeypatch.setattr(bl, "IDLE_S", 1)
    assert not bl.available()
    bl.require("a time")                                         # nothing to hold: no error
    with bl.cpu_phase("verify"):
        assert "TRUESTAR_VERIFY_DEVICE" not in os.environ        # a machine of its own: the default device
    with bl.timed_region("timing"):
        pass
    assert polled                                                # the idle check still ran
    with bl.timed_region("cpu benchmark", gpu=False):
        pass


def test_best_deterministic_arm():
    det = _load("truestar_bench_det_under_test", os.path.join(SCRIPTS, "truestar_bench_det.py"))
    assert det.best({"eager": 3.0, "compile max-autotune": 2.5}) == ("compile max-autotune", 2.5)
    assert det.best({"eager": 3.0, "compile max-autotune": None}) == ("eager", 3.0)
    # an arm that did not run, or a time that is not a time, never wins
    assert det.best({"a": None, "b": float("nan"), "c": float("inf"), "d": 0.0, "e": -1.0}) == (None, None)
    assert det.best({}) == (None, None)
    v, err = det.attempt("arm", lambda: 1 / 0)
    assert v is None and err.startswith("ZeroDivisionError")
    assert det.attempt("arm", lambda: 7) == (7, None)


def test_deterministic_child_rows(tmp_path):
    det = _load("truestar_bench_det_child", os.path.join(SCRIPTS, "truestar_bench_det.py"))
    child = tmp_path / "child.py"
    child.write_text("import json, os, sys\n"
                     "print('noise')\n"
                     "print('DETROW ' + json.dumps({'arm': sys.argv[1], 'env': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}))\n")
    r = det.run_child(str(child), ["eager"])
    assert r == {"rows": [{"arm": "eager", "env": ":4096:8"}], "error": None}
    bad = tmp_path / "bad.py"
    bad.write_text("raise SystemExit('boom')\n")
    r = det.run_child(str(bad), [])
    assert r["rows"] == [] and "boom" in r["error"]
