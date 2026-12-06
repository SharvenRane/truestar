"""bench_compile_cold.py waits for its own children's GPU load to drain before it returns
(2026-12-05): a CUDA process's context teardown reads 9 to 14% utilization about 0.1 to 0.2 s after
the process exits, and the harness's end check sampled right after the last child (A1 PROVISIONAL,
"GPU 14-15% busy at the end of the run", the bench's own gate process the only GPU process). The
drain waits at least DRAIN_MIN_S after the last exit, then for consecutive idle reads, and gives up
after DRAIN_MAX_S without judging (the harness still marks a busy end). CPU only: a fake clock."""

import importlib.util
import os

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def _script():
    spec = importlib.util.spec_from_file_location("raw_bench_compile_cold", os.path.join(SCRIPTS, "bench_compile_cold.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_the_drain_outlasts_the_teardown_spike_after_the_last_exit():
    CC = _script()
    c = Clock()
    exit_at = c.t
    c.t += 0.05             # the harness would sample now: 0%, the spike comes 0.1 s after the exit
    reads = []

    def util():             # the measured shape: 0 right after the exit, 14% at +0.14 s, then 0
        dt = c.t - exit_at
        u = 14.0 if 0.1 <= dt < 0.3 else 0.0
        reads.append((round(dt, 2), u))
        return u
    d = CC.drain_own_children(exit_at, util=util, sleep=c.sleep, clock=c)
    assert d["idle"] and d["util_pct"] == 0.0
    assert c.t - exit_at >= CC.DRAIN_MIN_S
    assert all(dt >= CC.DRAIN_MIN_S for dt, _ in reads)
    assert len(reads) == CC.DRAIN_IDLE_READS


def test_a_busy_read_restarts_the_idle_count_and_the_wait_is_bounded():
    CC = _script()
    c = Clock()
    seq = iter([0.0, 30.0, 0.0, 0.0, 0.0])
    d = CC.drain_own_children(None, util=lambda: next(seq), sleep=c.sleep, clock=c)
    assert d["idle"] and abs(d["waited_s"] - 4 * CC.DRAIN_POLL_S) < 1e-9
    c2 = Clock()
    d = CC.drain_own_children(None, util=lambda: 50.0, sleep=c2.sleep, clock=c2)
    assert not d["idle"] and d["util_pct"] == 50.0
    assert CC.DRAIN_MAX_S <= d["waited_s"] <= CC.DRAIN_MAX_S + CC.DRAIN_POLL_S + 1e-9


def test_each_child_records_its_exit_time(monkeypatch):
    CC = _script()
    import subprocess
    import time

    class R:
        returncode = 0
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    before = time.monotonic()
    CC._run(["true"], dict(os.environ), lock=False)
    assert CC._LAST_EXIT[0] is not None and CC._LAST_EXIT[0] >= before
