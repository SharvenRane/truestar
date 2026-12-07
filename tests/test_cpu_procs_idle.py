"""The CPU compile workers (kernel/cpu_procs.py) exit after TRUESTAR_CPU_COMPILE_IDLE seconds without
a job and start again on the next compile (before: min(8, CPUs - 1) workers of about 300 MB each
stayed for the whole life of any process that compiled a CPU program, about 2.5 GB idle).

* a burst of jobs keeps one set of workers; they exit only after the idle period;
* a compile after that starts a new set, and its program gives the same bits as compiling in the
  calling process alone;
* a forked child drops the parent's workers and the parent still retires them;
* a pending idle timer never holds the interpreter at exit.
"""

import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _py(code, tmp_path, timeout=600, **extra):
    tmp_path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / "k"), NUMBA_CACHE_DIR=str(tmp_path / "n"))
    env.update({k: str(v) for k, v in extra.items()})
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src"), env.get("PYTHONPATH", "")])
    probe = tmp_path / f"probe_{abs(hash(code)) % 10**8}.py"
    probe.write_text(textwrap.dedent(code), encoding="utf-8")
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, str(probe)], env=env, capture_output=True, text=True, timeout=timeout)
    took = time.perf_counter() - t0
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1]), took


_WAIT = """
    import time
    from truestar.kernel import cpu_procs as P

    def wait_gone(procs, limit=60.0):
        t0 = time.time()
        while time.time() - t0 < limit:
            if P.live_workers() == 0 and all(p.poll() is not None for p in procs):
                return time.time() - t0
            time.sleep(0.05)
        return None

    def job(name):
        f = P.submit_shared(name)     # a name no shared kernel has: the worker reports an error
        f.exception(timeout=120)
        return f
"""


def test_workers_exit_after_idle_and_restart(tmp_path):
    got, _ = _py(_WAIT + """
    import json
    out = {}
    job("no_such_kernel_a")
    out["after_first"] = P.live_workers()
    pool = P._pool
    procs = [w.proc for w in pool.ws]
    # a burst: jobs closer together than the idle period keep the same workers
    for i in range(5):
        time.sleep(0.3)
        job(f"no_such_kernel_b{i}")
    out["same_pool_in_burst"] = P._pool is pool and P.pools_started[0] == 1
    out["alive_in_burst"] = all(p.poll() is None for p in procs)
    out["gone_after"] = wait_gone(procs)
    out["reaped"] = [p.returncode for p in procs]
    job("no_such_kernel_c")             # a later compile starts a new set
    out["restarted"] = P.live_workers()
    out["pools"] = P.pools_started[0]
    print(json.dumps(out))
    """, tmp_path, TRUESTAR_CPU_COMPILE_WORKERS=2, TRUESTAR_CPU_COMPILE_IDLE=1.5)
    assert got["after_first"] == 2, got
    assert got["same_pool_in_burst"] and got["alive_in_burst"], got
    assert got["gone_after"] is not None and got["gone_after"] >= 0.5, got
    assert all(rc is not None for rc in got["reaped"]), got
    assert got["restarted"] == 2 and got["pools"] == 2, got


def test_idle_zero_keeps_workers(tmp_path):
    got, _ = _py(_WAIT + """
    import json
    job("no_such_kernel")
    time.sleep(2.0)
    print(json.dumps({"live": P.live_workers(), "timer": P._pool.timer is None}))
    """, tmp_path, TRUESTAR_CPU_COMPILE_WORKERS=2, TRUESTAR_CPU_COMPILE_IDLE=0)
    assert got == {"live": 2, "timer": True}


def test_pending_idle_timer_does_not_hold_exit(tmp_path):
    got, took = _py(_WAIT + """
    import json
    job("no_such_kernel")
    print(json.dumps({"live": P.live_workers(), "timer": P._pool.timer is not None}))
    """, tmp_path, TRUESTAR_CPU_COMPILE_WORKERS=2, TRUESTAR_CPU_COMPILE_IDLE=3600)
    assert got == {"live": 2, "timer": True}
    assert took < 300


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this platform")
def test_fork_child_drops_the_parents_workers(tmp_path):
    got, _ = _py(_WAIT + """
    import json, os
    job("no_such_kernel")
    procs = [w.proc for w in P._pool.ws]
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        ok = P._pool is None and P.live_workers() == 0 and not P._shared_jobs.get("pending_x")
        os.write(w, b"1" if ok else b"0")
        time.sleep(8)                   # stays alive while the parent retires its workers
        os._exit(0)
    child_ok = os.read(r, 1) == b"1"
    P.retire()
    gone = wait_gone(procs, 6.0)        # the child's copies of the pipes are closed: EOF reaches them
    os.waitpid(pid, 0)
    print(json.dumps({"child_ok": child_ok, "gone": gone is not None}))
    """, tmp_path, TRUESTAR_CPU_COMPILE_WORKERS=2, TRUESTAR_CPU_COMPILE_IDLE=3600)
    assert got == {"child_ok": True, "gone": True}


_TWO = """
    import hashlib, json, time
    import torch
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor
    from truestar.kernel import cpu_procs as P

    def wait_gone(limit=120.0):
        t0 = time.time()
        while time.time() - t0 < limit:
            if P.live_workers() == 0:
                return True
            time.sleep(0.1)
        return False

    g = torch.Generator().manual_seed(0)
    x, w1, w2 = (torch.randn(8, 16, generator=g), torch.randn(16, 64, generator=g),
                 torch.randn(64, 4, generator=g))
    ex = CompiledExecutor("cpu", "float32")

    @truestar.native(executor=ex)
    def mlp(x: Tensor["B", 16], w1: Tensor[16, 64], w2: Tensor[64, 4]) -> Tensor["B", 4]:
        return ops.tanh(x @ w1) @ w2

    out = {"a": hashlib.sha256(mlp(x, w1, w2).numpy().tobytes()).hexdigest()}
    out["pools_a"] = P.pools_started[0]
    out["gone"] = wait_gone()
    jobs = P.jobs_sent[0]
    ex2 = CompiledExecutor("cpu", "float32")

    @truestar.native(executor=ex2)
    def mlp2(x: Tensor["B", 16], w1: Tensor[16, 64], w2: Tensor[64, 4]) -> Tensor["B", 4]:
        return ops.sigmoid(ops.exp(x @ w1) * 0.5) @ w2 + 1.0

    out["b"] = hashlib.sha256(mlp2(x, w1, w2).numpy().tobytes()).hexdigest()
    out["verified"] = bool(ex.programs[0].verified) and bool(ex2.programs[0].verified)
    out["pools"] = P.pools_started[0]
    out["new_jobs"] = P.jobs_sent[0] - jobs
    print(json.dumps(out))
"""


def test_restarted_workers_give_the_same_bits(tmp_path):
    pytest.importorskip("numba")
    alone, _ = _py(_TWO.replace("wait_gone()", "True"), tmp_path / "alone",
                   TRUESTAR_CPU_COMPILE_WORKERS=0)
    pooled, _ = _py(_TWO, tmp_path / "pooled", TRUESTAR_CPU_COMPILE_WORKERS=2, TRUESTAR_CPU_COMPILE_IDLE=1)
    assert pooled["verified"] and alone["verified"], pooled
    assert pooled["pools_a"] == 1 and pooled["gone"], pooled
    assert pooled["pools"] == 2 and pooled["new_jobs"] > 0, pooled      # the second program restarted them
    assert (pooled["a"], pooled["b"]) == (alone["a"], alone["b"])
