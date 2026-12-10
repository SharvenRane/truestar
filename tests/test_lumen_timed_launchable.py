"""Lumen's float32 autotune (gemm_f32.autotune) and its cold prebuild (prefetch_tune, _prebuild)
build only the schedules its timing loop can launch (2026-12-06). AUTO_MID (9 to 128 rows) brought
SgemmConfig(16, 32, 256, 2, 4, 2), whose 104.5 KB of shared memory with B stored [K, N] is above the
L40S's 99 KB per block: the prebuild workers validated and assembled it (the most expensive
schedule of the list), then the loop's load failed (TS1604) and skipped it, and the next shape of
the same epilogue built it again on the calling thread. The 2 column block SgemmConfig.check
refuses for that layout did the same. The cold first result of the A1 MLP went from 2.5 s to 3.4 s.

The timed set and the winner are unchanged: only schedules the loop always skipped are left out,
and only when the device's limit is read (otherwise the loop decides, as before)."""

import pytest

from truestar.lumen import driver, gemm_f32 as g32
from truestar.lumen.errors import LumenError

# the prebuild worker processes run only off Windows (gemm_f32 skips them where os.name is "nt":
# the pool waits on its pipes with select, which Windows has only for sockets)
posix_workers = pytest.mark.skipif(__import__("os").name == "nt", reason="prebuild worker processes are not used on Windows")

L40S = 101376           # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, sm_89
H100 = 232448           # sm_90


@pytest.fixture
def optin(monkeypatch):
    def set_(v):
        monkeypatch.setattr(g32, "_smem_optin", {})
        if isinstance(v, Exception):
            def boom(attr, device=0):
                raise v
            monkeypatch.setattr(driver, "device_attr", boom)
        else:
            monkeypatch.setattr(driver, "device_attr", lambda attr, device=0: v)
    return set_


def test_a_schedule_above_the_shared_memory_limit_is_not_timed(optin):
    optin(L40S)
    full = g32._timed_list(64, 2048, 1024, "mk")
    kept = g32._timed_list(64, 2048, 1024, "mk", "kn", 0)
    dropped = [c for c in full if c not in kept]
    # the deep block over the L40S's 99 KB, then every 2 column block (the v2 kn body reads B in
    # groups of 4 columns: check() refuses them, 32 x 16 since 12-05, six more since 12-07)
    assert dropped == [g32.SgemmConfig(16, 32, 256, 2, 4, 2, body="v2")] + [c for c in full if c.TN % 4]
    assert g32.SgemmConfig(32, 16, 128, 4, 2, 2, body="v2") in dropped
    assert kept == [c for c in full if c not in dropped]          # the loop's order
    # B stored [N, K]: every schedule fits and check() accepts it
    assert g32._timed_list(64, 2048, 1024, "mk", "nk", 0) == full


def test_the_small_m_list_drops_only_the_refused_kn_blocks(optin):
    optin(L40S)
    full = g32._timed_list(3, 2048, 2048, "mk")
    kept = g32._timed_list(3, 2048, 2048, "mk", "kn", 0)
    assert [c for c in full if c not in kept] == [c for c in full if getattr(c, "TN", 4) % 4]
    assert g32._timed_list(3, 2048, 2048, "mk", "nk", 0) == full


def test_a_larger_limit_keeps_the_deep_block_and_no_limit_keeps_all(optin):
    optin(H100)
    kept = g32._timed_list(64, 2048, 1024, "mk", "kn", 0)
    assert g32.SgemmConfig(16, 32, 256, 2, 4, 2, body="v2") in kept
    optin(RuntimeError("no driver"))
    full = g32._timed_list(64, 2048, 1024, "mk")
    kept = g32._timed_list(64, 2048, 1024, "mk", "kn", 0)
    assert [c for c in full if c not in kept] == [c for c in full if c.TN % 4]     # the kn refusals only


@posix_workers
def test_prefetch_tune_hands_the_workers_only_launchable_schedules(optin, monkeypatch):
    optin(L40S)
    import torch
    got = []
    monkeypatch.setattr(g32, "prebuild_mode", lambda: "procs")
    monkeypatch.setattr(g32.gemm, "disk_cache_on", lambda: True)
    monkeypatch.setattr(g32.gemm, "ptxas", lambda: ("/bin/true", "x"))
    monkeypatch.setattr(g32, "_autotune_path", lambda *a: None)
    monkeypatch.setattr(driver, "arch", lambda device=0: "sm_89")
    monkeypatch.setattr(g32, "_prebuild_async", lambda todo, *a: got.append(list(todo)) or True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # no winner in this process yet (prefetch_tune starts nothing for a tuned GEMM): the B64 MLP of
    # tests/test_tune_bits_rule.py times this very GEMM (64 x 1024 by 1024 x 2048, bias and GELU),
    # and earlier in the same worker it left the key in _tuned (L40S suite, 2026-12-09). The dry
    # run's record of the GEMM it started goes to a dict of the test's own, not the process's.
    monkeypatch.setattr(g32, "_tuned", {})
    monkeypatch.setattr(g32, "_ahead", {})
    a = torch.empty(64, 1024, device="meta")
    b = torch.empty(1024, 2048, device="meta")      # B stored [K, N]
    assert g32.prefetch_tune(a, b, "kn", bias=torch.empty(2048, device="meta"), gelu=True)
    assert got and g32.SgemmConfig(16, 32, 256, 2, 4, 2, body="v2") not in got[0]
    assert got[0] == g32._timed_list(64, 2048, 1024, "mk", "kn", 0)


def _gpu():
    try:
        import torch
        return torch.cuda.is_available() and driver.available()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _gpu(), reason="needs a CUDA GPU and the driver API")
@pytest.mark.parametrize("M", [3, 64])
@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_every_dropped_schedule_is_one_the_loop_could_not_launch(M, bl, tmp_path, monkeypatch):
    """On this GPU: each schedule _timed_list leaves out fails compile_gemm32's load (so the timing
    loop skipped it before and the winner cannot change); each one it keeps loads."""
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_LUMEN_PREBUILD", "threads")
    monkeypatch.setattr(g32, "_smem_optin", {})
    epi = g32.Epilogue(bias=True, gelu=True)
    full = g32._timed_list(M, 2048, 1024, "mk")
    kept = g32._timed_list(M, 2048, 1024, "mk", bl, 0)
    for c in full:
        if isinstance(c, g32.GemvConfig):
            assert c in kept    # always kept: its own refusals (no GELU epilogue) cost nothing
            continue
        if c in kept and g32.smem_bytes(c, bl, "mk") <= 48 * 1024:
            continue            # loads like every small block (the limit only matters above 48 KB)
        try:
            g32.compile_gemm32(c, "fma", bl, epi, device=0, a_layout="mk")
            ok = True
        except LumenError:
            ok = False
        assert ok == (c in kept), (c, bl)


def test_prebuild_workers_start_one_blas_thread(monkeypatch):
    """The workers import NumPy, whose OpenBLAS started a spinning thread per CPU in each of them:
    0.7 s of CPU per worker on the cold path. The validator calls no BLAS."""
    import subprocess
    seen = []

    class P:
        def __init__(self, cmd, **k):
            seen.append(k["env"])
    monkeypatch.setattr(subprocess, "Popen", P)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    g32._Pool(2)
    assert len(seen) == 2
    for env in seen:
        assert env["OPENBLAS_NUM_THREADS"] == "1" and env["OMP_NUM_THREADS"] == "1"
        assert env["TRUESTAR_LUMEN_PREBUILD"] == "threads"


_ECHO = r"""
import os, pickle, struct, sys, time
inp = sys.stdin.buffer
out = os.fdopen(os.dup(1), "wb", 0)
while True:
    head = inp.read(4)
    if len(head) < 4:
        break
    job = pickle.loads(inp.read(struct.unpack("<I", head)[0]))
    time.sleep(job[1])
    out.write(b"\x01")
"""


def _echo_pool(n):
    import subprocess
    import sys
    pool = g32._Pool.__new__(g32._Pool)
    pool.procs = [subprocess.Popen([sys.executable, "-c", _ECHO], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, bufsize=0) for _ in range(n)]
    return pool


@posix_workers
def test_a_free_worker_takes_the_next_prebuild_before_this_one_ends():
    """Two workers, a slow and a fast schedule: the worker the fast one frees takes the next
    queued prebuild's schedule (more()) at once, not after the slow one ends."""
    pool = _echo_pool(2)
    order, calls = [], []

    def more():
        calls.append(1)
        return [("sleep", 0.05)] if len(calls) == 1 else None
    try:
        failed = pool.run([("sleep", 0.6), ("sleep", 0.02)], more=more, done=order.append)
    finally:
        pool.close()
    assert failed == 0
    assert order == [1, 2, 0]


@posix_workers
def test_the_prebuild_stream_sets_each_event_when_its_own_schedules_are_over(monkeypatch):
    import queue
    import threading
    import time
    pool = _echo_pool(2)
    monkeypatch.setattr(g32, "_pool", pool)
    monkeypatch.setattr(g32, "_payloads", lambda todo, *a, **k: [("sleep", t) for t in todo])
    q = queue.Queue()
    e1, e2 = threading.Event(), threading.Event()
    item = lambda ev, todo: (("fma", "kn", None, "sm_89", "mk", "/tmp", ()), ev, todo, "fma", "kn",
                             None, "sm_89", "mk", None)
    q.put(item(e1, [0.05, 0.05]))
    q.put(item(e2, [0.8, 0.05]))
    t0 = time.monotonic()
    threading.Thread(target=g32._prebuild_loop, args=(q,), daemon=True).start()
    try:
        assert e1.wait(5)
        t1 = time.monotonic() - t0
        assert not e2.is_set() and t1 < 0.6      # the first does not wait for the second
        assert e2.wait(5)
    finally:
        pool.close()


@pytest.mark.skipif(not __import__("os").path.exists("/proc/self/stat"), reason="reads /proc")
def test_prebuild_workers_run_below_the_callers_priority():
    """A worker yields the CPU to the Triton compiles and the calling process the first call
    waits for (its own schedules only delay their own GEMM's timing)."""
    import os
    pool = g32._Pool(1)
    try:
        assert pool.procs
        pid = pool.procs[0].pid
        import time
        for _ in range(100):        # the worker renices itself as it starts
            nice = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[16])
            if nice:
                break
            time.sleep(0.05)
        assert nice == os.nice(0) + g32.PREBUILD_NICE
    finally:
        pool.close()
