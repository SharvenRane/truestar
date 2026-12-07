"""Lumen's schedule prebuild (gemm_f32._prebuild, the cold first call of a float32 GEMM shape)
validates and assembles the timed schedules in worker processes, kept for the next prebuild of the
process (2026-12-05): the validator holds
the GIL, so threads in the calling process ran them nearly one after the other. The workers write
into the same disk cache under the same keys, so the timing loop's compile reads back the same
proofs and cubins; the parent validates nothing itself, a dead worker's schedules are built by the
caller, the workers exit when the pool closes, and TRUESTAR_LUMEN_PREBUILD=threads keeps the old in process threads. CPU only (ptxas runs
on the host)."""

import pytest

from truestar.lumen import driver, gemm, gemm_f32 as g32, gemm_validate

CFGS = list(g32.AUTO[:4])
EPI = g32.Epilogue(bias=True, relu=True)


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    if gemm.ptxas() is None:
        pytest.skip("no pinned ptxas (Triton's bundled one or TRUESTAR_PTXAS)")
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TRUESTAR_LUMEN_DISK_CACHE", raising=False)
    monkeypatch.delenv("TRUESTAR_LUMEN_PREBUILD", raising=False)
    monkeypatch.setenv("TRUESTAR_AOT", "0")     # build every schedule (the shipped ones: test_aotlib.py)
    monkeypatch.setattr(driver, "arch", lambda device=0: "sm_89")
    g32._cache.clear()          # kernels an earlier test compiled in this process
    g32.close_prebuild_pool()   # workers an earlier test started carry its environment (TRUESTAR_AOT)
    yield tmp_path
    g32._cache.clear()
    g32.close_prebuild_pool()


def _count_checks(monkeypatch):
    calls = []
    orig = gemm_validate.check32

    def counted(*a, **k):
        calls.append(1)
        return orig(*a, **k)
    monkeypatch.setattr(gemm_validate, "check32", counted)
    return calls


def test_the_prebuild_validates_in_worker_processes_and_the_loop_reads_their_proofs(monkeypatch, _cache):
    calls = _count_checks(monkeypatch)
    g32._prebuild(CFGS, "fma", "kn", EPI, 0, "mk")
    assert calls == [], "the calling process validated a schedule itself"
    assert g32.prebuild_stats["procs"] >= 2 and g32.prebuild_stats["worker_failures"] == 0
    before = dict(gemm.stats)
    for c in CFGS:      # what the timing loop does next: every proof and cubin is read back
        g32.compile_gemm32(c, "fma", "kn", EPI, arch="sm_89", device=0, load=False)
        gemm.assemble(g32.generate(c, "fma", "kn", EPI, "sm_89", "mk", 0), "sm_89")
    assert calls == []
    assert gemm.stats.get("validations_cached", 0) - before.get("validations_cached", 0) == len(CFGS)
    assert gemm.stats.get("assembles_cached", 0) - before.get("assembles_cached", 0) == len(CFGS)


def test_a_worker_proof_is_the_proof_this_process_computes(monkeypatch, _cache, tmp_path_factory):
    g32._prebuild(CFGS[:2], "fma", "kn", EPI, 0, "mk")
    got = g32.compile_gemm32(CFGS[0], "fma", "kn", EPI, arch="sm_89", device=0, load=False).record
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path_factory.mktemp("other")))
    g32._cache.clear()
    here = g32.compile_gemm32(CFGS[0], "fma", "kn", EPI, arch="sm_89", device=0, load=False).record
    import json
    assert got["validator"].pop("cached") is True and "cached" not in here["validator"]
    for r in (got, here):
        r["validator"].pop("seconds")
    assert json.loads(json.dumps(got, default=str)) == json.loads(json.dumps(here, default=str))


def _children():
    import glob
    import os
    kids = set()
    for f in glob.glob(f"/proc/{os.getpid()}/task/*/children"):
        kids |= {int(x) for x in open(f).read().split()}
    return kids


def test_the_workers_are_reused_and_none_is_left_after_close(monkeypatch, _cache):
    import os
    if not os.path.exists(f"/proc/{os.getpid()}/task"):
        pytest.skip("no /proc")
    g32.close_prebuild_pool()
    g32._prebuild(CFGS, "fma", "kn", EPI, 0, "mk")
    started = g32.prebuild_stats["started"]
    pids = {p.pid for p in g32._pool.procs}
    assert len(pids) >= 2 and pids <= _children()
    g32._prebuild(CFGS, "fma", "kn", g32.Epilogue(bias=True), 0, "mk")     # another epilogue
    assert g32.prebuild_stats["started"] == started, "a second prebuild started new workers"
    g32.close_prebuild_pool()
    assert not pids & _children(), "a prebuild worker is still running (or an unreaped zombie)"


def test_a_dead_worker_leaves_its_schedules_to_the_calling_process(monkeypatch, _cache):
    g32.close_prebuild_pool()
    g32._prebuild(CFGS[:2], "fma", "kn", EPI, 0, "mk")
    for p in g32._pool.procs:
        p.kill()
        p.wait()
    g32._prebuild(CFGS, "fma", "kn", g32.Epilogue(residual=True), 0, "mk")
    assert g32.prebuild_stats["worker_failures"] >= 1
    calls = _count_checks(monkeypatch)
    for c in CFGS:      # the timing loop's compile validates what no worker did, here
        g32.compile_gemm32(c, "fma", "kn", g32.Epilogue(residual=True), arch="sm_89", device=0, load=False)
    assert len(calls) == len(CFGS)
    g32.close_prebuild_pool()


def test_threads_mode_validates_in_this_process(monkeypatch, _cache):
    monkeypatch.setenv("TRUESTAR_LUMEN_PREBUILD", "threads")
    calls = _count_checks(monkeypatch)
    g32._prebuild(CFGS, "fma", "kn", EPI, 0, "mk")
    assert len(calls) == len(CFGS)
