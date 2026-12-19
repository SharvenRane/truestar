"""Cold first call overlap (2026-12-05, A1 encoder cold first result 12.3 s, torch.compile 2.1 s): the
dry run before a program's first call also starts the Lumen GEMM schedule prebuilds of every
launch the route rule gives to Lumen (gemm_f32.prefetch_tune), Triton's C utilities are built once
before the prefetch threads start (each thread built the same one at once), and each prefetched
kernel's C launcher is built in its prefetch thread, not on the calling thread at the first launch.
Each runs in a new process with an empty TRUESTAR_CACHE_DIR (Triton's binaries live under it), so
every compile is cold. The bits are the same with the prefetch off."""

import json
import os
import subprocess
import sys

import pytest

from truestar.lumen import driver, gemm, gemm_f32 as g32, gemm_validate

def _has_gpu_early():
    try:
        import torch
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r'''
import json, sys, threading, hashlib
import torch, torch.nn as nn
import triton.runtime.build as B
builds = []
orig_build, orig_src = B._build, B.compile_module_from_src
def build(name, *a, **k):
    builds.append((name, threading.current_thread().name))
    return orig_build(name, *a, **k)
B._build = build
from truestar import ir
from truestar.compiler import compile_program
from truestar.lumen import gemm_f32, gemm_validate
checks = []
orig_check = gemm_validate.check32
def check(*a, **k):
    checks.append(threading.current_thread().name)
    return orig_check(*a, **k)
gemm_validate.check32 = check
import triton
compiles = [0]
def hook(**kw):
    compiles[0] += 1
    return False
triton.knobs.runtime.jit_post_compile_hook = hook
torch.manual_seed(0)
import os
from truestar.kernel import compiler as _kc
_kc.PREFETCH = os.environ.get("TS_TEST_PREFETCH", "1") != "0"     # kernel.compiler.PREFETCH, set in this process
tail = [nn.LayerNorm(64), nn.Softmax(-1)]
if os.environ.get("TS_TEST_NOTAIL"):
    tail = []
m = nn.Sequential(*(tail if os.environ.get("TS_TEST_TAIL") else [nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64)] + tail)).eval()
x = torch.randn(32, 64, generator=torch.Generator().manual_seed(1))
cp = compile_program(ir.import_module(m, (x,), name="mlp"), "cuda", "float32")
from truestar.kernel import compiler as kc
drv = getattr(kc, "_driver_thread", None)
drv_started = drv.name if drv is not None else None
pool = getattr(gemm_f32, "_pool", None)
pool_at_compile = len(pool.procs) if pool is not None else 0
out = cp([x.cuda()])[0]
getattr(gemm_f32, "close_prebuild_pool", lambda: None)()
from truestar.kernel import tune
routes = [r.get("chosen") for r in tune.stats.log if r.get("rule") == "library.covers"]
searches = [r.get("kernel") for r in tune.stats.log if "compile_seconds" in r]
print(json.dumps({"routes": routes, "searches": searches, "compiles": compiles[0], "builds": builds, "checks": checks, "inflight": len(getattr(gemm_f32, "_inflight", {})), "driver_thread": drv_started, "pool_at_compile": pool_at_compile,
                  "sha": hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest()}))
'''


@pytest.mark.skipif(not _has_gpu_early(), reason="needs CUDA and Triton")
def test_a_launch_the_route_gives_to_lumen_compiles_and_tunes_no_triton_binary(tmp_path):
    """Both Linear layers of the MLP go to Lumen's GEMM (library.covers): before 2026-12-05 the
    first call still chose (and the dry run compiled) the Triton side's configs, a launch no call
    ran; a refused Lumen call falls back to the default config (_alt), compiled when it happens."""
    tail = _child(tmp_path, "tail", TS_TEST_TAIL="1")     # the same program without the two GEMMs
    assert tail["routes"] == []
    for prefetch in ("1", "0"):
        got = _child(tmp_path, f"route{prefetch}", TS_TEST_PREFETCH=prefetch)
        assert got["routes"] == ["library", "library"], got["routes"]
        assert got["searches"] == [] and got["compiles"] == tail["compiles"], (got, tail["compiles"])


def _has_gpu():
    try:
        import torch
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def _child(tmp_path, name, **env):
    e = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / name), PYTHONPATH=os.path.join(ROOT, "src"))
    e.pop("TRITON_CACHE_DIR", None)
    e.update(env)
    r = subprocess.run([sys.executable, "-c", CHILD], env=e, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")
def test_a_cold_first_call_builds_launchers_and_lumen_schedules_off_the_calling_thread(tmp_path):
    got = _child(tmp_path, "on")
    names = [n for n, _ in got["builds"]]
    assert names.count("cuda_utils") == 1, got["builds"]        # once, not once per prefetch thread
    launchers = [t for n, t in got["builds"] if n == "__triton_launcher"]
    # a prefetch thread, or the thread that sent its compile early (triton_procs.compile_early).
    # Triton 3.7 and later build no launcher per kernel (CudaLauncher takes the driver utilities' one
    # C launch, backends/nvidia/driver.py of 3.7.1, 3.8.0 and 3.9.0 read; the base suite saw only
    # cuda_utils built), so there none is built on any thread, the calling thread included
    import triton.backends.nvidia.driver as nd
    if not hasattr(nd, "make_launcher"):
        assert launchers == [], got["builds"]
    else:
        assert launchers, got["builds"]
    assert all(t.startswith(("truestar-prefetch", "truestar-triton-early")) for t in launchers), got["builds"]
    assert got["inflight"] >= 1                         # the dry run started the GEMM prebuilds
    assert got["checks"] == [], "a Lumen schedule was validated in the calling process"
    off = _child(tmp_path, "off", TS_TEST_PREFETCH="0")
    assert off["sha"] == got["sha"]


@pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")
def test_triton_driver_builds_during_the_compile_only_when_a_kernel_needs_triton(tmp_path):
    """compile_program starts building Triton's C utilities in a background thread once it has a
    kernel no library slot can take (LayerNorm, Softmax), so the build overlaps the compile and the
    first call's start (2026-12-06, resnet18 cold first result 9.35 -> 9.08 s); a program of
    Lumen GEMMs only builds nothing (the A1 MLP compiles no Triton binary)."""
    got = _child(tmp_path, "drv")
    assert got["driver_thread"] == "truestar-triton-driver"
    assert [t for n, t in got["builds"] if n == "cuda_utils"] == ["truestar-triton-driver"], got["builds"]
    lumen = _child(tmp_path, "nodrv", TS_TEST_NOTAIL="1")
    assert lumen["driver_thread"] is None
    assert [n for n, _ in lumen["builds"] if n == "cuda_utils"] == [], lumen["builds"]


@pytest.fixture
def _cpu_cache(tmp_path, monkeypatch):
    if gemm.ptxas() is None:
        pytest.skip("no pinned ptxas")
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TRUESTAR_LUMEN_PREBUILD", raising=False)
    monkeypatch.delenv("TRUESTAR_TUNE", raising=False)
    monkeypatch.setattr(driver, "arch", lambda device=0: "sm_89")
    g32._cache.clear()
    g32._tuned.clear()
    yield tmp_path
    g32.close_prebuild_pool()
    g32._cache.clear()


def test_prefetch_tune_starts_the_prebuild_the_first_call_then_waits_for(monkeypatch, _cpu_cache):
    import torch
    a = torch.empty((96, 64), device="meta")
    b = torch.empty((64, 128), device="meta")
    bias = torch.empty((128,), device="meta")
    assert g32.prefetch_tune(a, b, "kn", "strict", bias, None, True, False) is True
    epi = g32.Epilogue(bias=True, relu=True)
    timed = g32._timed_list(96, 128, 64, "mk", "kn", 0)     # the list prefetch_tune hands the workers
    calls = []
    orig = gemm_validate.check32
    monkeypatch.setattr(gemm_validate, "check32", lambda *x, **k: calls.append(1) or orig(*x, **k))
    g32._prebuild(timed, "fma", "kn", epi, 0, "mk")          # autotune's prebuild: waits for that one
    assert calls == []
    for c in timed:     # the timing loop's compiles read the workers' proofs
        g32.compile_gemm32(c, "fma", "kn", epi, arch="sm_89", device=0, load=False)
    assert calls == []
    # a shape already tuned in this process, TF32 and an off switch start nothing
    g32._tuned[("fma", 96, 128, 64, "kn", "mk", epi)] = timed[0]
    assert g32.prefetch_tune(a, b, "kn", "strict", bias, None, True, False) is False
    assert g32.prefetch_tune(a, b, "kn", "tf32", bias, None, True, False) is False
    monkeypatch.setenv("TRUESTAR_TUNE", "off")
    assert g32.prefetch_tune(a, torch.empty((64, 256), device="meta"), "kn") is False


@pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")
def test_lumen_prebuild_workers_start_during_the_compile_when_a_gemm_can_take_the_library(tmp_path):
    """compile_program starts Lumen's prebuild workers at its first kernel a library slot can take
    (gemm_f32.start_prebuild_pool), so their start overlaps the compile instead of the first
    call's first prebuild (A1 mlp cold first result 2.81 -> 2.74 s on the 8 vCPU L40S box,
    2026-12-06); a program without such a kernel starts none. The output is the same."""
    got = _child(tmp_path, "pool")
    assert got["pool_at_compile"] >= 1, got
    tail = _child(tmp_path, "nopool", TS_TEST_TAIL="1")
    assert tail["pool_at_compile"] == 0, tail
    off = _child(tmp_path, "pooloff", TRUESTAR_LUMEN_PREBUILD="threads")
    assert off["pool_at_compile"] == 0 and off["sha"] == got["sha"]
