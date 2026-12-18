"""Triton compiles in worker processes (kernel/triton_procs.py, A1 cold first result 2026-12-06).

A worker compiles a generated kernel module's JITFunction for an explicit target into the same
TRITON_CACHE_DIR; the caller's own compile() then finds the binary there (a cache hit, nothing
compiled twice), and the binary is byte for byte the one the caller compiles itself. No GPU is
needed: Triton compiles for an explicit target with its bundled ptxas."""

import os
import subprocess
import sys

import pytest

triton = pytest.importorskip("triton")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODULE = '''import triton
import triton.language as tl


@triton.jit
def _twice(x):
    return x + x


@triton.jit
def kern(p_x, p_o, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(p_o + i, _twice(tl.load(p_x + i, mask=m)), mask=m)
'''

CHILD = r'''
import importlib.util, json, os, sys, glob
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, get_cache_invalidating_env_vars
import triton
from truestar.kernel import triton_procs
path, mode = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("truestar_kernel_triton_test", path)
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
src = ASTSource(m.kern, {"p_x": "*fp32", "p_o": "*fp32", "n": "i32", "BLOCK": "constexpr"}, {"BLOCK": 128},
                {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]})
target = GPUTarget("cuda", 89, 32)
env = get_cache_invalidating_env_vars()
routed = False
if mode == "worker":
    triton_procs.start(1)
    routed = triton_procs.compile_in_worker(src, target, {"num_warps": 4}, env, os.environ["TRITON_CACHE_DIR"])
before = sorted(glob.glob(os.path.join(os.environ["TRITON_CACHE_DIR"], "*", "*.cubin")))
hits = []
triton.knobs.compilation.listener = lambda **k: hits.append(k["cache_hit"])
k = triton.compile(src, target=target, options={"num_warps": 4}, _env_vars=env)
triton_procs.close()
print(json.dumps({"routed": routed, "hit": hits, "hash": k.hash, "cubin": k.asm["cubin"].hex(), "before": len(before)}))
'''


def _run(tmp_path, mode):
    mod = tmp_path / "k_test.py"
    if not mod.exists():    # one file: the line table holds its directory and modification time
        mod.write_text(MODULE)
    d = tmp_path / ("tc_" + mode)
    env = dict(os.environ, TRITON_CACHE_DIR=str(d), PYTHONPATH=os.path.join(ROOT, "src"))
    env.pop("TRUESTAR_TRITON_PROCS", None)
    r = subprocess.run([sys.executable, "-c", CHILD, str(mod), mode], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    import json
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_worker_compile_is_the_callers_binary_and_a_cache_hit(tmp_path):
    here = _run(tmp_path, "here")
    w = _run(tmp_path, "worker")
    assert here["routed"] is False and here["hit"] == [False] and here["before"] == 0
    assert w["routed"] is True and w["before"] == 1, w      # the worker wrote the binary
    assert w["hit"] == [True]                               # the caller compiled nothing
    assert w["hash"] == here["hash"] and w["cubin"] == here["cubin"]


def test_off_switch_and_no_pool_leave_the_compile_to_the_caller(monkeypatch):
    from truestar.kernel import triton_procs as tp
    tp.close()
    assert tp.compile_in_worker(object(), None, {}, {}, "/nonexistent") is False   # no pool
    monkeypatch.setenv("TRUESTAR_TRITON_PROCS", "0")
    assert tp.enabled() is False
    tp.start(1)
    assert tp._pool is None


LAUNCH = r'''
import importlib.util, json, sys, types
from triton.compiler.compiler import ASTSource
import triton.runtime.build as B
import triton.backends.nvidia.driver as nd
from truestar.kernel import triton_procs
spec = importlib.util.spec_from_file_location("truestar_kernel_triton_test2", sys.argv[1])
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
src = ASTSource(m.kern, {"p_x": "*fp32", "p_o": "*fp32", "n": "i32", "BLOCK": "constexpr"}, {"BLOCK": 128}, {})
builds = []
orig = B._build
B._build = lambda name, *a, **k: builds.append(name) or orig(name, *a, **k)
triton_procs.launcher_ahead(src)
ahead = list(builds)
meta = types.SimpleNamespace(tensordesc_meta=(), num_ctas=1, global_scratch_size=0, global_scratch_align=1,
                             profile_scratch_size=0, profile_scratch_align=1, launch_cooperative_grid=False,
                             launch_pdl=False)
nd.CudaLauncher(src, meta)                      # what the binary's first load builds
print(json.dumps({"ahead": ahead, "after": builds[len(ahead):], "stats": triton_procs.launcher_stats}))
'''


def test_launcher_built_ahead_is_the_one_the_first_load_uses(tmp_path):
    """The launcher built while the worker compiles (launcher_ahead) is the module Triton's own
    CudaLauncher loads at the binary's first load: that load builds nothing."""
    try:
        import triton.backends.nvidia.driver as nd
        nd.library_dirs()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no CUDA driver library: {e}")
    mod = tmp_path / "k_test.py"
    mod.write_text(MODULE)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tmp_path / "tc"), PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, "-c", LAUNCH, str(mod)], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    import json
    got = json.loads(r.stdout.strip().splitlines()[-1])
    if not hasattr(nd, "make_launcher"):
        # Triton 3.7 and later (3.7.1, 3.8.0, 3.9.0 read): CudaLauncher takes the driver utilities'
        # one C launch and builds no module per kernel, so there is nothing to build ahead and the
        # first load builds no launcher either (only the utilities, cuda_utils, in a cold cache).
        # Fails before: launcher_ahead called the missing make_launcher and counted a failure.
        assert got["ahead"] == [] and got["stats"] == {"built": 0, "failed": 0}, got
        assert "__triton_launcher" not in got["after"], got
        return
    assert got["ahead"] == ["__triton_launcher"] and got["stats"]["built"] == 1, got
    assert got["after"] == [], got


def _has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


PROGRAM = r'''
import hashlib, json
import torch, torch.nn as nn
from truestar import ir
from truestar.compiler import compile_program
from truestar.kernel import triton_procs, triton_index
torch.manual_seed(0)
m = nn.Sequential(nn.LayerNorm(64), nn.Softmax(-1), nn.LayerNorm(64)).eval()
x = torch.randn(32, 64, generator=torch.Generator().manual_seed(1))
cp = compile_program(ir.import_module(m, (x,), name="ln"), "cuda", "float32")
out = cp([x.cuda()])[0]
print(json.dumps({"procs": triton_procs.stats, "early": triton_procs.early_stats, "misses": triton_index.stats.misses,
                  "sha": hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest()}))
'''


@pytest.mark.skipif(not _has_gpu(), reason="needs CUDA")
def test_a_cold_first_call_compiles_each_binary_once_in_a_worker_sent_before_the_driver(tmp_path):
    """The dry run sends its compiles to the workers while Triton's driver still builds
    (compile_early); the warmups that follow wait for those compiles instead of sending their own,
    so each binary the index missed is compiled once, in a worker; the bits are those of the
    in-process compile (TRUESTAR_TRITON_PROCS=0)."""
    def run(name, **extra):
        e = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / name), PYTHONPATH=os.path.join(ROOT, "src"))
        e.pop("TRITON_CACHE_DIR", None)
        e.pop("TRUESTAR_TRITON_PROCS", None)
        e.update(extra)
        r = subprocess.run([sys.executable, "-c", PROGRAM], env=e, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]
        import json
        return json.loads(r.stdout.strip().splitlines()[-1])
    on = run("on")
    assert on["early"]["sent"] >= 1, on
    assert on["misses"] >= 1 and on["procs"]["routed"] == on["misses"] and on["procs"]["failed"] == 0, on
    off = run("off", TRUESTAR_TRITON_PROCS="0")
    assert off["procs"]["routed"] == 0 and off["early"]["sent"] == 0, off
    assert off["sha"] == on["sha"]


AHEAD = r"""
import hashlib, json, os
import torch
from truestar.lumen import gemm_f32 as g
g.TUNE_AHEAD = os.environ.get("TS_TEST_TUNE_AHEAD") != "0"
a = torch.randn(96, 64, generator=torch.Generator().manual_seed(1)).cuda()
b = torch.randn(64, 128, generator=torch.Generator().manual_seed(2)).cuda()
bias = torch.randn(128, generator=torch.Generator().manual_seed(3)).cuda()
started = g.prefetch_tune(a, b, "kn", "strict", bias, None, True, False)
if g.TUNE_AHEAD:
    rec = g._ahead[next(iter(g._ahead))]
    g._inflight[rec[0]].wait(600)                   # the dry run's prebuild is over
    calls = [0]
    g.tune_ahead(lambda: calls.__setitem__(0, calls[0] + 1) or calls[0] < 3)
before = g.stats.get("autotunes", 0)
out = g.matmul(a, b, "kn", "strict", bias, None, True)
torch.cuda.synchronize()
g.close_prebuild_pool()
print(json.dumps({"started": started, "ahead": g.ahead_stats, "before": before, "autotunes": g.stats.get("autotunes", 0),
                  "left": len(g._ahead), "sha": hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest()}))
"""


@pytest.mark.skipif(not _has_gpu(), reason="needs CUDA")
def test_a_gemm_timed_ahead_on_stand_ins_is_not_timed_again_and_gives_the_same_bits(tmp_path):
    """gemm_f32.tune_ahead times a GEMM the dry run registered (prefetch_tune) once its prebuild is
    over, on zero filled operands of its shapes; the GEMM's own first call then finds the winner
    (no second autotune), and its bits are those of a process that times at the call
    (gemm_f32.TUNE_AHEAD False: every schedule gives the same bits)."""
    def run(name, **extra):
        e = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / name), PYTHONPATH=os.path.join(ROOT, "src"))
        e.pop("TRITON_CACHE_DIR", None)
        e.update(extra)
        r = subprocess.run([sys.executable, "-c", AHEAD], env=e, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]
        import json
        return json.loads(r.stdout.strip().splitlines()[-1])
    on = run("on")
    off = run("off", TS_TEST_TUNE_AHEAD="0")
    assert on["started"] and off["started"]
    assert on["ahead"] == {"timed": 1, "failed": 0} and on["left"] == 0, on
    assert on["before"] == 1 and on["autotunes"] == 1, on      # timed ahead, not again at the call
    assert off["ahead"]["timed"] == 0 and off["before"] == 0 and off["autotunes"] == 1, off
    assert on["sha"] == off["sha"]


def test_the_pool_starts_small_and_grows_when_many_binaries_are_coming(monkeypatch):
    """A cold first call with a few Triton compiles (decode 7, encoder 3) keeps FIRST workers: each
    worker's start imports Triton (about 0.4 s of CPU), and on the 8 vCPU L40S box 7 of them cost
    the decode first result 0.26 s. At GROW_AT coming binaries (resnet18 has 74) the pool grows to
    tune._workers(), in a background thread."""
    import time
    from truestar.kernel import triton_procs as tp
    tp.close()
    monkeypatch.delenv("TRUESTAR_TRITON_PROCS", raising=False)
    monkeypatch.setenv("TRUESTAR_TUNE_WORKERS", "5")
    try:
        tp.start()
        assert len(tp._pool.all) == tp.FIRST == 2
        for _ in range(tp.GROW_AT - 1):
            tp.need()
        time.sleep(0.2)
        assert len(tp._pool.all) == 2             # 15 binaries: still the first two
        tp.need()
        t0 = time.time()
        while len(tp._pool.all) < 5 and time.time() - t0 < 30:
            time.sleep(0.05)
        assert len(tp._pool.all) == 5             # grown to tune._workers(), once
        for _ in range(40):
            tp.need()
        time.sleep(0.2)
        assert len(tp._pool.all) == 5
    finally:
        tp.close()
    assert tp._needed == 0 and tp._pool is None
