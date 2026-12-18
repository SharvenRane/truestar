"""The shipped ahead of time Triton library (kernel/aotlib.py, A1 cold first result 2026-12-06).

A binary recorded under its library key loads back as Triton's CompiledKernel with the same
machine code; a request differing in any compile input misses; TRUESTAR_AOT=0 turns it off; the
key follows the contents of library files (libdevice), not where they are, and the ptxas version;
a corrupt shipped file is not loaded. On a GPU, a program
whose kernels are all in the library compiles no Triton binary and gives the bits of the program
that compiles them."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("triton")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODULE = '''import triton
import triton.language as tl


@triton.jit
def kern(p_x, p_o, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(p_o + i, tl.load(p_x + i, mask=m) * 2.0, mask=m)
'''

CHILD = r'''
import importlib.util, json, os, sys
from pathlib import Path
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, get_cache_invalidating_env_vars
import triton
from truestar.kernel import aotlib
path, lib = sys.argv[1], sys.argv[2]
aotlib.LIB = Path(lib)
spec = importlib.util.spec_from_file_location("truestar_kernel_triton_aot", path)
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
def src(block):
    return ASTSource(m.kern, {"p_x": "*fp32", "p_o": "*fp32", "n": "i32", "BLOCK": "constexpr"}, {"BLOCK": block}, {})
target = GPUTarget("cuda", 89, 32)
env = get_cache_invalidating_env_vars()
opts = {"num_warps": 4}
k = triton.compile(src(128), target=target, options=opts, _env_vars=env)
os.environ["TRUESTAR_AOT_RECORD"] = lib
aotlib.record(src(128), target, opts, env, k)
del os.environ["TRUESTAR_AOT_RECORD"]
got = aotlib.load(src(128), target, opts, env)
other = aotlib.load(src(64), target, opts, env)
from triton.backends.nvidia.compiler import get_ptxas_version
os.environ["TRITON_MOCK_PTX_VERSION"] = "another ptxas"     # TRITON_PTXAS_PATH elsewhere
get_ptxas_version.cache_clear()
other_ptxas = aotlib.load(src(128), target, opts, env)
del os.environ["TRITON_MOCK_PTX_VERSION"]
get_ptxas_version.cache_clear()
tmp = Path(lib).parent
for name, text in (("a", "bits"), ("b", "bits"), ("c", "other bits")):
    (tmp / name).mkdir(exist_ok=True)
    (tmp / name / "libdevice.10.bc").write_text(text)
def lib_key(d):
    return aotlib.key(src(128), target, dict(opts, extern_libs=(("libdevice", str(tmp / d / "libdevice.10.bc")),)), env)
moved = lib_key("a") is not None and lib_key("a") == lib_key("b")
changed = lib_key("a") != lib_key("c")
entry = str(aotlib.stack_dir(target) / aotlib.key(src(128), target, opts, env))
cubin = next(f for f in os.listdir(entry) if f.endswith(".cubin"))
good = Path(entry, cubin).read_bytes()
Path(entry, cubin).write_bytes(good[:-16] + bytes(16))     # a corrupt shipped file
corrupt = aotlib.load(src(128), target, opts, env)
Path(entry, cubin).write_bytes(good)
os.environ["TRUESTAR_AOT"] = "0"
off = aotlib.load(src(128), target, opts, env)
def _meta(c):     # the shipped metadata keeps extern libraries by file name (aotlib.scrub_meta)
    d = dict(c.metadata._asdict())
    d["extern_libs"] = [[n, os.path.basename(str(p))] for n, p in (d.get("extern_libs") or ())]
    return d
print(json.dumps({"recorded": aotlib.stats["recorded"], "hit": got is not None,
                  "same_cubin": got is not None and got.asm["cubin"] == k.asm["cubin"],
                  "same_meta": got is not None and _meta(got) == _meta(k),
                  "libs_by_name": got is not None and all("/" not in str(p) and "\\" not in str(p)
                                                          for _, p in (got.metadata._asdict().get("extern_libs") or ())),
                  "other": other is None, "off": off is None, "moved": moved, "changed": changed,
                  "other_ptxas": other_ptxas is None, "corrupt": corrupt is None}))
'''


def test_a_recorded_binary_loads_back_and_only_for_its_own_request(tmp_path):
    mod = tmp_path / "k_aot.py"
    mod.write_text(MODULE)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tmp_path / "tc"), PYTHONPATH=os.path.join(ROOT, "src"))
    env.pop("TRUESTAR_AOT", None)
    r = subprocess.run([sys.executable, "-c", CHILD, str(mod), str(tmp_path / "lib")], capture_output=True,
                       text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got == {"recorded": 1, "hit": True, "same_cubin": True, "same_meta": True, "libs_by_name": True, "other": True,
                   "off": True, "moved": True, "changed": True, "other_ptxas": True, "corrupt": True}, got


def test_the_shipped_library_is_package_data():
    import tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        data = tomllib.load(f)["tool"]["setuptools"]["package-data"]
    # one directory per stack: kernel/aotlib/<stack>/<key>/<file>, lumen/shipped/<stack>/<cubin>
    assert {"aotlib/*/*", "aotlib/*/*/*"} <= set(data["truestar.kernel"])
    assert {"shipped/*", "shipped/*/*"} <= set(data["truestar.lumen"])


def _has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


PROGRAM = r'''
import hashlib, json, sys
from pathlib import Path
import torch, torch.nn as nn
from truestar import ir
from truestar.compiler import compile_program
from truestar.kernel import aotlib, triton_procs, triton_index
aotlib.LIB = Path(sys.argv[1])
torch.manual_seed(0)
m = nn.Sequential(nn.LayerNorm(64), nn.Softmax(-1)).eval()
x = torch.randn(32, 64, generator=torch.Generator().manual_seed(1))
cp = compile_program(ir.import_module(m, (x,), name="ln"), "cuda", "float32")
out = cp([x.cuda()])[0]
print(json.dumps({"aot": aotlib.stats, "routed": triton_procs.stats["routed"], "misses": triton_index.stats.misses,
                  "sha": hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest()}))
'''


@pytest.mark.skipif(not _has_gpu(), reason="needs CUDA")
def test_a_program_whose_kernels_are_shipped_compiles_none_and_gives_the_same_bits(tmp_path):
    lib = tmp_path / "lib"

    def run(name, **extra):
        e = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / name), PYTHONPATH=os.path.join(ROOT, "src"))
        e.pop("TRITON_CACHE_DIR", None)
        e.pop("TRUESTAR_AOT", None)
        e.update(extra)
        r = subprocess.run([sys.executable, "-c", PROGRAM, str(lib)], env=e, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]
        return json.loads(r.stdout.strip().splitlines()[-1])
    built = run("build", TRUESTAR_AOT="0", TRUESTAR_AOT_RECORD=str(lib))
    assert built["aot"]["recorded"] >= 1 and built["routed"] >= 1, built
    shipped = run("shipped")
    assert shipped["aot"]["hits"] == built["aot"]["recorded"], shipped
    assert shipped["routed"] == 0, shipped           # no Triton compile, in a worker or here
    assert shipped["sha"] == built["sha"]


PTX = """.version 8.0
.target sm_89
.address_size 64
.visible .entry k()
{
    ret;
}
"""


def test_shipped_lumen_validations_and_cubins_stand_in_for_the_build(tmp_path, monkeypatch):
    """A Lumen validation and cubin recorded by the builder (TRUESTAR_AOT_RECORD) are read back from
    the shipped directory by a process with an empty cache: the validator does not run, ptxas does
    not run, and the cubin is the recorded one (its sha256 checked); TRUESTAR_AOT=0 builds again."""
    from truestar.lumen import gemm
    if gemm.ptxas() is None:
        pytest.skip("no pinned ptxas")
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "c1"))
    monkeypatch.setenv("TRUESTAR_AOT_RECORD", str(tmp_path / "rec"))
    monkeypatch.delenv("TRUESTAR_AOT", raising=False)
    monkeypatch.setattr(gemm, "SHIPPED", str(tmp_path / "none"))
    monkeypatch.setattr(gemm, "_shipped_names", None)
    info = gemm.validated(PTX, "test-check", lambda: {"proved": 1})
    image, ainfo = gemm.assemble(PTX, "sm_89")
    assert info == {"proved": 1}
    # the cubin goes to this stack's directory, the validation (no stack changes it) beside them
    rec = tmp_path / "rec" / "lumen"
    sub = gemm._stack_sub("sm_89")
    assert sub == f"ptxas-{gemm.ptxas()[1]}_sm_89"
    assert sorted(f[-5:] for f in os.listdir(rec / sub)) == [".json", "cubin"]
    assert [f[:2] for f in os.listdir(rec) if os.path.isfile(rec / f)] == ["v_"]
    monkeypatch.delenv("TRUESTAR_AOT_RECORD")
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "c2"))      # a new, empty cache
    monkeypatch.setattr(gemm, "SHIPPED", str(tmp_path / "rec" / "lumen"))
    monkeypatch.setattr(gemm, "_shipped_names", None)

    def refuse():
        raise AssertionError("the validator ran")
    assert gemm.validated(PTX, "test-check", refuse) == {"proved": 1, "cached": True}
    monkeypatch.setattr(gemm, "_assemble", lambda *a: (_ for _ in ()).throw(AssertionError("ptxas ran")))
    assert gemm.assemble(PTX, "sm_89") == (image, ainfo)
    with pytest.raises(AssertionError):
        gemm.validated(PTX, "another-check", refuse)              # another check: not shipped
    monkeypatch.setattr(gemm, "_stack_sub", lambda arch: "ptxas-0.0.1_sm_89")
    with pytest.raises(AssertionError, match="ptxas ran"):
        gemm.assemble(PTX, "sm_89")                                # another stack's cubins: not read
    monkeypatch.setenv("TRUESTAR_AOT", "0")
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "c3"))
    with pytest.raises(AssertionError):
        gemm.validated(PTX, "test-check", refuse)


STATIC = r'''
import json, sys
from pathlib import Path
import torch
from truestar import compile_cache
from truestar.compiler import gather_native
from truestar.kernel import aotlib
aotlib.LIB = Path(sys.argv[1])
gather_native.INDEX_COPY_FUSED = sys.argv[2] != "0"
compile_cache.install_triton_dir()          # what a compiled program does before its first call
g = torch.Generator().manual_seed(3)
x = torch.randn(2, 2, 16, 64, generator=g).cuda()
src = torch.randn(2, 2, 1, 64, generator=g).cuda()
flag = gather_native.index_copy_rows(x, 2, torch.tensor([5]).cuda(), src)
torch.cuda.synchronize()
print(json.dumps({"aot": aotlib.stats, "flag": int(flag.item()), "x5": bool(torch.equal(x[:, :, 5:6], src))}))
'''


@pytest.mark.skipif(not _has_gpu(), reason="needs CUDA")
def test_fixed_module_kernels_are_shipped_like_generated_ones(tmp_path):
    """gather_native's index copy kernels (a decode step's KV cache write) are recorded by the
    builder and loaded from the library by a new process: no Triton compile, the same copy."""
    lib = tmp_path / "lib"

    def run(name, fused, **extra):
        e = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / name), PYTHONPATH=os.path.join(ROOT, "src"))
        e.pop("TRITON_CACHE_DIR", None)
        e.pop("TRUESTAR_AOT", None)
        e.update(extra)
        r = subprocess.run([sys.executable, "-c", STATIC, str(lib), fused], env=e, capture_output=True, text=True,
                           timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]
        return json.loads(r.stdout.strip().splitlines()[-1])
    # the fused check and copy kernel for a short index (default), and the two kernel path
    for fused, n in (("1", 1), ("0", 2)):
        built = run("build" + fused, fused, TRUESTAR_AOT="0", TRUESTAR_AOT_RECORD=str(lib))
        assert built["aot"]["recorded"] == n and built["flag"] == 0 and built["x5"], built
        shipped = run("shipped" + fused, fused)
        assert shipped["aot"]["hits"] == n and shipped["aot"]["misses"] == 0, shipped
        assert shipped["flag"] == 0 and shipped["x5"]
