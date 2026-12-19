"""One shipped kernel library per stack (kernel/aotlib.stack_tag, scripts/build_aot_library.py).

The 0.4 library was one flat directory built on torch 2.11 / Triton 3.6; on torch 2.15 / Triton 3.9
every key missed (the Triton version and its ptxas are in the key), the encoder, decode and resnet18
A1 workloads compiled 3, 6 and 66 Triton binaries and the cold first results lost to torch (L40S,
2026-12-08), and rebuilding for 3.9 with --clean would have deleted the 3.6 entries. Now each stack
has its own directory with the builder's STACK.json, a process reads only its own stack's directory
after checking that record once, and a build adds or replaces only its own stack. These tests run
on the CPU (no binary is compiled; the ptxas version is stubbed)."""

import json
import os
import re
import importlib.util

import pytest

pytest.importorskip("triton")

from triton.backends.compiler import GPUTarget  # noqa: E402

from truestar.kernel import aotlib  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_LIB = aotlib.LIB


def _builder():
    spec = importlib.util.spec_from_file_location("build_aot_library", os.path.join(ROOT, "scripts", "build_aot_library.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(aotlib, "LIB", tmp_path / "lib")
    monkeypatch.setattr(aotlib, "_index", {})
    monkeypatch.setattr(aotlib, "_ptxas", lambda target: "ptxas 12.9.86")
    monkeypatch.setattr(aotlib, "stats", {"hits": 0, "misses": 0, "recorded": 0})
    return tmp_path / "lib"


def _stack(lib, tag, record, keys):
    d = lib / tag
    for k in keys:
        (d / k).mkdir(parents=True)
    if record is not None:
        (d / aotlib.STACK_FILE).write_text(json.dumps(record))
    return d


def test_the_stack_tag_names_the_triton_version_and_the_target():
    import triton
    assert aotlib.stack_tag(GPUTarget("cuda", 89, 32)) == f"triton-{triton.__version__}_cuda-89"
    assert aotlib.stack_tag(GPUTarget("hip", "gfx1103", 32)) == f"triton-{triton.__version__}_hip-gfx1103"
    assert aotlib.stack_tag(GPUTarget("cuda", 120, 32)) != aotlib.stack_tag(GPUTarget("cuda", 89, 32))


def test_a_process_reads_only_its_own_stack(lib):
    t = GPUTarget("cuda", 89, 32)
    mine = aotlib.stack_tag(t)
    _stack(lib, mine, aotlib.stack_record(t), ["a" * 40])
    _stack(lib, "triton-0.0.1_cuda-89", dict(aotlib.stack_record(t), triton="0.0.1"), ["b" * 40])
    _stack(lib, mine.replace("cuda-89", "cuda-120"), dict(aotlib.stack_record(t), arch="120"), ["c" * 40])
    assert aotlib._entries(t) == frozenset({"a" * 40})
    assert aotlib._have("a" * 40, t) and not aotlib._have("b" * 40, t) and not aotlib._have("c" * 40, t)
    assert aotlib.stack_dir(t) == lib / mine


@pytest.mark.parametrize("change", ["ptxas", "triton", "arch", "missing", "broken"])
def test_a_stack_directory_whose_record_is_not_this_install_is_not_read(lib, change):
    t = GPUTarget("cuda", 89, 32)
    rec = aotlib.stack_record(t)
    if change in ("ptxas", "triton", "arch"):
        rec[change] = "something else"
    d = _stack(lib, aotlib.stack_tag(t), None if change in ("missing", "broken") else rec, ["a" * 40])
    if change == "broken":
        (d / aotlib.STACK_FILE).write_text("{not json")
    assert aotlib._entries(t) == frozenset()
    assert not aotlib._have("a" * 40, t)


def test_the_stack_is_verified_once_per_process(lib, monkeypatch):
    t = GPUTarget("cuda", 89, 32)
    d = _stack(lib, aotlib.stack_tag(t), aotlib.stack_record(t), ["a" * 40])
    reads = []
    real = aotlib.stack_record
    monkeypatch.setattr(aotlib, "stack_record", lambda target: reads.append(1) or real(target))
    for _ in range(3):
        assert aotlib._have("a" * 40, t)
    (d / aotlib.STACK_FILE).unlink()
    assert aotlib._have("a" * 40, t) and len(reads) == 1


def test_record_writes_into_the_stack_directory_with_its_record(lib, tmp_path, monkeypatch):
    t = GPUTarget("cuda", 89, 32)
    out = tmp_path / "rec"
    monkeypatch.setenv("TRUESTAR_AOT_RECORD", str(out))
    monkeypatch.setattr(aotlib, "key", lambda *a: "k" * 40)
    meta, cubin = tmp_path / "kern.json", tmp_path / "kern.cubin"
    meta.write_text(json.dumps({"name": "kern"}))
    cubin.write_bytes(b"\x7fELF bits")

    class Src:
        name = "kern"

    class K:
        hash = "h"
        metadata_group = {"kern.json": str(meta), "kern.cubin": str(cubin)}
    aotlib.record(Src(), t, {}, {}, K())
    sd = out / aotlib.stack_tag(t)
    assert sorted(p.name for p in (sd / ("k" * 40)).iterdir()) == ["entry.json", "kern.cubin", "kern.json"]
    assert json.loads((sd / aotlib.STACK_FILE).read_text()) == aotlib.stack_record(t)
    assert [p.name for p in out.iterdir()] == [sd.name]       # nothing outside the stack directory


def _tree(root):
    return sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file())


def test_a_build_replaces_its_own_stack_and_keeps_every_other(tmp_path):
    b = _builder()
    out, lout, rec = tmp_path / "aotlib", tmp_path / "shipped", tmp_path / "rec"
    for stack, ptx in (("triton-3.6.0_cuda-89", "ptxas-12.8.93_sm_89"), ("triton-3.9.0_cuda-89", "ptxas-12.9.86_sm_89")):
        (out / stack / "old").mkdir(parents=True)
        (out / stack / "old" / "entry.json").write_text("{}")
        (out / stack / "STACK.json").write_text("{}")
        (lout / ptx).mkdir(parents=True)
        (lout / ptx / "p_old.cubin").write_bytes(b"x")
    (lout / "v_old.json").write_text("{}")
    b.clean_stack(str(out), str(lout), "triton-3.9.0_cuda-89", "ptxas-12.9.86_sm_89")
    assert _tree(out) == ["triton-3.6.0_cuda-89/STACK.json", "triton-3.6.0_cuda-89/old/entry.json"]
    assert _tree(lout) == ["ptxas-12.8.93_sm_89/p_old.cubin"]
    (rec / "triton-3.9.0_cuda-89" / "new").mkdir(parents=True)
    (rec / "triton-3.9.0_cuda-89" / "new" / "entry.json").write_text("{}")
    (rec / "triton-3.9.0_cuda-89" / "STACK.json").write_text('{"triton": "3.9.0"}')
    (rec / "lumen" / "ptxas-12.9.86_sm_89").mkdir(parents=True)
    (rec / "lumen" / "ptxas-12.9.86_sm_89" / "p_new.cubin").write_bytes(b"y")
    (rec / "lumen" / "v_new.json").write_text("{}")
    assert b.install(str(rec), str(out), str(lout), "triton-3.9.0_cuda-89", "ptxas-12.9.86_sm_89")
    assert _tree(out) == ["triton-3.6.0_cuda-89/STACK.json", "triton-3.6.0_cuda-89/old/entry.json",
                          "triton-3.9.0_cuda-89/STACK.json", "triton-3.9.0_cuda-89/new/entry.json"]
    assert _tree(lout) == ["VALIDATION_ARCHS.json", "ptxas-12.8.93_sm_89/p_old.cubin", "ptxas-12.9.86_sm_89/p_new.cubin",
                          "v_new.json"]
    assert json.loads((lout / "VALIDATION_ARCHS.json").read_text()) == {"sm_89": ["new"]}


def test_a_build_refuses_a_recording_of_another_stack(tmp_path):
    b = _builder()
    rec = tmp_path / "rec"
    (rec / "triton-3.6.0_cuda-89" / "k").mkdir(parents=True)
    assert not b.install(str(rec), str(tmp_path / "out"), str(tmp_path / "lout"), "triton-3.9.0_cuda-89", "ptxas-12.9.86_sm_89")
    assert not (tmp_path / "out" / "triton-3.6.0_cuda-89").exists()
    rec2 = tmp_path / "rec2"
    (rec2 / "lumen" / "ptxas-12.8.93_sm_89").mkdir(parents=True)
    (rec2 / "lumen" / "ptxas-12.8.93_sm_89" / "p.cubin").write_bytes(b"z")
    assert not b.install(str(rec2), str(tmp_path / "out"), str(tmp_path / "lout"), "triton-3.9.0_cuda-89", "ptxas-12.9.86_sm_89")
    assert not (tmp_path / "lout" / "ptxas-12.8.93_sm_89").exists()


def test_the_shipped_library_is_one_directory_per_stack_each_with_its_record():
    import truestar.lumen.gemm as gemm
    stacks = [p for p in PKG_LIB.iterdir() if p.is_dir()]
    assert stacks, "no shipped stack"
    for d in stacks:
        rec = json.loads((d / aotlib.STACK_FILE).read_text())
        assert d.name == f"triton-{rec['triton']}_{rec['backend']}-{rec['arch']}", d.name
        assert rec["torch"] and rec["ptxas"]
        entries = [e for e in d.iterdir() if e.is_dir()]
        assert entries and all((e / "entry.json").is_file() for e in entries), d.name
    assert not [p for p in PKG_LIB.iterdir() if p.is_file()]
    lumen = os.listdir(gemm.SHIPPED)
    assert not [f for f in lumen if f.startswith("p_")], "a Lumen cubin outside its stack directory"
    ptxas_of = {json.loads((d / aotlib.STACK_FILE).read_text())["ptxas"] for d in stacks}
    for name in lumen:
        if os.path.isdir(os.path.join(gemm.SHIPPED, name)):
            m = re.fullmatch(r"ptxas-(\d+\.\d+\.\d+)_sm_\d+", name)
            assert m and any(f"V{m.group(1)}" in p for p in ptxas_of), f"Lumen cubins {name} of no shipped stack's ptxas"
            files = os.listdir(os.path.join(gemm.SHIPPED, name))
            assert files and all(f.startswith("p_") for f in files)
            for f in files:
                if f.endswith(".json"):
                    with open(os.path.join(gemm.SHIPPED, name, f)) as fh:
                        assert json.load(fh)["info"]["ptxas"] == m.group(1), f


def test_the_lumen_cubin_directory_is_named_without_importing_triton():
    """A prebuild worker gets the pinned ptxas from its parent and never imports Triton; naming the
    shipped cubin directory must not import it either (an import there cost each process with
    Lumen GEMMs about 0.13 s of its first result on the L40S, mlp warm 0.80 to 0.93 s, 2026-12-09)."""
    import subprocess
    import sys
    code = ("import sys; from truestar.lumen import gemm; gemm._PTXAS = ('/p/ptxas', '12.9.86'); "
            "print(gemm._stack_sub('sm_89'), 'triton' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src")))
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ["ptxas-12.9.86_sm_89", "False"]
