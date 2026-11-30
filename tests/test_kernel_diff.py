"""The generated kernel diff gate (scripts/kernel_diff.py): manifests are stable from run to run,
a deliberate kernel change is found and named, and none of it needs a GPU or Triton."""

import copy
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.kernel import compiler as kc
from truestar.kernel import triton_backend as tb

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("kernel_diff_under_test", ROOT / "scripts" / "kernel_diff.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


KD = _tool()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(16, 32), nn.Linear(32, 8)

    def forward(self, x):
        return torch.softmax(self.b(torch.tanh(self.a(x))), dim=-1)


def _programs():
    def mlp():
        torch.manual_seed(0)
        return ir.import_module(Net().eval(), (torch.randn(4, 16),), name="net")
    return {"unit/net": lambda: (mlp(), "float32", {}),
            "unit/net@det": lambda: (mlp(), "float32", {"deterministic": True}),
            "unit/net@bf16": lambda: (mlp(), "bfloat16", {})}


def _build(**kw):
    return KD.build_manifest(ROOT, programs=_programs(), static=False, **kw)


@pytest.fixture(scope="module")
def base():
    return _build()


def test_manifest_is_the_same_on_a_second_run(base):
    again = _build()
    assert json.dumps(again, sort_keys=True) == json.dumps(base, sort_keys=True)
    assert again["digest"] == base["digest"]
    res = KD.diff_manifests(base, again)
    assert not res["changed"] and not res["kernels"] and not res["programs"]
    lines = []
    assert KD.report(res, base, again, out=lines.append) == 0
    assert any(ln.startswith("IDENTICAL") for ln in lines)


def test_manifest_holds_every_kernel_with_source_configs_and_ptx(base):
    steps = base["programs"]["unit/net"]["steps"]
    kernels = [base["kernels"][s["kernel"]] for s in steps if s["kind"] == "kernel"]
    assert sorted(k["kind"] for k in kernels) == ["contraction", "contraction", "tile"]
    for k in kernels:
        assert set(k["configs"]) == set(KD.TARGETS)
        assert isinstance(k["configs"]["sm70"]["static"]["default"], dict)
        assert k["configs"]["sm70"]["static"]["candidates"][0] >= 1
    tile = next(k for k in kernels if k["kind"] == "tile")
    assert len(tile["lumen"]["static/aligned"]["ptx"]) == 24      # the softmax tile has Lumen PTX
    assert next(k for k in kernels if k["kind"] == "contraction")["lumen"] is None
    # deterministic kernels are other kernels (their options are part of the entry)
    det = [base["kernels"][s["kernel"]] for s in base["programs"]["unit/net@det"]["steps"] if "kernel" in s]
    assert any("deterministic" in k["opts"] for k in det)


def test_build_needs_no_gpu_and_no_triton(base, monkeypatch):
    monkeypatch.setitem(sys.modules, "triton", None)      # an import of triton would now fail
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _build()["digest"] == base["digest"]


def test_capture_leaves_the_process_as_it_was(base):
    before = (dict(kc._memory), os.environ.get("TRUESTAR_CACHE_DIR"), kc._load_module, kc.compile)
    _build()
    assert dict(kc._memory) == before[0]                  # no kernel without a module stays cached
    assert os.environ.get("TRUESTAR_CACHE_DIR") == before[1]
    assert kc._load_module is before[2] and kc.compile is before[3]


def test_a_changed_tile_source_is_found_and_named(base, monkeypatch):
    real = tb.gen_tile
    monkeypatch.setattr(tb, "gen_tile", lambda *a, **kw: real(*a, **kw).replace("num_warps", "num_warps ", 1) + "\n    pass")
    head = _build()
    res = KD.diff_manifests(base, head)
    assert res["changed"] and head["digest"] != base["digest"]
    assert res["kernels"] and all(k["kind"] == "tile" for k in res["kernels"])     # contractions untouched
    assert all(any(w.startswith("Triton source") for w in k["what"]) for k in res["kernels"])
    assert set(res["programs"]) == set(base["programs"])        # every program runs the softmax tile
    used = [u for k in res["kernels"] for u in k["uses"]]
    assert any(u.startswith("unit/net ") and "softmax" in u for u in used)
    lines = []
    assert KD.report(res, base, head, out=lines.append) == 1
    assert lines and any(ln.startswith("CHANGED") for ln in lines)


def test_a_changed_launch_config_is_found(base, monkeypatch):
    real = tb._contraction_default

    def other(p, env):
        cfg = dict(real(p, env))
        cfg["num_warps"] = 2 if cfg["num_warps"] != 2 else 4
        return cfg
    monkeypatch.setattr(tb, "_contraction_default", other)
    res = KD.diff_manifests(base, _build())
    assert res["changed"]
    assert res["kernels"] and all(k["kind"] == "contraction" for k in res["kernels"])
    assert all(len(k["what"]) == 1 and k["what"][0].startswith("launch config") for k in res["kernels"])


def test_changed_lumen_ptx_is_found(base, monkeypatch):
    from truestar.lumen import ptx
    real = ptx.generate
    monkeypatch.setattr(ptx, "generate", lambda *a, **kw: real(*a, **kw) + "\n// other text\n")
    res = KD.diff_manifests(base, _build())
    assert res["changed"] and res["kernels"]
    assert all(k["what"] == ["Lumen PTX"] for k in res["kernels"])


def test_a_changed_plan_is_found(base):
    head = copy.deepcopy(base)
    steps = head["programs"]["unit/net"]["steps"]
    gone = steps.pop()
    head["programs"]["unit/gone"] = head["programs"].pop("unit/net@bf16")
    res = KD.diff_manifests(base, head)
    assert res["changed"]
    assert res["programs_added"] == ["unit/gone"] and res["programs_removed"] == ["unit/net@bf16"]
    assert any(gone["name"] in ln and ln.startswith("step removed") for ln in res["programs"]["unit/net"])


def test_static_kernels_hash_code_not_comments(tmp_path):
    src = ("import triton\n\n\n@triton.jit\ndef _k(x_ptr, N: tl.constexpr):\n    \"\"\"doc\"\"\"\n"
           "    x = tl.load(x_ptr)  # note\n    tl.store(x_ptr, x + 1)\n\n\n"
           "def launch(x):\n    _k[(1,)](x, 4)\n\n\nTEMPLATE = '''\n@triton.jit\ndef _gen(a):\n    return a\n'''\n")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text(src, encoding="utf-8")
    (pkg / "plain.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    k0, h0 = KD.static_kernels(pkg)
    assert set(k0) == {"mod:_k", "mod:<template _gen>"} and set(h0) == {"mod"}
    (pkg / "mod.py").write_text(src.replace("# note", "# another note").replace("doc", "new doc"), encoding="utf-8")
    assert KD.static_kernels(pkg) == (k0, h0)                 # comments and docstrings do not count
    (pkg / "mod.py").write_text(src.replace("_k[(1,)](x, 4)", "_k[(2,)](x, 4)"), encoding="utf-8")
    k1, h1 = KD.static_kernels(pkg)
    assert k1 == k0 and h1 != h0                              # launch code only: a host change
    (pkg / "mod.py").write_text(src.replace("x + 1", "x + 2"), encoding="utf-8")
    k2, _ = KD.static_kernels(pkg)
    assert k2["mod:_k"] != k0["mod:_k"] and k2["mod:<template _gen>"] == k0["mod:<template _gen>"]


def test_static_kernels_of_the_repo_are_found():
    kernels, hosts = KD.static_kernels(ROOT / "src" / "truestar")
    assert len(kernels) >= 50 and "compiler.fused_ce:_fused_ce_fwd" in kernels
    assert "compiler.fused_ce" in hosts


def test_command_line_exit_codes(base, tmp_path, capsys):
    a, b, c = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json"
    KD.write_manifest(base, a)
    KD.write_manifest(base, b)
    assert KD.main(["diff", str(a), str(b)]) == 0
    assert "IDENTICAL" in capsys.readouterr().out
    head = copy.deepcopy(base)
    head["static"] = {"m:_k": "1"}
    head["hosts"] = {"m": "1"}
    KD.write_manifest(head, c)
    assert KD.main(["diff", str(a), str(c), "--json", str(tmp_path / "d.json")]) == 1
    assert "static kernel added: m:_k" in capsys.readouterr().out
    assert json.loads((tmp_path / "d.json").read_text())["static_added"] == ["m:_k"]
    host_only = copy.deepcopy(base)
    host_only["hosts"] = {"m": "2"}
    KD.write_manifest(host_only, c)
    assert KD.main(["diff", str(a), str(c)]) == 0             # same kernels, launch code changed: a note
    assert "launch code changed" in capsys.readouterr().out
    assert KD.main(["diff", str(a), str(c), "--strict"]) == 1


def test_a_program_that_stops_compiling_is_a_difference(base):
    progs = _programs()

    def broken():
        raise RuntimeError("no such op at 0xdeadbeef")
    progs["unit/net"] = broken
    head = KD.build_manifest(ROOT, programs=progs, static=False)
    assert head["programs"]["unit/net"] == {"error": "RuntimeError: no such op at 0x"}
    res = KD.diff_manifests(base, head)
    assert res["changed"] and res["errors"] == ["unit/net"]
    assert "base: compiles" in res["programs"]["unit/net"][0]
