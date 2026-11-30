"""Phase D0: `import truestar` and the torch free entry points never import torch.

Each check runs in a fresh interpreter (``python -c``) with a meta path finder that raises on any
import of torch, so the failure names the import chain that pulled torch in. The same entry points
are also imported with torch installed and unblocked, and must leave ``torch`` out of sys.modules.
A static check keeps module level torch imports out of the native tier's files.

``test_report_torch_chains`` lists, for the modules that still need torch today, the chain of
Truestar modules through which each one imports it (run with -s to see it); that list is the work
queue of the later phase D stages.
"""

import ast
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
PKG = os.path.join(SRC, "truestar")

# entry points that must import without torch (D0, D1)
TORCH_FREE = [
    "truestar",
    "truestar.codes",
    "truestar.deps",
    "truestar.kernel",
    "truestar.kernel.ir",
    "truestar.kernel.triton_backend",
    "truestar.runtime",
    "truestar.runtime.errors",
    "truestar.runtime.tensor",
    "truestar.runtime.cpu",
    "truestar.runtime.alloc",
    "truestar.runtime.transfer",
    "truestar.runtime.dlpack",
    "truestar.runtime.cuda",
    "truestar.runtime.hip",
    "truestar.runtime.triton_launch",
]

# the native tier's files: no module level torch import allowed
NATIVE_FILES = ["runtime/__init__.py", "runtime/errors.py", "runtime/tensor.py", "runtime/cpu.py",
                "runtime/alloc.py", "runtime/transfer.py", "runtime/dlpack.py", "runtime/cuda.py",
                "runtime/hip.py", "runtime/triton_launch.py"]

# modules that still import torch today, reported with their chains (planned for D1 to D7)
STILL_ON_TORCH = ["truestar.ir", "truestar.interop", "truestar.frontend", "truestar.compiler", "truestar.check",
                  "truestar.rng", "truestar.runtime.graphs"]

_PROBE = r"""
import importlib, json, sys, traceback
sys.path.insert(0, {src!r})
BLOCK = {block!r}

class _BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch blocked: " + name)
        return None

if BLOCK:
    sys.meta_path.insert(0, _BlockTorch())
out = {{}}
for mod in {mods!r}:
    try:
        importlib.import_module(mod)
        out[mod] = {{"ok": "torch" not in sys.modules, "chain": []}}
    except ImportError as e:
        chain = []
        for fr, _ in traceback.walk_tb(e.__traceback__):
            if fr.f_code.co_name == "<module>":
                name = fr.f_globals.get("__name__", "?")
                if name.startswith("truestar") and (not chain or chain[-1] != name):
                    chain.append(name)
        out[mod] = {{"ok": False, "chain": chain, "error": str(e)}}
print(json.dumps(out))
"""


def probe(mods, block=True):
    """{module: {"ok": bool, "chain": [truestar modules, outermost first]}} from a fresh interpreter."""
    code = _PROBE.format(src=os.path.abspath(SRC), block=block, mods=list(mods))
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def _chains(res):
    return "\n".join(f"  {m}: {' -> '.join(v['chain']) or '(torch imported without an ImportError)'} -> torch"
                     for m, v in res.items() if not v["ok"])


def test_torch_free_entry_points_with_torch_blocked():
    res = probe(TORCH_FREE, block=True)
    bad = {m: v for m, v in res.items() if not v["ok"]}
    assert not bad, "these entry points import torch:\n" + _chains(bad)


def test_torch_free_entry_points_leave_torch_unloaded_when_installed():
    pytest.importorskip("torch")
    res = probe(TORCH_FREE, block=False)
    bad = {m: v for m, v in res.items() if not v["ok"]}
    assert not bad, "these entry points load torch although it is not needed:\n" + _chains(bad)


def test_one_liner_from_the_design():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.abspath(SRC)
    r = subprocess.run([sys.executable, "-c", "import truestar, sys; assert 'torch' not in sys.modules"],
                       capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, r.stderr


def _top_level_torch_imports(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    hits = []
    for node in tree.body:     # module level statements only (and their if/try bodies)
        stack = [node]
        while stack:
            n = stack.pop()
            if isinstance(n, ast.Import) and any(a.name == "torch" or a.name.startswith("torch.") for a in n.names):
                hits.append(n.lineno)
            elif isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "torch" and n.level == 0:
                hits.append(n.lineno)
            elif isinstance(n, (ast.If, ast.Try)):
                stack.extend(getattr(n, "body", []) + getattr(n, "orelse", []) + getattr(n, "finalbody", []))
                for h in getattr(n, "handlers", []):
                    stack.extend(h.body)
    return hits


def test_native_tier_has_no_module_level_torch_import():
    bad = {}
    for f in NATIVE_FILES:
        hits = _top_level_torch_imports(os.path.join(PKG, f))
        if hits:
            bad[f] = hits
    assert not bad, f"module level torch imports in the native tier: {bad}"


def test_the_static_check_sees_a_torch_import(tmp_path):
    p = tmp_path / "m.py"
    p.write_text("import os\ntry:\n    import torch.nn as nn\nexcept ImportError:\n    pass\n", encoding="utf-8")
    assert _top_level_torch_imports(str(p)) == [3]


def test_the_blocker_reports_a_chain():
    """Guard for the guard: a module that needs torch today fails under the blocker with a chain
    that starts at that module."""
    res = probe(["truestar.runtime.graphs"], block=True)
    v = res["truestar.runtime.graphs"]
    assert not v["ok"] and v["chain"][-1] == "truestar.runtime.graphs"


def test_report_torch_chains(capsys):
    res = probe(STILL_ON_TORCH, block=True)
    with capsys.disabled():
        print("\nmodules still importing torch (chain of Truestar modules, outermost first):")
        print(_chains(res) or "  none")
    # informational: today every one of them still needs torch; when one stops, move it to TORCH_FREE
    assert all(isinstance(v["chain"], list) for v in res.values())
