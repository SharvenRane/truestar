"""The torch free runtime never reaches torch (docs/RUNTIME.md): a guard against imports like the one
the x3 attention merge (c8b72e92) added, where kernel/compiler._f32_x3 imported
compiler.attention_bwd for every float32 kernel, and truestar.compiler's package imports torch.

tests/_torchfree_scan.py compiles and launches kernels of every plan kind the Triton backend defines
(tile in its pointwise, single and looped forms, contraction incl. a long K, causal attention in
float32 x3, float32 ieee and float16, split KV decode, conv, window) in a process where torch cannot
be imported, recording each Truestar module it loads, each Truestar function it runs and each import
a Truestar frame asks for by any route (import statement, __import__, importlib.import_module).
Then:

* no loaded module imports torch at module level, directly or through the Truestar modules (and
  their packages) it imports at module level (a graph search, so import cycles are followed);
* no import anywhere in a function that ran (also in a branch that did not run this time; import
  statements, and importlib.import_module / __import__ calls with a constant name) names torch or a
  Truestar module that imports torch that way, except the opt in branches listed in OPT_IN with
  their reason; a dynamic import whose name is computed must be listed in DYNAMIC;
* at run time, every import a Truestar frame asked for (the dynamic ones with their real names) is
  checked the same way, and torch itself was asked for only by the probes listed in PROBES (a
  function that tries torch and goes on without it).
"""
import ast
import collections
import importlib.util
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")


def _cuda_and_triton():
    try:
        import torch
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


# (module, function, imported module): why that import is not on the torch free path. Each entry must
# still exist (a stale entry fails the test), so the list cannot hide a new import.
OPT_IN = {
    ("truestar.kernel.triton_backend", "device_limits", "torch"):
        "reached only outside target_limits(); the runtime compiles and launches inside "
        "tb.target_limits(*_limits(dev)) (runtime/triton_launch.py), so it never gets past the early return",
    ("truestar.runtime", "__getattr__", "truestar.runtime.graphs"):
        "the torch CUDA graph names (_GRAPHS: capture, CapturedFunction...) are torch API by design "
        "(docs/RUNTIME.md); `from truestar.runtime import tensor` asks __getattr__ and ends at its "
        "AttributeError, it never names one of them",
    ("truestar.runtime", "__getattr__", "truestar.runtime.timing"):
        "torch event timing helpers, by design (same as above); only `truestar.runtime.timing` reaches it",
}

# Truestar functions that ask for torch and go on without it (the scan sees the attempt): each entry
# must still be asked for by the scan (a stale entry fails), so a new probe cannot hide.
PROBES = {
    ("truestar.kernel.rocm", "hip_version"):
        "asks whether torch is a ROCm build; without torch it returns None (no ROCm torch either), the "
        "torch free runtime's answer",
}

# (module, function): why its dynamic import with a computed name is not on the torch free path (the
# names it really asked for in the scan are checked like any import). Each entry must still be found.
DYNAMIC = {
    ("truestar", "__getattr__"):
        "the package's lazy public names (_SUBPACKAGES, _LAZY): user facing torch API such as "
        "truestar.check or truestar.nn, which the runtime never names; what it really asked for in the "
        "scan is checked by the run time test",
}

# stands for a dynamic import whose module name is computed at run time
UNRESOLVED = "<computed name>"

# exception types whose handler catches an ImportError: the handler makes an import inside its try
# optional only when it swallows the error (the function goes on without the module, as
# hip_version() and pdl_enabled() do), never when it raises again
_CATCHES_IMPORT_ERROR = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


def _path(mod):
    base = os.path.join(SRC, *mod.split("."))
    for p in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.exists(p):
            return p
    return None


_TREES = {}


def _tree(mod):
    if mod not in _TREES:
        p = _path(mod)
        _TREES[mod] = ast.parse(open(p, encoding="utf-8").read(), p) if p else None
    return _TREES[mod]


def _dynamic_import(call):
    """A synthetic Import node for an ``importlib.import_module(name, package)`` or
    ``__import__(name, ..., level)`` call (its .dyn holds what _resolve needs), else None."""
    f = call.func
    if (isinstance(f, ast.Attribute) and f.attr == "import_module") or (isinstance(f, ast.Name) and f.id == "import_module"):
        kind = "import_module"
    elif isinstance(f, ast.Name) and f.id == "__import__":
        kind = "__import__"
    else:
        return None

    def arg(i, kw):
        if len(call.args) > i:
            return call.args[i]
        return next((k.value for k in call.keywords if k.arg == kw), None)
    a = arg(0, "name")
    name = a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else None
    extra = arg(1, "package") if kind == "import_module" else arg(4, "level")
    node = ast.Import(names=[ast.alias(name=name or UNRESOLVED)])
    node.lineno = call.lineno
    node.dyn = (kind, name, extra)
    return node


def _resolve_dynamic(mod, dyn):
    kind, name, extra = dyn
    if name is None:
        return [UNRESOLVED]
    is_pkg = (_path(mod) or "").endswith("__init__.py")
    here = mod if is_pkg else mod.rpartition(".")[0]
    if kind == "import_module":
        if not name.startswith("."):
            return [name]
        if isinstance(extra, ast.Name) and extra.id in ("__name__", "__package__"):
            pkg = mod if extra.id == "__name__" else here
        elif isinstance(extra, ast.Constant) and isinstance(extra.value, str):
            pkg = extra.value
        else:
            return [UNRESOLVED]
        return [importlib.util.resolve_name(name, pkg)]
    if extra is None or (isinstance(extra, ast.Constant) and extra.value == 0):
        return [name]
    if isinstance(extra, ast.Constant) and isinstance(extra.value, int):
        return [importlib.util.resolve_name("." * extra.value + name, here)]
    return [UNRESOLVED]


def _resolve(mod, node):
    """Absolute module names an import statement in module ``mod`` loads (for ``from X import Y``:
    X, and X.Y when Y is a module; for a dynamic import, its name or UNRESOLVED)."""
    if getattr(node, "dyn", None):
        return _resolve_dynamic(mod, node.dyn)
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    is_pkg = (_path(mod) or "").endswith("__init__.py")
    if node.level:
        parts = mod.split(".") if is_pkg else mod.split(".")[:-1]
        parts = parts[:len(parts) - (node.level - 1)]
        base = ".".join(parts + ([node.module] if node.module else []))
    else:
        base = node.module or ""
    out = [base]
    for a in node.names:
        sub = f"{base}.{a.name}"
        if _path(sub):
            out.append(sub)
    return out


def _type_checking_only(node):
    """True for ``if TYPE_CHECKING:`` (also ``typing.TYPE_CHECKING`` or a module's private alias of it,
    such as truestar/__init__.py's ``_TYPE_CHECKING``): typing.TYPE_CHECKING is False at run time, so
    the body of that branch never runs (its else branch does)."""
    t = node.test
    name = t.id if isinstance(t, ast.Name) else t.attr if isinstance(t, ast.Attribute) else None
    return name in ("TYPE_CHECKING", "_TYPE_CHECKING")


def _module_level_imports(tree):
    """Imports that run when the module is imported (import statements and dynamic import calls):
    not inside a function body, and not in the body of an ``if TYPE_CHECKING:`` branch, which never
    runs (_type_checking_only)."""
    out = []

    def visit(n):
        for c in ast.iter_child_nodes(n):
            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(c, ast.If) and _type_checking_only(c):
                for b in c.orelse:
                    visit(ast.Module(body=[b], type_ignores=[]))
                continue
            if isinstance(c, (ast.Import, ast.ImportFrom)):
                out.append(c)
            elif isinstance(c, ast.Call) and _dynamic_import(c) is not None:
                out.append(_dynamic_import(c))
            visit(c)
    visit(tree)
    return out


def _is_torch(mod):
    return mod == "torch" or mod.startswith("torch.")


def _edges(mod):
    """What importing ``mod`` imports first: the packages it lives in, then its module level imports."""
    parts = mod.split(".")
    out = [".".join(parts[:i]) for i in range(1, len(parts))]
    tree = _tree(mod)
    for node in (_module_level_imports(tree) if tree is not None else ()):
        got = _resolve(mod, node)
        assert UNRESOLVED not in got, f"{mod} line {node.lineno}: module level dynamic import with a computed name"
        out += got
    return out


_TORCHY = {}


def _imports_torch(mod):
    """The chain of modules through which importing ``mod`` imports torch, or None. A breadth first
    search over the module level import graph: a module reached through an import cycle is followed
    like any other (the old depth first walk cached None for a module whose cycle partner had
    not resolved yet), and only complete answers are cached."""
    if _is_torch(mod):
        return [mod]
    if mod in _TORCHY:
        return _TORCHY[mod]
    parent, todo, hit = {mod: None}, collections.deque([mod]), None
    while todo:
        m = todo.popleft()
        if _is_torch(m):
            hit = m
            break
        if not (m == "truestar" or m.startswith("truestar.")):
            continue
        for e in _edges(m):
            if e not in parent:
                parent[e] = m
                todo.append(e)
    chain = None
    if hit is not None:
        chain = []
        while hit is not None:
            chain.append(hit)
            hit = parent[hit]
        chain.reverse()
    _TORCHY[mod] = chain
    return chain


def _function_node(tree, name, line):
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name:
            first = min([n.lineno] + [d.lineno for d in n.decorator_list])
            if line in (n.lineno, first):
                return n
        if isinstance(n, ast.Lambda) and name == "<lambda>" and n.lineno == line:
            return n
    return None


def _raises(body) -> bool:
    """A raise statement anywhere in a handler body (nested functions and classes are not run by it).
    A conditional raise counts: the handler does not always swallow the error."""
    todo = list(body)
    while todo:
        n = todo.pop()
        if isinstance(n, ast.Raise):
            return True
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        todo.extend(ast.iter_child_nodes(n))
    return False


def _guards(t: ast.Try) -> bool:
    """True when the try makes an import in its body optional: the handler Python picks for an
    ImportError (the first one whose type catches it) swallows the error, with no raise in it."""
    for h in t.handlers:
        names = [] if h.type is None else [h.type] if not isinstance(h.type, ast.Tuple) else list(h.type.elts)
        if h.type is None or any(isinstance(x, ast.Name) and x.id in _CATCHES_IMPORT_ERROR for x in names):
            return not _raises(h.body)
    return False


def _own_imports(fn):
    """Import statements in a function's own body (nested functions are their own entries) that are
    not optional: an import in the body of a try whose handler catches ImportError (or Exception)
    and swallows it lets the function go on without the module, so it is not counted (_guards)."""
    out = []

    def visit(n, guarded):
        for c in ast.iter_child_nodes(n):
            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(c, (ast.Import, ast.ImportFrom)):
                if not guarded:
                    out.append(c)
                continue
            if isinstance(c, ast.Call) and _dynamic_import(c) is not None and not guarded:
                out.append(_dynamic_import(c))
            if isinstance(c, ast.Try):
                g = guarded or _guards(c)
                for b in c.body:
                    if isinstance(b, (ast.Import, ast.ImportFrom)):
                        if not g:
                            out.append(b)
                    else:
                        visit(ast.Module(body=[b], type_ignores=[]), g)
                for part in (c.handlers, c.orelse, c.finalbody):
                    for b in part:
                        visit(ast.Module(body=[b], type_ignores=[]), guarded)
                continue
            visit(c, guarded)
    visit(fn, False)
    return out


@pytest.fixture(scope="module")
def scan():
    env = dict(os.environ, PYTHONPATH=os.path.abspath(SRC))
    r = subprocess.run([sys.executable, os.path.join(HERE, "_torchfree_scan.py")], capture_output=True,
                       text=True, env=env, timeout=1800)
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.startswith("{")]
    assert lines, (r.returncode, r.stdout[-2000:], r.stderr[-3000:])
    return json.loads(lines[-1])


needs = pytest.mark.skipif(not _cuda_and_triton(), reason="needs CUDA and Triton")


@needs
def test_kernels_of_every_plan_kind_compile_and_launch_with_torch_blocked(scan):
    """Fail before (c8b72e92 to 2048f0f2): 'torch is blocked in this process' at the first float32
    kernel (kernel/compiler._f32_x3 imported compiler.attention_bwd)."""
    assert scan["error"] is None, scan.get("trace", scan["error"])
    assert scan["torch_loaded"] is False
    kinds = {k for _, k, _ in scan["cases"]}
    # every plan kind the Triton backend defines (a new kind fails here until the scan runs it)
    assert set(scan["plan_kinds"]) >= {"tile", "contraction", "attention", "conv", "window"}, scan["plan_kinds"]
    assert kinds == set(scan["plan_kinds"]), scan["cases"]
    split = {c for c, _, s in scan["cases"] if s}
    assert {"decode_f32", "decode_f16"} <= split, scan["cases"]       # split KV decode, its combine pass
    assert len(scan["cases"]) == 13


@needs
def test_no_module_the_torch_free_runtime_loads_imports_torch_at_module_level(scan):
    bad = {m: _imports_torch(m) for m in scan["modules"] if _imports_torch(m)}
    assert not bad, bad


@needs
def test_no_function_the_torch_free_runtime_runs_imports_torch_in_any_branch(scan):
    """Every import statement in every Truestar function that ran, taken or not this time: none may
    reach torch, except OPT_IN's listed opt in branches."""
    bad, used, missing = [], set(), []
    for mod, name, line in scan["functions"]:
        tree = _tree(mod)
        fn = _function_node(tree, name, line) if tree is not None else None
        if fn is None:
            if name not in ("<module>", "<genexpr>", "<listcomp>", "<dictcomp>", "<setcomp>"):
                missing.append((mod, name, line))
            continue
        for node in _own_imports(fn):
            for m in _resolve(mod, node):
                if m == UNRESOLVED:
                    if (mod, name) in DYNAMIC:
                        used.add((mod, name))
                    else:
                        bad.append(f"{mod}.{name} (line {node.lineno}): dynamic import with a computed name, "
                                   "not in DYNAMIC")
                    continue
                chain = _imports_torch(m)
                if not chain:
                    continue
                key = (mod, name, m)
                if key in OPT_IN:
                    used.add(key)
                    continue
                bad.append(f"{mod}.{name} (line {node.lineno}) imports {m}: {' -> '.join(chain)}")
    assert not bad, "\n".join(sorted(set(bad)))
    stale = (set(OPT_IN) | set(DYNAMIC)) - used
    assert not stale, f"OPT_IN / DYNAMIC entries no longer found (remove them): {sorted(stale)}"
    assert not missing, missing


@needs
def test_every_import_the_torch_free_runtime_asked_for_at_run_time_stays_torch_free(scan):
    """The run time half: every import a Truestar frame asked for during the scan, by any
    route (an import statement, __import__, importlib.import_module with a computed name, a module
    reached through an import cycle), with its real name. torch only from a listed probe; a Truestar
    module only when importing it does not import torch."""
    bad, probes = [], set()
    for mod, name, line, m in scan["imports"]:
        if _is_torch(m):
            if (mod, name) in PROBES:
                probes.add((mod, name))
            else:
                bad.append(f"{mod}.{name} (line {line}) asked for {m}")
            continue
        chain = _imports_torch(m) if (m == "truestar" or m.startswith("truestar.")) else None
        if chain and (mod, name, m) not in OPT_IN:
            bad.append(f"{mod}.{name} (line {line}) asked for {m}: {' -> '.join(chain)}")
    assert not bad, "\n".join(sorted(set(bad)))
    stale = set(PROBES) - probes
    assert not stale, f"PROBES entries the scan no longer asks for (remove them): {sorted(stale)}"


def _own(src):
    """_own_imports of the one function in ``src``, as the names it imports."""
    fn = ast.parse(src).body[0]
    return sorted(a.name for n in _own_imports(fn) for a in n.names)


@pytest.mark.parametrize("handler,optional", [
    ("except ImportError:\n        return None", True),
    ("except Exception:\n        torch = None", True),
    ("except:\n        pass", True),
    ("except (ValueError, ImportError):\n        return 0", True),
    ("except ImportError as e:\n        raise RuntimeError('[TS1597] no torch') from e", False),
    ("except Exception:\n        raise", False),
    ("except BaseException:\n        if strict:\n            raise\n        return None", False),
    ("except ValueError:\n        return None", False),
    ("except ImportError:\n        raise\n    except Exception:\n        return None", False),
    ("except ModuleNotFoundError:\n        def later():\n            raise ValueError\n        return later", True),
])
def test_an_import_counts_as_optional_only_when_its_handler_swallows_the_error(handler, optional):
    """a review finding. Fail before: a handler that catches the ImportError and raises again (a TS error or a
    bare raise) made the import optional, so a branch where the runtime dies on torch passed."""
    src = f"def f(strict=False):\n    try:\n        import torch\n    {handler}\n    return torch\n"
    assert _own(src) == ([] if optional else ["torch"]), src


def _fake_src(monkeypatch, tmp_path, files):
    """A src tree of Truestar modules for the static rules, with fresh caches."""
    for rel, text in files.items():
        p = tmp_path.joinpath(*rel.split("/"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    me = sys.modules[__name__]
    monkeypatch.setattr(me, "SRC", str(tmp_path))
    monkeypatch.setattr(me, "_TREES", {})
    monkeypatch.setattr(me, "_TORCHY", {})


def test_a_module_reached_through_an_import_cycle_still_reports_its_torch_import(monkeypatch, tmp_path):
    """a review finding. truestar.a imports truestar.b, which imports truestar.a back; a imports torch after b.
    Fail before: asking for a first cached None for b (its partner a was still on the stack), so a
    later function import of b passed although importing b imports torch through a."""
    _fake_src(monkeypatch, tmp_path, {"truestar/__init__.py": "",
                                      "truestar/a.py": "from . import b\nimport torch\n",
                                      "truestar/b.py": "from . import a\n"})
    assert _imports_torch("truestar.a") == ["truestar.a", "torch"]
    assert _imports_torch("truestar.b") == ["truestar.b", "truestar.a", "torch"]


def test_dynamic_imports_with_a_constant_name_are_followed_and_computed_ones_are_named(monkeypatch, tmp_path):
    """a review finding. importlib.import_module and __import__ were invisible to the static rule. Fail before:
    none of these function bodies counted as importing anything."""
    _fake_src(monkeypatch, tmp_path, {
        "truestar/__init__.py": "",
        "truestar/pkg/__init__.py": "import importlib\n_t = importlib.import_module('torch')\n",
        "truestar/pkg/leaf.py": "",
        "truestar/clean.py": "",
        "truestar/user.py": (
            "import importlib\n"
            "def by_name():\n    return importlib.import_module('truestar.pkg.leaf')\n"
            "def relative():\n    return importlib.import_module('.pkg', __package__)\n"
            "def builtin():\n    return __import__('torch')\n"
            "def computed(n):\n    return importlib.import_module(f'.{n}', __name__)\n"
            "def clean():\n    return importlib.import_module('truestar.clean')\n")})
    tree = _tree("truestar.user")
    got = {}
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef):
            got[fn.name] = [(m, bool(_imports_torch(m)) if m != UNRESOLVED else None)
                            for n in _own_imports(fn) for m in _resolve("truestar.user", n)]
    assert got == {"by_name": [("truestar.pkg.leaf", True)],       # its package imports torch dynamically
                   "relative": [("truestar.pkg", True)],
                   "builtin": [("torch", True)],
                   "computed": [(UNRESOLVED, None)],
                   "clean": [("truestar.clean", False)]}


def test_the_module_level_scan_skips_only_the_type_checking_branch():
    """The scan counted the imports of truestar/__init__.py's type checker block (7f533e2c, never run:
    typing.TYPE_CHECKING is False at run time) as module level imports, so every Truestar module
    seemed to import torch through ``truestar -> truestar.optim``. The body of that branch is left
    out; its else branch and every other ``if`` are still scanned."""
    tree = ast.parse(
        "from typing import TYPE_CHECKING as _TYPE_CHECKING\n"
        "import typing\n"
        "if _TYPE_CHECKING:\n    import torch\nelse:\n    import json\n"
        "if typing.TYPE_CHECKING:\n    import torch.nn\n"
        "if DEBUG:\n    import torch.cuda\n")
    names = sorted(a.name for n in _module_level_imports(tree) if isinstance(n, ast.Import) for a in n.names)
    assert names == ["json", "torch.cuda", "typing"]
    assert _imports_torch("truestar") is None
