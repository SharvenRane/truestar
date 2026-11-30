"""Every scripts/*.py byte compiles and reads no global name that nothing defines.

A benchmark script that calls a helper which an edit removed (scripts/bench_attention_fwdbwd.py lost
pct() while run_case still called it) only fails at the end of a long GPU run, after its timings, and
writes no rows. This check finds that class of bug without running anything: a name read anywhere in
a script must be bound somewhere in it (an import, def, class, assignment, argument, loop or with
target, except name, comprehension variable or global statement) or be a builtin. A name bound only
in another function still passes, so the check never flags correct code; it catches names that no
longer exist anywhere in the file.
"""
from __future__ import annotations

import ast
import builtins
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
MODULE_NAMES = {"__file__", "__name__", "__doc__", "__spec__", "__loader__", "__package__", "__builtins__",
                "__path__", "__annotations__", "__dict__"}


def _files():
    return sorted(f for f in os.listdir(SCRIPTS) if f.endswith(".py"))


def undefined_names(source: str, filename: str = "<script>"):
    """(name, line) for every name the module reads that nothing in it binds and is not a builtin.
    A module with ``from x import *`` is not checked (any name may come from it)."""
    tree = ast.parse(source, filename)
    bound = set(dir(builtins)) | MODULE_NAMES
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            return []
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and getattr(node, "name", None):
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update"
              and isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name)
              and node.func.value.func.id == "globals"):
            bound.update(k.arg for k in node.keywords if k.arg)     # globals().update(H=h): binds H
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in bound:
            out.append((node.id, node.lineno))
    return sorted(set(out), key=lambda t: (t[1], t[0]))


@pytest.mark.parametrize("name", _files())
def test_script_compiles_and_reads_no_undefined_global(name):
    path = os.path.join(SCRIPTS, name)
    with open(path, encoding="utf-8") as f:
        src = f.read()
    compile(src, path, "exec")                           # byte compiles (SyntaxError fails the test)
    missing = undefined_names(src, path)
    assert not missing, f"{name}: names read but never defined: {missing}"


def test_the_check_sees_a_removed_helper():
    """The bug this file exists for: a helper deleted while a caller still uses it."""
    src = "def run_case(x):\n    return pct(x)\n"
    assert undefined_names(src) == [("pct", 2)]
    assert undefined_names("def pct(v):\n    return v\n" + src) == []


def test_the_check_passes_names_bound_in_other_scopes_and_star_imports():
    assert undefined_names("def f():\n    global G\n    G = 1\n\ndef g():\n    return G\n") == []
    assert undefined_names("from os.path import *\nprint(join)\n") == []
    assert undefined_names("def f():\n    globals().update(H=3)\n    return H\n") == []
    assert undefined_names("[y for y in range(3)]\ntry:\n    pass\nexcept Exception as e:\n    print(e)\n") == []
