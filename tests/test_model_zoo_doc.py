"""docs/MODEL_ZOO.md lists only tests that exist (docs/QUALITY_BAR.md: docs show only what runs).

Every test id in the page's tables must name a test file and a module level test function (AST
lookup). Where the row's dependency is importable here, the exact parametrized id must also be
collected by pytest, so a renamed test or a dropped parameter breaks the page. The families of the
"Not run here" list must be exactly the keys of the registries they name, so a family added to a
registry is listed too."""

import ast
import importlib.util
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ZOO = ROOT / "docs" / "MODEL_ZOO.md"
TEST_ID = re.compile(r"`(tests/test_\w+\.py)::(test_\w+)(\[[^\]`]+\])?`")
REGISTRY = re.compile(r"`(truestar\.testing_\w+|tests/test_\w+\.py)[.:]([A-Z_0-9]+)`")


def _rows(section):
    """The table rows of one ``## `` section of the page, as lists of cells."""
    text = ZOO.read_text(encoding="utf-8")
    body = text.split("\n## " + section + "\n", 1)[1].split("\n## ", 1)[0]
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in body.splitlines()
            if line.startswith("|")]
    return rows[0], rows[2:]


def _functions(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _registry_keys(where, name):
    """The string keys of a module level dict (or the strings of a tuple or list) ``name`` in
    ``truestar.testing_*`` or a test file, read from the source."""
    path = where if where.startswith("tests/") else "src/" + where.replace(".", "/") + ".py"
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in tree.body:
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        if isinstance(target, ast.Name) and target.id == name:
            value = node.value
            items = value.keys if isinstance(value, ast.Dict) else getattr(value, "elts", [])
            return {k.value for k in items if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    raise AssertionError(f"no {name} in {path}")


def _importable(cell):
    """The dependencies a row names (``torchvision``, ``numba``); ``none`` names none."""
    names = re.findall(r"[a-z_0-9]+", cell)
    return all(n == "none" or importlib.util.find_spec(n) is not None for n in names)


def _collected(files):
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *files],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    return {line.strip() for line in out.stdout.splitlines() if "::" in line}


def test_every_test_id_in_the_tested_table_exists_and_is_collected():
    header, rows = _rows("Tested")
    ids_col, needs_col = header.index("test ids"), header.index("needs")
    assert len(rows) >= 10
    wanted = []
    for row in rows:
        ids = TEST_ID.findall(row[ids_col])
        assert ids, f"a row with no test id: {row[0]}"
        assert "passed 2026-" in row[-1], f"a row without a dated pass: {row[0]}"
        for path, func, param in ids:
            assert func in _functions(path), f"{path}::{func} is not a test function ({row[0]})"
            wanted.append((f"{path}::{func}{param}", _importable(row[needs_col])))
    collected = _collected(sorted({w.split("::")[0] for w, _ in wanted}))
    missing = [w for w, check in wanted if check and w not in collected]
    assert not missing, f"named in docs/MODEL_ZOO.md but not collected: {missing}"


def test_not_run_here_lists_every_registered_family_and_its_tests():
    """A registry's families are either listed here or named by a test id of the Tested table."""
    header, rows = _rows("Not run here")
    _, tested = _rows("Tested")
    in_tested = {piece for row in tested for _, _, param in TEST_ID.findall(" ".join(row))
                 for piece in param.strip("[]").split("-")}
    assert rows
    for row in rows:
        ids = TEST_ID.findall(row[header.index("test ids")])
        assert ids, row[0]
        for path, func, _ in ids:
            assert func in _functions(path), f"{path}::{func} is not a test function"
        registry = REGISTRY.findall(row[0])
        assert len(registry) == 1, row[0]
        listed = set(re.findall(r"`([a-z_0-9]+)`", row[header.index("families")]))
        keys = _registry_keys(*registry[0])
        assert listed <= keys, (registry[0], sorted(listed - keys))
        assert keys - listed <= in_tested, (registry[0], "neither listed nor tested", sorted(keys - listed - in_tested))
