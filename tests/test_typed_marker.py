"""The package ships py.typed, so a user's mypy or pyright reads Truestar's annotations instead of
treating the whole package as untyped.

Checked first with `pyright --verifytypes truestar --ignoreexternal` (pyright 1.1.414, 2026-12-07):
0 errors, type completeness 69.2% of 19,090 exported symbols (the rest is unannotated parameters and
returns, mostly in kernel, compiler and parallel). The lazy top level names (truestar.native,
truestar.check and the others) resolve to their real definitions through a TYPE_CHECKING import
block; before it, pyright saw them only through the module __getattr__, as Unknown.
"""

import ast
from pathlib import Path

import truestar

ROOT = Path(__file__).resolve().parent.parent
INIT = ROOT / "src" / "truestar" / "__init__.py"


def test_py_typed_ships_in_the_package():
    assert (ROOT / "src" / "truestar" / "py.typed").is_file()
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"truestar" = ["py.typed"]' in pyproject


def test_every_lazy_public_name_is_visible_to_type_checkers():
    tree = ast.parse(INIT.read_text(encoding="utf-8"))
    block = next(n for n in tree.body if isinstance(n, ast.If) and getattr(n.test, "id", "") == "_TYPE_CHECKING")
    seen = set()
    for node in ast.walk(block):
        if isinstance(node, ast.ImportFrom):
            seen |= {a.asname or a.name for a in node.names}
            for a in node.names:      # each name comes from the module the lazy table loads it from
                if node.module and a.name in truestar._LAZY:
                    assert truestar._LAZY[a.name] == node.module, (a.name, node.module)
    lazy_public = {n for n in truestar.__all__ if n in truestar._LAZY} | set(truestar._SUBPACKAGES)
    assert lazy_public <= seen, lazy_public - seen
    assert not truestar._TYPE_CHECKING          # the block never runs
