"""The AttributeError of a package that has no such name, with the nearest public names."""

import difflib
from typing import Iterable


def missing(module: str, name: str, names: Iterable[str]) -> AttributeError:
    """``AttributeError`` for ``module.name`` that lists up to three public names close to ``name``."""
    near = difflib.get_close_matches(name, [n for n in names if not n.startswith("_")], n=3)
    hint = f"; did you mean {', '.join(repr(n) for n in near)}?" if near else ""
    return AttributeError(f"module {module!r} has no attribute {name!r}{hint}")
