"""sympy, imported on first use.

Importing sympy costs about 0.4 s, most of what ``import truestar`` costs. A program whose dims
are all integers never needs it: lowering, compiling and running it (or loading it from a .tsx)
only asks "is this dim symbolic?", and no symbolic dim can exist before sympy has been imported.
So the package's modules write ``from .._sympy import sympy, is_a`` (an object that imports the
real module on its first attribute access) and ask ``is_a(d, "Basic")`` instead of an
isinstance check against ``sympy.Basic``.
"""

from __future__ import annotations

import sys
from typing import Any


class _Lazy:
    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        import sympy as _m
        return getattr(_m, name)

    def __repr__(self) -> str:
        return "<sympy, imported on first use>"


sympy: Any = _Lazy()


def loaded() -> bool:
    return "sympy" in sys.modules


def is_a(x: Any, name: str) -> bool:
    """isinstance(x, getattr(sympy, name)) without importing sympy: before sympy is imported no
    object can be one of its types."""
    m = sys.modules.get("sympy")
    return m is not None and isinstance(x, getattr(m, name))
