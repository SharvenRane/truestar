"""Truestar: an ML framework whose compiled programs are checked against float64."""

import sys as _sys
import types as _types

__version__ = "0.5.0"

__all__ = [
    "check",
    "grad_check",
    "CheckReport",
    "BackendResult",
    "LayerResult",
    "Backend",
    "available_backends",
    "resolve_backends",
    "__version__",
    "native",
    "grad",
    "value_and_grad",
    "nn",
    "optim",
    "models",
    "fit",
    "train_step",
    "pipeline_step",
    "Tensor",
    "ops",
    "torch_op",
    "assert_derived_close",
    "close_report",
    "verified_autotune",
    "debug",
    "options",
]

# Imported on first use, so `truestar mcp` and `truestar codes` start without loading torch
# (a torch import with CUDA commits gigabytes of memory per process). The native front end
# (native, Tensor, ops) is lazy too, so `truestar check` does not pay for it.
_LAZY = {
    "check": "check", "grad_check": "gradcheck", "CheckReport": "check", "BackendResult": "check", "LayerResult": "check",
    "Backend": "backends", "available_backends": "backends", "resolve_backends": "backends",
    "native": "frontend", "grad": "frontend", "value_and_grad": "frontend",
    "fit": "fitting", "train_step": "fitting", "pipeline_step": "parallel.pipeline", "Tensor": "frontend", "ops": "frontend",
    "torch_op": "customop",
    "assert_derived_close": "tolerance", "close_report": "tolerance",
    "verified_autotune": "autotune",
    "debug": "frontend",
    "options": "switches",
    "l2_persist": "compiler.l2persist",
}


_SUBPACKAGES = ("nn", "optim", "models")

# For type checkers only (the package ships py.typed): the lazy names with their real types. Never
# runs, so importing truestar still loads none of these modules.
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:  # pragma: no cover
    from . import models, nn, optim
    from .autotune import verified_autotune
    from .backends import Backend, available_backends, resolve_backends
    from .check import BackendResult, CheckReport, LayerResult, check
    from .compiler.l2persist import l2_persist
    from .customop import torch_op
    from .fitting import fit, train_step
    from .frontend import Tensor, debug, grad, native, ops, value_and_grad
    from .gradcheck import grad_check
    from .parallel.pipeline import pipeline_step
    from .switches import options
    from .tolerance import assert_derived_close, close_report

# Names 0.2 had, for the error text only: the old names are not defined.
_RENAMED_IN_03 = {"function": "native", "assert_close": "assert_derived_close",
                  "kernelbench": "kernelcases", "kernelbench_triton": "kernelcases_triton"}

# Modules 0.2 had, for the error text only: importing one raises ModuleNotFoundError naming the new
# module (a finder that never returns a spec, so no old name ever loads).
_MODULES_RENAMED_IN_03 = {
    "truestar.kernelbench": "truestar.kernelcases",
    "truestar.kernelbench_triton": "truestar.kernelcases_triton",
    "truestar.ir.vmap": "truestar.ir.batching (the transform is truestar.ir.batched)",
    "truestar.ir.custom_vjp": "truestar.ir.custom_grad",
    "truestar.compiler.remat": "truestar.compiler.mincut_offload",
}


class _RenamedModuleFinder:
    """Last on sys.meta_path: reached only when no other finder found the module."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        new = _MODULES_RENAMED_IN_03.get(fullname)
        if new is not None:
            raise ModuleNotFoundError(f"No module named {fullname!r}: it is {new} since 0.3 "
                                      "(CHANGELOG.md, Migrating from 0.2)")   # no name=: a from import keeps this text
        return None


if not any(isinstance(f, type) and f.__name__ == "_RenamedModuleFinder" for f in _sys.meta_path):
    _sys.meta_path.append(_RenamedModuleFinder)


def __getattr__(name):
    if name in _SUBPACKAGES:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    if name in _RENAMED_IN_03:
        raise AttributeError(f"module 'truestar' has no attribute {name!r}: it is "
                             f"truestar.{_RENAMED_IN_03[name]} since 0.3 (CHANGELOG.md, Migrating from 0.2)")
    import difflib

    near = difflib.get_close_matches(name, [n for n in __all__ if not n.startswith("_")], n=3)
    hint = f"; did you mean {', '.join(repr(n) for n in near)}? The public names are in docs/api/truestar.md" if near else ""
    raise AttributeError(f"module 'truestar' has no attribute {name!r}{hint}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))


class _Package(_types.ModuleType):
    """When the import system binds the submodule truestar.check onto this package, keep the
    check() function there instead, as the eager `from .check import check` used to."""

    def __setattr__(self, name, value):
        if name in _LAZY and isinstance(value, _types.ModuleType) and hasattr(value, name):
            value = getattr(value, name)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _Package

# Triton launches round every multiply and add on its own (fpstrict.py). Installed when Triton is
# imported, which this package never does itself.
from . import fpstrict as _fpstrict  # noqa: E402

_fpstrict.watch()
