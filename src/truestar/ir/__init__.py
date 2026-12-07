"""Truestar tensor IR (Stage 2 foundation).

* ``core``: shape typed values, pure nodes, programs, the printer and a builder.
* ``shapes``: the shape and dtype rule of every op, with symbolic dims.
* ``importer``: torch.export (ATen) graphs to IR, loud on anything unsupported.
* ``trace_import``: models torch.export cannot trace, recorded by running them; values read into Python
  are checked decisions (``import_traced``).
* ``reference``: the float64 reference interpreter, written from textbook formulas.
* ``autodiff``: reverse mode autodiff as a program transformation (``grad``), see docs/AUTODIFF.md.
* ``custom_grad``: the op that carries a user written backward (docs/AUTODIFF.md, custom gradients).
* ``batching``, ``forward``: batching (``batched``) and forward mode (``pushforward``, ``jacobian``,
  ``hessian``, ``linearize``) as program transformations, see docs/TRANSFORMS.md.

See docs/IR.md.
"""

from .core import (Builder, Dim, IRError, Node, Program, ShapeError, TensorType, UnsupportedOpError,
                   Value, symbol)
from .importer import import_exported, import_module, initial_state, supported_aten_ops
from .trace_import import import_traced
from .reference import run
from .transform_util import specialize
from .shapes import RULES as _RULES
from . import custom_grad as _custom_grad  # noqa: F401  registers the custom_grad op and its gradient rule
from . import debug_print as _debug_print  # noqa: F401  registers debug_print
from . import require as _require  # noqa: F401  registers require
_require.register_handler()
from . import import_rnn as _import_rnn  # noqa: E402  registers truestar::rnn_seq (symbolic sequence lengths)
_import_rnn.register_handler()
from . import random_batched as _random_batched  # noqa: F401  registers random_batched (``batched`` of random)
from . import fft as _fft  # noqa: F401  registers fft and atan2 (complex values in the pair layout)


def ir_ops():
    """Names of every op the IR defines.

    Example:
        from truestar import ir

        names = ir.ir_ops()
        assert {"add", "mul", "sum", "linear"} <= set(names)
        print(len(names) > 50)
    """
    return sorted(_RULES)


__all__ = [
    "Builder", "Dim", "IRError", "Node", "Program", "ShapeError", "TensorType", "UnsupportedOpError",
    "Value", "symbol", "import_exported", "import_module", "import_traced", "initial_state", "supported_aten_ops", "run", "ir_ops",
    "specialize",
    "grad", "batched", "pushforward", "jacobian", "hessian", "linearize",
]


def __getattr__(name):
    # Loaded on first use: importing autodiff registers its extra ops (erf) and rules.
    if name == "grad":
        from .autodiff import grad

        return grad
    if name == "batched":
        from .batching import batched

        return batched
    if name in ("pushforward", "jacobian", "hessian", "linearize"):
        from . import forward

        return getattr(forward, name)
    if name in _RENAMED_IN_03:
        raise AttributeError(f"module 'truestar.ir' has no attribute {name!r}: it is "
                             f"{_RENAMED_IN_03[name]} since 0.3 (CHANGELOG.md, Migrating from 0.2)")
    raise AttributeError(f"module 'truestar.ir' has no attribute {name!r}")


# Names 0.2 had, for the error text only: the old names are not defined.
_RENAMED_IN_03 = {"vmap": "truestar.ir.batched", "jvp": "truestar.ir.pushforward",
                  "jacfwd": 'truestar.ir.jacobian(..., mode="forward")',
                  "jacrev": 'truestar.ir.jacobian(..., mode="reverse")',
                  "custom_vjp": "truestar.ir.custom_grad (the IR op is custom_grad)"}
