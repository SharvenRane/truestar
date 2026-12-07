"""The ``require`` IR op: a condition on run time values that stops the program when it is false.

    %ok2 = require(%ok) message="image 1 is all zero" : bool[N]

The op is the identity on a bool tensor of any shape. When the step runs and an entry is False it
raises ``RuntimeRequirementError`` (TS505) with the message and the index of the first False entry, and no
output is returned. Its output is its input, so a value that reads it (``where(require(ok), x,
0.0)``) keeps it in the program and runs after it. It is not a check of Truestar's own arithmetic:
``TRUESTAR_VERIFY=0`` does not turn it off.

The importer emits it for ``torch.ops.truestar.require``, which a lowering calls where a model
itself would fail on the input (``hf_vision``: an Idefics image of zeros). Compiled executors run it
as an exact step on the device's own bool tensor (one read of one flag by the host). A bool carries
no gradient; batched, the condition must hold for every element of the batch.
"""

from __future__ import annotations

import torch

from . import reference, shapes
from .core import TensorType

OP = "require"


class RuntimeRequirementError(RuntimeError):
    """An input breaks a condition the imported model states or relies on; nothing was returned
    (TS505, ``err.code``)."""

    code = "TS505"


def check(ok: torch.Tensor, message: str) -> None:
    """Stop the program unless every element of ``ok`` is true.

    Args:
        ok: the boolean tensor.
        message: what the requirement is.

    Raises:
        RuntimeRequirementError: TS505 naming the first failing index.
    """
    if bool(ok.all()):
        return
    first = (~ok).reshape(-1).nonzero()[0].item()
    at = []
    for d in reversed(ok.shape):
        at.append(first % d)
        first //= d
    raise RuntimeRequirementError(f"[TS505] {message} (first at index {tuple(reversed(at))} of {tuple(ok.shape)}). "
                                  "The program stopped; no output was returned.")


@shapes.rule(OP)
def _shape(types, attrs):
    (t,) = types
    if t.dtype != torch.bool:
        raise shapes.ShapeError(OP, f"takes a bool tensor, got {t.dtype}", [("ok", t)])
    if not isinstance(attrs.get("message"), str) or not attrs["message"]:
        raise shapes.ShapeError(OP, "message must be a string that is not empty")
    return TensorType(torch.bool, t.shape)


@reference.impl(OP)
def _run(attrs, args, shape):
    check(args[0], attrs["message"])
    return args[0]


@torch.library.custom_op("truestar::require", mutates_args=())
def require(ok: torch.Tensor, message: str) -> torch.Tensor:
    """The ``truestar::require`` custom op: check ``ok`` and return a copy of it.

    Args:
        ok: the boolean tensor.
        message: what the requirement is.

    Returns:
        A copy of ``ok``.

    Raises:
        RuntimeRequirementError: TS505 when an element is false.
    """
    check(ok, message)
    return ok.clone()


@require.register_fake
def _(ok, message):
    return torch.empty_like(ok)


def register_handler() -> None:
    """Register the importer of ``torch.ops.truestar.require``."""
    from .importer import aten

    @aten("truestar.require.default")
    def _require(c, a):
        return c.emit(OP, [c.tensor(a["ok"])], message=a["message"])
