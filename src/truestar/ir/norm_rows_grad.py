"""``norm_rows_grad``: the input gradient of a parameter free layer norm over the last dim, as one op.

    x_bar = (g - mean(g) - y mean(g y)) / sqrt(var(x) + eps)        (row means over the last dim)

with y the normalized output the forward stored and var the biased row variance of x. The reverse rule
of a ``layer_norm`` without weight and bias (``grad_rules._whole_layer_norm``) emits it, so the compiled
backward is one kernel that reads each row of x, y and g and makes its four row means in one pass
(compiler/coverage_rules.py), instead of four row reductions in four kernels. Written from the
definition of the layer norm derivative; no code from another project.

The reference computes in the interpreter's compute dtype (float64 for the reference executor), in the
order above. The op has no gradient rule of its own: a second reverse pass through it is refused by
name (``grad`` lists ops without a rule).
"""

from __future__ import annotations

import torch

from . import reference, shapes
from .core import ShapeError, dims_equal

OP = "norm_rows_grad"


@shapes.rule(OP)
def _shape(types, attrs):
    if len(types) != 3 or any(t is None for t in types):
        raise ShapeError(OP, f"takes 3 operands (x, y, g), got {len(types)}")
    x = types[0]
    labels = shapes._labels(types, ["x", "y", "g"])
    if x.rank < 1 or not x.dtype.is_floating_point:
        raise ShapeError(OP, "x must be a floating point tensor of rank 1 or more", labels)
    for t in types[1:]:
        if len(t.shape) != len(x.shape) or not all(dims_equal(a, b) for a, b in zip(t.shape, x.shape)) \
                or t.dtype != x.dtype:
            raise ShapeError(OP, "x, y and g must have one shape and dtype", labels)
    if not isinstance(x.shape[-1], int):
        raise ShapeError(OP, "the normalized (last) dim must have a fixed size", labels)
    eps = attrs.get("eps")
    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps < 0:
        raise ShapeError(OP, f"eps must be a number of at least 0, got {eps!r}", labels)
    return x


def norm_rows_grad(x: torch.Tensor, y: torch.Tensor, g: torch.Tensor, eps: float) -> torch.Tensor:
    """The definition, in the dtype of the inputs.

    Args:
        x: the layer norm input [..., n].
        y: its output [..., n].
        g: the cotangent of y [..., n].
        eps: the layer norm's eps.
    Returns:
        The cotangent of x, [..., n].
    """
    mu = x.mean(dim=-1, keepdim=True)
    c = x - mu
    s = torch.sqrt((c * c).mean(dim=-1, keepdim=True) + eps)
    a = g.mean(dim=-1, keepdim=True)
    b = (g * y).mean(dim=-1, keepdim=True)
    return (g - a - y * b) / s


@reference.impl(OP)
def _ref(attrs, args, shape):
    x, y, g = (a.to(reference.COMPUTE_DTYPE) for a in args)
    return norm_rows_grad(x, y, g, float(attrs["eps"]))
