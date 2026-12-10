"""The programs of the published corpus: one small native function per corpus op name.

A corpus case names its op with one of the keys of ``PROGRAMS``; the parameters of the function are
typed from the case's inputs when the case runs (``build``). The op names are plain descriptions
of what is computed, so an engine other than Truestar can run the corpus from its own ops:

* ``add``, ``sub``, ``mul``, ``div``, ``maximum``: elementwise on two tensors of one shape.
* ``sqrt``, ``exp``, ``tanh``, ``relu``: elementwise on one tensor.
* ``sum_last``, ``amax_last``, ``softmax_last``, ``argmax_last``: along the last dim.
* ``sort_last``, ``sort_last_desc``: stable sort along the last dim, values then int64 indices.
* ``matmul``: ``a @ b`` of two 2 dim tensors.
* ``layer_norm_last``: layer norm over a last dim of 48 with weight and bias, eps 1e-5.
* ``cast_f16``, ``cast_bf16``, ``cast_i32``: casts of a float32 tensor.
"""

from __future__ import annotations

import types
from typing import Callable, Dict, Sequence

import torch

from .. import ops
from ..frontend.types import Tensor


def add(x, y):
    """x + y, elementwise."""
    return x + y


def sub(x, y):
    """x - y, elementwise."""
    return x - y


def mul(x, y):
    """x * y, elementwise."""
    return x * y


def div(x, y):
    """x / y, elementwise."""
    return x / y


def maximum(x, y):
    """The IEEE maximum of x and y, elementwise."""
    return ops.maximum(x, y)


def sqrt(x):
    """The square root of x."""
    return ops.sqrt(x)


def exp(x):
    """e to the power x."""
    return ops.exp(x)


def tanh(x):
    """The hyperbolic tangent of x."""
    return ops.tanh(x)


def relu(x):
    """max(x, +0)."""
    return ops.relu(x)


def sum_last(x):
    """The sum along the last dim."""
    return ops.sum(x, dim=-1)


def amax_last(x):
    """The maximum along the last dim."""
    return ops.amax(x, dim=-1)


def softmax_last(x):
    """Softmax along the last dim."""
    return ops.softmax(x, dim=-1)


def argmax_last(x):
    """The index of the maximum along the last dim."""
    return ops.argmax(x, dim=-1)


def sort_last(x):
    """Stable ascending sort along the last dim: values, then int64 indices."""
    v, i = ops.sort(x, dim=-1)
    return v, i


def sort_last_desc(x):
    """Stable descending sort along the last dim: values, then int64 indices."""
    v, i = ops.sort(x, dim=-1, descending=True)
    return v, i


def matmul(a, b):
    """a @ b."""
    return ops.matmul(a, b)


def layer_norm_last(x, w, b):
    """Layer norm over a last dim of 48 with weight w, bias b, eps 1e-5."""
    return ops.layer_norm(x, (48,), w, b, eps=1e-5)


def cast_f16(x):
    """x rounded to float16."""
    return ops.cast(x, "f16")


def cast_bf16(x):
    """x rounded to bfloat16."""
    return ops.cast(x, "bf16")


def cast_i32(x):
    """x truncated to int32."""
    return ops.cast(x, "i32")


PROGRAMS: Dict[str, Callable] = {f.__name__: f for f in (
    add, sub, mul, div, maximum, sqrt, exp, tanh, relu, sum_last, amax_last, softmax_last, argmax_last,
    sort_last, sort_last_desc, matmul, layer_norm_last, cast_f16, cast_bf16, cast_i32)}

DT_NAMES = {torch.float64: "f64", torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16",
            torch.int64: "i64", torch.int32: "i32", torch.int16: "i16", torch.uint8: "u8", torch.bool: "bool"}


def build(op: str, inputs: Sequence[torch.Tensor], executor=None):
    """The native function of corpus op ``op`` typed from ``inputs``; on ``executor`` when given.

    A fresh function object per call, so two cases of one op with other shapes never share types.
    """
    import truestar
    if op not in PROGRAMS:
        raise ValueError(f"[TS2526] unknown corpus op {op!r}; known: {', '.join(sorted(PROGRAMS))}")
    src = PROGRAMS[op]
    fn = types.FunctionType(src.__code__, src.__globals__, src.__name__, src.__defaults__, src.__closure__)
    fn.__module__ = src.__module__
    fn.__qualname__ = src.__qualname__
    fn.__doc__ = src.__doc__
    params = src.__code__.co_varnames[:src.__code__.co_argcount]
    if len(params) != len(inputs):
        raise ValueError(f"[TS2526] corpus op {op} takes {len(params)} inputs, the case gives {len(inputs)}")
    fn.__annotations__ = {p: Tensor[tuple(x.shape) + (DT_NAMES[x.dtype],)] for p, x in zip(params, inputs)}
    return truestar.native(fn) if executor is None else truestar.native(executor=executor)(fn)
