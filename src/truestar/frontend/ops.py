"""The truestar ops namespace for native functions.

Inside an ``@truestar.native`` these calls are translated to IR ops at compile time. Outside a
compiled function each one runs eagerly through PyTorch, so the same source can be executed as plain
Python (``f.python(...)``) for comparison. A Python float constant is used at its exact double value
inside a compiled function and rounded to float32 first by eager PyTorch, so in float32 the two can
differ in the last bit (docs/SEMANTICS.md, SEM-ELEM-5).

    from truestar import ops
    y = ops.softmax(ops.relu(x @ w), dim=-1)
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from .types import DTYPES  # noqa: F401


def _op(name: str):
    def deco(fn):
        fn.__truestar_op__ = name
        return fn
    return deco


def _dt(dtype):
    if dtype is None:
        return torch.float32
    from .types import native_dtype_of
    return native_dtype_of(dtype, "dtype")     # the refusals of the native function (TS2190, TS2191)


# ----------------------------------------------------------------------------- elementwise


@_op("relu")
def relu(x):
    """max(x, 0) elementwise.

    Eagerly this is torch.relu; inside a ``@truestar.native`` function it becomes the IR ``relu`` op.
    The two differ on -0: torch.relu(-0.0) is -0.0, the IR op gives +0.0 (docs/IR.md, signed zero in
    min and max).

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor of the shape and dtype of ``x`` with negative entries replaced by 0.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([-2.0, -0.5, 0.0, 3.0])
        y = ops.relu(x)
        assert y.tolist() == [0.0, 0.0, 0.0, 3.0]
    """
    return torch.relu(x)


@_op("gelu")
def gelu(x, approximate: str = "none"):
    """GELU elementwise: x * Phi(x), or the tanh approximation with ``approximate="tanh"``.

    Args:
        x: a tensor of any shape.
        approximate: default "none", the exact form with the error function; "tanh" uses the tanh formula.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        from truestar import ops

        x = torch.linspace(-3, 3, 7)
        exact = ops.gelu(x)
        approx = ops.gelu(x, approximate="tanh")
        assert exact[3].item() == 0.0
        assert torch.allclose(exact, approx, atol=1e-2)
    """
    return F.gelu(x, approximate=approximate)


@_op("sigmoid")
def sigmoid(x):
    """1 / (1 + exp(-x)) elementwise.

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor of the shape and dtype of ``x`` with every entry in [0, 1]; 0 maps to 0.5, -inf to 0
        and inf to 1, and in float32 the result rounds to 1 above about 17 and to 0 below about -104.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([-1.0, 0.0, 1.0])
        y = ops.sigmoid(x)
        assert y[1].item() == 0.5
        assert torch.allclose(y[0] + y[2], torch.tensor(1.0))
    """
    return torch.sigmoid(x)


@_op("tanh")
def tanh(x):
    """Hyperbolic tangent elementwise.

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor of the shape and dtype of ``x`` with every entry in [-1, 1]; an odd function, tanh(0) = 0.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([-2.0, 0.0, 2.0])
        y = ops.tanh(x)
        assert y[1].item() == 0.0
        assert torch.allclose(y[0], -y[2])
        assert bool((y.abs() < 1).all())
    """
    return torch.tanh(x)


@_op("silu")
def silu(x):
    """x * sigmoid(x) elementwise (also called swish).

    Args:
        x: the input tensor, any shape.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            return ops.silu(x)


        x = torch.randn(3, 4, dtype=torch.float64)
        assert torch.allclose(f(x).double(), F.silu(x))
    """
    return F.silu(x)


@_op("exp")
def exp(x):
    """e to the power x, elementwise.

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor of the shape and dtype of ``x``; large inputs overflow to inf, and exp(0) is 1.
    Example:
        import math

        import torch
        from truestar import ops

        x = torch.tensor([0.0, 1.0, -1.0])
        y = ops.exp(x)
        assert y[0].item() == 1.0
        assert abs(y[1].item() - math.e) < 1e-6
        assert torch.allclose(y[1] * y[2], torch.tensor(1.0), atol=1e-6)
    """
    return torch.exp(x)


@_op("sqrt")
def sqrt(x):
    """Square root elementwise; negative inputs give NaN.

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([0.0, 4.0, 9.0, -1.0])
        y = ops.sqrt(x)
        assert y[:3].tolist() == [0.0, 2.0, 3.0]
        assert bool(torch.isnan(y[3]))
    """
    return torch.sqrt(x)


@_op("rsqrt")
def rsqrt(x):
    """1 / sqrt(x) elementwise.

    Args:
        x: a tensor of any shape; +0 gives inf, -0 gives -inf and negative entries give NaN.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([1.0, 4.0, 16.0])
        y = ops.rsqrt(x)
        assert torch.allclose(y, torch.tensor([1.0, 0.5, 0.25]))
        assert torch.allclose(y, 1 / ops.sqrt(x))
    """
    return torch.rsqrt(x)


@_op("abs")
def abs(x):  # noqa: A001 (mirrors torch.abs)
    """Absolute value elementwise.

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor of the shape and dtype of ``x`` with every entry nonnegative.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([-3.0, 0.0, 2.5])
        assert ops.abs(x).tolist() == [3.0, 0.0, 2.5]
    """
    return torch.abs(x)


@_op("clamp")
def clamp(x, min: Optional[float] = None, max: Optional[float] = None):  # noqa: A002
    """x limited to [min, max]; either bound may be None. NaN stays NaN.

    Args:
        x: the input tensor, any shape.
        min: default None, no lower bound; a number, a compile time value inside a native function.
        max: default None, no upper bound; a number, a compile time value inside a native function.
    Returns:
        A tensor of the shape and dtype of ``x`` with every value inside the bounds.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            return ops.clamp(x, -0.5, 0.5)


        x = torch.randn(3, 4, dtype=torch.float64)
        assert torch.allclose(f(x).double(), torch.clamp(x, -0.5, 0.5))
    """
    return torch.clamp(x, min=min, max=max)


@_op("maximum")
def maximum(a, b):
    """The larger of a and b elementwise, with broadcasting; either side may be a Python number.

    Args:
        a: a tensor or a Python number, broadcast against ``b``; at least one of the two is a tensor.
        b: a tensor or a Python number, broadcast against ``a``; a number takes the dtype of the tensor
            side.
    Returns:
        A tensor of the broadcast shape of ``a`` and ``b``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(a: Tensor[3, 4, "f64"], b: Tensor[3, 4, "f64"]):
            return ops.maximum(a, b), ops.maximum(a, 0.0)


        a = torch.randn(3, 4, dtype=torch.float64)
        b = torch.randn(3, 4, dtype=torch.float64)
        both, with_zero = f(a, b)
        assert torch.allclose(both.double(), torch.maximum(a, b))
        assert torch.allclose(with_zero.double(), torch.maximum(a, torch.zeros_like(a)))
    """
    from ..ir.reference import zero_tie_max
    a, b = _pair(a, b)
    return zero_tie_max(a, b, torch.where((a > b) | (a != a), a, b))


@_op("minimum")
def minimum(a, b):
    """The smaller of a and b elementwise, with broadcasting; either side may be a Python number.

    Args:
        a: a tensor or a Python number, broadcast against ``b``; at least one of the two is a tensor.
        b: a tensor or a Python number, broadcast against ``a``; a number takes the dtype of the tensor
            side.
    Returns:
        A tensor of the broadcast shape of ``a`` and ``b``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(a: Tensor[3, 4, "f64"], b: Tensor[3, 4, "f64"]):
            return ops.minimum(a, b), ops.minimum(a, 0.0)


        a = torch.randn(3, 4, dtype=torch.float64)
        b = torch.randn(3, 4, dtype=torch.float64)
        both, with_zero = f(a, b)
        assert torch.allclose(both.double(), torch.minimum(a, b))
        assert torch.allclose(with_zero.double(), torch.minimum(a, torch.zeros_like(a)))
    """
    from ..ir.reference import zero_tie_min
    a, b = _pair(a, b)
    return zero_tie_min(a, b, torch.where((a < b) | (a != a), a, b))


def _pair(a, b):
    if not isinstance(a, torch.Tensor):
        a = torch.as_tensor(a, dtype=b.dtype)
    if not isinstance(b, torch.Tensor):
        b = torch.as_tensor(b, dtype=a.dtype)
    return a, b


@_op("where")
def where(condition, a, b):
    """a where ``condition`` is True, else b, with broadcasting.

    Args:
        condition: a bool tensor. Inside a native function a tensor of another dtype is accepted and
            means ``condition != 0``; eager torch.where refuses it.
        a: the values taken where ``condition`` is True; a tensor or a value that broadcasts.
        b: the values taken where it is False.
    Returns:
        A tensor of the broadcast shape of ``condition``, ``a`` and ``b``.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([-1.0, 2.0, -3.0, 4.0])
        y = ops.where(x > 0, x, torch.zeros_like(x))
        assert y.tolist() == [0.0, 2.0, 0.0, 4.0]
    """
    return torch.where(condition, a, b)


# ----------------------------------------------------------------------------- reductions


@_op("sum")
def sum(x, dim=None, keepdim: bool = False):  # noqa: A001
    """Sum over ``dim`` (an int, a list of ints, or None for every dim).

    Inside a ``@truestar.native`` function this is the IR ``sum`` reduction; ``dim`` and ``keepdim``
    are compile time values. The result keeps the dtype of a float or int64 ``x``. A sum of int32,
    int16, int8, uint8 or bool gives int64, as torch does. A ``dim`` outside the rank of ``x``
    is a shape error raised when the function is translated, before any data exists.

    Args:
        x: the tensor to reduce.
        dim: default None, every dim (the result is a 0 dim tensor); an int (negative counts from the
            end) or a list of ints.
        keepdim: default False; True keeps each reduced dim with size 1.
    Returns:
        A tensor: the shape of ``x`` without the reduced dims (with ``keepdim``, those dims of size 1).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def total(x: Tensor[3, 4]) -> Tensor[()]:
            return ops.sum(x)


        @truestar.native
        def row_sums(x: Tensor[3, 4]) -> Tensor[3, 1]:
            return ops.sum(x, dim=-1, keepdim=True)


        x = torch.randn(3, 4)
        assert torch.allclose(total(x).to(x.dtype), x.sum(), atol=1e-5)
        assert torch.allclose(row_sums(x).to(x.dtype), x.sum(-1, keepdim=True), atol=1e-5)
    """
    return x.sum() if dim is None and not keepdim else x.sum(dim=_dims(x, dim), keepdim=keepdim)


@_op("mean")
def mean(x, dim=None, keepdim: bool = False):
    """Mean over ``dim`` (an int, a list of ints, or None for every dim).

    Args:
        x: a floating point tensor.
        dim: default None, every dim (the result is a 0 dim tensor); an int (negative counts from the end)
            or a list of ints.
        keepdim: default False; True keeps each reduced dim with size 1.
    Returns:
        A tensor: the shape of ``x`` without the reduced dims (with ``keepdim``, those dims of size 1).
    Example:
        import torch
        from truestar import ops

        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        assert ops.mean(x).item() == 2.5
        assert ops.mean(x, dim=-1).tolist() == [1.0, 4.0]
        assert ops.mean(x, dim=0, keepdim=True).shape == (1, 3)
    """
    return x.mean() if dim is None and not keepdim else x.mean(dim=_dims(x, dim), keepdim=keepdim)


@_op("any")
def any(x, dim=None, keepdim: bool = False):  # noqa: A001
    """True where any element over ``dim`` is nonzero.

    Args:
        x: the tensor to test; a bool tensor, or any tensor in which nonzero counts as True.
        dim: default None, every dim (the result is a 0 dim tensor); an int (negative counts from the end)
            or a list of ints. A compile time value inside a native function.
        keepdim: default False; True keeps each reduced dim with size 1.
    Returns:
        A bool tensor: the shape of ``x`` without the reduced dims (with ``keepdim``, those dims of size 1).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(m: Tensor[2, 3, "bool"]):
            return ops.any(m, dim=-1), ops.any(m)


        m = torch.tensor([[True, False, True], [True, True, True]])
        per_row, overall = f(m)
        assert torch.equal(per_row.bool(), m.any(-1))
        assert bool(overall) == bool(m.any())
    """
    if dim is None and not keepdim:
        return x.any()
    out = x
    for d in sorted([d % x.dim() for d in _dims(x, dim)], reverse=True):
        out = out.any(dim=d, keepdim=keepdim)
    return out


@_op("all")
def all(x, dim=None, keepdim: bool = False):  # noqa: A001
    """True where every element over ``dim`` is nonzero.

    Args:
        x: the tensor to test; a bool tensor, or any tensor in which nonzero counts as True.
        dim: default None, every dim (the result is a 0 dim tensor); an int (negative counts from the end)
            or a list of ints. A compile time value inside a native function.
        keepdim: default False; True keeps each reduced dim with size 1.
    Returns:
        A bool tensor: the shape of ``x`` without the reduced dims (with ``keepdim``, those dims of size 1).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(m: Tensor[2, 3, "bool"]):
            return ops.all(m, dim=-1), ops.all(m)


        m = torch.tensor([[True, False, True], [True, True, True]])
        per_row, overall = f(m)
        assert torch.equal(per_row.bool(), m.all(-1))
        assert bool(overall) == bool(m.all())
    """
    return ~any(~x.bool(), dim=dim, keepdim=keepdim)


def _dims(x, dim):
    if dim is None:
        return list(range(x.dim()))
    return [dim] if isinstance(dim, int) else list(dim)


@_op("softmax")
def softmax(x, dim: int = -1, temperature=None):
    """softmax(x / temperature) along dim; ``temperature`` is a number or a scalar tensor.

    Inside a ``@truestar.native`` function this is the IR ``softmax`` op (preceded by a division when
    ``temperature`` is given); ``dim`` is a compile time value. A ``dim`` outside the rank of ``x``
    is a shape error raised when the function is translated.

    Args:
        x: the scores, any floating point shape.
        dim: default -1; the dim normalized to sum to 1 (negative counts from the end).
        temperature: default None, no scaling; a Python number or a scalar tensor dividing ``x`` first.
    Returns:
        A tensor of the shape and dtype of ``x``, nonnegative, summing to 1 along ``dim``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def probs(x: Tensor["B", 5]) -> Tensor["B", 5]:
            return ops.softmax(x, dim=-1, temperature=2.0)


        x = torch.randn(3, 5)
        got = probs(x).to(x.dtype)
        assert torch.allclose(got, torch.softmax(x / 2.0, dim=-1), atol=1e-6)
        assert torch.allclose(got.sum(-1), torch.ones(3), atol=1e-6)
    """
    return torch.softmax(x if temperature is None else x / temperature, dim=dim)


# ----------------------------------------------------------------------------- linear algebra, norms


@_op("matmul")
def matmul(a, b):
    """Matrix product with batch dims broadcast, as ``a @ b``.

    Args:
        a: the left operand [..., n, k], rank 2 or more inside a native function.
        b: the right operand [..., k, m]; the batch dims of ``a`` and ``b`` broadcast, and in a native
            function both have the same dtype.
    Returns:
        A tensor [..., n, m].
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(a: Tensor[3, 4, "f64"], b: Tensor[4, 5, "f64"]):
            return ops.matmul(a, b)


        a = torch.randn(3, 4, dtype=torch.float64)
        b = torch.randn(4, 5, dtype=torch.float64)
        assert torch.allclose(f(a, b).double(), a @ b)
    """
    return torch.matmul(a, b)


@_op("linear")
def linear(x, weight, bias=None):
    """x @ weight.T + bias, weight of shape [out, in]; bias may be None.

    Inside a ``@truestar.native`` function this is the IR ``linear`` op (torch's
    ``F.linear``). A weight that is not rank 2, a last dim of ``x`` that differs from the weight's in
    features, or a bias that is not [out] is a shape error raised when the function is translated.

    Args:
        x: the input [..., in], any leading dims (symbolic ones too).
        weight: the weight [out, in].
        bias: default None, no bias; else a tensor [out] added to every row.
    Returns:
        A tensor [..., out]: the leading dims of ``x`` and the out features of ``weight``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def dense(x: Tensor["B", 4], w: Tensor[3, 4], b: Tensor[3]) -> Tensor["B", 3]:
            return ops.linear(x, w, b)


        x, w, b = torch.randn(2, 4), torch.randn(3, 4), torch.randn(3)
        assert torch.allclose(dense(x, w, b).to(x.dtype), F.linear(x, w, b), atol=1e-5)
    """
    if x.dim() and weight.dim() == 2 and x.shape[-1] != weight.shape[-1]:
        from ..ir.core import ShapeError

        raise ShapeError("linear", f"[TS023] the input's last dim is {x.shape[-1]} (shape {list(x.shape)}) but the "
                         f"weight {list(weight.shape)} takes {weight.shape[-1]} input features")
    return F.linear(x, weight, bias)


@_op("quant_linear")
def quant_linear(x, data, scale, zero=None, perm=None, bias=None, spec: str = "int4:g128"):
    """x @ dequant(W).T + bias for a quantized weight W [out, in] held as its packed leaves.

    Inside a ``@truestar.native`` function this is the IR ``quant_linear`` op: the float64
    reference dequantizes W exactly (and rounds the activations by the format for the W8A8 specs);
    on CUDA the compiled program runs the quantized kernel, checked against the exact float64
    product of its own operands on its first call (docs/QUANT.md). The leaves and their layout per
    spec are in ``truestar.quant.native``.

    Args:
        x: the input [..., in], float16 or bfloat16 for the CUDA kernels.
        data: the packed codes (uint8 [out, in / 2] for int4, int8 [out, in], FP8 bits as uint8).
        scale: the scales (float16 per group for int4, float32 otherwise).
        zero: default None; the uint8 zero points per group of ``int4:gG:zp``.
        perm: default None; int64 [in], the input permutation of GPTQ act order.
        bias: default None; [out].
        spec: compile time format name, for example ``"int4:g128:zp"`` or ``"fp8_e4m3:b128"``.
    Returns:
        A tensor [..., out] of the dtype of ``x``.
    Example:
        import torch
        from truestar import ops

        x = torch.randn(2, 4, generator=torch.Generator().manual_seed(0))
        data = torch.tensor([[1, -2, 3, 0], [0, 1, 0, 1], [-1, -1, -1, -1]], dtype=torch.int8)   # W [out 3, in 4]
        scale = torch.full((3,), 0.5)                                                           # one scale per row
        y = ops.quant_linear(x, data, scale, spec="int8")
        assert y.shape == (2, 3)
        assert torch.allclose(y, x @ (data.float() * scale[:, None]).T)
        print(y)
    """
    from ..quant import native as QN
    return QN.run(x, QN.weight_of(spec, data, scale, zero, perm), bias)


@_op("layer_norm")
def layer_norm(x, normalized_shape: Sequence[int], weight=None, bias=None, eps: float = 1e-5):
    """Normalize over the trailing ``normalized_shape`` dims: (x - mean) / sqrt(var + eps), then times weight plus bias when given.

    Args:
        x: the input [..., *normalized_shape].
        normalized_shape: the trailing dims of ``x`` to normalize over, a list of ints (or one int); a
            compile time value.
        weight: default None, no scale; else a tensor of shape ``normalized_shape`` multiplied in.
        bias: default None, no shift; else a tensor of shape ``normalized_shape`` added.
        eps: default 1e-5, added to the variance before the square root.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"], w: Tensor[4, "f64"], b: Tensor[4, "f64"]):
            return ops.layer_norm(x, [4], w, b, eps=1e-5)


        x = torch.randn(3, 4, dtype=torch.float64)
        w = torch.randn(4, dtype=torch.float64)
        b = torch.randn(4, dtype=torch.float64)
        assert torch.allclose(f(x, w, b).double(), F.layer_norm(x, [4], w, b, 1e-5))
    """
    return F.layer_norm(x, list(normalized_shape), weight, bias, eps)


@_op("attention")
def attention(q, k, v, mask=None, is_causal: bool = False, scale: Optional[float] = None,
              enable_gqa: bool = False, window: Optional[int] = None):
    """Scaled dot product attention. With ``enable_gqa`` k and v may have fewer heads (dim -3) than q
    (grouped query attention; one KV head is multi query attention). ``window`` (with ``is_causal``)
    keeps, for query i, only the keys i - window + 1 to i: a sliding window, aligned top left like
    ``is_causal``.

    The result is softmax(q k^T * scale + mask) v. Inside a ``@truestar.native`` function this is the
    IR ``attention`` op; ``is_causal``, ``scale``, ``enable_gqa`` and ``window`` are compile time
    values, and ``window`` becomes a mask built in the program. Mismatched ranks, q and k head dims
    that differ, k and v sequence lengths that differ, a mask that does not broadcast to the scores, or a
    ``window`` without ``is_causal`` are errors raised when the function is translated.

    Args:
        q: queries [..., H, L, D].
        k: keys [..., H, S, D] (with ``enable_gqa`` fewer heads, a divisor of H).
        v: values [..., H, S, Dv] (the same heads as ``k``).
        mask: default None; a bool tensor (True keeps a score) or an additive float tensor,
            broadcastable to the scores [..., H, L, S]. A query row with every key masked (all False
            or all -inf) gives NaN.
        is_causal: default False; True lets query i see keys 0 to i only (aligned top left).
        scale: default None, 1 / sqrt(D); else the number the scores are multiplied by.
        enable_gqa: default False; True repeats each KV head over its group of query heads.
        window: default None, no window; a positive int, which needs ``is_causal=True``.
    Returns:
        A tensor [..., H, L, Dv] of the dtype of ``q``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def causal(q: Tensor[1, 2, 5, 8], k: Tensor[1, 2, 5, 8], v: Tensor[1, 2, 5, 8]) -> Tensor[1, 2, 5, 8]:
            return ops.attention(q, k, v, is_causal=True)


        @truestar.native
        def local(q: Tensor[1, 2, 5, 8], k: Tensor[1, 2, 5, 8], v: Tensor[1, 2, 5, 8]) -> Tensor[1, 2, 5, 8]:
            return ops.attention(q, k, v, is_causal=True, window=2)


        q, k, v = torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
        want = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert torch.allclose(causal(q, k, v).to(q.dtype), want, atol=1e-5)
        i, j = torch.arange(5).reshape(-1, 1), torch.arange(5).reshape(1, -1)
        keep = (j <= i) & (j > i - 2)
        want = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        assert torch.allclose(local(q, k, v).to(q.dtype), want, atol=1e-5)
    """
    mask, is_causal = _window_mask(q, k, mask, is_causal, window)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal, scale=scale,
                                         enable_gqa=enable_gqa)
    if mask is not None and mask.dim() > 0 and mask.shape[-1] > 0:
        # a query row with every key masked is NaN, as on the native path (docs/NN.md); current
        # torch returns 0 for it
        dead = (~mask if mask.dtype == torch.bool else mask == float("-inf")).all(dim=-1, keepdim=True)
        if bool(dead.any()):
            out = torch.where(dead, torch.full((), float("nan"), dtype=out.dtype, device=out.device), out)
    return out


# ----------------------------------------------------------------------------- shape ops


@_op("reshape")
def reshape(x, shape):
    """x with a new shape of the same number of elements; one entry may be -1.

    Inside a ``@truestar.native`` function this is the IR ``reshape`` op (no arithmetic, the same
    values in row major order); ``shape`` is a compile time value and may hold symbolic dims. More
    than one -1, or a shape whose element count differs from that of ``x``, is a shape error raised
    when the function is translated.

    Args:
        x: the tensor to reshape.
        shape: a list or tuple of ints (or a single int); at most one entry -1, inferred from the rest.
    Returns:
        A tensor of shape ``shape`` with the elements and dtype of ``x``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def square(x: Tensor[2, 8]) -> Tensor[4, 4]:
            return ops.reshape(x, [-1, 4])


        x = torch.randn(2, 8)
        assert torch.allclose(square(x).to(x.dtype), x.reshape(4, 4))
    """
    return x.reshape(*shape)


@_op("permute")
def permute(x, dims):
    """x with its dims reordered: dim i of the result is dim ``dims[i]`` of x.

    Args:
        x: the tensor to reorder.
        dims: a list or tuple holding every dim of ``x`` once; a compile time value.
    Returns:
        A tensor whose shape is ``[x.shape[d] for d in dims]``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[2, 3, 4, "f64"]):
            return ops.permute(x, [2, 0, 1])


        x = torch.randn(2, 3, 4, dtype=torch.float64)
        assert torch.equal(f(x).double(), x.permute(2, 0, 1))
    """
    return x.permute(*dims)


@_op("transpose")
def transpose(x, dim0: int, dim1: int):
    """x with dims ``dim0`` and ``dim1`` swapped.

    Args:
        x: the tensor, rank 1 or more.
        dim0: the first dim to swap; negative counts from the end.
        dim1: the second dim to swap; negative counts from the end.
    Returns:
        A tensor of the shape of ``x`` with sizes ``dim0`` and ``dim1`` exchanged.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[2, 3, 4, "f64"]):
            return ops.transpose(x, 1, 2)


        x = torch.randn(2, 3, 4, dtype=torch.float64)
        assert torch.equal(f(x).double(), x.transpose(1, 2))
    """
    return x.transpose(dim0, dim1)


@_op("cat")
def cat(tensors, dim: int = 0):
    """Join a list of tensors along ``dim``; the other dims must match.

    Args:
        tensors: a list or tuple of tensors of the same rank. Mixed dtypes are accepted and promoted
            with ``torch.promote_types``.
        dim: default 0; the dim to join along (negative counts from the end).
    Returns:
        A tensor whose size along ``dim`` is the sum of the inputs' sizes.
    Example:
        import torch
        from truestar import ops

        a, b = torch.ones(2, 3), torch.zeros(1, 3)
        y = ops.cat([a, b], dim=0)
        assert y.shape == (3, 3)
        assert y[2].tolist() == [0.0, 0.0, 0.0]
        assert ops.cat([a, a], dim=1).shape == (2, 6)
    """
    return torch.cat(list(tensors), dim=dim)


# ----------------------------------------------------------------------------- creation


@_op("full")
def full(shape, value, dtype="f32"):
    """A new tensor of ``shape`` filled with ``value``; dtype is a name such as "f32", "bf16", "i64".

    Args:
        shape: a list or tuple of ints (or one int inside a native function): the dims of the new tensor.
        value: the number to fill with; an int for an integer dtype (a float value is refused for one inside
            a native function).
        dtype: default "f32"; a dtype name such as "f32", "f64", "bf16", "i64" or "bool".
    Returns:
        A tensor of ``shape`` and ``dtype`` with every element equal to ``value``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[2, 3, "f64"]):
            filled = ops.full((2, 3), 1.5, "f64")
            return filled, x + filled


        x = torch.randn(2, 3, dtype=torch.float64)
        filled, total = f(x)
        assert torch.equal(filled.double(), torch.full((2, 3), 1.5, dtype=torch.float64))
        assert torch.allclose(total.double(), x + 1.5)
    """
    return torch.full(tuple(int(d) for d in shape), value, dtype=_dt(dtype))


@_op("zeros")
def zeros(shape, dtype="f32"):
    """A new tensor of ``shape`` filled with 0.

    Args:
        shape: a list or tuple of ints.
        dtype: default "f32"; a dtype name such as "f32", "bf16", "i64", or a torch dtype.
    Returns:
        A tensor of that shape and dtype, all zeros.
    Example:
        import torch
        from truestar import ops

        z = ops.zeros([2, 3])
        assert z.shape == (2, 3) and z.dtype == torch.float32
        assert float(z.abs().sum()) == 0.0
        assert ops.zeros([4], dtype="i64").dtype == torch.int64
    """
    return torch.zeros(tuple(int(d) for d in shape), dtype=_dt(dtype))


@_op("ones")
def ones(shape, dtype="f32"):
    """A new tensor of ``shape`` filled with 1.

    Args:
        shape: a list or tuple of ints (or one int inside a native function): the dims of the new tensor.
        dtype: default "f32"; a dtype name such as "f32", "f64", "bf16", "i64" or "bool".
    Returns:
        A tensor of ``shape`` and ``dtype`` filled with 1.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[2, 3, "f64"]):
            o = ops.ones((2, 3), "f64")
            return o, x * o


        x = torch.randn(2, 3, dtype=torch.float64)
        o, y = f(x)
        assert torch.equal(o.double(), torch.ones(2, 3, dtype=torch.float64))
        assert torch.equal(y.double(), x)
    """
    return torch.ones(tuple(int(d) for d in shape), dtype=_dt(dtype))


@_op("zeros_like")
def zeros_like(x):
    """Zeros with the shape and dtype of x.

    Args:
        x: the tensor whose shape and dtype the result copies; its values are not read.
    Returns:
        A tensor with the shape and dtype of ``x``. Every element is 0.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            z = ops.zeros_like(x)
            return z, x + z


        x = torch.randn(3, 4, dtype=torch.float64)
        z, y = f(x)
        assert torch.equal(z.double(), torch.zeros_like(x))
        assert torch.equal(y.double(), x)
    """
    return torch.zeros_like(x)


@_op("ones_like")
def ones_like(x):
    """Ones with the shape and dtype of x.

    Args:
        x: the tensor whose shape and dtype the result copies; its values are not read.
    Returns:
        A tensor with the shape and dtype of ``x``. Every element is 1.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            o = ops.ones_like(x)
            return o, x * o


        x = torch.randn(3, 4, dtype=torch.float64)
        o, y = f(x)
        assert torch.equal(o.double(), torch.ones_like(x))
        assert torch.equal(y.double(), x)
    """
    return torch.ones_like(x)


@_op("full_like")
def full_like(x, value):
    """``value`` everywhere, with the shape and dtype of x.

    Args:
        x: the tensor whose shape and dtype the result copies; its values are not read.
        value: the number to fill with; a compile time value inside a native function. A float value
            for an integer ``x`` is truncated toward zero, not refused as ``ops.full`` refuses it.
    Returns:
        A tensor with the shape and dtype of ``x``. Every element is ``value``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            return x + ops.full_like(x, 2.5)


        x = torch.randn(3, 4, dtype=torch.float64)
        assert torch.allclose(f(x).double(), x + 2.5)
    """
    return torch.full_like(x, value)



# ----------------------------------------------------------------------------- decoder LLM ops (2026-11-24)
# See docs/LLM.md. Eager versions follow PyTorch; inside a compiled function each becomes IR ops.


@_op("cos")
def cos(x):
    """Cosine elementwise (radians).

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor of the shape and dtype of ``x`` with every entry in [-1, 1].
    Example:
        import math

        import torch
        from truestar import ops

        x = torch.tensor([0.0, math.pi])
        y = ops.cos(x)
        assert torch.allclose(y, torch.tensor([1.0, -1.0]), atol=1e-6)
    """
    return torch.cos(x)


@_op("sin")
def sin(x):
    """Sine elementwise (radians).

    Args:
        x: the angles in radians, any shape.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            return ops.sin(x)


        x = torch.randn(3, 4, dtype=torch.float64)
        assert torch.allclose(f(x).double(), torch.sin(x))
    """
    return torch.sin(x)


@_op("log")
def log(x):
    """Natural logarithm elementwise; 0 gives -inf and negative inputs give NaN.

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import math

        import torch
        from truestar import ops

        x = torch.tensor([1.0, math.e, 0.0])
        y = ops.log(x)
        assert abs(y[0].item()) == 0.0
        assert abs(y[1].item() - 1.0) < 1e-6
        assert y[2].item() == float("-inf")
    """
    return torch.log(x)


@_op("cast")
def cast(x, dtype):
    """x converted to ``dtype``: to a float dtype rounding to nearest even, from a float to an integer
    dtype truncating toward zero, and to bool as ``x != 0``.

    Args:
        x: a tensor.
        dtype: a name such as "f32", "bf16", "f16", "i64", or a torch dtype; a complex or wide unsigned
            dtype is refused (TS2190), an unknown name too (TS2191).
    Returns:
        A tensor of the shape of ``x`` in the new dtype.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([1.0, 2.0, 3.0])
        h = ops.cast(x, "bf16")
        assert h.dtype == torch.bfloat16
        assert h.tolist() == [1.0, 2.0, 3.0]
        assert ops.cast(h, torch.float32).dtype == torch.float32
    """
    return x.to(_dt(dtype))


# ----------------------------------------------------------------------------- layer library ops (2026-11-24)
# Used by truestar.nn (docs/NN.md); each is an existing IR op or a short composition of them.


@_op("expm1")
def expm1(x):
    """exp(x) - 1, accurate near 0 (no cancellation).

    It is a degree 17 series on [-1/2, 1/2] and exp(x) - 1 outside, where the subtraction loses at most
    about one bit.

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([1e-8, 0.0, 1.0])
        y = ops.expm1(x)
        assert abs(y[0].item() - 1e-8) < 1e-14
        assert y[1].item() == 0.0
        assert abs(y[2].item() - 1.718281828) < 1e-6
    """
    return torch.expm1(x)


@_op("frozen")
def frozen(x):
    """x itself, with no derivative: gradients do not flow through it (the IR op ``frozen``).

    ``w + ops.frozen(q - w)`` has the value q and the gradient of w: the straight through
    estimator of quantization aware training (``truestar.quant.qat``).

    Args:
        x: a tensor of any shape.
    Returns:
        A tensor equal to ``x`` whose derivative with respect to anything is zero.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([1.5, -2.0], requires_grad=True)
        y = ops.frozen(x * 3.0)
        assert y.tolist() == [4.5, -6.0] and not y.requires_grad
    """
    return x.detach()


@_op("log_softmax")
def log_softmax(x, dim: int = -1):
    """x - max - log(sum(exp(x - max))) along dim, as one op with its own gradient rule.

    Args:
        x: the scores, a floating point tensor.
        dim: default -1; the dim to normalize over (negative counts from the end).
    Returns:
        A tensor of the shape and dtype of ``x``; exp of it sums to 1 along ``dim``.
    Example:
        import torch
        from truestar import ops

        x = torch.randn(3, 5)
        y = ops.log_softmax(x, dim=-1)
        assert torch.allclose(y, torch.log_softmax(x, dim=-1), atol=1e-6)
        assert torch.allclose(y.exp().sum(-1), torch.ones(3), atol=1e-6)
    """
    return torch.log_softmax(x, dim=dim)


@_op("conv2d")
def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups: int = 1):
    """2D cross correlation over [N, C, H, W] with weight [O, C / groups, kH, kW].

    Args:
        x: the input [N, C, H, W].
        weight: the kernels [O, C / groups, kH, kW].
        bias: default None, no bias; else a tensor [O].
        stride: default 1; an int or a pair of ints (height, width).
        padding: default 0; an int or a pair of ints (height, width), added on each side.
        dilation: default 1; an int or a pair of ints (height, width).
        groups: default 1; the number of channel groups.
    Returns:
        A tensor [N, O, H_out, W_out] with H_out = (H + 2 * padding - dilation * (kH - 1) - 1) // stride +
        1, and W_out likewise.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[1, 2, 5, 5, "f64"], w: Tensor[3, 2, 3, 3, "f64"], b: Tensor[3, "f64"]):
            return ops.conv2d(x, w, b, stride=1, padding=1)


        x = torch.randn(1, 2, 5, 5, dtype=torch.float64)
        w = torch.randn(3, 2, 3, 3, dtype=torch.float64)
        b = torch.randn(3, dtype=torch.float64)
        got = f(x, w, b)
        assert got.shape == (1, 3, 5, 5)
        assert torch.allclose(got.double(), F.conv2d(x, w, b, 1, 1))
    """
    return F.conv2d(x, weight, bias, stride, padding, dilation, groups)


@_op("conv_transpose2d")
def conv_transpose2d(x, weight, bias=None, stride=1, padding=0, output_padding=0, groups: int = 1, dilation=1):
    """The adjoint of conv2d over [N, C_in, H, W] with weight [C_in, C_out / groups, kH, kW]; the
    output size is (H - 1) stride - 2 padding + dilation (k - 1) + output_padding + 1 (added
    2026-11-24 with the op coverage work; IR ``conv2d_input_grad``).

    The bias is a separate ``add`` after the convolution: on the compiled executor the sum is rounded
    to the working dtype and then the bias is added and rounded again (two roundings), unlike
    ``conv2d`` and ``linear``, which round once (docs/SEMANTICS.md, SEM-CONV_TRANSPOSE2D-3).

    Args:
        x: the input [N, C_in, H, W]; inside a native function H, W and the kernel size are fixed ints.
        weight: the kernels [C_in, C_out / groups, kH, kW].
        bias: default None, no bias; else a tensor [C_out].
        stride: default 1; an int or a pair of ints (height, width).
        padding: default 0; an int or a pair of ints (height, width).
        output_padding: default 0; an int or a pair of ints (height, width), each entry smaller than the
            stride; added to one side of the output.
        groups: default 1; the number of channel groups.
        dilation: default 1; an int or a pair of ints (height, width).
    Returns:
        A tensor [N, C_out, H_out, W_out] with the sizes given by the formula in the summary.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[1, 2, 4, 4, "f64"], w: Tensor[2, 3, 3, 3, "f64"], b: Tensor[3, "f64"]):
            return ops.conv_transpose2d(x, w, b, stride=2, padding=1, output_padding=1)


        x = torch.randn(1, 2, 4, 4, dtype=torch.float64)
        w = torch.randn(2, 3, 3, 3, dtype=torch.float64)
        b = torch.randn(3, dtype=torch.float64)
        got = f(x, w, b)
        assert got.shape == (1, 3, 8, 8)
        assert torch.allclose(got.double(), F.conv_transpose2d(x, w, b, 2, 1, 1))
    """
    return F.conv_transpose2d(x, weight, bias, stride, padding, output_padding, groups, dilation)


@_op("group_norm")
def group_norm(x, num_groups: int, weight=None, bias=None, eps: float = 1e-5):
    """Per sample and group of C / num_groups channels: (x - mean) / sqrt(biased variance + eps), then
    weight and bias per channel ([N, C, ...]; added 2026-11-24, IR ``group_norm``).

    Args:
        x: the input [N, C, ...].
        num_groups: a positive int that divides C; a compile time value.
        weight: default None, no scale; else a tensor [C].
        bias: default None, no shift; else a tensor [C].
        eps: default 1e-5, added to the variance before the square root.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[2, 4, 3, 3, "f64"], w: Tensor[4, "f64"], b: Tensor[4, "f64"]):
            return ops.group_norm(x, 2, w, b, eps=1e-5)


        x = torch.randn(2, 4, 3, 3, dtype=torch.float64)
        w = torch.randn(4, dtype=torch.float64)
        b = torch.randn(4, dtype=torch.float64)
        assert torch.allclose(f(x, w, b).double(), F.group_norm(x, 2, w, b, 1e-5))
    """
    return F.group_norm(x, num_groups, weight, bias, eps)


@_op("max_pool2d")
def max_pool2d(x, kernel_size, stride=None, padding=0):
    """Max over kernel_size windows of [N, C, H, W] with the given stride (default kernel_size); padding
    entries are -inf, so they never win.

    Args:
        x: the input [N, C, H, W].
        kernel_size: the window: an int or a pair of ints (height, width).
        stride: default None, the same as ``kernel_size``; else an int or a pair of ints (height, width).
        padding: default 0; an int or a pair of ints (height, width), the padding added on each side.
    Returns:
        A tensor [N, C, H_out, W_out], one value per window.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[1, 2, 6, 6, "f64"]):
            return ops.max_pool2d(x, 2)


        x = torch.randn(1, 2, 6, 6, dtype=torch.float64)
        got = f(x)
        assert got.shape == (1, 2, 3, 3)
        assert torch.equal(got.double(), F.max_pool2d(x, 2))
    """
    return F.max_pool2d(x, kernel_size, stride, padding)


@_op("avg_pool2d")
def avg_pool2d(x, kernel_size: int):
    """Mean over non overlapping kernel_size windows (stride = kernel_size); H and W must be
    multiples of kernel_size, so every window is full and none is padded.

    Args:
        x: the input [N, C, H, W]; inside a native function H and W are fixed ints that are multiples of
            ``kernel_size``.
        kernel_size: a positive int, the side of the square window (and the stride).
    Returns:
        A tensor [N, C, H / kernel_size, W / kernel_size].
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[1, 2, 6, 6, "f64"]):
            return ops.avg_pool2d(x, 3)


        x = torch.randn(1, 2, 6, 6, dtype=torch.float64)
        got = f(x)
        assert got.shape == (1, 2, 2, 2)
        assert torch.allclose(got.double(), F.avg_pool2d(x, 3))
    """
    return F.avg_pool2d(x, kernel_size)


@_op("adaptive_avg_pool2d")
def adaptive_avg_pool2d(x, output_size):
    """Mean over the windows that split H and W into ``output_size`` parts, as torch.nn.functional.adaptive_avg_pool2d.

    Args:
        x: the input [N, C, H, W].
        output_size: the size of the result's last two dims: an int or a pair of ints (height, width); a
            compile time value.
    Returns:
        A tensor [N, C, out_h, out_w].
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[1, 2, 6, 6, "f64"]):
            return ops.adaptive_avg_pool2d(x, (2, 3))


        x = torch.randn(1, 2, 6, 6, dtype=torch.float64)
        got = f(x)
        assert got.shape == (1, 2, 2, 3)
        assert torch.allclose(got.double(), F.adaptive_avg_pool2d(x, (2, 3)))
    """
    return F.adaptive_avg_pool2d(x, output_size)


@_op("adaptive_max_pool2d")
def adaptive_max_pool2d(x, output_size):
    """Max over the adaptive windows of torch.nn.functional.adaptive_max_pool2d (values only).

    Args:
        x: the input [N, C, H, W].
        output_size: the size of the result's last two dims: an int or a pair of ints (height, width); a
            compile time value.
    Returns:
        A tensor [N, C, out_h, out_w] of the window maxima.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[1, 2, 6, 6, "f64"]):
            return ops.adaptive_max_pool2d(x, (2, 3))


        x = torch.randn(1, 2, 6, 6, dtype=torch.float64)
        got = f(x)
        assert got.shape == (1, 2, 2, 3)
        assert torch.equal(got.double(), F.adaptive_max_pool2d(x, (2, 3)))
    """
    return F.adaptive_max_pool2d(x, output_size)


@_op("arange")
def arange(start, end=None, step=1, dtype="i64"):
    """Values from start (inclusive) to end (exclusive) by step; ``arange(n)`` is 0 to n - 1.

    Float arguments and float dtypes are accepted, eagerly and inside a native function.

    Args:
        start: the first value, or the count when ``end`` is None.
        end: default None; the stop value, not included.
        step: default 1; an int or a float.
        dtype: default "i64"; a dtype name or a torch dtype.
    Returns:
        A 1 dim tensor of the values.
    Example:
        import torch
        from truestar import ops

        assert ops.arange(4).tolist() == [0, 1, 2, 3]
        assert ops.arange(2, 10, 3).tolist() == [2, 5, 8]
        assert ops.arange(3, dtype="i32").dtype == torch.int32
    """
    if end is None:
        start, end = 0, start
    return torch.arange(start, end, step, dtype=_dt(dtype))


@_op("rms_norm")
def rms_norm(x, normalized_shape, weight=None, eps: float = 1e-6):
    """x / sqrt(mean(x * x) + eps) over the trailing ``normalized_shape`` dims, times weight when given.

    Args:
        x: the input [..., *normalized_shape].
        normalized_shape: an int or a list of ints, the trailing dims the mean is taken over.
        weight: default None; a tensor of ``normalized_shape`` that scales the result.
        eps: default 1e-6; added to the mean square before the root.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        from truestar import ops

        x = torch.randn(2, 8)
        y = ops.rms_norm(x, 8)
        rms = y.pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones(2), atol=1e-4)
        w = torch.full((8,), 2.0)
        assert torch.allclose(ops.rms_norm(x, [8], weight=w), 2 * y, atol=1e-6)
    """
    ns = [normalized_shape] if isinstance(normalized_shape, int) else list(normalized_shape)
    dims = list(range(x.dim() - len(ns), x.dim()))
    y = x * torch.rsqrt((x * x).mean(dim=dims, keepdim=True) + eps)
    return y if weight is None else y * weight


@_op("cumsum")
def cumsum(x, dim: int):
    """Running sum along ``dim``.

    Args:
        x: the input tensor.
        dim: the dim to accumulate along; negative counts from the end.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            return ops.cumsum(x, dim=1)


        x = torch.randn(3, 4, dtype=torch.float64)
        assert torch.allclose(f(x).double(), torch.cumsum(x, dim=1))
    """
    return torch.cumsum(x, dim=dim)


@_op("amax")
def amax(x, dim=None, keepdim: bool = False):
    """Largest value over ``dim`` (None for every dim).

    Args:
        x: the input tensor.
        dim: default None, every dim; an int or a tuple of ints.
        keepdim: default False; True keeps each reduced dim with size 1.
    Returns:
        A tensor: the shape of ``x`` without the reduced dims (with ``keepdim``, those dims of size 1).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            return ops.amax(x, dim=-1), ops.amax(x, dim=(0, 1), keepdim=True)


        x = torch.randn(3, 4, dtype=torch.float64)
        rows, everything = f(x)
        assert torch.equal(rows.double(), x.amax(-1))
        assert torch.equal(everything.double(), x.amax((0, 1), keepdim=True))
    """
    return torch.amax(x, dim=() if dim is None else dim, keepdim=keepdim)


@_op("amin")
def amin(x, dim=None, keepdim: bool = False):
    """Smallest value over ``dim`` (None for every dim).

    Args:
        x: the input tensor.
        dim: default None, every dim; an int or a tuple of ints.
        keepdim: default False; True keeps each reduced dim with size 1.
    Returns:
        A tensor: the shape of ``x`` without the reduced dims (with ``keepdim``, those dims of size 1).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            return ops.amin(x, dim=-1), ops.amin(x, dim=(0, 1), keepdim=True)


        x = torch.randn(3, 4, dtype=torch.float64)
        rows, everything = f(x)
        assert torch.equal(rows.double(), x.amin(-1))
        assert torch.equal(everything.double(), x.amin((0, 1), keepdim=True))
    """
    return torch.amin(x, dim=() if dim is None else dim, keepdim=keepdim)


@_op("flip")
def flip(x, dims):
    """x reversed along ``dims`` (an int or a list).

    Args:
        x: the input tensor.
        dims: an int or a list of ints: the dims to reverse; negative counts from the end.
    Returns:
        A tensor of the shape and dtype of ``x``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            return ops.flip(x, [0, 1])


        x = torch.randn(3, 4, dtype=torch.float64)
        assert torch.equal(f(x).double(), torch.flip(x, [0, 1]))
    """
    return torch.flip(x, dims=[dims] if isinstance(dims, int) else list(dims))


@_op("argmax")
def argmax(x, dim=None, keepdim: bool = False):
    """Index of the largest value along ``dim``.

    Args:
        x: a tensor.
        dim: default None, the index into the flattened tensor; an int picks one dim.
        keepdim: default False; True keeps the reduced dim with size 1.
    Returns:
        An int64 tensor of indices.
    Example:
        import torch
        from truestar import ops

        x = torch.tensor([[1.0, 5.0, 2.0], [7.0, 0.0, 3.0]])
        assert ops.argmax(x, dim=1).tolist() == [1, 0]
        assert ops.argmax(x).item() == 3
        assert ops.argmax(x, dim=1, keepdim=True).shape == (2, 1)
    """
    return torch.argmax(x, dim=dim, keepdim=keepdim)


@_op("argmin")
def argmin(x, dim=None, keepdim: bool = False):
    """Index of the smallest value along ``dim``.

    Args:
        x: the input tensor.
        dim: default None, the index into the flattened tensor; else the dim to search along (negative
            counts from the end).
        keepdim: default False; True keeps each reduced dim with size 1.
    Returns:
        An int64 tensor of indices: the shape of ``x`` without ``dim`` (with ``keepdim``, that dim of size
        1).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            return ops.argmin(x, dim=-1), ops.argmin(x, dim=0, keepdim=True)


        x = torch.randn(3, 4, dtype=torch.float64)
        per_row, per_col = f(x)
        assert torch.equal(per_row.long(), torch.argmin(x, dim=-1))
        assert torch.equal(per_col.long(), torch.argmin(x, dim=0, keepdim=True))
    """
    return torch.argmin(x, dim=dim, keepdim=keepdim)


@_op("sort")
def sort(x, dim: int = -1, descending: bool = False):
    """(values, indices); stable: equal values keep their input order.

    Args:
        x: the input tensor.
        dim: default -1; the dim to sort along.
        descending: default False, ascending order; True sorts from the largest.
    Returns:
        A tuple (values, indices): ``values`` has the shape and dtype of ``x``, ``indices`` is int64 of the
        same shape and gives each value's position in ``x``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            values, indices = ops.sort(x, dim=-1, descending=True)
            return values, indices


        x = torch.randn(3, 4, dtype=torch.float64)
        values, indices = f(x)
        want = torch.sort(x, dim=-1, descending=True, stable=True)
        assert torch.equal(values.double(), want.values)
        assert torch.equal(indices.long(), want.indices)
    """
    out = torch.sort(x, dim=dim, descending=descending, stable=True)
    return out.values, out.indices


@_op("topk")
def topk(x, k: int, dim: int = -1, largest: bool = True):
    """(values, indices) of the k largest (or smallest with ``largest=False``) along ``dim``, sorted.

    Args:
        x: the input tensor.
        k: how many entries to keep; a compile time int no larger than the size of ``dim``.
        dim: default -1; the dim to select along.
        largest: default True, the k largest; False gives the k smallest.
    Returns:
        A tuple (values, indices), each of the shape of ``x`` with size k along ``dim``, sorted from the
        best entry; ``indices`` is int64.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 6, "f64"]):
            values, indices = ops.topk(x, 3, dim=-1, largest=False)
            return values, indices


        x = torch.randn(3, 6, dtype=torch.float64)
        values, indices = f(x)
        want = torch.topk(x, 3, dim=-1, largest=False)
        assert torch.equal(values.double(), want.values)
        assert torch.equal(indices.long(), want.indices)
    """
    # the first k of a stable sort, as the native function (SEM-TOPK-2, SEM-TOPK-6): torch.topk
    # promises no order among equal values and its order changed with the build and thread count
    from ..compiler.runtime import _stable_sort
    d = dim % x.dim() if x.dim() else 0
    values, indices = _stable_sort(x, d, bool(largest))
    if x.dim() == 0:
        return values.clone(), indices.clone()
    return values.narrow(d, 0, k).contiguous(), indices.narrow(d, 0, k).contiguous()


@_op("gather")
def gather(x, dim: int, index):
    """Values of x picked along ``dim`` by ``index``: out[i][j] = x[i][index[i][j]] for dim 1.

    Args:
        x: the source tensor.
        dim: the dim to pick along.
        index: an int64 tensor of the same rank as ``x``; its values are positions along ``dim`` of ``x``.
    Returns:
        A tensor of the shape of ``index`` and the dtype of ``x``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 5, "f64"], i: Tensor[3, 2, "i64"]):
            return ops.gather(x, 1, i)


        x = torch.randn(3, 5, dtype=torch.float64)
        i = torch.randint(0, 5, (3, 2))
        assert torch.equal(f(x, i).double(), torch.gather(x, 1, i))
    """
    return torch.gather(x, dim, index)


@_op("index_select")
def index_select(x, dim: int, index):
    """The slices of x along ``dim`` named by the 1D ``index``, in that order.

    Args:
        x: the source tensor.
        dim: the dim to pick along.
        index: a 1 dim int64 tensor of positions along ``dim``. Inside a native function an entry in
            [-size, 0) counts from the end; eager torch.index_select refuses a negative entry.
    Returns:
        A tensor of the shape of ``x`` with size ``len(index)`` along ``dim``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 5, "f64"], j: Tensor[2, "i64"]):
            return ops.index_select(x, 1, j)


        x = torch.randn(3, 5, dtype=torch.float64)
        j = torch.tensor([4, 1])
        assert torch.equal(f(x, j).double(), torch.index_select(x, 1, j))
    """
    return torch.index_select(x, dim, index)


@_op("embedding")
def embedding(weight, ids):
    """weight[ids]: one row of ``weight`` per id.

    Args:
        weight: the table [V, D]: one row per id.
        ids: an int64 tensor of row numbers in [0, V), any shape. Inside a native function ids in
            [-V, 0) count from the end; eager F.embedding refuses them.
    Returns:
        A tensor of shape ``ids.shape + [D]`` with the dtype of ``weight``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(w: Tensor[10, 4, "f64"], ids: Tensor[2, 3, "i64"]):
            return ops.embedding(w, ids)


        w = torch.randn(10, 4, dtype=torch.float64)
        ids = torch.randint(0, 10, (2, 3))
        got = f(w, ids)
        assert got.shape == (2, 3, 4)
        assert torch.equal(got.double(), F.embedding(ids, w))
    """
    return F.embedding(ids, weight)


@_op("index_copy")
def index_copy(x, dim: int, index, src):
    """x with x.select(dim, index[j]) replaced by src.select(dim, j): a KV cache write at run time positions.

    Args:
        x: the tensor to write into; it is not changed.
        dim: the dim the positions index.
        index: a 1 dim int64 tensor of positions along ``dim``, no repeats. Inside a native function
            an entry in [-size, 0) counts from the end; eager torch.index_copy refuses a negative entry.
        src: the new slices, the shape of ``x`` except size ``len(index)`` along ``dim``.
    Returns:
        A new tensor of the shape of ``x`` with those slices replaced.
    Example:
        import torch
        from truestar import ops

        cache = torch.zeros(4, 3)
        new = torch.ones(2, 3)
        out = ops.index_copy(cache, 0, torch.tensor([1, 3]), new)
        assert out[:, 0].tolist() == [0.0, 1.0, 0.0, 1.0]
        assert float(cache.abs().sum()) == 0.0
    """
    return torch.index_copy(x, dim, index, src)


@_op("masked_fill")
def masked_fill(x, mask, value):
    """x with ``value`` where ``mask`` is True.

    Args:
        x: the input tensor.
        mask: a bool tensor that broadcasts with ``x``. Inside a native function a mask of another
            dtype is accepted and means ``mask != 0``.
        value: the number written where ``mask`` is True.
    Returns:
        A tensor of the broadcast shape of ``x`` and ``mask``, with the dtype of ``x``: a float value
        written into an integer ``x`` is truncated toward zero, a nonzero value into a bool ``x`` is True.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"], m: Tensor[3, 4, "bool"]):
            return ops.masked_fill(x, m, -1.0)


        x = torch.randn(3, 4, dtype=torch.float64)
        m = torch.rand(3, 4) > 0.5
        assert torch.equal(f(x, m).double(), x.masked_fill(m, -1.0))
    """
    return x.masked_fill(mask, value)


@_op("repeat_interleave")
def repeat_interleave(x, repeats: int, dim: int):
    """Each slice of x along ``dim`` repeated ``repeats`` times in place, as torch.repeat_interleave.

    Args:
        x: the input tensor.
        repeats: how many times each slice is repeated; a non negative int (0 gives size 0 along
            ``dim``).
        dim: the dim whose slices are repeated.
    Returns:
        A tensor of the shape of ``x`` with size ``repeats`` times larger along ``dim``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[2, 3, "f64"]):
            return ops.repeat_interleave(x, 2, dim=1)


        x = torch.randn(2, 3, dtype=torch.float64)
        got = f(x)
        assert got.shape == (2, 6)
        assert torch.equal(got.double(), torch.repeat_interleave(x, 2, dim=1))
    """
    return torch.repeat_interleave(x, repeats, dim=dim)


@_op("chunk")
def chunk(x, chunks: int, dim: int = 0):
    """A tuple of at most ``chunks`` near equal pieces of x along ``dim``, as torch.chunk.

    Args:
        x: the tensor to cut.
        chunks: the most pieces; the pieces have size ceil(size / chunks), the last may be smaller, so
            there can be fewer than ``chunks`` (6 in 4 chunks gives 3 pieces).
        dim: default 0; the dim to cut along.
    Returns:
        A tuple of tensors, the pieces of ``x`` in order.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 5, "f64"]):
            a, b = ops.chunk(x, 2, dim=1)
            return a, b


        x = torch.randn(3, 5, dtype=torch.float64)
        a, b = f(x)
        want = torch.chunk(x, 2, dim=1)
        assert a.shape == (3, 3) and b.shape == (3, 2)
        assert torch.equal(a.double(), want[0]) and torch.equal(b.double(), want[1])
    """
    return tuple(torch.chunk(x, chunks, dim=dim))


@_op("split")
def split(x, split_size, dim: int = 0):
    """A tuple of pieces of x along ``dim``: of size ``split_size``, or of the sizes in a list.

    Args:
        x: the tensor to cut.
        split_size: an int, the size of each piece (the last may be smaller), or a list of piece sizes.
        dim: default 0; the dim to cut along.
    Returns:
        A tuple of tensors, the pieces of ``x`` in order.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[3, 4, "f64"]):
            a, b = ops.split(x, [1, 3], dim=1)
            c, d = ops.split(x, 2, dim=1)
            return a, b, c, d


        x = torch.randn(3, 4, dtype=torch.float64)
        got = f(x)
        want = torch.split(x, [1, 3], dim=1) + torch.split(x, 2, dim=1)
        assert len(got) == 4
        assert all(torch.equal(g.double(), w) for g, w in zip(got, want))
    """
    return tuple(torch.split(x, split_size if isinstance(split_size, int) else list(split_size), dim=dim))


def _window_mask(q, k, mask, is_causal, window):
    if window is None:
        return mask, is_causal
    if not is_causal:
        raise ValueError("[TS1813] window needs is_causal=True")
    i = torch.arange(q.shape[-2]).reshape(-1, 1)
    j = torch.arange(k.shape[-2]).reshape(1, -1)
    keep = (j <= i) & (j > i - window)
    if mask is None:
        return keep, False
    if mask.dtype == torch.bool:
        return keep & mask, False
    return mask.masked_fill(~keep, float("-inf")), False


@_op("multinomial")
def multinomial(weights, num_samples: int = 1, seed: int = 0, offset=None):
    """Category indices drawn by inverse CDF from the IR's counter based generator (docs/LLM.md):
    deterministic for a given seed and offset, identical inside and outside a compiled function.

    Args:
        weights: non negative weights [K] or [N, K] (rank 1 or 2), not required to sum to 1; each row
            needs a positive entry.
        num_samples: default 1; draws per row (with replacement).
        seed: default 0; the seed of the counter based generator.
        offset: default None, 0; an int or a scalar int64 tensor that moves the stream on, for example the
            decoding step.
    Returns:
        An int64 tensor [num_samples] or [N, num_samples] of category indices. Eagerly a negative,
        infinite or NaN weight, a row without a positive weight, a seed outside [0, 2**64), weights of
        another rank or an integer dtype, or num_samples below 1 raise ValueError, as the compiled op
        refuses them.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(w: Tensor[2, 5, "f64"]):
            return ops.multinomial(w, num_samples=3, seed=7)


        w = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0], [0.1, 0.2, 0.3, 0.2, 0.2]], dtype=torch.float64)
        got = f(w)
        assert got.shape == (2, 3)
        assert torch.equal(got.long(), ops.multinomial(w, num_samples=3, seed=7))
        assert set(got[0].tolist()) <= {1, 3}
    """
    from ..ir.reference import uniform01

    # the refusals of the compiled op (ir/shapes.py _multinomial, ir/reference.py _multinomial)
    if not isinstance(weights, torch.Tensor) or not weights.dtype.is_floating_point or weights.dim() not in (1, 2):
        raise ValueError("[TS2193] ops.multinomial: weights must be a float tensor of rank 1 or 2")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2 ** 64:
        raise ValueError(f"[TS2193] ops.multinomial: seed must be an int in [0, 2**64), got {seed!r}")
    if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 1:
        raise ValueError(f"[TS2193] ops.multinomial: num_samples must be a positive int, got {num_samples!r}")
    off = 0 if offset is None else int(offset)
    rows = weights.reshape(1, -1) if weights.dim() == 1 else weights
    out = torch.zeros((rows.shape[0], num_samples), dtype=torch.int64)
    for r in range(rows.shape[0]):
        w = rows[r].double()
        if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
            raise ValueError(f"[TS2193] ops.multinomial: row {r} has a negative, infinite or NaN weight")
        if not bool((w > 0).any()):
            raise ValueError(f"[TS2193] ops.multinomial: row {r} has no positive weight")
        cum = torch.cumsum(w, 0)
        last = int(torch.nonzero(w > 0).max())
        for s in range(num_samples):
            target = uniform01(seed, off, r * num_samples + s) * float(cum[-1])
            out[r, s] = min(int((cum <= target).sum()), last)
    return out.reshape(*weights.shape[:-1], num_samples)


@_op("top_p_filter")
def top_p_filter(logits, p: float, min_keep: int = 1):
    """Nucleus filtering along the last dim: logits outside the smallest set of top tokens whose
    probability reaches ``p`` become -inf (the cumsum recipe of Hugging Face's TopPLogitsWarper).

    Args:
        logits: the scores [..., V]; inside a native function V is a fixed int.
        p: the probability mass to keep, meant to be in (0, 1]; a compile time number. It is not checked:
            p = 0 keeps only the ``min_keep`` best tokens and p > 1 keeps every token. p = 1 still drops a
            token whose probability is 0 in the working dtype (an underflow); where that underflow
            differs from float64 the first call check refuses a compiled float32 program
            (ProgramMismatchError).
        min_keep: default 1; the number of best tokens that are always kept.
    Returns:
        A tensor of the shape and dtype of ``logits``: the dropped entries are -inf, the others unchanged.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def f(x: Tensor[2, 6, "f64"]):
            return ops.top_p_filter(x, 0.8)


        x = torch.tensor([[2.0, 1.0, 0.0, -1.0, -2.0, -3.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        got = f(x).double()
        sorted_x, order = torch.sort(x, dim=-1, stable=True)
        drop = sorted_x.softmax(-1).cumsum(-1) <= 1 - 0.8
        drop[..., -1:] = False
        want = x.masked_fill(drop.scatter(-1, order, drop), float("-inf"))
        assert torch.equal(got, want)
        assert int(torch.isinf(got).sum()) == 5
    """
    sorted_logits, idx = torch.sort(logits, dim=-1, descending=False, stable=True)
    cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    remove = cum <= (1 - p)
    if min_keep > 0:          # min_keep = 0 forces no token (a -0: slice would be the whole row)
        remove[..., -min_keep:] = False
    remove = remove.scatter(-1, idx, remove)
    return logits.masked_fill(remove, float("-inf"))

# ----------------------------------------------------------------------------- random and training (docs/RANDOM.md)
#
# Every draw is a pure function of (key, name, element index), the same bits on every backend. Inside
# an @truestar.native the key defaults to one derived from the function's seed and call count and
# the name to the op's site in the source (``fn/dropout#0``), so neither needs writing. Eagerly there
# is no function to derive them from: ``key`` is required and ``name`` defaults to the op's name.


def _eager_key(op: str, key) -> int:
    if key is None:
        raise TypeError(f"[TS1813] ops.{op} outside an @truestar.native needs key= (an int): eager code has no "
                        "function seed and call count to derive one from. Inside a compiled function the key "
                        "is derived for you (docs/RANDOM.md)")
    if isinstance(key, torch.Tensor):
        key = int(key.item())
    return int(key)


def _draw(op, dist, shape, dtype, key, name, device="cpu", **kw):
    from .. import rng

    shape = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
    return rng.generate(dist, shape, _dt(dtype) if dtype != "bool" else torch.bool, _eager_key(op, key),
                        op if name is None else name, device=device, **kw)


@_op("rand")
def rand(shape, dtype="f32", *, key=None, name=None):
    """Uniform in [0, 1), a pure function of (key, name, element index): the same bits on every backend.

    Inside an ``@truestar.native`` the key defaults to one derived from the function's seed and call
    count; eagerly there is no function to derive it from, so ``key`` is required (a TypeError otherwise).

    Args:
        shape: an int or a list of ints.
        dtype: default "f32"; a float dtype name or torch dtype.
        key: the integer key of the draw (keyword only).
        name: default None, the op's name; a label that separates draws sharing a key (keyword only).
    Returns:
        A tensor of ``shape`` with entries in [0, 1).
    Example:
        import torch
        from truestar import ops

        a = ops.rand([1000], key=7)
        assert a.shape == (1000,) and float(a.min()) >= 0.0 and float(a.max()) < 1.0
        assert torch.equal(a, ops.rand([1000], key=7))
        assert not torch.equal(a, ops.rand([1000], key=8))
    """
    return _draw("rand", "uniform", shape, dtype, key, name)


@_op("randn")
def randn(shape, dtype="f32", *, key=None, name=None):
    """Standard normal draws, a pure function of (key, name, element index): the same bits on every backend.

    Eagerly ``key`` is required (a TypeError otherwise); inside an ``@truestar.native`` it defaults to
    one derived from the function's seed and call count.

    Args:
        shape: an int or a list of ints.
        dtype: default "f32"; a float dtype name or torch dtype.
        key: the integer key of the draw (keyword only).
        name: default None, the op's name; a label that separates draws sharing a key (keyword only).
    Returns:
        A tensor of ``shape`` with mean near 0 and standard deviation near 1.
    Example:
        import torch
        from truestar import ops

        a = ops.randn([4096], key=1)
        assert abs(float(a.mean())) < 0.1 and abs(float(a.std()) - 1.0) < 0.1
        assert torch.equal(a, ops.randn([4096], key=1))
    """
    return _draw("randn", "normal", shape, dtype, key, name)


@_op("normal")
def normal(shape, mean=0.0, std=1.0, dtype="f32", *, key=None, name=None):
    """mean + std * a standard normal draw.

    A compiled function applies ``std`` and ``mean`` at their float64 values with each op rounded once
    to the working dtype, while eager PyTorch rounds them to float32 first, so in float32 the two can
    differ in the last bit (``normal(shape, 1.3, 0.7)``, for example).

    Args:
        shape: a list or tuple of ints (or one int inside a native function): the dims of the new tensor.
        mean: default 0.0; the mean.
        std: default 1.0; the standard deviation.
        dtype: default "f32"; a float dtype name.
        key: keyword only, default None; an int or a scalar int64 tensor. Required outside a native
            function, derived from the function's seed and call count inside one.
        name: keyword only, default None; names the draw so equal keys give different numbers. Outside a
            native function the op's name; inside one a non empty string without "/", default the op's place
            in the source.
    Returns:
        A tensor of ``shape``: ``mean`` plus ``std`` times a standard normal draw.
    Raises:
        TypeError: when ``key`` is None outside a native function (eager code has no function seed to derive
            one from).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def draw(x: Tensor[8]):
            return ops.normal((8,), 1.0, 2.0, key=7, name="n")


        x = torch.zeros(8)
        got = draw(x)
        want = ops.normal((8,), 1.0, 2.0, key=7, name="draw/n")
        assert torch.allclose(got.double(), want.double(), atol=1e-5)
        z = ops.randn((8,), key=7, name="draw/n")
        assert torch.allclose(want, z * 2.0 + 1.0, atol=1e-5)
    """
    return _draw("normal", "normal", shape, dtype, key, name) * std + mean


@_op("bernoulli")
def bernoulli(shape, p=0.5, dtype="bool", *, key=None, name=None):
    """True (or 1) with probability p.

    Args:
        shape: a list or tuple of ints (or one int inside a native function): the dims of the new tensor.
        p: default 0.5; the probability of True (or 1), a number in [0, 1].
        dtype: default "bool"; a dtype name such as "bool" or "f32".
        key: keyword only, default None; an int or a scalar int64 tensor. Required outside a native
            function, derived from the function's seed and call count inside one.
        name: keyword only, default None; names the draw so equal keys give different numbers. Outside a
            native function the op's name; inside one a non empty string without "/", default the op's place
            in the source.
    Returns:
        A tensor of ``shape`` and ``dtype`` that is True (1) with probability ``p``, independently per
        element.
    Raises:
        TypeError: when ``key`` is None outside a native function (eager code has no function seed to derive
            one from).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def draw(x: Tensor[8]):
            return ops.bernoulli((16,), 0.3, key=7, name="b")


        x = torch.zeros(8)
        got = draw(x)
        want = ops.bernoulli((16,), 0.3, key=7, name="draw/b")
        assert torch.equal(got.bool(), want)
        assert want.dtype == torch.bool and want.shape == (16,)
    """
    return _draw("bernoulli", "bernoulli", shape, dtype, key, name, p=float(p))


@_op("randint")
def randint(low, high, shape, dtype="i64", *, key=None, name=None):
    """Integers in [low, high), a pure function of (key, name, element index).

    Eagerly ``key`` is required (a TypeError otherwise); inside an ``@truestar.native`` it defaults to
    one derived from the function's seed and call count.

    Args:
        low: the smallest value, included.
        high: the stop value, not included.
        shape: an int or a list of ints.
        dtype: default "i64"; "i64" or "i32" (a torch dtype also works).
        key: the integer key of the draw (keyword only).
        name: default None, the op's name; a label that separates draws sharing a key (keyword only).
    Returns:
        An integer tensor of ``shape`` with entries in [low, high).
    Example:
        import torch
        from truestar import ops

        a = ops.randint(0, 5, [200], key=3)
        assert a.dtype == torch.int64
        assert int(a.min()) >= 0 and int(a.max()) < 5
        assert torch.equal(a, ops.randint(0, 5, [200], key=3))
    """
    return _draw("randint", "randint", shape, dtype, key, name, low=int(low), high=int(high))


@_op("rand_like")
def rand_like(x, *, key=None, name=None):
    """Uniform draws in [0, 1) with the shape and dtype of x, from the keyed generator.

    Args:
        x: the tensor whose shape, dtype and device the result copies; its values are not read.
        key: keyword only, default None; an int or a scalar int64 tensor. Required outside a native
            function, derived from the function's seed and call count inside one.
        name: keyword only, default None; names the draw so equal keys give different numbers. Outside a
            native function the op's name; inside one a non empty string without "/", default the op's place
            in the source.
    Returns:
        A tensor with the shape and dtype of ``x`` and values uniform in [0, 1).
    Raises:
        TypeError: when ``key`` is None outside a native function (eager code has no function seed to derive
            one from).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def draw(x: Tensor[8]):
            return ops.rand_like(x, key=7, name="u")


        x = torch.zeros(8)
        got = draw(x)
        want = ops.rand_like(x, key=7, name="draw/u")
        assert torch.equal(got.double(), want.double())
        assert want.shape == x.shape and bool((want < 1).all())
    """
    return _draw("rand_like", "uniform", x.shape, x.dtype, key, name, device=x.device)


@_op("randn_like")
def randn_like(x, *, key=None, name=None):
    """Standard normal draws with the shape and dtype of x, from the keyed generator.

    Args:
        x: the tensor whose shape, dtype and device the result copies; its values are not read.
        key: keyword only, default None; an int or a scalar int64 tensor. Required outside a native
            function, derived from the function's seed and call count inside one.
        name: keyword only, default None; names the draw so equal keys give different numbers. Outside a
            native function the op's name; inside one a non empty string without "/", default the op's place
            in the source.
    Returns:
        A tensor with the shape and dtype of ``x`` and standard normal values.
    Raises:
        TypeError: when ``key`` is None outside a native function (eager code has no function seed to derive
            one from).
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops


        @truestar.native
        def draw(x: Tensor[8]):
            return ops.randn_like(x, key=7, name="z")


        x = torch.zeros(8)
        got = draw(x)
        want = ops.randn_like(x, key=7, name="draw/z")
        assert torch.equal(got.double(), want.double())
        assert want.shape == x.shape and bool(torch.isfinite(want).all())
    """
    return _draw("randn_like", "normal", x.shape, x.dtype, key, name, device=x.device)


@_op("dropout")
def dropout(x, p=0.5, training=True, *, key=None, name=None):
    """Inverted dropout with a keyed mask; identity when ``training`` is False or p is 0.

    Kept entries are scaled by 1 / (1 - p). A compiled function multiplies by that constant at its
    float64 value and rounds once to the working dtype, while eager PyTorch rounds the constant to
    float32 first, so in float32 the two can differ in the last bit (at p = 0.1 or 0.3, for example).
    The mask is a pure function of (key, name, element index), so
    it is the same on every backend. Eagerly ``key`` is required when dropout is active (a TypeError
    otherwise); inside an ``@truestar.native`` it defaults to one derived from the function's seed and
    call count.

    Args:
        x: a tensor; an integer x is accepted and gives a float32 result.
        p: default 0.5; the probability of dropping an entry, in [0, 1).
        training: default True; False returns ``x`` unchanged.
        key: the integer key of the mask (keyword only).
        name: default None, "dropout"; a label that separates masks sharing a key (keyword only).
    Returns:
        A tensor of the shape and dtype of ``x`` (float32 for an integer ``x``) whose entries are 0 or the
        input scaled by 1 / (1 - p).
    Example:
        import torch
        from truestar import ops

        x = torch.ones(1000)
        y = ops.dropout(x, p=0.5, key=11)
        assert set(y.unique().tolist()) <= {0.0, 2.0}
        assert 0.4 < float((y == 0).float().mean()) < 0.6
        assert torch.equal(y, ops.dropout(x, p=0.5, key=11))
        assert torch.equal(ops.dropout(x, p=0.5, training=False), x)
    """
    from .. import rng

    if not training or p == 0:
        return x
    return rng.dropout(x, float(p), _eager_key("dropout", key), "dropout" if name is None else name)


@_op("batch_norm")
def batch_norm(x, weight=None, bias=None, running_mean=None, running_var=None, training=False, momentum=0.1,
               eps=1e-5):
    """Batch norm over dim 1.

    ``training=False`` normalizes with the running statistics and returns y. ``training=True`` normalizes
    with the batch statistics and returns ``(y, new_running_mean, new_running_var)``; the inputs are never
    changed (state in, state out).

    Args:
        x: the input [N, C, ...].
        weight: default None; the scale [C].
        bias: default None; the shift [C].
        running_mean: default None; the running mean [C] (needed when ``training`` is False).
        running_var: default None; the running variance [C] (needed when ``training`` is False).
        training: default False; True uses the batch statistics.
        momentum: default 0.1; the weight of the batch statistics in the new running values.
        eps: default 1e-5; added to the variance before the root.
    Returns:
        y, a tensor of the shape of ``x``; with ``training=True`` and running statistics given, the tuple
        ``(y, new_running_mean, new_running_var)``.
    Example:
        import torch
        from truestar import ops

        x = torch.randn(8, 3, 4)
        mean, var = torch.zeros(3), torch.ones(3)
        y, new_mean, new_var = ops.batch_norm(x, running_mean=mean, running_var=var, training=True)
        assert abs(float(y.mean())) < 1e-5
        assert float(mean.abs().sum()) == 0.0
        assert not torch.equal(new_mean, mean)
        z = ops.batch_norm(x, running_mean=mean, running_var=var, training=False)
        assert torch.allclose(z, x / (1 + 1e-5) ** 0.5, atol=1e-5)
    """
    if not training:
        return F.batch_norm(x, running_mean, running_var, weight, bias, False, 0.0, eps)
    if running_mean is None:
        return F.batch_norm(x, None, None, weight, bias, True, 0.0, eps)
    rm, rv = running_mean.clone(), running_var.clone()
    y = F.batch_norm(x, rm, rv, weight, bias, True, momentum, eps)
    return y, rm, rv


# ----------------------------------------------------------------------------- framework features (2026-11-25)


@_op("checkpoint")
def checkpoint(fn, *args, **kwargs):
    """Gradient checkpointing (torch.utils.checkpoint): ``fn``'s intermediate values are not kept for the backward.

    The backward recomputes them from ``fn``'s inputs. Eagerly this is ``fn(*args)``; inside a native
    function it is one ``custom_grad`` node (frontend/checkpoint.py, docs/AUTODIFF.md).

    Args:
        fn: the function to run, of tensors.
        *args: the arguments passed to ``fn``.
        **kwargs: the keyword arguments passed to ``fn``.
    Returns:
        What ``fn(*args, **kwargs)`` returns.
    Example:
        import torch
        from truestar import ops

        def block(x, w):
            return ops.tanh(x @ w)

        x = torch.randn(2, 3)
        w = torch.randn(3, 3)
        y = ops.checkpoint(block, x, w)
        assert torch.equal(y, block(x, w))
    """
    return fn(*args, **kwargs)


@_op("debug_print")
def debug_print(x, label: str = "", summary: bool = False):
    """Print x when this point of the program runs, eagerly or compiled, and return x unchanged.

    h = ops.debug_print(h, "h after block 3"). summary=True prints shape, min, max, mean and the count of
    non finite entries instead of the values. truestar.debug.capture() records instead of printing.
    Compiled code runs it as a host step after x is computed; the gradient passes through
    (frontend/debug.py, ir/debug_print.py).

    Args:
        x: the tensor to show.
        label: default ""; text printed before the value.
        summary: default False; True shows shape, min, max, mean and the non finite count only.
    Returns:
        ``x``, the same object.
    Example:
        import torch
        import truestar
        from truestar import ops

        x = torch.arange(4, dtype=torch.float32)
        with truestar.debug.capture() as got:
            y = ops.debug_print(x, "values")
        assert y is x
        assert len(got) == 1 and got[0][0] == "values"
        assert torch.equal(got[0][1], x)
    """
    from . import debug

    debug.emit(label, x, summary)
    return x


@_op("_cross_entropy_rows")
def _cross_entropy_rows(logits, targets, ignore_index: int = -100):
    """Mean negative log likelihood of the int64 ``targets`` [N] under ``logits`` [N, C], rows whose
    target equals ``ignore_index`` left out: the loss ``nn.cross_entropy`` emits (not public API).

    Inside a ``@truestar.native`` function this is the IR ``fused_cross_entropy`` op (ir/fused_ce.py):
    one op with its own gradient rule, so a training step can take the linear head into it and never
    hold the [N, C] log probabilities or their gradient. Eagerly it is torch's cross entropy.
    """
    return F.cross_entropy(logits, targets, ignore_index=ignore_index)


__all__ = [n for n, v in dict(globals()).items() if hasattr(v, "__truestar_op__") and not n.startswith("_")]
