"""The layer library. Every ``forward`` is written in the native subset: it runs eagerly through
PyTorch outside a native function and is translated from this source inside one (docs/NN.md).

Conventions, the same for every layer:

* ``layer(p, x)``: a layer with parameters takes its parameter tree first.
* ``layer(x)``: a layer without parameters (activations, pools, dropout) takes none.
* ``layer(p, s, x, training=...)`` returns ``(y, new_s)``: a layer with state (batch norm) takes its
  state tree after the parameters and returns the new state. Nothing is updated in place.
* ``training=`` is a compile time argument: the evaluation program has no dropout and no running
  statistic update in it at all, instead of a flag read at run time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from ..frontend import ops
from .core import Layer, Param, fan_in_uniform, inline, layer, normal, ones, zeros

_ACTS = ("relu", "gelu", "gelu_tanh", "silu", "tanh", "sigmoid", "none")


def _check_act(act):
    if act not in _ACTS:
        raise ValueError(f"unknown activation {act!r}; one of {', '.join(_ACTS)}")


# ----------------------------------------------------------------------------- dense


@layer
class Linear(Layer):
    """y = x W^T + b with W [d_out, d_in]. Both drawn uniform on +-1/sqrt(d_in).

    Args:
        d_in: size of the last dim of the input.
        d_out: size of the last dim of the output.
        bias: add the bias b (default True); False leaves "b" out of the parameter tree.
        dtype: dtype of the parameters, "f32" (default) or another truestar dtype name such as "f64".
        The call is ``lin(p, x)``: p is the tree from ``init``, ``{"w": [d_out, d_in], "b": [d_out]}``,
        and x is [..., d_in] (any number of leading dims).
    Returns:
        ``lin(p, x)`` returns y [..., d_out]. ``init(seed)`` returns the dict ``{"w": tensor [d_out, d_in],
        "b": tensor [d_out]}`` (no "b" when ``bias=False``), the same bits for the same seed on every machine.
    Raises:
        truestar.frontend.FrontendShapeError: at decoration of a native function whose x does not end in d_in.
        truestar.frontend.InputError: when a native function is called with a tree missing "w" or "b", or
            with a leaf of the wrong shape.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, nn

        lin = nn.Linear(4, 3, dtype="f64")
        p = lin.init(seed=0)
        assert p["w"].shape == (3, 4) and p["b"].shape == (3,)
        x = torch.randn(5, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = lin(p, x)
        assert y.shape == (5, 3)
        assert torch.allclose(y, F.linear(x, p["w"], p["b"]))

        @truestar.native
        def f(p: lin.spec, x: Tensor["B", 4, "f64"]):
            return lin(p, x)

        z = f(p, x)
        assert z.shape == (5, 3)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    d_in: int
    d_out: int
    bias: bool = True
    dtype: str = "f32"

    def __post_init__(self):
        if not (isinstance(self.d_in, int) and isinstance(self.d_out, int) and self.d_in >= 1 and self.d_out >= 1):
            from .core import LayerConfigError

            raise LayerConfigError(f"[TS023] Linear needs d_in and d_out that are integers of at least 1, "
                                   f"got d_in={self.d_in!r} and d_out={self.d_out!r}")

    def params(self):
        """The weight and optional bias.

        Returns:
            ``{"w": Param([d_out, d_in]), "b": Param([d_out])}``, both uniform on plus or minus 1 / sqrt(d_in); no
            "b" when ``bias=False``.
        """
        out = {"w": Param((self.d_out, self.d_in), fan_in_uniform(self.d_in))}
        if self.bias:
            out["b"] = Param((self.d_out,), fan_in_uniform(self.d_in))
        return out

    def forward(self, p, x):
        """Compute x W^T + b.

        Args:
            p: parameter tree ``{"w": [d_out, d_in], "b": [d_out]}`` (no "b" when ``bias=False``).
            x: tensor [..., d_in].
        Returns:
            Tensor [..., d_out].
        """
        if self.bias:
            return ops.linear(x, p["w"], p["b"])
        return ops.linear(x, p["w"])


@layer
class Embedding(Layer):
    """Row ``i`` of a [count, dim] table for each id ``i``; ids of any shape. Drawn N(0, 1).

    Args:
        count: number of rows in the table (the vocabulary size).
        dim: size of each row.
        std: standard deviation of the normal draw of the table (default 1.0).
        dtype: dtype of the table (default "f32").
        The call is ``emb(p, ids)``: p is ``{"w": [count, dim]}`` from ``init`` and ids is an int64
        tensor of any shape with values in [0, count). ``emb.attend(p, x)`` takes x [..., dim].
    Returns:
        ``emb(p, ids)`` returns [*ids.shape, dim], the rows of the table. ``emb.attend(p, x)`` returns the
        logits [..., count] against the table (a tied output head). ``init(seed)`` returns
        ``{"w": tensor [count, dim]}``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, nn

        emb = nn.Embedding(10, 4, dtype="f64")
        p = emb.init(seed=0)
        assert p["w"].shape == (10, 4)
        ids = torch.tensor([[1, 4, 4], [9, 0, 1]])

        y = emb(p, ids)
        assert y.shape == (2, 3, 4)
        assert torch.allclose(y, F.embedding(ids, p["w"]))

        @truestar.native
        def f(p: emb.spec, ids: Tensor["B", "T", "i64"]):
            return emb(p, ids)

        z = f(p, ids)
        assert z.shape == (2, 3, 4)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    count: int
    dim: int
    std: float = 1.0
    dtype: str = "f32"

    def params(self):
        """The embedding table.

        Returns:
            ``{"w": Param([count, dim], normal(std))}``.
        """
        return {"w": Param((self.count, self.dim), normal(self.std))}

    def forward(self, p, ids):
        """Look up the table row of every id.

        Args:
            p: parameter tree ``{"w": [count, dim]}``.
            ids: int64 tensor of any shape with values in [0, count).
        Returns:
            Tensor [*ids.shape, dim].
        """
        n = 1
        for d in ids.shape:
            n = n * d
        rows = ops.index_select(p["w"], 0, ops.reshape(ids, [n]))
        return ops.reshape(rows, list(ids.shape) + [self.dim])

    def attend(self, p, x):
        """Logits against the table (a tied output head): x [..., dim] -> [..., count].

        Args:
            p: parameter tree ``{"w": [count, dim]}`` of the embedding.
            x: tensor [..., dim].
        Returns:
            Logits, a tensor [..., count], the product of ``x`` with the table.
        """
        return ops.linear(x, p["w"])


# ----------------------------------------------------------------------------- convolution and pooling


@layer
class Conv2d(Layer):
    """2D convolution over [N, C, H, W]; weight [c_out, c_in / groups, k, k]. dilation spaces the
    kernel taps (torch.nn.Conv2d's dilation; last field, so positional calls are unchanged).

    Args:
        c_in: input channels C.
        c_out: output channels.
        kernel: side k of the square kernel.
        stride: step of the kernel over H and W (default 1).
        padding: zeros added on each side of H and W (default 0).
        groups: channel groups (default 1); ``groups == c_in`` is a depthwise convolution.
        bias: add a bias per output channel (default True); False leaves "b" out of the tree.
        dtype: dtype of the parameters (default "f32").
        dilation: spacing of the kernel taps (default 1).
        The call is ``conv(p, x)``: p is ``{"w": [c_out, c_in / groups, k, k], "b": [c_out]}`` from
        ``init`` and x is [N, c_in, H, W].
    Returns:
        ``conv(p, x)`` returns [N, c_out, H_out, W_out] with
        H_out = (H + 2 padding - dilation (k - 1) - 1) // stride + 1, and W_out alike. ``init(seed)`` returns
        ``{"w": tensor [c_out, c_in / groups, k, k], "b": tensor [c_out]}``, both uniform on
        +-1/sqrt(c_in / groups * k * k).
    Raises:
        ValueError: when c_in or c_out is not a multiple of groups (at construction).
        truestar.frontend.FrontendShapeError: at decoration of a native function whose x has the wrong
            channel count.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, nn

        conv = nn.Conv2d(2, 4, 3, padding=1, dtype="f64")
        p = conv.init(seed=0)
        assert p["w"].shape == (4, 2, 3, 3) and p["b"].shape == (4,)
        x = torch.randn(1, 2, 5, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = conv(p, x)
        assert y.shape == (1, 4, 5, 5)
        assert torch.allclose(y, F.conv2d(x, p["w"], p["b"], padding=1))

        @truestar.native
        def f(p: conv.spec, x: Tensor["B", 2, 5, 5, "f64"]):
            return conv(p, x)

        z = f(p, x)
        assert z.shape == (1, 4, 5, 5)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    c_in: int
    c_out: int
    kernel: int
    stride: int = 1
    padding: int = 0
    groups: int = 1
    bias: bool = True
    dtype: str = "f32"
    dilation: int = 1

    def __post_init__(self):
        if self.c_in % self.groups or self.c_out % self.groups:
            raise ValueError(f"c_in {self.c_in} and c_out {self.c_out} must both be multiples of groups {self.groups}")

    def params(self):
        """The convolution weight and optional bias.

        Returns:
            ``{"w": Param([c_out, c_in / groups, k, k]), "b": Param([c_out])}``, both uniform on plus or minus
            1 / sqrt(c_in / groups * k * k); no "b" when ``bias=False``.
        """
        fan = self.c_in // self.groups * self.kernel * self.kernel
        out = {"w": Param((self.c_out, self.c_in // self.groups, self.kernel, self.kernel), fan_in_uniform(fan))}
        if self.bias:
            out["b"] = Param((self.c_out,), fan_in_uniform(fan))
        return out

    def forward(self, p, x):
        """Convolve x over H and W with the weight ``p["w"]``.

        Args:
            p: parameter tree ``{"w": [c_out, c_in / groups, k, k], "b": [c_out]}`` (no "b" when ``bias=False``).
            x: tensor [N, c_in, H, W].
        Returns:
            Tensor [N, c_out, H_out, W_out], sizes as in the class summary.
        """
        b = p["b"] if self.bias else None
        return ops.conv2d(x, p["w"], b, stride=self.stride, padding=self.padding, dilation=self.dilation,
                          groups=self.groups)


@layer
class MaxPool2d(Layer):
    """Max over ``kernel`` by ``kernel`` windows, moved by ``stride`` (default: ``kernel``), with ``padding``
    added on each side.

    Args:
        kernel: side of the square window.
        stride: step of the window (default None, which means ``kernel``: non overlapping windows).
        padding: padding added on each side of H and W (default 0).
        The call is ``pool(x)`` with x [N, C, H, W]; the layer has no parameters, so it takes no tree.
    Returns:
        ``pool(x)`` returns [N, C, H_out, W_out] with H_out = (H + 2 padding - kernel) // stride + 1, and
        W_out alike. ``init(seed)`` returns the empty dict ``{}``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, nn

        pool = nn.MaxPool2d(2)
        assert pool.init(seed=0) == {}
        x = torch.randn(1, 3, 4, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = pool(x)
        assert y.shape == (1, 3, 2, 2)
        assert torch.allclose(y, F.max_pool2d(x, 2))

        @truestar.native
        def f(x: Tensor["B", 3, 4, 4, "f64"]):
            return pool(x)

        z = f(x)
        assert z.shape == (1, 3, 2, 2)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    kernel: int
    stride: Optional[int] = None
    padding: int = 0

    def forward(self, x):
        """Take the maximum of x over ``kernel`` by ``kernel`` windows.

        Args:
            x: tensor [N, C, H, W].
        Returns:
            Tensor [N, C, H_out, W_out], sizes as in the class summary.
        """
        return ops.max_pool2d(x, self.kernel, self.kernel if self.stride is None else self.stride, self.padding)


@layer
class AvgPool2d(Layer):
    """Mean over non overlapping ``kernel`` windows; H and W must be multiples of ``kernel``.

    Args:
        kernel: side of the square window (also the stride).
        The call is ``pool(x)`` with x [N, C, H, W]; the layer has no parameters, so it takes no tree.
    Returns:
        ``pool(x)`` returns [N, C, H // kernel, W // kernel], the mean of each window. ``init(seed)`` returns ``{}``.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        pool = nn.AvgPool2d(2)
        assert pool.init(seed=0) == {}
        x = torch.randn(1, 3, 4, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = pool(x)
        assert y.shape == (1, 3, 2, 3)
        assert torch.allclose(y, F.avg_pool2d(x, 2))
    """

    kernel: int

    def forward(self, x):
        """Average x over non overlapping ``kernel`` by ``kernel`` windows.

        Args:
            x: tensor [N, C, H, W] with H and W multiples of ``kernel``.
        Returns:
            Tensor [N, C, H // kernel, W // kernel].
        """
        return ops.avg_pool2d(x, self.kernel)


@layer
class GlobalAvgPool(Layer):
    """[N, C, H, W] -> [N, C]: the mean over each channel's plane.

    Args:
        none: this layer has no settings; it is built as ``GlobalAvgPool()``.
    """

    def forward(self, x):
        """Average every channel's plane to one number.

        Args:
            x: tensor [N, C, H, W].
        Returns:
            Tensor [N, C].
        """
        return ops.mean(x, dim=(2, 3))


@layer
class Flatten(Layer):
    """Merge every dim from ``start`` on: [N, C, H, W] -> [N, C * H * W].

    Args:
        start: the first dim that is merged (default 1, so the batch dim is kept).
        The call is ``flat(x)`` with x a tensor with more than ``start`` dims; the layer has no parameters,
        so it takes no tree.
    Returns:
        ``flat(x)`` returns x reshaped to ``x.shape[:start] + (product of x.shape[start:],)``.
        ``init(seed)`` returns ``{}``.
    Example:
        import torch
        from truestar import nn

        x = torch.randn(2, 3, 4, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        flat = nn.Flatten()
        assert flat.init(seed=0) == {}

        y = flat(x)
        assert y.shape == (2, 60)
        assert torch.equal(y, torch.flatten(x, 1))
        assert nn.Flatten(start=2)(x).shape == (2, 3, 20)
    """

    start: int = 1

    def forward(self, x):
        """Merge every dim of x from ``start`` on into one.

        Args:
            x: tensor with more than ``start`` dims.
        Returns:
            Tensor of shape ``x.shape[:start] + [prod(x.shape[start:])]``.
        """
        n = 1
        for d in x.shape[self.start:]:
            n = n * d
        return ops.reshape(x, list(x.shape[:self.start]) + [n])


# ----------------------------------------------------------------------------- normalization


@layer
class LayerNorm(Layer):
    """(x - mean) / sqrt(var + eps) * w + b over the last dim (biased variance, as torch).

    Args:
        dim: size of the last dim, the one normalized.
        eps: added to the variance before the square root (default 1e-5).
        dtype: dtype of the parameters (default "f32").
        The call is ``norm(p, x)``: p is ``{"w": [dim], "b": [dim]}`` from ``init`` and x is [..., dim].
    Returns:
        ``norm(p, x)`` returns a tensor of the shape of x. ``init(seed)`` returns ``{"w": ones [dim],
        "b": zeros [dim]}``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, nn

        norm = nn.LayerNorm(6, dtype="f64")
        p = norm.init(seed=0)
        assert torch.equal(p["w"], torch.ones(6, dtype=torch.float64)) and p["b"].shape == (6,)
        x = torch.randn(2, 3, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = norm(p, x)
        assert y.shape == (2, 3, 6)
        assert torch.allclose(y, F.layer_norm(x, [6], p["w"], p["b"], 1e-5))

        @truestar.native
        def f(p: norm.spec, x: Tensor["B", "T", 6, "f64"]):
            return norm(p, x)

        z = f(p, x)
        assert z.shape == (2, 3, 6)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    dim: int
    eps: float = 1e-5
    dtype: str = "f32"

    def params(self):
        """The scale and shift over the last dim.

        Returns:
            ``{"w": Param([dim], ones), "b": Param([dim], zeros)}``.
        """
        return {"w": Param((self.dim,), ones), "b": Param((self.dim,), zeros)}

    def forward(self, p, x):
        """Normalize x over its last dim, then scale and shift.

        Args:
            p: parameter tree ``{"w": [dim], "b": [dim]}``.
            x: tensor [..., dim].
        Returns:
            Tensor of the shape of x.
        """
        return ops.layer_norm(x, [self.dim], p["w"], p["b"], self.eps)


@layer
class RMSNorm(Layer):
    """x / sqrt(mean(x^2) + eps) * w over the last dim.

    Args:
        dim: size of the last dim, the one normalized.
        eps: added to the mean square before the square root (default 1e-6).
        dtype: dtype of the weight (default "f32").
        The call is ``norm(p, x)``: p is ``{"w": [dim]}`` from ``init`` and x is [..., dim].
    Returns:
        ``norm(p, x)`` returns a tensor of the shape of x. ``init(seed)`` returns ``{"w": ones [dim]}``
        (no bias).
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        norm = nn.RMSNorm(6, dtype="f64")
        p = norm.init(seed=0)
        assert list(p) == ["w"] and p["w"].shape == (6,)
        x = torch.randn(2, 3, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = norm(p, x)
        want = x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6) * p["w"]
        assert y.shape == (2, 3, 6)
        assert torch.allclose(y, want)

        @truestar.native
        def f(p: norm.spec, x: Tensor["B", "T", 6, "f64"]):
            return norm(p, x)

        z = f(p, x)
        assert z.shape == (2, 3, 6)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    dim: int
    eps: float = 1e-6
    dtype: str = "f32"

    def params(self):
        """The scale over the last dim.

        Returns:
            ``{"w": Param([dim], ones)}``.
        """
        return {"w": Param((self.dim,), ones)}

    def forward(self, p, x):
        """Scale x over its last dim by the reciprocal of its root mean square, then by the weight.

        Args:
            p: parameter tree ``{"w": [dim]}``.
            x: tensor [..., dim].
        Returns:
            Tensor of the shape of x.
        """
        r = ops.rsqrt(ops.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * r * p["w"]


@layer
class BatchNorm(Layer):
    """Batch norm over dim 1 ([N, C] or [N, C, H, W]), with the running statistics held as explicit state.

    ``y, s = bn(p, s, x, training=True)`` normalizes with the batch statistics and returns the updated
    running mean and (unbiased) variance; ``training=False`` uses ``s`` and returns it unchanged.

    Args:
        channels: size of dim 1, the number of features C.
        momentum: weight of the batch statistics in the running ones (default 0.1).
        eps: added to the variance before the square root (default 1e-5).
        dtype: dtype of the parameters and the state (default "f32").
        The call is ``bn(p, s, x, training=False)``: p is ``{"w": [C], "b": [C]}`` from ``init`` (ones and
        zeros), s is ``{"mean": [C], "var": [C]}`` from ``init_state`` (zeros and ones), x is [N, C] or
        [N, C, H, W]. ``training`` is a compile time value inside a native function.
    Returns:
        ``(y, s)``: y has the shape of x; s is the new state when training, else the state passed in.
        ``bn.state_spec`` is the annotation of s for a native function.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        bn = nn.BatchNorm(3, dtype="f64")
        p, s = bn.init(seed=0), bn.init_state()
        assert p["w"].tolist() == [1.0] * 3 and s["var"].tolist() == [1.0] * 3
        x = torch.randn(16, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 2 + 1

        mean, var = s["mean"].clone(), s["var"].clone()
        want = F.batch_norm(x, mean, var, p["w"], p["b"], training=True, momentum=0.1, eps=1e-5)
        y, s2 = bn(p, s, x, training=True)
        assert torch.allclose(y, want, atol=1e-10)
        assert torch.allclose(s2["mean"], mean, atol=1e-10) and torch.allclose(s2["var"], var, atol=1e-10)

        z, s3 = bn(p, s2, x)                      # evaluation: the running statistics, no update
        assert torch.equal(s3["mean"], s2["mean"]) and z.shape == x.shape
    """

    channels: int
    momentum: float = 0.1
    eps: float = 1e-5
    dtype: str = "f32"
    uses_training = True

    def params(self):
        """The scale and shift per channel.

        Returns:
            ``{"w": Param([channels], ones), "b": Param([channels], zeros)}``.
        """
        return {"w": Param((self.channels,), ones), "b": Param((self.channels,), zeros)}

    def state(self):
        """The running statistics carried between calls.

        Returns:
            ``{"mean": Param([channels], zeros), "var": Param([channels], ones)}``.
        """
        return {"mean": Param((self.channels,), zeros), "var": Param((self.channels,), ones)}

    def forward(self, p, s, x, training=False):
        """Normalize x per channel with batch statistics (training) or the running statistics (evaluation).

        Args:
            p: parameter tree ``{"w": [channels], "b": [channels]}``.
            s: state tree ``{"mean": [channels], "var": [channels]}``, the running statistics.
            x: tensor [N, channels] or [N, channels, H, W].
            training: when True normalize with the batch mean and variance and update the running statistics with
                ``momentum``; when False use ``s`` (default False). A compile time value inside a native function.
        Returns:
            The pair ``(y, new_s)``: y has the shape of x; new_s holds the updated running mean and unbiased
            variance when training, and is ``s`` unchanged otherwise. Nothing is modified in place.
        """
        if training:
            y, m, v = ops.batch_norm(x, p["w"], p["b"], s["mean"], s["var"], training=True,
                                     momentum=self.momentum, eps=self.eps)
            return y, {"mean": m, "var": v}
        y = ops.batch_norm(x, p["w"], p["b"], s["mean"], s["var"], training=False, eps=self.eps)
        return y, s


# ----------------------------------------------------------------------------- activations and dropout


@inline
def _act(kind, x):
    if kind == "relu":
        return ops.relu(x)
    if kind == "gelu":
        return ops.gelu(x)
    if kind == "gelu_tanh":
        return ops.gelu(x, approximate="tanh")
    if kind == "silu":
        return ops.silu(x)
    if kind == "tanh":
        return ops.tanh(x)
    if kind == "sigmoid":
        return ops.sigmoid(x)
    return x


@layer
class Activation(Layer):
    """An elementwise activation by name: relu, gelu, gelu_tanh, silu, tanh, sigmoid, none.

    Args:
        kind: the activation, one of "relu" (default), "gelu", "gelu_tanh" (the tanh approximation of gelu),
            "silu", "tanh", "sigmoid" or "none" (the identity).
        The call is ``act(x)`` with x a tensor of any shape; the layer has no parameters, so it takes no tree.
        ``nn.ReLU()``, ``nn.GELU()``, ``nn.SiLU()`` and ``nn.Tanh()`` return the matching Activation.
    Returns:
        ``act(x)`` returns the activation of x elementwise, with the shape of x. ``init(seed)`` returns ``{}``.
    Raises:
        ValueError: at construction, when ``kind`` is not one of the names above.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        x = torch.randn(3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        want = {"relu": torch.relu(x), "gelu": F.gelu(x), "gelu_tanh": F.gelu(x, approximate="tanh"),
                "silu": F.silu(x), "tanh": torch.tanh(x), "sigmoid": torch.sigmoid(x), "none": x}
        for kind, y in want.items():
            assert torch.allclose(nn.Activation(kind)(x), y), kind

        try:
            nn.Activation("swish")
        except ValueError as e:
            assert "unknown activation" in str(e)
        else:
            raise AssertionError("an unknown activation name must be refused")
    """

    kind: str = "relu"

    def __post_init__(self):
        _check_act(self.kind)

    def forward(self, x):
        """Apply the activation named by ``kind`` to every element.

        Args:
            x: tensor of any shape.
        Returns:
            Tensor of the shape of x.
        """
        return _act(self.kind, x)


def ReLU():
    """An :class:`Activation` layer applying relu.

    Args:
        None: ``ReLU()`` takes no arguments. The layer it returns is called ``act(x)`` with x a tensor
        of any shape; it has no parameters, so it takes no tree.
    Returns:
        ``Activation("relu")``, a layer equal to every other ``ReLU()``. ``act(x)`` returns max(x, 0)
        elementwise, the shape of x. ``act.init(seed)`` returns the empty dict ``{}``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        act = nn.ReLU()
        assert act == nn.Activation("relu") and act.init(seed=0) == {}
        x = torch.randn(3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = act(x)
        assert y.shape == (3, 5)
        assert torch.allclose(y, torch.relu(x))

        @truestar.native
        def f(x: Tensor["B", 5, "f64"]):
            return act(x)

        z = f(x)
        assert z.shape == (3, 5)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """
    return Activation("relu")


def GELU(approximate: str = "none"):
    """An :class:`Activation` layer applying gelu; any ``approximate`` other than "none" selects the tanh
    approximation.

    Args:
        approximate: "none" (default) for the exact erf form, as torch.nn.GELU; any other value (torch
            uses "tanh") for the tanh approximation.
        The layer it returns is called ``act(x)`` with x a tensor of any shape; it has no parameters,
        so it takes no tree.
    Returns:
        ``Activation("gelu")``, or ``Activation("gelu_tanh")`` for the approximation. ``act(x)`` returns
        gelu(x) elementwise, the shape of x. ``act.init(seed)`` returns the empty dict ``{}``.
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, nn

        act = nn.GELU()
        assert act == nn.Activation("gelu") and nn.GELU("tanh") == nn.Activation("gelu_tanh")
        assert act.init(seed=0) == {}
        x = torch.randn(3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = act(x)
        assert y.shape == (3, 5)
        assert torch.allclose(y, F.gelu(x))

        @truestar.native
        def f(x: Tensor["B", 5, "f64"]):
            return act(x)

        z = f(x)
        assert z.shape == (3, 5)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """
    return Activation("gelu" if approximate == "none" else "gelu_tanh")


def SiLU():
    """An :class:`Activation` layer applying silu (x times sigmoid(x)).

    Args:
        None: ``SiLU()`` takes no arguments. The layer it returns is called ``act(x)`` with x a tensor
        of any shape; it has no parameters, so it takes no tree.
    Returns:
        ``Activation("silu")``, a layer equal to every other ``SiLU()``. ``act(x)`` returns
        x * sigmoid(x) elementwise, the shape of x. ``act.init(seed)`` returns the empty dict ``{}``.
    Example:
        import torch
        from truestar import nn

        act = nn.SiLU()
        assert act == nn.Activation("silu") and act.init(seed=0) == {}
        x = torch.randn(3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = act(x)
        assert y.shape == (3, 5)
        assert torch.allclose(y, torch.nn.functional.silu(x))
    """
    return Activation("silu")


def Tanh():
    """An :class:`Activation` layer applying tanh.

    Args:
        None: ``Tanh()`` takes no arguments. The layer it returns is called ``act(x)`` with x a tensor
        of any shape; it has no parameters, so it takes no tree.
    Returns:
        ``Activation("tanh")``, a layer equal to every other ``Tanh()``. ``act(x)`` returns
        tanh(x) elementwise, the shape of x. ``act.init(seed)`` returns the empty dict ``{}``.
    Example:
        import torch
        from truestar import nn

        act = nn.Tanh()
        assert act == nn.Activation("tanh") and act.init(seed=0) == {}
        x = torch.randn(3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = act(x)
        assert y.shape == (3, 5)
        assert torch.allclose(y, torch.tanh(x))
    """
    return Activation("tanh")


@layer
class Dropout(Layer):
    """Inverted dropout with a keyed mask. Inside a native function the key comes from the
    function's seed, its call number and this call site, so a step replays bit for bit on every
    backend; eagerly pass ``key=``. ``training=False`` (the default) is the identity and emits
    nothing.

    Args:
        p: probability of zeroing each element, in [0, 1) (default 0.1). Kept elements are scaled by
            1 / (1 - p).
        The call is ``drop(x, training=False, key=None)`` with x a tensor of any shape; the layer has no
        parameters, so it takes no tree. ``training`` is a compile time value inside a native function.
        ``key`` is an int, needed eagerly when training and ignored inside a native function.
    Returns:
        ``drop(x, ...)`` returns a tensor of the shape of x: x itself when not training (or p is 0), else
        x with each element zeroed with probability p and the rest scaled by 1 / (1 - p). ``init(seed)``
        returns the empty dict ``{}``.
    Raises:
        ValueError: when p is outside [0, 1) (at construction).
        TypeError: when called eagerly with ``training=True`` and no ``key=``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        drop = nn.Dropout(0.5)
        assert drop.init(seed=0) == {}
        x = torch.ones(4, 8, dtype=torch.float64)

        assert torch.equal(drop(x), x)
        e = drop(x, training=True, key=3)
        assert e.shape == (4, 8) and torch.equal(e, drop(x, training=True, key=3))
        assert set(e.unique().tolist()) <= {0.0, 2.0}

        @truestar.native(seed=0)
        def f(x: Tensor["B", 8, "f64"], training: bool = False):
            return drop(x, training=training)

        assert torch.allclose(f(x).double(), drop(x).double(), atol=1e-5)
        y = f(x, training=True)
        assert y.shape == (4, 8) and set(y.unique().tolist()) <= {0.0, 2.0}
    """

    p: float = 0.1
    uses_training = True

    def __post_init__(self):
        if not 0.0 <= self.p < 1.0:
            raise ValueError(f"dropout probability must be in [0, 1), got {self.p}")

    def forward(self, x, training=False, key=None):
        """Zero each element with probability ``p`` and scale the rest by 1 / (1 - p), only when training.

        Args:
            x: tensor of any shape.
            training: apply dropout when True (default False, the identity).
            key: int that keys the mask; needed eagerly when training, ignored inside a native function.
        Returns:
            Tensor of the shape of x: x itself when not training or when ``p`` is 0.
        """
        if not training or self.p == 0.0:
            return x
        return ops.dropout(x, self.p, True, key=key)


# ----------------------------------------------------------------------------- containers


@dataclass(frozen=True, init=False)
class Sequential(Layer):
    """Layers applied in order. The parameter tree has one entry per layer with parameters, keyed
    by position (``"0"``, ``"2"``); with a stateful layer inside, ``seq(p, x, training=..., state=s)``
    returns ``(y, new_s)``.

    Args:
        *layers: the layers, applied in order; a single list or tuple of layers is accepted too.
        The call is ``seq(p, x, training=False, state=None)``: p is the tree from ``init``, one entry
        per layer with parameters keyed by its position, holding that layer's own tree; x is what the
        first layer takes. ``training`` is passed to every layer that takes it; ``state`` is the state
        tree (``init_state()``) when a layer has state.
    Returns:
        ``seq(p, x)`` returns the last layer's output, or ``(y, new_state)`` when a layer inside has
        state. ``init(seed)`` returns ``{"<position>": that layer's tree}`` for the layers with
        parameters only (``Sequential(Linear(4, 8), ReLU(), Linear(8, 2))`` gives keys "0" and "2").
    Raises:
        TypeError: when an item is not a truestar.nn layer (at construction).
        truestar.frontend.FrontendShapeError: at decoration of a native function when one layer's output
            does not fit the next layer's input.
        truestar.frontend.InputError: when a native function is called with a tree missing a key.
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        net = nn.Sequential(nn.Linear(4, 8, dtype="f64"), nn.ReLU(), nn.Linear(8, 2, dtype="f64"))
        p = net.init(seed=0)
        assert list(p) == ["0", "2"] and p["0"]["w"].shape == (8, 4) and p["2"]["w"].shape == (2, 8)
        x = torch.randn(3, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = net(p, x)
        want = torch.relu(x @ p["0"]["w"].T + p["0"]["b"]) @ p["2"]["w"].T + p["2"]["b"]
        assert y.shape == (3, 2)
        assert torch.allclose(y, want)

        @truestar.native
        def f(p: net.spec, x: Tensor["B", 4, "f64"]):
            return net(p, x)

        z = f(p, x)
        assert z.shape == (3, 2)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    layers: Tuple[Layer, ...]

    def __init__(self, *layers: Layer):
        if len(layers) == 1 and isinstance(layers[0], (list, tuple)):
            layers = tuple(layers[0])
        for i, l in enumerate(layers):
            if not isinstance(l, Layer):
                raise TypeError(f"Sequential item {i} is {type(l).__name__}, not a truestar.nn layer")
        object.__setattr__(self, "layers", tuple(layers))

    @property
    def dtype(self):
        """The dtype name of the first layer ("f32" when there are no layers)."""
        return self.layers[0].dtype if self.layers else "f32"

    @property
    def uses_training(self):
        """True when any layer takes the ``training`` argument."""
        return any(l.uses_training for l in self.layers)

    @property
    def state_keys(self):
        """The positions, as strings, of the layers that have state."""
        return tuple(str(i) for i, l in enumerate(self.layers) if l.has_state)

    def children(self):
        """The layers keyed by their position.

        Returns:
            ``{"0": layer0, "1": layer1, ...}``.
        """
        return {str(i): l for i, l in enumerate(self.layers)}

    def forward(self, p, x, training=False, state=None):
        """Apply the layers in order, passing each its own parameters, state and ``training`` as it needs them.

        Args:
            p: parameter tree keyed by the position of each layer that has parameters.
            x: input of the first layer.
            training: passed to every layer that takes it (default False).
            state: state tree keyed by position (``init_state()``); needed when a layer has state.
        Returns:
            The output of the last layer, or the pair ``(y, new_state)`` when a layer has state.
        """
        new = ()
        for i, item in enumerate(self.layers):
            k = str(i)
            if item.has_state:
                x, s = item(p[k], state[k], x, training=training)
                new = new + (s,)
            elif item.has_params:
                if item.uses_training:
                    x = item(p[k], x, training=training)
                else:
                    x = item(p[k], x)
            elif item.uses_training:
                x = item(x, training=training)
            else:
                x = item(x)
        if self.has_state:
            return x, dict(zip(self.state_keys, new))
        return x


@layer
class MLP(Layer):
    """d -> hidden -> d_out (default d) with an activation between and optional dropout after it.

    Args:
        dim: size of the last dim of the input.
        hidden: width of the middle layer.
        d_out: size of the last dim of the output (default None, which means ``dim``).
        act: the activation between the two Linear layers, a name of :class:`Activation` (default "gelu").
        dropout: probability of dropout after the activation, applied only when ``training=True`` (default 0.0).
        bias: biases on both Linear layers (default True).
        dtype: dtype of the parameters (default "f32").
        The call is ``mlp(p, x, training=False)``: p is ``{"fc1": {"w": [hidden, dim], "b": [hidden]},
        "fc2": {"w": [d_out, hidden], "b": [d_out]}}`` from ``init``; x is [..., dim].
    Returns:
        ``mlp(p, x)`` returns [..., d_out] equal to ``fc2(act(fc1(x)))``.
    Raises:
        ValueError: at construction, when ``act`` is not an activation name.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        mlp = nn.MLP(4, 8, dtype="f64")
        p = mlp.init(seed=0)
        assert p["fc1"]["w"].shape == (8, 4) and p["fc2"]["w"].shape == (4, 8)
        x = torch.randn(5, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = mlp(p, x)
        h = F.gelu(F.linear(x, p["fc1"]["w"], p["fc1"]["b"]))
        assert torch.allclose(y, F.linear(h, p["fc2"]["w"], p["fc2"]["b"]))

        small = nn.MLP(4, 8, d_out=2, dtype="f64")
        assert small(small.init(seed=0), x).shape == (5, 2)
    """

    dim: int
    hidden: int
    d_out: Optional[int] = None
    act: str = "gelu"
    dropout: float = 0.0
    bias: bool = True
    dtype: str = "f32"
    uses_training = True

    def __post_init__(self):
        _check_act(self.act)

    def children(self):
        """The two linear layers of the block.

        Returns:
            ``{"fc1": Linear(dim, hidden), "fc2": Linear(hidden, d_out)}`` with ``d_out`` defaulting to ``dim``.
        """
        return {"fc1": Linear(self.dim, self.hidden, self.bias, self.dtype),
                "fc2": Linear(self.hidden, self.dim if self.d_out is None else self.d_out, self.bias, self.dtype)}

    def forward(self, p, x, training=False):
        """Apply fc1, the activation, dropout when training, then fc2.

        Args:
            p: parameter tree ``{"fc1": ..., "fc2": ...}``.
            x: tensor [..., dim].
            training: apply dropout after the activation when True and ``dropout`` is above 0 (default False).
        Returns:
            Tensor [..., d_out].
        """
        h = _act(self.act, self.fc1(p["fc1"], x))
        if training and self.dropout > 0.0:
            h = ops.dropout(h, self.dropout, True)
        return self.fc2(p["fc2"], h)


# ----------------------------------------------------------------------------- attention


@layer
class MultiHeadAttention(Layer):
    """Self attention over x [B, T, dim] with ``heads`` query heads and ``kv_heads`` key and value
    heads (fewer is grouped query attention; 1 is multi query).

    ``mask``: bool [B, S], True where a key may be attended (padding mask). ``causal``: position i
    attends to positions <= i. ``cache``: ``{"k": [B, kv_heads, S, head_dim], "v": ...}`` with
    ``pos`` int64 [T], the absolute positions of the T new tokens: the new keys and values are
    written at ``pos`` and every query attends to cache slots <= its position, so unwritten slots
    never take part. With a cache the call returns ``(y, new_cache)``. One compiled program serves
    every batch size, length, position and cache capacity.

    Args:
        dim: model width, the last dim of x; a multiple of heads.
        heads: number of query heads; head_dim = dim // heads.
        kv_heads: number of key and value heads (default None, which means ``heads``); heads must be a
            multiple of it.
        causal: mask out keys after each query position (default False).
        bias: biases on the four projections (default True).
        dtype: dtype of the parameters (default "f32").
        The call is ``att(p, x, mask=None)`` or ``att(p, x, mask=None, cache=c, pos=pos)``: p is
        ``{"q", "k", "v", "o"}``, each a Linear tree ``{"w", "b"}`` with q and o weights [dim, dim] and
        k and v weights [kv_heads * head_dim, dim]; x is [B, T, dim]; mask is bool [B, S]; c is
        ``att.init_cache(B, capacity)``; pos is int64 [T].
    Returns:
        ``att(p, x)`` returns y [B, T, dim]; with a cache, ``(y, new_cache)`` with the cache's shapes.
        ``init(seed)`` returns ``{"q": {"w": [dim, dim], "b": [dim]}, "k": {"w": [kv, dim], "b": [kv]},
        "v": {"w": [kv, dim], "b": [kv]}, "o": {"w": [dim, dim], "b": [dim]}}`` with kv = kv_heads * head_dim.
    Raises:
        ValueError: when dim is not a multiple of heads, or heads not a multiple of kv_heads (at construction).
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        att = nn.MultiHeadAttention(8, 2, kv_heads=1, causal=True, dtype="f64")
        p = att.init(seed=0)
        assert p["q"]["w"].shape == (8, 8) and p["k"]["w"].shape == (4, 8)
        x = torch.randn(2, 5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = att(p, x)
        assert y.shape == (2, 5, 8)
        # causal: the first position sees only itself, so later tokens do not change it
        assert torch.allclose(att(p, x[:, :1])[:, 0], y[:, 0])

        @truestar.native
        def f(p: att.spec, x: Tensor["B", "T", 8, "f64"]):
            return att(p, x)

        z = f(p, x)
        assert z.shape == (2, 5, 8)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    dim: int
    heads: int
    kv_heads: Optional[int] = None
    causal: bool = False
    bias: bool = True
    dtype: str = "f32"

    def __post_init__(self):
        if self.dim % self.heads:
            raise ValueError(f"dim {self.dim} is not a multiple of heads {self.heads}")
        if self.heads % self.n_kv:
            raise ValueError(f"heads {self.heads} is not a multiple of kv_heads {self.n_kv}")

    @property
    def n_kv(self) -> int:
        """Number of key and value heads: ``kv_heads``, or ``heads`` when ``kv_heads`` is None."""
        return self.heads if self.kv_heads is None else self.kv_heads

    @property
    def head_dim(self) -> int:
        """Width of one head, ``dim // heads``."""
        return self.dim // self.heads

    def children(self):
        """The four projections.

        Returns:
            ``{"q": Linear(dim, dim), "k": Linear(dim, n_kv * head_dim), "v": Linear(dim, n_kv * head_dim),
            "o": Linear(dim, dim)}``.
        """
        kv = self.n_kv * self.head_dim
        return {"q": Linear(self.dim, self.dim, self.bias, self.dtype), "k": Linear(self.dim, kv, self.bias, self.dtype),
                "v": Linear(self.dim, kv, self.bias, self.dtype), "o": Linear(self.dim, self.dim, self.bias, self.dtype)}

    def init_cache(self, batch: int, capacity: int):
        """An empty cache for ``batch`` sequences of up to ``capacity`` tokens.

        Args:
            batch: number of sequences (int).
            capacity: most tokens a sequence can hold (int).
        Returns:
            A dict ``{"k": ..., "v": ...}`` of zero tensors [batch, n_kv, capacity, head_dim] in the layer's dtype.
        """
        import torch

        from .core import _dtype
        shape = (batch, self.n_kv, capacity, self.head_dim)
        return {"k": torch.zeros(shape, dtype=_dtype(self.dtype)), "v": torch.zeros(shape, dtype=_dtype(self.dtype))}

    def cache_spec(self, batch="B", capacity="S"):
        """The annotation of the key and value cache, for a native function's signature.

        Args:
            batch: batch dim, a name or an int (default "B").
            capacity: number of cache slots, a name or an int (default "S").
        Returns:
            ``{"k": t, "v": t}`` with t = Tensor[batch, n_kv, capacity, head_dim, dtype].
        """
        from ..frontend.types import Tensor
        t = Tensor[batch, self.n_kv, capacity, self.head_dim, self.dtype]
        return {"k": t, "v": t}

    def forward(self, p, x, mask=None, cache=None, pos=None):
        """Attend over x, optionally reading and writing a key and value cache.

        Args:
            p: parameter tree ``{"q": ..., "k": ..., "v": ..., "o": ...}``.
            x: tensor [B, T, dim].
            mask: optional bool tensor [B, S], True where a key may be attended (default None).
            cache: optional ``{"k": [B, n_kv, S, head_dim], "v": ...}`` (default None).
            pos: int64 tensor [T] of the absolute positions of the new tokens; needed with a cache.
        Returns:
            y [B, T, dim], or the pair ``(y, new_cache)`` when a cache is given.
        """
        B = x.shape[0]
        T = x.shape[1]
        hd = self.head_dim
        q = ops.permute(ops.reshape(self.q(p["q"], x), [B, T, self.heads, hd]), [0, 2, 1, 3])
        k = ops.permute(ops.reshape(self.k(p["k"], x), [B, T, self.n_kv, hd]), [0, 2, 1, 3])
        v = ops.permute(ops.reshape(self.v(p["v"], x), [B, T, self.n_kv, hd]), [0, 2, 1, 3])
        keep = None
        if cache is None:
            S = T
            if self.causal:   # an explicit mask: differentiable for every (symbolic) length T
                rows = ops.reshape(ops.arange(T), [T, 1])
                cols = ops.reshape(ops.arange(T), [1, T])
                keep = cols <= rows
        else:
            k = ops.index_copy(cache["k"], 2, pos, k)
            v = ops.index_copy(cache["v"], 2, pos, v)
            S = cache["k"].shape[2]
            rows = ops.reshape(pos, [T, 1])
            cols = ops.reshape(ops.arange(S), [1, S])
            keep = cols <= rows
        if mask is not None:
            m = ops.reshape(mask, [B, 1, 1, S])
            if keep is None:
                keep = m
            else:
                keep = ops.where(keep, m, keep)
        a = ops.attention(q, k, v, mask=keep, enable_gqa=self.n_kv != self.heads)
        y = self.o(p["o"], ops.reshape(ops.permute(a, [0, 2, 1, 3]), [B, T, self.dim]))
        if cache is None:
            return y
        return y, {"k": k, "v": v}


@layer
class TransformerBlock(Layer):
    """Pre norm block: x + attn(norm1(x)), then x + mlp(norm2(x)), dropout on both residual
    branches when training. ``norm`` is "layer" or "rms".

    Args:
        dim: model width, the last dim of x; a multiple of heads.
        heads: number of query heads.
        hidden: width of the MLP (default None, which means 4 * dim).
        kv_heads: key and value heads of the attention (default None, which means ``heads``).
        causal: causal attention (default True).
        norm: "layer" for LayerNorm (default) or "rms" for RMSNorm.
        act: activation of the MLP: relu, gelu (default), gelu_tanh, silu, tanh, sigmoid or none.
        dropout: dropout probability on both residual branches when training (default 0.0).
        bias: biases in the attention and MLP projections (default True).
        dtype: dtype of the parameters (default "f32").
        The call is ``blk(p, x, mask=None, training=False, cache=None, pos=None)``: p is the tree from
        ``init``, x is [B, T, dim], mask, cache and pos are as for :class:`MultiHeadAttention`.
    Returns:
        ``blk(p, x)`` returns [B, T, dim]; with a cache, ``(y, new_cache)``. ``init(seed)`` returns
        ``{"n1": norm tree, "attn": MultiHeadAttention tree, "n2": norm tree, "mlp": {"fc1": {"w": [hidden,
        dim], "b": [hidden]}, "fc2": {"w": [dim, hidden], "b": [dim]}}}``; a norm tree is ``{"w": [dim],
        "b": [dim]}`` for "layer" and ``{"w": [dim]}`` for "rms".
    Raises:
        ValueError: when norm is not "layer" or "rms", or act is unknown (at construction); when dim
            and heads do not fit the attention (when the sublayers are first built, at ``init`` or the
            first call).
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        blk = nn.TransformerBlock(8, 2, hidden=16, dtype="f64")
        p = blk.init(seed=0)
        assert sorted(p) == ["attn", "mlp", "n1", "n2"] and p["mlp"]["fc1"]["w"].shape == (16, 8)
        x = torch.randn(2, 4, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = blk(p, x)
        assert y.shape == (2, 4, 8)

        @truestar.native
        def f(p: blk.spec, x: Tensor["B", "T", 8, "f64"]):
            return blk(p, x)

        z = f(p, x)
        assert z.shape == (2, 4, 8)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    dim: int
    heads: int
    hidden: Optional[int] = None
    kv_heads: Optional[int] = None
    causal: bool = True
    norm: str = "layer"
    act: str = "gelu"
    dropout: float = 0.0
    bias: bool = True
    dtype: str = "f32"
    uses_training = True

    def __post_init__(self):
        if self.norm not in ("layer", "rms"):
            raise ValueError(f"norm must be 'layer' or 'rms', got {self.norm!r}")
        _check_act(self.act)

    def children(self):
        """The norms, attention and MLP of the block.

        Returns:
            ``{"n1": norm, "attn": MultiHeadAttention, "n2": norm, "mlp": MLP}``; the norm is LayerNorm or RMSNorm per
            ``norm``, and the MLP width is ``hidden`` (4 * dim by default).
        """
        mk = (lambda: LayerNorm(self.dim, dtype=self.dtype)) if self.norm == "layer" else \
            (lambda: RMSNorm(self.dim, dtype=self.dtype))
        return {"n1": mk(),
                "attn": MultiHeadAttention(self.dim, self.heads, self.kv_heads, self.causal, self.bias, self.dtype),
                "n2": mk(),
                "mlp": MLP(self.dim, 4 * self.dim if self.hidden is None else self.hidden, None, self.act, 0.0,
                           self.bias, self.dtype)}

    def forward(self, p, x, mask=None, training=False, cache=None, pos=None):
        """Apply x + attn(n1(x)), then x + mlp(n2(x)), with dropout on both branches when training.

        Args:
            p: parameter tree ``{"n1": ..., "attn": ..., "n2": ..., "mlp": ...}``.
            x: tensor [B, T, dim].
            mask: optional bool tensor [B, S], True where a key may be attended (default None).
            training: apply dropout when True and ``dropout`` is above 0 (default False).
            cache: optional key and value cache as in ``MultiHeadAttention`` (default None).
            pos: int64 tensor [T] of the absolute positions of the new tokens; needed with a cache.
        Returns:
            x [B, T, dim], or the pair ``(x, new_cache)`` when a cache is given.
        """
        h = self.n1(p["n1"], x)
        if cache is None:
            a = self.attn(p["attn"], h, mask=mask)
        else:
            a, cache = self.attn(p["attn"], h, mask=mask, cache=cache, pos=pos)
        if training and self.dropout > 0.0:
            a = ops.dropout(a, self.dropout, True)
        x = x + a
        m = self.mlp(p["mlp"], self.n2(p["n2"], x))
        if training and self.dropout > 0.0:
            m = ops.dropout(m, self.dropout, True)
        x = x + m
        if cache is None:
            return x
        return x, cache


__all__ = ["Linear", "Embedding", "Conv2d", "MaxPool2d", "AvgPool2d", "GlobalAvgPool", "Flatten", "LayerNorm",
           "RMSNorm", "BatchNorm", "Activation", "ReLU", "GELU", "SiLU", "Tanh", "Dropout", "Sequential", "MLP",
           "MultiHeadAttention", "TransformerBlock"]
