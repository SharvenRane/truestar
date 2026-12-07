"""Conv3d, 1D and 3D pooling and adaptive pools (2026-11-25), built from the 2D ops.

Conv3d is a sum over the depth taps of 2D convolutions with depth folded into the batch, so it runs
on Truestar's conv2d (and its gradient rules) on every backend; the same holds for the 3D pools.
Every layer matches the torch.nn layer of the same name (tests/test_nn_pool.py, float64, values and
gradients).
"""

from __future__ import annotations

from typing import Optional

from ..frontend import ops
from .core import Layer, Param, fan_in_uniform, layer


@layer
class Conv3d(Layer):
    """3D convolution over [N, C, D, H, W]; weight [c_out, c_in / groups, k, k, k] (cubic kernel,
    one stride, padding and dilation for all three dims, as ints).

    Args:
        c_in: number of input channels.
        c_out: number of output channels.
        kernel: side of the cubic kernel.
        stride: step of the kernel in every dim (default 1).
        padding: zeros added on each side of D, H and W (default 0).
        groups: channel groups; c_in and c_out must be multiples of it (default 1).
        bias: add the bias b (default True).
        dtype: dtype of the parameters (default "f32").
        dilation: spacing between kernel taps in every dim (default 1).
        The call is ``conv(p, x)``: p is ``{"w": [c_out, c_in // groups, k, k, k], "b": [c_out]}`` from ``init``
        and x is [N, c_in, D, H, W].
    Returns:
        ``conv(p, x)`` returns [N, c_out, D_out, H_out, W_out], each size (S + 2 padding - dilation (kernel - 1)
        - 1) // stride + 1.
    Raises:
        ValueError: at construction, when c_in or c_out is not a multiple of groups.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        conv = nn.Conv3d(2, 3, 3, padding=1, dtype="f64")
        p = conv.init(seed=0)
        assert p["w"].shape == (3, 2, 3, 3, 3)
        x = torch.randn(1, 2, 4, 5, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = conv(p, x)
        assert y.shape == (1, 3, 4, 5, 6)
        assert torch.allclose(y, F.conv3d(x, p["w"], p["b"], padding=1), atol=1e-10)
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
            raise ValueError(f"[TS1802] c_in {self.c_in} and c_out {self.c_out} must both be multiples of groups {self.groups}")

    def params(self):
        """The convolution weight and optional bias.

        Returns:
            ``{"w": Param([c_out, c_in / groups, k, k, k]), "b": Param([c_out])}``, both uniform on plus or minus
            1 / sqrt(c_in / groups * k^3); no "b" when ``bias=False``.
        """
        k = self.kernel
        fan = self.c_in // self.groups * k * k * k
        out = {"w": Param((self.c_out, self.c_in // self.groups, k, k, k), fan_in_uniform(fan))}
        if self.bias:
            out["b"] = Param((self.c_out,), fan_in_uniform(fan))
        return out

    def forward(self, p, x):
        """Convolve x over D, H and W with the weight ``p["w"]``.

        Args:
            p: parameter tree ``{"w": [c_out, c_in / groups, k, k, k], "b": [c_out]}`` (no "b" when ``bias=False``).
            x: tensor [N, c_in, D, H, W].
        Returns:
            Tensor [N, c_out, D_out, H_out, W_out], each size (S + 2 padding - dilation (k - 1) - 1) // stride + 1
            for its input size S.
        """
        N = x.shape[0]
        C = x.shape[1]
        H = x.shape[3]
        W = x.shape[4]
        k, s, pd, dl = self.kernel, self.stride, self.padding, self.dilation
        if pd > 0:
            z = ops.zeros([N, C, pd, H, W], self.dtype)
            x = ops.cat([z, x, z], dim=2)
        D = x.shape[2]
        Do = (D - dl * (k - 1) - 1) // s + 1
        y = None
        for kd in range(k):
            a = kd * dl
            xs = ops.permute(x[:, :, a:a + (Do - 1) * s + 1:s], (0, 2, 1, 3, 4))
            xs = ops.reshape(xs, [N * Do, C, H, W])
            t = ops.conv2d(xs, p["w"][:, :, kd], None, stride=s, padding=pd, dilation=dl, groups=self.groups)
            y = t if y is None else y + t
        y = ops.permute(ops.reshape(y, [N, Do, self.c_out, y.shape[2], y.shape[3]]), (0, 2, 1, 3, 4))
        if self.bias:
            y = y + ops.reshape(p["b"], [1, self.c_out, 1, 1, 1])
        return y


@layer
class MaxPool3d(Layer):
    """Max over k x k x k windows of [N, C, D, H, W] (stride defaults to the kernel, no padding).

    Args:
        kernel: side of the cubic window.
        stride: step of the window (default None, which means ``kernel``).
        The call is ``pool(x)`` with x [N, C, D, H, W]; the layer has no parameters, so it takes no tree.
    Returns:
        ``pool(x)`` returns [N, C, D_out, H_out, W_out], each size (S - kernel) // stride + 1.
        ``init(seed)`` returns ``{}``.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        pool = nn.MaxPool3d(2)
        assert pool.init(seed=0) == {}
        x = torch.randn(1, 2, 4, 4, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = pool(x)
        assert y.shape == (1, 2, 2, 2, 3)
        assert torch.allclose(y, F.max_pool3d(x, 2))
    """

    kernel: int
    stride: Optional[int] = None

    def forward(self, x):
        """Take the maximum of x over ``kernel`` cubed windows (no padding).

        Args:
            x: tensor [N, C, D, H, W].
        Returns:
            Tensor [N, C, D_out, H_out, W_out], each size (S - kernel) // stride + 1 for its input size S.
        """
        N = x.shape[0]
        C = x.shape[1]
        D = x.shape[2]
        k = self.kernel
        s = self.kernel if self.stride is None else self.stride
        planes = ops.reshape(ops.permute(x, (0, 2, 1, 3, 4)), [N * D, C, x.shape[3], x.shape[4]])
        m = ops.max_pool2d(planes, k, s, 0)
        m = ops.reshape(m, [N, D, C, m.shape[2], m.shape[3]])
        Do = (D - k) // s + 1
        y = None
        for kd in range(k):
            t = m[:, kd:kd + (Do - 1) * s + 1:s]
            y = t if y is None else ops.maximum(y, t)
        return ops.permute(y, (0, 2, 1, 3, 4))


@layer
class AvgPool3d(Layer):
    """Mean over non overlapping k x k x k windows of [N, C, D, H, W]; D, H, W multiples of k.

    Args:
        kernel: side of the cubic window (also the stride).
        The call is ``pool(x)`` with x [N, C, D, H, W]; the layer has no parameters, so it takes no tree.
    Returns:
        ``pool(x)`` returns [N, C, D // kernel, H // kernel, W // kernel]. ``init(seed)`` returns ``{}``.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        pool = nn.AvgPool3d(2)
        assert pool.init(seed=0) == {}
        x = torch.randn(1, 2, 4, 4, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = pool(x)
        assert y.shape == (1, 2, 2, 2, 3)
        assert torch.allclose(y, F.avg_pool3d(x, 2))
    """

    kernel: int

    def forward(self, x):
        """Average x over non overlapping ``kernel`` cubed windows.

        Args:
            x: tensor [N, C, D, H, W] with D, H and W multiples of ``kernel``.
        Returns:
            Tensor [N, C, D // kernel, H // kernel, W // kernel].
        """
        k = self.kernel
        s = x.shape
        y = ops.reshape(x, [s[0], s[1], s[2] // k, k, s[3] // k, k, s[4] // k, k])
        return ops.mean(y, dim=(3, 5, 7))


@layer
class MaxPool1d(Layer):
    """Max over windows of [N, C, L] (torch.nn.MaxPool1d: stride defaults to the kernel).

    Args:
        kernel: window length (int).
        stride: step between windows (int, default None, which means ``kernel``).
        padding: padding on each side (int, default 0).
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        pool = nn.MaxPool1d(3, stride=1, padding=1)
        x = torch.randn(1, 2, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        y = pool(x)
        assert torch.equal(y, F.max_pool1d(x, 3, stride=1, padding=1))
        print(y.shape)
    """

    kernel: int
    stride: Optional[int] = None
    padding: int = 0

    def forward(self, x):
        """Take the maximum of x over windows of ``kernel`` positions along the last dim.

        Args:
            x: tensor [N, C, L].
        Returns:
            Tensor [N, C, L_out] with L_out = (L + 2 padding - kernel) // stride + 1.
        """
        s = self.kernel if self.stride is None else self.stride
        y = ops.max_pool2d(ops.reshape(x, [x.shape[0], x.shape[1], 1, x.shape[2]]), (1, self.kernel), (1, s),
                           (0, self.padding))
        return ops.reshape(y, [y.shape[0], y.shape[1], y.shape[3]])


@layer
class AvgPool1d(Layer):
    """Mean over non overlapping windows of [N, C, L]; L a multiple of the kernel.

    Args:
        kernel: window length and stride (int).
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        pool = nn.AvgPool1d(2)
        x = torch.arange(8, dtype=torch.float64).reshape(1, 2, 4)
        y = pool(x)
        assert torch.allclose(y, F.avg_pool1d(x, 2))
        print(y)
    """

    kernel: int

    def forward(self, x):
        """Average x over non overlapping windows of ``kernel`` positions along the last dim.

        Args:
            x: tensor [N, C, L] with L a multiple of ``kernel``.
        Returns:
            Tensor [N, C, L // kernel].
        """
        k = self.kernel
        return ops.mean(ops.reshape(x, [x.shape[0], x.shape[1], x.shape[2] // k, k]), dim=3)


@layer
class AdaptiveAvgPool2d(Layer):
    """[N, C, H, W] -> [N, C, h, w]: torch.nn.AdaptiveAvgPool2d's windows (fixed H and W).

    Args:
        output_size: the output side, used for both h and w.
        The call is ``pool(x)`` with x [N, C, H, W]; the layer has no parameters, so it takes no tree.
    Returns:
        ``pool(x)`` returns [N, C, output_size, output_size], the mean of the windows torch picks for
        that size. ``init(seed)`` returns ``{}``.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        pool = nn.AdaptiveAvgPool2d(3)
        assert pool.init(seed=0) == {}
        x = torch.randn(1, 2, 7, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = pool(x)
        assert y.shape == (1, 2, 3, 3)
        assert torch.allclose(y, F.adaptive_avg_pool2d(x, 3))
    """

    output_size: int

    def forward(self, x):
        """Average x over adaptive windows down to ``output_size`` by ``output_size`` positions.

        Args:
            x: tensor [N, C, H, W].
        Returns:
            Tensor [N, C, output_size, output_size], windows chosen as torch.nn.AdaptiveAvgPool2d does.
        """
        return ops.adaptive_avg_pool2d(x, self.output_size)


@layer
class AdaptiveMaxPool2d(Layer):
    """[N, C, H, W] -> [N, C, h, w]: torch.nn.AdaptiveMaxPool2d's windows, values only.

    Args:
        output_size: side of the square output (int).
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        pool = nn.AdaptiveMaxPool2d(2)
        x = torch.randn(1, 3, 5, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        y = pool(x)
        assert torch.equal(y, F.adaptive_max_pool2d(x, 2))
        print(y.shape)
    """

    output_size: int

    def forward(self, x):
        """Take the maximum of x over adaptive windows down to ``output_size`` by ``output_size`` positions.

        Args:
            x: tensor [N, C, H, W].
        Returns:
            Tensor [N, C, output_size, output_size], windows chosen as torch.nn.AdaptiveMaxPool2d does.
        """
        return ops.adaptive_max_pool2d(x, self.output_size)
