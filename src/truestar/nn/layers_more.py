"""More layers (added 2026-11-24 with the op coverage work, docs/NN.md): the layers the models of
docs/MODEL_COVERAGE.md need beyond the first library. Same conventions as layers.py; every forward is
the native subset, eager through PyTorch outside a native function and translated inside one.

* GroupNorm, InstanceNorm: the IR ``group_norm`` op (instance norm is one group per channel).
* Conv1d (a 2D convolution over [N, C, 1, L]) and ConvTranspose2d (IR ``conv2d_input_grad``, the
  adjoint of conv2d). Depthwise and grouped 2D convolution are ``Conv2d(groups=...)``.
* Upsample (nearest, bilinear with or without align_corners) from source indices computed with
  ``arange`` and two ``index_select`` reads per axis; PixelShuffle as reshape and permute.
* LSTM and GRU over a symbolic sequence length with an IR loop (one compile for every length).
* EmbeddingBag: sum, mean or max of the rows of each bag ([B, L] ids, optional per sample weights).
* Rotary positions (RoPE, the rotate half layout of Llama) and ALiBi biases.
* SwiGLU and GEGLU feed forward blocks.
"""

from __future__ import annotations

import math

from ..frontend import ops
from .core import Layer, Param, fan_in_uniform, inline, layer, normal, ones, zeros

# ----------------------------------------------------------------------------- normalization


@layer
class GroupNorm(Layer):
    """(x - mean) / sqrt(biased variance + eps) per sample and group of channels / groups channels,
    then a weight and bias per channel. x is [N, C, ...].

    Args:
        groups: number of channel groups; channels must be a multiple of it.
        channels: number of channels C.
        eps: added to the variance before the square root (default 1e-5).
        affine: learn a weight and bias per channel (default True); False gives an empty tree.
        dtype: dtype of the parameters (default "f32").
        The call is ``norm(p, x)``: p is ``{"w": [channels], "b": [channels]}`` from ``init`` (``{}``
        when not affine) and x is [N, channels, ...] with any number of trailing dims.
    Returns:
        ``norm(p, x)`` returns a tensor of the shape of x. ``init(seed)`` returns ``{"w": ones [channels],
        "b": zeros [channels]}``, or ``{}`` when ``affine=False``.
    Raises:
        ValueError: when channels is not a multiple of groups (at construction).
    Example:
        import torch
        import torch.nn.functional as F
        import truestar
        from truestar import Tensor, nn

        norm = nn.GroupNorm(2, 4, dtype="f64")
        p = norm.init(seed=0)
        assert p["w"].shape == (4,) and p["b"].shape == (4,)
        x = torch.randn(2, 4, 3, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = norm(p, x)
        assert y.shape == (2, 4, 3, 3)
        assert torch.allclose(y, F.group_norm(x, 2, p["w"], p["b"], 1e-5))

        @truestar.native
        def f(p: norm.spec, x: Tensor["B", 4, 3, 3, "f64"]):
            return norm(p, x)

        z = f(p, x)
        assert z.shape == (2, 4, 3, 3)
        assert torch.allclose(z.double(), y.double(), atol=1e-5)
    """

    groups: int
    channels: int
    eps: float = 1e-5
    affine: bool = True
    dtype: str = "f32"

    def __post_init__(self):
        if self.channels % self.groups:
            raise ValueError(f"[TS1802] channels {self.channels} must be a multiple of groups {self.groups}")

    def params(self):
        """The per channel scale and shift, none when not ``affine``.

        Returns:
            ``{"w": Param([channels], ones), "b": Param([channels], zeros)}``, or ``{}`` when ``affine=False``.
        """
        if not self.affine:
            return {}
        return {"w": Param((self.channels,), ones), "b": Param((self.channels,), zeros)}

    def forward(self, p, x):
        """Normalize x over each group of channels, then scale and shift per channel when ``affine``.

        Args:
            p: parameter tree ``{"w": [channels], "b": [channels]}``, or ``{}`` when not ``affine``.
            x: tensor [N, channels, ...] with any number of trailing dims.
        Returns:
            Tensor of the shape of x.
        """
        if self.affine:
            return ops.group_norm(x, self.groups, p["w"], p["b"], self.eps)
        return ops.group_norm(x, self.groups, None, None, self.eps)


@layer
class InstanceNorm(Layer):
    """Normalization over the spatial dims of each sample and channel (torch's InstanceNorm1d, 2d,
    3d with track_running_stats=False): group norm with one group per channel.

    Args:
        channels: number of channels (int).
        eps: added to the variance before the square root (float, default 1e-5).
        affine: whether there is a learned scale and shift per channel (default False).
        dtype: parameter dtype name (default "f32").
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        norm = nn.InstanceNorm(3, dtype="f64")
        p = norm.init(seed=0)
        x = torch.randn(2, 3, 4, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        y = norm(p, x)
        assert torch.allclose(y, F.instance_norm(x, eps=1e-5))
        print(y.shape)
    """

    channels: int
    eps: float = 1e-5
    affine: bool = False
    dtype: str = "f32"

    def params(self):
        """The per channel scale and shift, none unless ``affine``.

        Returns:
            ``{"w": Param([channels], ones), "b": Param([channels], zeros)}``, or ``{}`` when ``affine=False``
            (the default).
        """
        if not self.affine:
            return {}
        return {"w": Param((self.channels,), ones), "b": Param((self.channels,), zeros)}

    def forward(self, p, x):
        """Normalize x over its spatial dims for every sample and channel, then scale and shift when ``affine``.

        Args:
            p: parameter tree ``{"w": [channels], "b": [channels]}``, or ``{}`` when not ``affine`` (the default).
            x: tensor [N, channels, ...] with one or more spatial dims.
        Returns:
            Tensor of the shape of x.
        """
        if self.affine:
            return ops.group_norm(x, self.channels, p["w"], p["b"], self.eps)
        return ops.group_norm(x, self.channels, None, None, self.eps)


# ----------------------------------------------------------------------------- convolution


@layer
class Conv1d(Layer):
    """1D convolution over [N, C, L]; weight [c_out, c_in / groups, k].

    Args:
        c_in: number of input channels.
        c_out: number of output channels.
        kernel: width of the kernel.
        stride: step of the kernel (default 1).
        padding: zeros added on each side of L (default 0).
        dilation: spacing between kernel taps (default 1).
        groups: channel groups; c_in and c_out must be multiples of it (default 1).
        bias: add the bias b (default True).
        dtype: dtype of the parameters (default "f32").
        The call is ``conv(p, x)``: p is ``{"w": [c_out, c_in // groups, kernel], "b": [c_out]}`` from ``init``
        and x is [N, c_in, L].
    Returns:
        ``conv(p, x)`` returns [N, c_out, L_out] with L_out = (L + 2 padding - dilation (kernel - 1) - 1)
        // stride + 1.
    Raises:
        ValueError: at construction, when c_in or c_out is not a multiple of groups.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        conv = nn.Conv1d(3, 4, 3, padding=1, dtype="f64")
        p = conv.init(seed=0)
        assert p["w"].shape == (4, 3, 3)
        x = torch.randn(2, 3, 10, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = conv(p, x)
        assert y.shape == (2, 4, 10)
        assert torch.allclose(y, F.conv1d(x, p["w"], p["b"], padding=1), atol=1e-10)
    """

    c_in: int
    c_out: int
    kernel: int
    stride: int = 1
    padding: int = 0
    dilation: int = 1
    groups: int = 1
    bias: bool = True
    dtype: str = "f32"

    def __post_init__(self):
        if self.c_in % self.groups or self.c_out % self.groups:
            raise ValueError(f"[TS1802] c_in {self.c_in} and c_out {self.c_out} must both be multiples of groups {self.groups}")

    def params(self):
        """The convolution weight and optional bias.

        Returns:
            ``{"w": Param([c_out, c_in / groups, kernel]), "b": Param([c_out])}``, both uniform on plus or minus
            1 / sqrt(c_in / groups * kernel); no "b" when ``bias=False``.
        """
        fan = self.c_in // self.groups * self.kernel
        out = {"w": Param((self.c_out, self.c_in // self.groups, self.kernel), fan_in_uniform(fan))}
        if self.bias:
            out["b"] = Param((self.c_out,), fan_in_uniform(fan))
        return out

    def forward(self, p, x):
        """Convolve x along its last dim with the weight ``p["w"]``.

        Args:
            p: parameter tree ``{"w": [c_out, c_in / groups, kernel], "b": [c_out]}`` (no "b" when ``bias=False``).
            x: tensor [N, c_in, L].
        Returns:
            Tensor [N, c_out, L_out] with L_out = (L + 2 padding - dilation (kernel - 1) - 1) // stride + 1.
        """
        n, c, length = x.shape
        x4 = ops.reshape(x, [n, c, 1, length])
        w4 = ops.reshape(p["w"], [self.c_out, self.c_in // self.groups, 1, self.kernel])
        b = p["b"] if self.bias else None
        y = ops.conv2d(x4, w4, b, stride=[1, self.stride], padding=[0, self.padding], dilation=[1, self.dilation],
                       groups=self.groups)
        return ops.reshape(y, [y.shape[0], y.shape[1], y.shape[3]])


@layer
class ConvTranspose2d(Layer):
    """The transposed 2D convolution (the adjoint of Conv2d) over [N, C, H, W]; weight
    [c_in, c_out / groups, k, k] as torch.nn.ConvTranspose2d.

    Args:
        c_in: number of input channels.
        c_out: number of output channels.
        kernel: side of the square kernel.
        stride: step of the kernel (default 1); the output grows by this factor.
        padding: amount cut from each side of the output (default 0).
        output_padding: extra size added to one side of the output, smaller than ``stride`` (default 0).
        groups: channel groups; c_in and c_out must be multiples of it (default 1).
        dilation: spacing between kernel taps (default 1).
        bias: add the bias b (default True).
        dtype: dtype of the parameters (default "f32").
        The call is ``up(p, x)``: p is ``{"w": [c_in, c_out // groups, kernel, kernel], "b": [c_out]}`` from
        ``init`` and x is [N, c_in, H, W].
    Returns:
        ``up(p, x)`` returns [N, c_out, H_out, W_out] with H_out = (H - 1) stride - 2 padding
        + dilation (kernel - 1) + output_padding + 1, and W_out alike.
    Raises:
        ValueError: at construction, when c_in or c_out is not a multiple of groups, or output_padding is
            not smaller than stride.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        up = nn.ConvTranspose2d(2, 3, 3, stride=2, padding=1, output_padding=1, dtype="f64")
        p = up.init(seed=0)
        assert p["w"].shape == (2, 3, 3, 3)
        x = torch.randn(1, 2, 4, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

        y = up(p, x)
        assert y.shape == (1, 3, 8, 8)
        want = F.conv_transpose2d(x, p["w"], p["b"], stride=2, padding=1, output_padding=1)
        assert torch.allclose(y, want, atol=1e-10)
    """

    c_in: int
    c_out: int
    kernel: int
    stride: int = 1
    padding: int = 0
    output_padding: int = 0
    groups: int = 1
    dilation: int = 1
    bias: bool = True
    dtype: str = "f32"

    def __post_init__(self):
        if self.c_in % self.groups or self.c_out % self.groups:
            raise ValueError(f"[TS1802] c_in {self.c_in} and c_out {self.c_out} must both be multiples of groups {self.groups}")
        if self.output_padding >= self.stride:
            raise ValueError(f"[TS1802] output_padding {self.output_padding} must be smaller than stride {self.stride}")

    def params(self):
        """The transposed convolution weight and optional bias.

        Returns:
            ``{"w": Param([c_in, c_out / groups, k, k]), "b": Param([c_out])}``, both uniform on plus or minus
            1 / sqrt(c_out / groups * k * k); no "b" when ``bias=False``.
        """
        fan = self.c_out // self.groups * self.kernel * self.kernel   # torch's fan in for this layout
        out = {"w": Param((self.c_in, self.c_out // self.groups, self.kernel, self.kernel), fan_in_uniform(fan))}
        if self.bias:
            out["b"] = Param((self.c_out,), fan_in_uniform(fan))
        return out

    def forward(self, p, x):
        """Apply the transposed convolution of the weight ``p["w"]`` to x.

        Args:
            p: parameter tree ``{"w": [c_in, c_out / groups, k, k], "b": [c_out]}`` (no "b" when ``bias=False``).
            x: tensor [N, c_in, H, W].
        Returns:
            Tensor [N, c_out, H_out, W_out] with H_out = (H - 1) stride - 2 padding + dilation (k - 1) +
            output_padding + 1, and W_out alike, as torch.nn.ConvTranspose2d.
        """
        b = p["b"] if self.bias else None
        return ops.conv_transpose2d(x, p["w"], b, stride=self.stride, padding=self.padding,
                                    output_padding=self.output_padding, groups=self.groups, dilation=self.dilation)


# ----------------------------------------------------------------------------- resampling


@layer
class Upsample(Layer):
    """Resize the last two dims of [N, C, H, W] by an integer ``scale``: ``nearest`` reads source row
    floor(i / scale); ``bilinear`` interpolates between the two nearest source rows and columns at
    (i + 1/2) / scale - 1/2 (clamped at 0), or at i (H - 1) / (H scale - 1) with align_corners, as
    torch.nn.Upsample.

    Args:
        scale: integer enlargement factor of H and W (default 2).
        mode: "nearest" or "bilinear" (default "nearest").
        align_corners: for "bilinear", whether the corner pixels of input and output line up (default False).
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        up = nn.Upsample(2)
        x = torch.arange(4, dtype=torch.float64).reshape(1, 1, 2, 2)
        y = up(x)
        assert torch.equal(y, F.interpolate(x, scale_factor=2, mode="nearest"))
        print(y[0, 0])
    """

    scale: int = 2
    mode: str = "nearest"
    align_corners: bool = False

    def __post_init__(self):
        if self.mode not in ("nearest", "bilinear"):
            raise ValueError(f"[TS1802] mode must be nearest or bilinear, got {self.mode!r}")

    def forward(self, x):
        """Enlarge H and W of x by the integer ``scale``.

        Args:
            x: tensor [N, C, H, W].
        Returns:
            Tensor [N, C, H scale, W scale], resampled by ``mode`` as torch.nn.Upsample does.
        """
        y = _resize(x, 2, self.scale, self.mode, self.align_corners)
        return _resize(y, 3, self.scale, self.mode, self.align_corners)


@inline
def _resize(x, d, scale, mode, align_corners):
    size = x.shape[d]
    out = size * scale
    i = ops.cast(ops.arange(out), x.dtype)
    if mode == "nearest":
        src = ops.cast(i * (1.0 / scale), "i64")
        return ops.index_select(x, d, src)
    if align_corners:
        pos = i * ((size - 1) / (out - 1))     # out >= 2: scale >= 2 and size >= 1
    else:
        pos = ops.clamp((i + 0.5) * (1.0 / scale) - 0.5, min=0.0)
    i0 = ops.cast(pos, "i64")
    i1 = ops.minimum(i0 + 1, ops.full_like(i0, size - 1))
    lam = pos - ops.cast(i0, x.dtype)
    a = ops.index_select(x, d, i0)
    b = ops.index_select(x, d, i1)
    if d == 2:
        lam = ops.reshape(lam, [out, 1])
    return a * (1.0 - lam) + b * lam


@layer
class PixelShuffle(Layer):
    """[N, C r^2, H, W] -> [N, C, H r, W r]: out[c, h r + i, w r + j] = x[c r^2 + i r + j, h, w].

    Args:
        factor: upscale factor r (int); the channel count must be a multiple of r squared.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        shuffle = nn.PixelShuffle(2)
        x = torch.arange(32, dtype=torch.float64).reshape(1, 8, 2, 2)
        y = shuffle(x)
        assert y.shape == (1, 2, 4, 4)
        assert torch.equal(y, F.pixel_shuffle(x, 2))
        print(y.shape)
    """

    factor: int

    def forward(self, x):
        """Move channel blocks of x into space.

        Args:
            x: tensor [N, C factor^2, H, W].
        Returns:
            Tensor [N, C, H factor, W factor].
        """
        n, c, h, w = x.shape
        r = self.factor
        v = ops.reshape(x, [n, c // (r * r), r, r, h, w])
        v = ops.permute(v, [0, 1, 4, 2, 5, 3])
        return ops.reshape(v, [n, c // (r * r), h * r, w * r])


# ----------------------------------------------------------------------------- recurrent layers


@layer
class LSTM(Layer):
    """One layer LSTM over [B, T, d_in] (batch first) with zero initial state. Gates i, f, g, o in
    torch.nn.LSTM's order and parameter layout (w_ih [4 H, d_in], w_hh [4 H, H], b_ih, b_hh). The
    time steps are an IR loop, so one compile serves every sequence length; the outputs are
    collected with a one hot sum (O(T^2) work, exact). Returns (out [B, T, H], h, c).

    Args:
        d_in: input width per time step (int).
        hidden: hidden state width H (int).
        bias: whether the gates have biases (default True).
        dtype: parameter dtype name (default "f32").
    Example:
        import torch
        from truestar import nn

        lstm = nn.LSTM(3, 5, dtype="f64")
        p = lstm.init(seed=0)
        x = torch.randn(2, 4, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        out, h, c = lstm(p, x)
        assert out.shape == (2, 4, 5) and h.shape == (2, 5) and c.shape == (2, 5)
        assert torch.allclose(out[:, -1], h)
        print(out.shape)
    """

    d_in: int
    hidden: int
    bias: bool = True
    dtype: str = "f32"

    def params(self):
        """The gate weights in torch.nn.LSTM's layout (gates i, f, g, o stacked).

        Returns:
            ``{"w_ih": [4 hidden, d_in], "w_hh": [4 hidden, hidden]}`` and, with ``bias``, ``"b_ih"`` and ``"b_hh"``
            [4 hidden]; every entry uniform on plus or minus 1 / sqrt(hidden).
        """
        h = self.hidden
        out = {"w_ih": Param((4 * h, self.d_in), fan_in_uniform(h)), "w_hh": Param((4 * h, h), fan_in_uniform(h))}
        if self.bias:
            out["b_ih"] = Param((4 * h,), fan_in_uniform(h))
            out["b_hh"] = Param((4 * h,), fan_in_uniform(h))
        return out

    def forward(self, p, x):
        """Run the LSTM over every time step from zero initial hidden and cell states.

        Args:
            p: parameter tree ``{"w_ih": [4 hidden, d_in], "w_hh": [4 hidden, hidden]}`` plus ``"b_ih"`` and
                ``"b_hh"`` [4 hidden] when ``bias`` is True.
            x: tensor [B, T, d_in] (batch first).
        Returns:
            The tuple ``(out, h, c)``: out [B, T, hidden] holds the hidden state of every step, h and c
            [B, hidden] the last hidden and cell states.
        """
        b, steps, _ = x.shape
        hd = self.hidden
        h = ops.zeros((b, hd), dtype=self.dtype)
        c = ops.zeros((b, hd), dtype=self.dtype)
        out = ops.zeros((b, steps, hd), dtype=self.dtype)
        slots = ops.arange(steps)
        for t in range(steps):
            if self.bias:
                g = ops.linear(x[:, t], p["w_ih"], p["b_ih"]) + ops.linear(h, p["w_hh"], p["b_hh"])
            else:
                g = ops.linear(x[:, t], p["w_ih"]) + ops.linear(h, p["w_hh"])
            i = ops.sigmoid(g[:, 0:hd])
            f = ops.sigmoid(g[:, hd:2 * hd])
            cand = ops.tanh(g[:, 2 * hd:3 * hd])
            o = ops.sigmoid(g[:, 3 * hd:4 * hd])
            c = f * c + i * cand
            h = o * ops.tanh(c)
            here = ops.cast(slots == t, self.dtype)
            out = out + ops.reshape(h, [b, 1, hd]) * ops.reshape(here, [1, steps, 1])
        return out, h, c


@layer
class GRU(Layer):
    """One layer GRU over [B, T, d_in] (batch first), zero initial state, torch.nn.GRU's gates (r, z,
    n) and layout: n = tanh(W_in x + b_in + r (W_hn h + b_hn)), h = (1 - z) n + z h. An IR loop over
    time like LSTM. Returns (out [B, T, H], h).

    Args:
        d_in: input width per time step (int).
        hidden: hidden state width H (int).
        bias: whether the gates have biases (default True).
        dtype: parameter dtype name (default "f32").
    Example:
        import torch
        from truestar import nn

        gru = nn.GRU(3, 5, dtype="f64")
        p = gru.init(seed=0)
        x = torch.randn(2, 4, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        out, h = gru(p, x)
        assert out.shape == (2, 4, 5) and h.shape == (2, 5)
        assert torch.allclose(out[:, -1], h)
        print(out.shape)
    """

    d_in: int
    hidden: int
    bias: bool = True
    dtype: str = "f32"

    def params(self):
        """The gate weights in torch.nn.GRU's layout (gates r, z, n stacked).

        Returns:
            ``{"w_ih": [3 hidden, d_in], "w_hh": [3 hidden, hidden]}`` and, with ``bias``, ``"b_ih"`` and ``"b_hh"``
            [3 hidden]; every entry uniform on plus or minus 1 / sqrt(hidden).
        """
        h = self.hidden
        out = {"w_ih": Param((3 * h, self.d_in), fan_in_uniform(h)), "w_hh": Param((3 * h, h), fan_in_uniform(h))}
        if self.bias:
            out["b_ih"] = Param((3 * h,), fan_in_uniform(h))
            out["b_hh"] = Param((3 * h,), fan_in_uniform(h))
        return out

    def forward(self, p, x):
        """Run the GRU over every time step from a zero initial state.

        Args:
            p: parameter tree ``{"w_ih": [3 hidden, d_in], "w_hh": [3 hidden, hidden]}`` plus ``"b_ih"`` and
                ``"b_hh"`` [3 hidden] when ``bias`` is True.
            x: tensor [B, T, d_in] (batch first).
        Returns:
            The pair ``(out, h)``: out [B, T, hidden] holds the hidden state of every step and h [B, hidden] the
            last one.
        """
        b, steps, _ = x.shape
        hd = self.hidden
        h = ops.zeros((b, hd), dtype=self.dtype)
        out = ops.zeros((b, steps, hd), dtype=self.dtype)
        slots = ops.arange(steps)
        for t in range(steps):
            if self.bias:
                gi = ops.linear(x[:, t], p["w_ih"], p["b_ih"])
                gh = ops.linear(h, p["w_hh"], p["b_hh"])
            else:
                gi = ops.linear(x[:, t], p["w_ih"])
                gh = ops.linear(h, p["w_hh"])
            r = ops.sigmoid(gi[:, 0:hd] + gh[:, 0:hd])
            z = ops.sigmoid(gi[:, hd:2 * hd] + gh[:, hd:2 * hd])
            n = ops.tanh(gi[:, 2 * hd:3 * hd] + r * gh[:, 2 * hd:3 * hd])
            h = n + z * (h - n)
            here = ops.cast(slots == t, self.dtype)
            out = out + ops.reshape(h, [b, 1, hd]) * ops.reshape(here, [1, steps, 1])
        return out, h


# ----------------------------------------------------------------------------- embeddings


@layer
class EmbeddingBag(Layer):
    """The sum, mean or max of the rows of each bag: ids [B, L] give B bags of L rows each (torch's
    EmbeddingBag with 2D input); ``per_sample_weights`` [B, L] scale the rows (sum mode).

    Args:
        count: number of rows in the table (int).
        dim: width of a row (int).
        mode: how the rows of a bag are reduced, "sum", "mean" or "max" (default "mean").
        std: standard deviation of the normal the table starts from (float, default 1.0).
        dtype: parameter dtype name (default "f32").
    Example:
        import torch
        from truestar import nn

        bag = nn.EmbeddingBag(10, 4, mode="sum", dtype="f64")
        p = bag.init(seed=0)
        ids = torch.tensor([[1, 2], [3, 3]])
        y = bag(p, ids)
        assert y.shape == (2, 4)
        assert torch.allclose(y[1], 2 * p["w"][3])
        print(y.shape)
    """

    count: int
    dim: int
    mode: str = "mean"
    std: float = 1.0
    dtype: str = "f32"

    def __post_init__(self):
        if self.mode not in ("sum", "mean", "max"):
            raise ValueError(f"[TS1802] mode must be sum, mean or max, got {self.mode!r}")

    def params(self):
        """The embedding table.

        Returns:
            ``{"w": Param([count, dim], normal(std))}``.
        """
        return {"w": Param((self.count, self.dim), normal(self.std))}

    def forward(self, p, ids, per_sample_weights=None):
        """Reduce the rows of each bag of ids to one vector by ``mode`` (sum, mean or max).

        Args:
            p: parameter tree ``{"w": [count, dim]}``.
            ids: int64 tensor [B, L] with values in [0, count): B bags of L ids.
            per_sample_weights: optional tensor [B, L] that multiplies each row before the reduction (default None).
        Returns:
            Tensor [B, dim].
        """
        b, length = ids.shape
        rows = ops.reshape(ops.index_select(p["w"], 0, ops.reshape(ids, [b * length])), [b, length, self.dim])
        if per_sample_weights is not None:
            rows = rows * ops.reshape(per_sample_weights, [b, length, 1])
        if self.mode == "sum":
            return ops.sum(rows, dim=1)
        if self.mode == "mean":
            return ops.mean(rows, dim=1)
        return ops.amax(rows, dim=1)


# ----------------------------------------------------------------------------- positions


@layer
class Rotary(Layer):
    """Rotary position embedding (RoPE) in the rotate half layout of Llama: for head dim D,
    frequency f_i = base^(-2 i / D) for i < D / 2, angle a = pos f, and
    y = x cos(a) + rotate_half(x) sin(a) with rotate_half(x) = cat(-x[D/2:], x[:D/2]) and both angle
    halves repeated. ``rot(x, pos)``: x [..., T, D], pos int [T].

    Args:
        head_dim: size D of each attention head (int, must be even).
        base: base of the frequencies (float, default 10000.0).
    Example:
        import torch
        from truestar import nn

        rot = nn.Rotary(8)
        x = torch.randn(2, 3, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        y = rot(x, torch.arange(3))
        assert y.shape == x.shape
        assert torch.allclose(y[:, 0], x[:, 0])           # position 0 is not rotated
        assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1))
        print(y.shape)
    """

    head_dim: int
    base: float = 10000.0

    def __post_init__(self):
        if self.head_dim % 2:
            raise ValueError(f"[TS1802] head_dim must be even, got {self.head_dim}")

    def forward(self, x, pos):
        """Rotate pairs of x by angles that grow with the position (rotate half layout).

        Args:
            x: tensor [..., T, head_dim] with an even head_dim.
            pos: int tensor [T] of the position of each row.
        Returns:
            Tensor of the shape and dtype of x; the angles are computed in float64.
        """
        half = self.head_dim // 2
        k = ops.cast(ops.arange(half), "f64")
        freq = ops.exp(k * (-2.0 * math.log(self.base) / self.head_dim))
        ang = ops.reshape(ops.cast(pos, "f64"), [pos.shape[0], 1]) * ops.reshape(freq, [1, half])
        cos = ops.cast(ops.cos(ang), x.dtype)
        sin = ops.cast(ops.sin(ang), x.dtype)
        cos = ops.cat([cos, cos], dim=-1)
        sin = ops.cat([sin, sin], dim=-1)
        rotated = ops.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + rotated * sin


@layer
class ALiBi(Layer):
    """Attention with linear biases (Press et al. 2022): head h of H gets slope m_h = 2^(-8 h / H)
    for h = 1..H when H is a power of two; otherwise the slopes of the next lower power of two and
    every other slope of the next higher one. ``alibi(q_len, k_len)`` returns the additive bias
    [H, q_len, k_len] = m_h (j - i), to add to the attention scores (with a causal mask, j <= i).

    Args:
        heads: number of attention heads (int).
    Example:
        import torch
        from truestar import nn

        alibi = nn.ALiBi(4)
        bias = alibi(3, 3)
        assert bias.shape == (4, 3, 3)
        assert torch.all(bias[:, 0, 0] == 0)
        print(alibi.slopes())
    """

    heads: int

    def slopes(self):
        """The per head slopes m_h, as a Python list of ``heads`` floats.

        Returns:
            List of floats, one per head: the geometric sequence 2^(-8 h / H) when ``heads`` is a power of two, else
            the slopes of the next lower power of two followed by every other slope of the next higher one.
        """
        def powers(n):
            start = 2.0 ** (-8.0 / n)
            return [start ** (i + 1) for i in range(n)]
        n = self.heads
        low = 1
        while low * 2 <= n:
            low *= 2
        out = powers(low)
        if low < n:
            out = out + powers(2 * low)[0::2][: n - low]
        return out

    def forward(self, q_len, k_len, dtype="f32"):
        """The additive attention bias [heads, q_len, k_len] with entry m_h (j - i), for query i and key j.

        Args:
            q_len: number of query positions.
            k_len: number of key positions.
            dtype: dtype name of the result (default "f32").
        Returns:
            Tensor [heads, q_len, k_len] to add to the attention scores: zero on the diagonal, negative for keys
            before the query and positive for keys after it (a causal mask removes those).
        """
        i = ops.reshape(ops.cast(ops.arange(q_len), dtype), [1, q_len, 1])
        j = ops.reshape(ops.cast(ops.arange(k_len), dtype), [1, 1, k_len])
        m = ops.zeros((self.heads, 1, 1), dtype=dtype)
        for h, s in enumerate(self.slopes()):
            m = m + ops.cast(ops.reshape(ops.arange(self.heads), [self.heads, 1, 1]) == h, dtype) * s
        return m * (j - i)


# ----------------------------------------------------------------------------- gated feed forward


@layer
class GatedMLP(Layer):
    """w2(act(w1 x) * w3 x): SwiGLU with act = silu (Llama's MLP), GEGLU with act = gelu.

    Args:
        dim: input and output width (int).
        hidden: width of the gate and up projections (int).
        act: activation of the gate, "silu", "gelu" or "gelu_tanh" (default "silu").
        bias: whether the three linears have a bias (default False).
        dtype: parameter dtype name (default "f32").
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        mlp = nn.GatedMLP(4, 8, act="silu", dtype="f64")
        p = mlp.init(seed=0)
        x = torch.randn(2, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        y = mlp(p, x)
        assert y.shape == (2, 4)
        print(sorted(p))
    """

    dim: int
    hidden: int
    act: str = "silu"
    bias: bool = False
    dtype: str = "f32"

    def __post_init__(self):
        if self.act not in ("silu", "gelu", "gelu_tanh"):
            raise ValueError(f"[TS1802] act must be silu, gelu or gelu_tanh, got {self.act!r}")

    def params(self):
        """The gate, up and down projection weights.

        Returns:
            ``{"w1": [hidden, dim], "w3": [hidden, dim], "w2": [dim, hidden]}`` and, with ``bias``, ``"b1"`` and
            ``"b3"`` [hidden] and ``"b2"`` [dim]; each uniform on plus or minus 1 / sqrt(its fan in).
        """
        out = {"w1": Param((self.hidden, self.dim), fan_in_uniform(self.dim)),
               "w3": Param((self.hidden, self.dim), fan_in_uniform(self.dim)),
               "w2": Param((self.dim, self.hidden), fan_in_uniform(self.hidden))}
        if self.bias:
            out["b1"] = Param((self.hidden,), fan_in_uniform(self.dim))
            out["b3"] = Param((self.hidden,), fan_in_uniform(self.dim))
            out["b2"] = Param((self.dim,), fan_in_uniform(self.hidden))
        return out

    def forward(self, p, x):
        """Compute w2(act(w1 x) * w3 x), with the bias terms when ``bias`` is True.

        Args:
            p: parameter tree from ``init`` (see ``params``).
            x: tensor [..., dim].
        Returns:
            Tensor [..., dim].
        """
        if self.bias:
            a = ops.linear(x, p["w1"], p["b1"])
            u = ops.linear(x, p["w3"], p["b3"])
        else:
            a = ops.linear(x, p["w1"])
            u = ops.linear(x, p["w3"])
        if self.act == "silu":
            g = ops.silu(a)
        elif self.act == "gelu":
            g = ops.gelu(a)
        else:
            g = ops.gelu(a, approximate="tanh")
        if self.bias:
            return ops.linear(g * u, p["w2"], p["b2"])
        return ops.linear(g * u, p["w2"])


def SwiGLU(dim: int, hidden: int, bias: bool = False, dtype: str = "f32"):
    """A :class:`GatedMLP` gated by silu (Llama's MLP): ``dim`` features in and out, ``hidden`` units, optional
    ``bias``.

    Args:
        dim: input and output width (int).
        hidden: width of the gate and up projections (int).
        bias: whether the linears have a bias (default False).
        dtype: parameter dtype name (default "f32").
    Returns:
        A GatedMLP layer with the silu gate.
    Example:
        import torch
        from truestar import nn

        mlp = nn.SwiGLU(4, 8, dtype="f64")
        p = mlp.init(seed=0)
        y = mlp(p, torch.ones(3, 4, dtype=torch.float64))
        assert y.shape == (3, 4)
        print(y.shape)
    """
    return GatedMLP(dim, hidden, "silu", bias, dtype)


def GEGLU(dim: int, hidden: int, bias: bool = False, dtype: str = "f32"):
    """A :class:`GatedMLP` gated by exact gelu: ``dim`` features in and out, ``hidden`` units, optional ``bias``.

    Args:
        dim: input and output width (int).
        hidden: width of the gate and up projections (int).
        bias: whether the linears have a bias (default False).
        dtype: parameter dtype name (default "f32").
    Returns:
        A GatedMLP layer with the exact gelu gate.
    Example:
        import torch
        from truestar import nn

        mlp = nn.GEGLU(4, 8, dtype="f64")
        p = mlp.init(seed=0)
        y = mlp(p, torch.ones(3, 4, dtype=torch.float64))
        assert y.shape == (3, 4)
        print(y.shape)
    """
    return GatedMLP(dim, hidden, "gelu", bias, dtype)
