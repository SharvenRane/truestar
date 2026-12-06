"""Flow transformer pieces and the flow matching objective (docs/NN.md, "Flow transformers
and flow matching").

Written in the native subset like every layer: eager through PyTorch, translated and differentiated
inside a native function. Random draws (the timestep and the noise of a flow matching step) are
keyed draws of ``truestar.rng`` (docs/RANDOM.md), so a training step built with ``train_step`` takes
the same timesteps and noise on every run, executor and device.

Flow matching (rectified flow) in the convention of current open video models: ``x_t = (1 - t) x0 +
t noise`` for ``t`` in [0, 1], and the model predicts the velocity ``v = noise - x0``. Timesteps come
from a logit normal (``t = sigmoid(mean + std z)``) or a uniform draw, optionally shifted toward the
noisy end with ``t' = s t / (1 + (s - 1) t)`` (the resolution dependent shift of large image and video
models).

Latent sizes are symbolic: annotate an image latent as ``Tensor["B", C, "2*h", "2*w"]`` for patch 2
(or a video latent ``Tensor["B", C, "f", "2*h", "2*w"]``), and one compiled program serves every
resolution and frame count; ``to_patches`` and ``from_patches`` are reshapes and permutes, no gather.
"""

from __future__ import annotations

import math
from typing import Optional

from ..frontend import ops
from .core import Layer, Param, inline, layer, zeros
from .layers import Embedding, Linear, MLP, MultiHeadAttention

_DISTS = ("logit_normal", "uniform")


def _config_error(msg: str):
    from .core import LayerConfigError

    return LayerConfigError(msg)


# ----------------------------------------------------------------------------- flow matching


@inline
def flow_timesteps(n, dist="logit_normal", mean=0.0, std=1.0, shift=1.0, dtype="f32", key=None):
    """Draw ``n`` flow matching timesteps in (0, 1) from the keyed generator.

    ``logit_normal``: ``t = sigmoid(mean + std z)`` with z a keyed standard normal draw. ``uniform``: ``t``
    a keyed uniform draw in [0, 1). A ``shift`` other than 1 then maps ``t`` to ``shift t / (1 + (shift -
    1) t)``, which moves mass toward 1 (more noise) for shift > 1.

    Args:
        n: how many timesteps (an int or a dim such as ``x.shape[0]``).
        dist: "logit_normal" (default) or "uniform".
        mean: mean of the normal before the sigmoid (default 0.0; logit normal only).
        std: standard deviation of the normal before the sigmoid (default 1.0; logit normal only).
        shift: the timestep shift s, a positive float (default 1.0, no shift).
        dtype: dtype of the draw (default "f32").
        key: the draw's key; eagerly required, inside a native function default None derives it from the
            function's seed and call count.
    Returns:
        Tensor [n] of timesteps.
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        t = nn.flow_timesteps(6, shift=3.0, dtype="f64", key=11)
        assert t.shape == (6,) and bool(((t > 0) & (t < 1)).all())
        assert torch.equal(t, nn.flow_timesteps(6, shift=3.0, dtype="f64", key=11))   # same key, same bits

        @truestar.native(seed=4)
        def draw(x: Tensor["B", 3, "f64"]):
            return nn.flow_timesteps(x.shape[0], dtype="f64")

        a = draw(torch.zeros(5, 3, dtype=torch.float64))
        b = draw(torch.zeros(5, 3, dtype=torch.float64))
        assert a.shape == (5,) and not torch.equal(a, b)    # call 1 draws other timesteps than call 0
    """
    if dist == "logit_normal":
        t = ops.sigmoid(ops.randn([n], dtype, key=key) * std + mean)
    elif dist == "uniform":
        t = ops.rand([n], dtype, key=key)
    else:
        raise ValueError("[TS1802] flow_timesteps: dist is 'logit_normal' or 'uniform'")
    if shift != 1.0:
        t = t * shift / (t * (shift - 1.0) + 1.0)
    return t


@inline
def _per_row(t, x):
    """t [B] viewed to broadcast against x [B, ...] (ranks 2 to 6)."""
    B = x.shape[0]
    nd = len(x.shape)
    if nd == 2:
        return ops.reshape(t, [B, 1])
    if nd == 3:
        return ops.reshape(t, [B, 1, 1])
    if nd == 4:
        return ops.reshape(t, [B, 1, 1, 1])
    if nd == 5:
        return ops.reshape(t, [B, 1, 1, 1, 1])
    return ops.reshape(t, [B, 1, 1, 1, 1, 1])


@inline
def flow_interpolate(x0, noise, t):
    """The flow matching pair: ``x_t = (1 - t) x0 + t noise`` and the target velocity ``noise - x0``.

    Args:
        x0: clean data [B, ...] (rank 2 to 6).
        noise: noise of the shape of x0, usually ``ops.randn_like(x0)``.
        t: timesteps [B] in [0, 1].
    Returns:
        ``(x_t, v)``, both of the shape of x0.
    Example:
        import torch
        from truestar import nn

        x0 = torch.ones(2, 3, dtype=torch.float64)
        noise = torch.zeros(2, 3, dtype=torch.float64)
        xt, v = nn.flow_interpolate(x0, noise, torch.tensor([0.0, 0.25], dtype=torch.float64))
        assert torch.equal(xt[0], x0[0]) and torch.allclose(xt[1], torch.full((3,), 0.75, dtype=torch.float64))
        assert torch.equal(v, noise - x0)
    """
    tb = _per_row(t, x0)
    return x0 * (1.0 - tb) + noise * tb, noise - x0


@inline
def flow_matching_loss(pred, x0, noise):
    """The velocity loss: the mean squared error between ``pred`` and ``noise - x0``.

    Args:
        pred: the model's predicted velocity, shape of x0.
        x0: clean data.
        noise: the noise the input was built with.
    Returns:
        A scalar tensor.
    Example:
        import torch
        from truestar import nn

        x0, noise = torch.zeros(2, 4, dtype=torch.float64), torch.ones(2, 4, dtype=torch.float64)
        assert nn.flow_matching_loss(noise - x0, x0, noise).item() == 0.0
        assert nn.flow_matching_loss(torch.zeros(2, 4, dtype=torch.float64), x0, noise).item() == 1.0
    """
    d = pred - (noise - x0)
    return ops.mean(d * d)


# ----------------------------------------------------------------------------- embeddings


@inline
def time_waves(t, dim, max_period=10000.0, cos_first=True, dtype="f32"):
    """Sinusoidal timestep features: frequencies ``max_period^(-i / (dim / 2))`` for i in [0, dim / 2), the
    cosines then the sines (``cos_first=True``, Veloformer and Wan) or the sines then the cosines.

    Args:
        t: timesteps [B] (any scale: [0, 1] or [0, 1000]).
        dim: number of features, an even int.
        max_period: the longest period (default 10000.0).
        cos_first: cosines first (default True).
        dtype: dtype of the features (default "f32").
    Returns:
        Tensor [B, dim].
    Example:
        import torch
        from truestar import nn

        t = torch.tensor([0.0, 500.0], dtype=torch.float64)
        e = nn.time_waves(t, 8, dtype="f64")
        f = torch.exp(-torch.log(torch.tensor(10000.0, dtype=torch.float64)) * torch.arange(4) / 4)
        a = t[:, None] * f[None]
        assert torch.allclose(e, torch.cat([torch.cos(a), torch.sin(a)], -1))
    """
    if dim % 2:
        raise ValueError("[TS1802] time_waves needs an even dim")
    half = dim // 2
    B = t.shape[0]
    freqs = ops.exp(ops.cast(ops.arange(half), dtype) * (-math.log(max_period) / half))
    args = ops.reshape(ops.cast(t, dtype), [B, 1]) * ops.reshape(freqs, [1, half])
    if cos_first:
        return ops.cat([ops.cos(args), ops.sin(args)], -1)
    return ops.cat([ops.sin(args), ops.cos(args)], -1)


@inline
def _sincos_1d(pos, dim, dtype):
    """[N] positions to [N, dim] features: sines then cosines at ``10000^(-i / (dim / 2))``."""
    half = dim // 2
    N = pos.shape[0]
    omega = ops.exp(ops.cast(ops.arange(half), dtype) * (-math.log(10000.0) / half))
    a = ops.reshape(ops.cast(pos, dtype), [N, 1]) * ops.reshape(omega, [1, half])
    return ops.cat([ops.sin(a), ops.cos(a)], -1)


@inline
def grid_waves(h, w, dim, f=None, dtype="f32"):
    """Fixed sine and cosine position features of a token grid, computed in the program, so one program
    serves every resolution. Tokens are in row major order (frame, row, column). The features are the
    1D features of each coordinate concatenated: (row, column) with ``dim / 2`` each, or (frame, row,
    column) with ``dim / 3`` each for a video grid.

    Args:
        h: rows of the grid (an int or a dim).
        w: columns of the grid.
        dim: features per token; a multiple of 4 (image) or 6 (video).
        f: frames of a video grid (default None: an image grid).
        dtype: dtype of the features (default "f32").
    Returns:
        Tensor [h * w, dim], or [f * h * w, dim] with ``f``.
    Example:
        import torch
        from truestar import nn

        e = nn.grid_waves(2, 3, 8, dtype="f64")
        assert e.shape == (6, 8)
        assert torch.equal(e[1, :4], e[0, :4]) and not torch.equal(e[1, 4:], e[0, 4:])   # same row, next column
        assert nn.grid_waves(2, 3, 12, f=4, dtype="f64").shape == (24, 12)
    """
    if f is None:
        if dim % 4:
            raise ValueError("[TS1802] grid_waves of an image grid needs dim a multiple of 4")
        rows = ops.reshape(ops.reshape(ops.arange(h), [h, 1]) + ops.reshape(ops.arange(w), [1, w]) * 0, [h * w])
        cols = ops.reshape(ops.reshape(ops.arange(h), [h, 1]) * 0 + ops.reshape(ops.arange(w), [1, w]), [h * w])
        return ops.cat([_sincos_1d(rows, dim // 2, dtype), _sincos_1d(cols, dim // 2, dtype)], -1)
    if dim % 6:
        raise ValueError("[TS1802] grid_waves of a video grid needs dim a multiple of 6")
    zf = ops.reshape(ops.arange(f), [f, 1, 1]) * 0
    zh = ops.reshape(ops.arange(h), [1, h, 1]) * 0
    zw = ops.reshape(ops.arange(w), [1, 1, w]) * 0
    fr = ops.reshape(ops.reshape(ops.arange(f), [f, 1, 1]) + zh + zw, [f * h * w])
    rows = ops.reshape(zf + ops.reshape(ops.arange(h), [1, h, 1]) + zw, [f * h * w])
    cols = ops.reshape(zf + zh + ops.reshape(ops.arange(w), [1, 1, w]), [f * h * w])
    third = dim // 3
    return ops.cat([_sincos_1d(fr, third, dtype), _sincos_1d(rows, third, dtype), _sincos_1d(cols, third, dtype)], -1)


@inline
def shift_scale(x, shift, scale):
    """Adaptive norm modulation: ``x (1 + scale) + shift`` with one shift and scale per batch row.

    Args:
        x: tokens [B, N, D].
        shift: [B, D].
        scale: [B, D].
    Returns:
        Tensor [B, N, D].
    Example:
        import torch
        from truestar import nn

        x = torch.ones(2, 3, 4, dtype=torch.float64)
        y = nn.shift_scale(x, torch.zeros(2, 4, dtype=torch.float64), torch.ones(2, 4, dtype=torch.float64))
        assert torch.equal(y, 2 * x)
    """
    B = x.shape[0]
    D = x.shape[2]
    return x * (ops.reshape(scale, [B, 1, D]) + 1.0) + ops.reshape(shift, [B, 1, D])


@inline
def to_patches(x, patch, patch_t=0):
    """Cut a latent into patch tokens. An image ``[B, C, p h, p w]`` gives ``[B, h w, C p p]``; a video
    ``[B, C, pt f, p h, p w]`` (``patch_t`` > 0) gives ``[B, f h w, C pt p p]``. The features of a token are
    in the order (channel, frame, row, column) of the patch, the flattening of a convolution weight
    ``[D, C, pt, p, p]``, so a strided convolution's weight reshaped is the matching projection.

    Args:
        x: the latent, rank 4 (image) or 5 (video), sizes multiples of the patch.
        patch: the spatial patch size.
        patch_t: the temporal patch size of a video (default 0, an image).
    Returns:
        Tensor [B, tokens, features].
    Example:
        import torch
        from truestar import nn

        x = torch.arange(2 * 3 * 4 * 6, dtype=torch.float64).reshape(2, 3, 4, 6)
        tok = nn.to_patches(x, 2)
        assert tok.shape == (2, 6, 12)
        assert torch.equal(tok[0, 1], x[0, :, 0:2, 2:4].reshape(-1))      # row 0, column 1
        assert torch.equal(nn.from_patches(tok, x, 2, 3), x)
    """
    B = x.shape[0]
    C = x.shape[1]
    if patch_t == 0:
        h = x.shape[2] // patch
        w = x.shape[3] // patch
        y = ops.reshape(x, [B, C, h, patch, w, patch])
        y = ops.permute(y, [0, 2, 4, 1, 3, 5])
        return ops.reshape(y, [B, h * w, C * patch * patch])
    f = x.shape[2] // patch_t
    h = x.shape[3] // patch
    w = x.shape[4] // patch
    y = ops.reshape(x, [B, C, f, patch_t, h, patch, w, patch])
    y = ops.permute(y, [0, 2, 4, 6, 1, 3, 5, 7])
    return ops.reshape(y, [B, f * h * w, C * patch_t * patch * patch])


@inline
def from_patches(tokens, like, patch, channels, patch_t=0):
    """Put patch tokens back into a latent: the inverse of ``to_patches`` with ``channels`` output channels
    and the spatial (and frame) sizes of ``like``. Token features are read in the order (channel, frame,
    row, column) of the patch, as ``to_patches`` writes them.

    Args:
        tokens: [B, tokens, channels * pt * p * p].
        like: a latent whose sizes give the grid (the model's input).
        patch: the spatial patch size.
        channels: output channels.
        patch_t: the temporal patch size of a video (default 0, an image).
    Returns:
        Tensor [B, channels, ...] with the spatial (and frame) sizes of ``like``.
    Example:
        import torch
        from truestar import nn

        x = torch.randn(1, 2, 2, 4, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        assert torch.equal(nn.from_patches(nn.to_patches(x, 2, 1), x, 2, 2, 1), x)
    """
    B = tokens.shape[0]
    if patch_t == 0:
        h = like.shape[2] // patch
        w = like.shape[3] // patch
        y = ops.reshape(tokens, [B, h, w, channels, patch, patch])
        y = ops.permute(y, [0, 3, 1, 4, 2, 5])
        return ops.reshape(y, [B, channels, like.shape[2], like.shape[3]])
    f = like.shape[2] // patch_t
    h = like.shape[3] // patch
    w = like.shape[4] // patch
    y = ops.reshape(tokens, [B, f, h, w, channels, patch_t, patch, patch])
    y = ops.permute(y, [0, 4, 1, 5, 2, 6, 3, 7])
    return ops.reshape(y, [B, channels, like.shape[2], like.shape[3], like.shape[4]])


@layer
class VeloTime(Layer):
    """Timestep features to a width ``dim`` conditioning vector: sinusoidal features of width ``freq_dim``,
    then Linear, SiLU, Linear.

    Args:
        dim: output width.
        freq_dim: width of the sinusoidal features, even (default 256).
        max_period: longest period of the features (default 10000.0).
        scale: the timestep is multiplied by this before the features (default 1000.0, so a flow matching t in
            [0, 1] gets the frequencies of a step count in [0, 1000]).
        dtype: dtype of the parameters (default "f32").
        The call is ``emb(p, t)`` with t [B].
    Returns:
        ``emb(p, t)`` returns [B, dim]. ``init(seed)`` gives ``{"fc1": Linear(freq_dim, dim), "fc2": Linear(dim,
        dim)}`` trees.
    Example:
        import torch
        from truestar import nn

        emb = nn.VeloTime(8, freq_dim=16, dtype="f64")
        p = emb.init(seed=0)
        c = emb(p, torch.tensor([0.1, 0.9], dtype=torch.float64))
        assert c.shape == (2, 8)
    """

    dim: int
    freq_dim: int = 256
    max_period: float = 10000.0
    scale: float = 1000.0
    dtype: str = "f32"

    def __post_init__(self):
        if self.freq_dim % 2:
            raise _config_error(f"[TS023] VeloTime needs an even freq_dim, got {self.freq_dim}")

    def children(self):
        """The two projections.

        Returns:
            ``{"fc1": Linear(freq_dim, dim), "fc2": Linear(dim, dim)}``.
        """
        return {"fc1": Linear(self.freq_dim, self.dim, True, self.dtype), "fc2": Linear(self.dim, self.dim, True, self.dtype)}

    def forward(self, p, t):
        """Embed timesteps.

        Args:
            p: parameter tree ``{"fc1": ..., "fc2": ...}``.
            t: timesteps [B].
        Returns:
            Tensor [B, dim].
        """
        e = time_waves(t * self.scale, self.freq_dim, self.max_period, True, self.dtype)
        return self.fc2(p["fc2"], ops.silu(self.fc1(p["fc1"], e)))


@layer
class VeloPatch(Layer):
    """Patch tokens of a latent projected to width ``dim`` (``to_patches`` then a Linear, the same as a
    strided convolution with kernel = stride = patch).

    Args:
        channels: latent channels C.
        dim: token width.
        patch: spatial patch size.
        patch_t: temporal patch size of a video latent (default 0, an image latent).
        dtype: dtype of the parameters (default "f32").
        The call is ``emb(p, x)`` with x [B, C, H, W] (or [B, C, F, H, W]).
    Returns:
        ``emb(p, x)`` returns [B, tokens, dim]. ``init(seed)`` gives ``{"proj": {"w": [dim, C pt p p], "b": [dim]}}``.
    Example:
        import torch
        import torch.nn.functional as F
        from truestar import nn

        emb = nn.VeloPatch(3, 8, 2, dtype="f64")
        p = emb.init(seed=0)
        x = torch.randn(2, 3, 4, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        conv = F.conv2d(x, p["proj"]["w"].reshape(8, 3, 2, 2), p["proj"]["b"], stride=2)
        assert torch.allclose(emb(p, x), conv.flatten(2).transpose(1, 2))
    """

    channels: int
    dim: int
    patch: int
    patch_t: int = 0
    dtype: str = "f32"

    def children(self):
        """The projection of one patch.

        Returns:
            ``{"proj": Linear(channels * max(patch_t, 1) * patch * patch, dim)}``.
        """
        return {"proj": Linear(self.channels * max(self.patch_t, 1) * self.patch * self.patch, self.dim, True,
                               self.dtype)}

    def forward(self, p, x):
        """Cut x into patches and project them.

        Args:
            p: parameter tree ``{"proj": ...}``.
            x: latent [B, C, H, W] or [B, C, F, H, W].
        Returns:
            Tensor [B, tokens, dim].
        """
        return self.proj(p["proj"], to_patches(x, self.patch, self.patch_t))


@layer
class VeloBlock(Layer):
    """A diffusion transformer block with adaptive layer norm and zero initialized gates (adaLN-Zero):
    from the conditioning vector c, ``ada(silu(c))`` gives shift, scale and gate for the attention and the
    MLP; ``x += gate1 attn(shift_scale(norm(x), shift1, scale1))``, then the same with the MLP. The norms
    have no parameters (eps 1e-6). The modulation projection starts at zero, so a fresh block is the
    identity.

    Args:
        dim: token width.
        heads: attention heads (non causal, full attention over the tokens).
        mlp_ratio: MLP width over ``dim`` (default 4.0).
        dtype: dtype of the parameters (default "f32").
        The call is ``blk(p, x, c)`` with x [B, N, dim] and c [B, dim].
    Returns:
        ``blk(p, x, c)`` returns [B, N, dim]. ``init(seed)`` gives ``{"ada_w": zeros [6 dim, dim], "ada_b": zeros [6
        dim], "attn": ..., "mlp": ...}``.
    Example:
        import torch
        from truestar import nn

        blk = nn.VeloBlock(8, 2, dtype="f64")
        p = blk.init(seed=0)
        x = torch.randn(2, 5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        c = torch.randn(2, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
        assert torch.equal(blk(p, x, c), x)                    # zero gates: the identity at init
        q = blk.init(seed=0, rules={"ada_*": nn.normal(0.1)})
        assert not torch.equal(blk(q, x, c), x)
    """

    dim: int
    heads: int
    mlp_ratio: float = 4.0
    dtype: str = "f32"

    def params(self):
        """The adaptive norm projection (zero initialized).

        Returns:
            ``{"ada_w": Param([6 dim, dim], zeros), "ada_b": Param([6 dim], zeros)}``.
        """
        return {"ada_w": Param((6 * self.dim, self.dim), zeros), "ada_b": Param((6 * self.dim,), zeros)}

    def children(self):
        """Attention and MLP.

        Returns:
            ``{"attn": MultiHeadAttention(dim, heads), "mlp": MLP(dim, int(dim * mlp_ratio), act="gelu_tanh")}``.
        """
        return {"attn": MultiHeadAttention(self.dim, self.heads, None, False, True, self.dtype),
                "mlp": MLP(self.dim, int(self.dim * self.mlp_ratio), None, "gelu_tanh", 0.0, True, self.dtype)}

    def forward(self, p, x, c):
        """One block.

        Args:
            p: parameter tree.
            x: tokens [B, N, dim].
            c: conditioning [B, dim].
        Returns:
            Tensor [B, N, dim].
        """
        D = self.dim
        B = x.shape[0]
        m = ops.linear(ops.silu(c), p["ada_w"], p["ada_b"])
        sh1, sc1, g1, sh2, sc2, g2 = ops.chunk(m, 6, -1)
        h = shift_scale(ops.layer_norm(x, [D], None, None, 1e-6), sh1, sc1)
        x = x + ops.reshape(g1, [B, 1, D]) * self.attn(p["attn"], h)
        h = shift_scale(ops.layer_norm(x, [D], None, None, 1e-6), sh2, sc2)
        return x + ops.reshape(g2, [B, 1, D]) * self.mlp(p["mlp"], h)


@layer
class Veloformer(Layer):
    """A diffusion transformer over image or video latents: patch tokens plus fixed sine and cosine
    positions (computed in the program for the input's grid), a timestep conditioning vector (plus a
    class embedding with ``classes`` > 0), ``depth`` adaLN-Zero blocks, a final norm scaled and shifted by the conditioning and a
    zero initialized projection back to patches. Predicts a velocity of the input's shape (``channels``
    output channels).

    Args:
        channels: latent channels C (in and out).
        dim: token width (a multiple of 4 for images, of 6 for video).
        depth: number of blocks.
        heads: attention heads.
        patch: spatial patch size.
        patch_t: temporal patch size (default 0: image latents [B, C, H, W]; > 0: video [B, C, F, H, W]).
        mlp_ratio: MLP width over ``dim`` (default 4.0).
        classes: number of class labels for class conditioning (default 0, none).
        freq_dim: width of the timestep features (default 256).
        dtype: dtype of the parameters (default "f32").
        The call is ``net(p, x, t)`` or ``net(p, x, t, y)`` with t [B] in [0, 1] and y int64 class ids [B].
    Returns:
        ``net(p, x, t)`` returns a tensor of the shape of x. ``init(seed)`` gives the parameter tree; the block
        gates and the final projection start at zero (``rules=`` overrides them).
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        net = nn.Veloformer(channels=2, dim=8, depth=1, heads=2, patch=2, freq_dim=8, dtype="f64")
        p = net.init(seed=0, rules={"*ada*": nn.normal(0.05), "final.*": nn.normal(0.05)})

        @truestar.native
        def velocity(p: net.spec, x: Tensor["B", 2, "2*h", "2*w", "f64"], t: Tensor["B", "f64"]):
            return net(p, x, t)

        x = torch.randn(3, 2, 4, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        t = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
        assert torch.allclose(velocity(p, x, t), net(p, x, t), atol=1e-12)
        y = velocity(p, torch.zeros(1, 2, 8, 2, dtype=torch.float64), t[:1])    # another resolution, same program
        assert y.shape == (1, 2, 8, 2)
    """

    channels: int
    dim: int
    depth: int
    heads: int
    patch: int
    patch_t: int = 0
    mlp_ratio: float = 4.0
    classes: int = 0
    freq_dim: int = 256
    dtype: str = "f32"

    def __post_init__(self):
        q = 6 if self.patch_t else 4
        if self.dim % q or self.dim % self.heads:
            raise _config_error(f"[TS023] Veloformer needs dim a multiple of {q} and of heads, got dim={self.dim}, "
                                f"heads={self.heads}")

    def params(self):
        """The final adaptive norm projection (zero initialized).

        Returns:
            ``{"final_ada_w": Param([2 dim, dim], zeros), "final_ada_b": Param([2 dim], zeros)}``.
        """
        return {"final_ada_w": Param((2 * self.dim, self.dim), zeros), "final_ada_b": Param((2 * self.dim,), zeros)}

    def children(self):
        """Patch embedding, timestep (and class) embedding, the blocks and the final projection.

        Returns:
            ``{"embed": VeloPatch, "time": VeloTime, "label": Embedding (classes > 0), "block<i>": VeloBlock,
            "final": zero initialized Linear(dim, C pt p p)}``.
        """
        out = {"embed": VeloPatch(self.channels, self.dim, self.patch, self.patch_t, self.dtype),
               "time": VeloTime(self.dim, self.freq_dim, 10000.0, 1000.0, self.dtype)}
        if self.classes:
            out["label"] = Embedding(self.classes, self.dim, 0.02, self.dtype)
        for i in range(self.depth):
            out[f"block{i}"] = VeloBlock(self.dim, self.heads, self.mlp_ratio, self.dtype)
        out["final"] = _ZeroLinear(self.dim, self.channels * max(self.patch_t, 1) * self.patch * self.patch, self.dtype)
        return out

    def forward(self, p, x, t, y=None):
        """Predict the velocity at (x, t).

        Args:
            p: parameter tree.
            x: latent [B, C, H, W] (or [B, C, F, H, W]).
            t: timesteps [B].
            y: class ids [B] (int64), only with ``classes`` > 0 (default None).
        Returns:
            Tensor of the shape of x.
        """
        D = self.dim
        tok = self.embed(p["embed"], x)
        if self.patch_t == 0:
            pos = grid_waves(x.shape[2] // self.patch, x.shape[3] // self.patch, D, None, self.dtype)
        else:
            pos = grid_waves(x.shape[3] // self.patch, x.shape[4] // self.patch, D, x.shape[2] // self.patch_t,
                                   self.dtype)
        h = tok + ops.reshape(pos, [1, tok.shape[1], D])
        c = self.time(p["time"], t)
        if self.classes:
            c = c + self.label(p["label"], y)
        for i in range(self.depth):
            k = "block" + str(i)
            h = self.parts[k](p[k], h, c)
        m = ops.linear(ops.silu(c), p["final_ada_w"], p["final_ada_b"])
        sh, sc = ops.chunk(m, 2, -1)
        h = shift_scale(ops.layer_norm(h, [D], None, None, 1e-6), sh, sc)
        out = self.final(p["final"], h)
        return from_patches(out, x, self.patch, self.channels, self.patch_t)


@layer
class _ZeroLinear(Layer):
    """A Linear whose weight and bias start at zero."""

    d_in: int
    d_out: int
    dtype: str = "f32"

    def params(self):
        """Zero weight and bias.

        Returns:
            ``{"w": Param([d_out, d_in], zeros), "b": Param([d_out], zeros)}``.
        """
        return {"w": Param((self.d_out, self.d_in), zeros), "b": Param((self.d_out,), zeros)}

    def forward(self, p, x):
        """x W^T + b.

        Args:
            p: ``{"w", "b"}``.
            x: [..., d_in].
        Returns:
            [..., d_out].
        """
        return ops.linear(x, p["w"], p["b"])


__all__ = ["Veloformer", "VeloBlock", "VeloPatch", "VeloTime", "flow_interpolate", "flow_matching_loss",
           "flow_timesteps", "shift_scale", "to_patches", "grid_waves", "time_waves", "from_patches"]
