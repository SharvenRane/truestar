"""A small 3D U-Net written with truestar.nn and compiled by Truestar (docs/MEDPATH.md, plan 0.4 item 12).

Author: Sharven Rane, 2026-12-07. The architecture is the public volumetric U-Net of Cicek,
Abdulkadir, Lienkamp, Brox and Ronneberger (MICCAI 2016, arXiv 1606.06650), scaled down: two
3x3x3 convolutions with ReLU per level, 2x2x2 max pooling down, nearest doubling and a 1x1x1
convolution up, skip concatenation, and a softmax over the classes. Written for this file from the
paper's description; the layers are Truestar's own (``nn.Conv3d`` is a sum of 2D convolutions over the
depth taps, ``nn.MaxPool3d`` a 2D pool and a maximum over depth). No pretrained weights ship.
"""

from typing import Optional

import numpy as np

from .. import nn, ops
from ..nn.core import inline
from ..frontend import Tensor


@inline
def _double(x, d: int):
    """Nearest doubling of dim d: output i reads input i // 2 (indices are exact integers)."""
    n = x.shape[d]
    src = ops.cast(ops.cast(ops.arange(2 * n), x.dtype) * 0.5, "i64")
    return ops.index_select(x, d, src)


@inline
def double3(x):
    """Nearest doubling of the last three dims of [N, C, D, H, W]."""
    return _double(_double(_double(x, 2), 3), 4)


class UNet3d:
    """A 3D U-Net whose forward pass is one compiled Truestar program; outputs class probabilities.

    Args:
        in_channels: image channels.
        classes: output classes.
        width: channels of the first level (doubled per level).
        patch: (depth, height, width) of the inputs it is compiled for; each divisible by 4.
        executor: "cpu", "cuda" or a CompiledExecutor (default "cpu", float32, deterministic).
        params: a parameter tree (default ``init(seed)``).
        seed: seed of the initialization.
        zero_bias: set every bias of the initialized weights to 0 (default False).
        head_gain: multiply the initialized last layer's weight by this (default 1); with zero_bias, a
            gain of about 30 makes untrained probabilities follow the image (tests and demos only).
    Raises:
        TS2292: a patch side that is not a multiple of 4.
    """

    def __init__(self, in_channels: int = 1, classes: int = 3, width: int = 4, patch=(16, 16, 16),
                 executor="cpu", params: Optional[dict] = None, seed: int = 0, zero_bias: bool = False,
                 head_gain: float = 1.0):
        import truestar
        from ..compiler import CompiledExecutor
        from .prep import PrepError
        from .unet import _zero_bias

        if len(patch) != 3 or any(p % 4 for p in patch):
            raise PrepError(f"[TS2292] a UNet3d patch is three sides, each a multiple of 4, got {tuple(patch)}")
        self.classes = classes
        self.patch = tuple(patch)
        levels = 3
        down, up = [], []
        c = in_channels
        for i in range(levels):
            w = width * 2 ** i
            down.append(nn.Sequential(nn.Conv3d(c, w, 3, padding=1), nn.ReLU(), nn.Conv3d(w, w, 3, padding=1),
                                      nn.ReLU()))
            c = w
        for i in range(levels - 2, -1, -1):
            w = width * 2 ** i
            up.append((nn.Conv3d(c, w, 1), nn.Sequential(nn.Conv3d(2 * w, w, 3, padding=1), nn.ReLU(),
                                                         nn.Conv3d(w, w, 3, padding=1), nn.ReLU())))
            c = w
        head = nn.Conv3d(c, classes, 1)
        pool = nn.MaxPool3d(2)
        spec = {"down": {str(i): m.spec for i, m in enumerate(down)},
                "up": {str(i): {"proj": a.spec, "block": b.spec} for i, (a, b) in enumerate(up)},
                "head": head.spec}
        if params is None:
            params = {"down": {str(i): m.init(seed=seed * 1000 + i) for i, m in enumerate(down)},
                      "up": {str(i): {"proj": a.init(seed=seed * 1000 + 100 + i),
                                      "block": b.init(seed=seed * 1000 + 200 + i)} for i, (a, b) in enumerate(up)},
                      "head": head.init(seed=seed * 1000 + 300)}
            if zero_bias:
                params = _zero_bias(params)
            params["head"]["w"] = params["head"]["w"] * head_gain
        self.params = params
        ex = CompiledExecutor(executor, "float32", deterministic=True) if isinstance(executor, str) else executor
        self.executor = ex
        D, H, W = self.patch

        @truestar.native(executor=ex)
        def forward(p: spec, x: Tensor["B", in_channels, D, H, W]):
            s0 = down[0](p["down"]["0"], x)
            s1 = down[1](p["down"]["1"], pool(s0))
            h = down[2](p["down"]["2"], pool(s1))
            h = up[0][0](p["up"]["0"]["proj"], double3(h))
            h = up[0][1](p["up"]["0"]["block"], ops.cat([s1, h], 1))
            h = up[1][0](p["up"]["1"]["proj"], double3(h))
            h = up[1][1](p["up"]["1"]["block"], ops.cat([s0, h], 1))
            return ops.softmax(head(p["head"], h), dim=1)

        self.forward = forward
        self._dev_params = {}

    def __call__(self, x):
        """Class probabilities for a batch of patches.

        Args:
            x: float32 [B, in_channels, D, H, W], a NumPy array (returns NumPy) or a torch tensor
                (returns a torch tensor on the executor's device).
        Returns:
            float32 [B, classes, D, H, W].
        """
        import torch

        from .unet import _to

        dev = str(getattr(self.executor, "device", "cpu"))
        as_numpy = not isinstance(x, torch.Tensor)
        xt = torch.from_numpy(np.ascontiguousarray(x, np.float32)) if as_numpy else x
        p = self.params
        if dev != "cpu":
            xt = xt.to(dev)
            if dev not in self._dev_params:
                self._dev_params[dev] = _to(p, dev)
            p = self._dev_params[dev]
        y = self.forward(p, xt).detach()
        return y.cpu().numpy() if as_numpy else y
