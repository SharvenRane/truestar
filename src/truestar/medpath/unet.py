"""A small 2D U-Net written with truestar.nn, compiled by Truestar (docs/MEDPATH.md).

Author: Sharven Rane, 2026-12-06. The architecture is the public U-Net of Ronneberger, Fischer and
Brox (MICCAI 2015, arXiv 1505.04597), scaled down to two pooling levels: two 3x3 convolutions with ReLU per level, max
pooling down, nearest upsampling and a 1x1 convolution up, skip concatenation, and a softmax over
the classes at the end. Weights come from ``nn.init(seed)`` or from a parameter file
(``truestar.nn.load_params``); no pretrained weights ship with Truestar.
"""


from typing import Optional

import numpy as np

from .. import nn, ops
from ..frontend import Tensor


class UNet2d:
    """A 2D U-Net whose forward pass is one compiled Truestar program; outputs class probabilities.

    Args:
        in_channels: image channels.
        classes: output classes.
        width: channels of the first level (doubled per level).
        patch: (height, width) of the inputs it is compiled for; each divisible by 4.
        executor: "cpu", "cuda" or a CompiledExecutor (default "cpu", float32).
        params: a parameter tree (default ``init(seed)``).
        seed: seed of the initialization.
        zero_bias: set every bias of the initialized weights to 0 (default False).
        head_gain: multiply the initialized last layer's weight by this (default 1). Untrained seeded
            weights give near constant probabilities dominated by the biases; zero_bias with a gain
            of about 30 makes them follow the image, which exercises the labels, regions and boxes
            in tests and demos. Neither touches weights passed in ``params``.
    """

    def __init__(self, in_channels: int = 1, classes: int = 3, width: int = 8, patch=(64, 64),
                 executor="cpu", params: Optional[dict] = None, seed: int = 0, zero_bias: bool = False,
                 head_gain: float = 1.0):
        import truestar
        from ..compiler import CompiledExecutor

        depth = 2
        self.classes = classes
        self.patch = tuple(patch)
        down, up = [], []
        c = in_channels
        for i in range(depth + 1):
            w = width * 2 ** i
            down.append(nn.Sequential(nn.Conv2d(c, w, 3, padding=1), nn.ReLU(), nn.Conv2d(w, w, 3, padding=1),
                                      nn.ReLU()))
            c = w
        for i in range(depth - 1, -1, -1):
            w = width * 2 ** i
            up.append((nn.Conv2d(c, w, 1), nn.Sequential(nn.Conv2d(2 * w, w, 3, padding=1), nn.ReLU(),
                                                         nn.Conv2d(w, w, 3, padding=1), nn.ReLU())))
            c = w
        head = nn.Conv2d(c, classes, 1)
        resize = nn.Upsample(2)
        self.layers = {"down": down, "up": up, "head": head}
        spec = {"down": {str(i): m.spec for i, m in enumerate(down)},
                "up": {str(i): {"proj": a.spec, "block": b.spec} for i, (a, b) in enumerate(up)},
                "head": head.spec}
        if params is None:
            params = {"down": {str(i): m.init(seed=seed * 1000 + i) for i, m in enumerate(down)},
                      "up": {str(i): {"proj": a.init(seed=seed * 1000 + 100 + i), "block": b.init(seed=seed * 1000 + 200 + i)}
                             for i, (a, b) in enumerate(up)},
                      "head": head.init(seed=seed * 1000 + 300)}
            if zero_bias:
                params = _zero_bias(params)
            params["head"]["w"] = params["head"]["w"] * head_gain
        self.params = params
        ex = CompiledExecutor(executor, "float32") if isinstance(executor, str) else executor
        self.executor = ex
        H, W = self.patch

        @truestar.native(executor=ex)
        def forward(p: spec, x: Tensor["B", in_channels, H, W]):
            s0 = down[0](p["down"]["0"], x)
            s1 = down[1](p["down"]["1"], ops.max_pool2d(s0, 2))
            h = down[2](p["down"]["2"], ops.max_pool2d(s1, 2))
            h = up[0][0](p["up"]["0"]["proj"], resize(h))
            h = up[0][1](p["up"]["0"]["block"], ops.cat([s1, h], 1))
            h = up[1][0](p["up"]["1"]["proj"], resize(h))
            h = up[1][1](p["up"]["1"]["block"], ops.cat([s0, h], 1))
            return ops.softmax(head(p["head"], h), dim=1)

        self.forward = forward

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Class probabilities for a batch of patches.

        Args:
            x: float32 [B, in_channels, H, W] (NumPy).
        Returns:
            float32 [B, classes, H, W] (NumPy).
        """
        import torch

        dev = getattr(self.executor, "device", "cpu")
        xt = torch.from_numpy(np.ascontiguousarray(x, np.float32))
        p = self.params
        if str(dev) != "cpu":
            xt = xt.to(dev)
            p = _to(p, dev)
        return self.forward(p, xt).detach().cpu().numpy()


def _to(tree, dev):
    if isinstance(tree, dict):
        return {k: _to(v, dev) for k, v in tree.items()}
    return tree.to(dev)


def _zero_bias(tree):
    import torch

    if isinstance(tree, dict):
        return {k: (torch.zeros_like(v) if k == "b" and not isinstance(v, dict) else _zero_bias(v))
                for k, v in tree.items()}
    return tree
