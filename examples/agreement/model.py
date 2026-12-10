"""Agreement is not correctness: a planted kernel bug that is wrong the same way on every device.

    python examples/agreement/demo.py                # hashes on every device here, then the check
    truestar check examples/agreement/model.py       # the check alone

The model is two linear layers that run on a hand written "kernel", registered as the custom op
``agreement_demo::tiled_linear``. The kernel walks K in tiles of 32 and, like many real kernels,
has a tail bug: when K is not a multiple of 32 it drops the last partial tile. Its arithmetic is
fixed order and correctly rounded (one float64 multiply and one float64 add per term in increasing
K order, one rounding to the model dtype at the end), so it gives the same bits on every device
and every thread count. Output hashes therefore agree everywhere, and every hash is wrong.

``fc1`` has K = 64 (two full tiles): the kernel is right there. ``fc2`` has K = 100 (three tiles
and a tail of 4): the kernel ignores 4 of the 100 terms. ``truestar check`` compares every module
with the float64 reference, refuses the model and names ``fc2`` and the op
``agreement_demo.tiled_linear.default``.

Like most kernel libraries, the op falls back to plain PyTorch math for float64, a dtype its fast
path does not handle; that fallback is the reference the check compares with.
"""
import os

import torch
from torch import nn

TILE = 32
# AGREEMENT_DEMO_FIXED=1 visits the tail tile: the same model with the kernel fixed (the check passes)
FIXED = os.environ.get("AGREEMENT_DEMO_FIXED") == "1"


@torch.library.custom_op("agreement_demo::tiled_linear", mutates_args=())
def tiled_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """x @ weight.T + bias. float64 runs plain PyTorch math; other dtypes run the tiled kernel."""
    if x.dtype == torch.float64:
        return torch.nn.functional.linear(x, weight, bias)
    k_total = x.shape[-1]
    k_done = k_total if FIXED else k_total - k_total % TILE  # BUG: the tail tile is never visited
    x64, w64 = x.to(torch.float64), weight.to(torch.float64)
    acc = torch.zeros(x.shape[:-1] + (weight.shape[0],), dtype=torch.float64, device=x.device)
    for k in range(k_done):
        acc = acc + x64[..., k:k + 1] * w64[:, k]
    return (acc + bias.to(torch.float64)).to(x.dtype)


@tiled_linear.register_fake
def _(x, weight, bias):
    return x.new_empty(x.shape[:-1] + (weight.shape[0],))


class TiledLinear(nn.Linear):
    """nn.Linear whose forward calls the tiled kernel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tiled_linear(x, self.weight, self.bias)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = TiledLinear(64, 100)   # K = 64: two full tiles, correct
        self.act = nn.ReLU()
        self.fc2 = TiledLinear(100, 10)   # K = 100: three tiles and a tail of 4, wrong

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def get_model():
    torch.manual_seed(0)
    return Model().eval()


def get_inputs():
    torch.manual_seed(1)
    return torch.randn(16, 64)
