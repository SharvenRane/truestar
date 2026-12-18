"""max_pool2d_grad as two kernels (2026-11-30): each window's winner once, then each cell gathers the
cotangent of the windows it won. Same bits as the one kernel form (conv_rules.POOL_WINNERS off), on ties,
NaN windows and padded windows, and the cell kernel no longer recomputes window maxima."""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_poolwin_"))

from truestar.compiler import compile_program  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])
POOLS = [dict(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
         dict(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False),
         dict(kernel_size=[3, 2], stride=[1, 2], padding=[1, 0], dilation=[2, 1], ceil_mode=False)]


def _program(attrs, H, W, OH, OW):
    b = Builder("pool_winners")
    x = b.input("x", torch.float32, ("B", 3, H, W))
    u = b.input("u", torch.float32, ("B", 3, OH, OW))
    d = b.op("max_pool2d_grad", x, u, **attrs)
    return b.build([d])


def _data(attrs, seed):
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 4, (2, 3, 11, 10), generator=g).float()        # many exact ties
    x[0, 0, 0, 0] = float("nan")
    x[1, 2, 5, 5] = -float("inf")
    y = F.max_pool2d(torch.nan_to_num(x), attrs["kernel_size"], attrs["stride"], attrs["padding"], attrs["dilation"])
    u = torch.randn(y.shape, generator=g)
    return x, u


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("attrs", POOLS)
def test_winner_kernel_keeps_the_bits_of_the_one_kernel_form(attrs, device, monkeypatch):
    """Fails before: one kernel (the winners kernel does not exist, conv_rules.POOL_WINNERS is not
    read). After: one kernel more (the winners), the same output bits."""
    x, u = _data(attrs, 0)
    prog = _program(attrs, x.shape[2], x.shape[3], u.shape[2], u.shape[3])
    xs = [x.to(device), u.to(device)]
    monkeypatch.setattr("truestar.compiler.conv_rules.POOL_WINNERS", False)
    one = compile_program(prog, device, "float32")
    monkeypatch.setattr("truestar.compiler.conv_rules.POOL_WINNERS", True)
    two = compile_program(prog, device, "float32")
    assert two.num_kernels == one.num_kernels + 1
    a, b = one(xs)[0], two(xs)[0]
    assert torch.equal(a.isnan(), b.isnan()) and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))
