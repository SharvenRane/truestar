"""A pointwise kernel that reads an input along its rows (a channels last copy) runs a square block.

The default pointwise tile gives each program POINTWISE_ELEMS elements along the lane. For a copy of
an [N, C, H, W] value as [N, H, W, C] the lane is C, the input is contiguous along the pixels, and
a program of BR 1, BC 512 read 512 elements of 512 sectors (resnet18's layer 4 weight relayout:
47.5 us on the L40S, 24.9 with the 16 x 64 block). The plan marks such a kernel
(TilePlan.transposed) and the default config is TRANSPOSE_TILE. A copy's bits cannot depend on its config; the CUDA test checks the values.
"""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_ttile_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def channels_last(C, H, W, batch=None, dtype="bfloat16"):
    g = Graph()
    x = g.input("x", (batch if batch is not None else K.sym("B"), C, H, W), dtype)
    y = g.transpose(g.transpose(x, 1, 2), 2, 3)        # [B, H, W, C]
    return g, {"y": y}


def plan_of(g, outs):
    (_, kern), = g.fuse(outs)
    return tb.generate(ir.canonicalize(kern)[0], {})[1]


@pytest.mark.parametrize("C,H,W", [(512, 7, 7), (256, 14, 14), (128, 28, 28), (64, 56, 56)])
def test_channels_last_copy_takes_the_square_tile(C, H, W):
    p = plan_of(*channels_last(C, H, W))
    assert p.kind == "tile" and not p.reduces
    assert p.transposed
    c = tb.default_config(p, {"s0": 32})
    br, bc, w = tb.TRANSPOSE_TILE
    assert c == dict(BR=br, BC=bc, num_warps=w)
    assert c["BR"] > 1 and c["BC"] <= C


def test_a_static_row_count_below_the_block_keeps_its_rows():
    p = plan_of(*channels_last(512, 1, 1, batch=2))
    c = tb.default_config(p, {})
    assert c["BR"] == 2 and c["BC"] == tb.TRANSPOSE_TILE[1]


def test_a_contiguous_pointwise_kernel_is_not_transposed():
    g = Graph()
    x = g.input("x", (K.sym("B"), 512, 7, 7), "bfloat16")
    p = plan_of(g, {"y": g.relu(x)})
    assert not p.transposed
    assert tb.default_config(p, {"s0": 32})["BC"] == min(tb.POINTWISE_ELEMS, 8)


@gpu
@pytest.mark.parametrize("C,H,W", [(512, 7, 7), (256, 14, 14), (96, 5, 9)])
def test_channels_last_copy_moves_every_value(C, H, W):
    g, outs = channels_last(C, H, W)
    f = g.compile(outs)
    for B in (1, 3, 32):
        x = torch.randn(B, C, H, W, device="cuda").bfloat16()
        y = f(x=x)
        y = y["y"] if isinstance(y, dict) else y
        assert torch.equal(y.view(torch.int16), x.permute(0, 2, 3, 1).contiguous().view(torch.int16))
