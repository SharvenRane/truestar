"""Max and min reductions propagate NaN on every device, as PyTorch and the float64 reference do.

Triton's ``tl.max`` and ``tl.min`` combine with ``maxnum`` / ``minnum``, which return the number when
one side is NaN, so a GPU max over a row with a NaN gave the row's largest number (and a max pool
window with a NaN gave its largest number). A verified call refused it; a later call, after the
first call check, returned a finite wrong value. These tests feed NaN to every max/min reduction path
(single block, looped, unrolled, max pool, softmax's max) and compare the NaN pattern and the values
with the float64 reference, through the unverified call path too.
"""
import math

import pytest
import torch

from truestar import ir
from truestar.compiler import compile_program

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
F32 = torch.float32
NAN = float("nan")


def _same_nan_and_values(got, want):
    got, want = got.detach().cpu().double(), want.detach().cpu().double()
    assert got.shape == want.shape
    gn, wn = torch.isnan(got), torch.isnan(want)
    assert torch.equal(gn, wn), f"NaN at {gn.nonzero().tolist()} but the reference has {wn.nonzero().tolist()}"
    assert torch.equal(got[~gn], want[~wn])


def _rows(n, size, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, size, generator=g, dtype=F32)
    x[1, size // 2] = NAN              # one NaN in the middle of a row
    x[2, 0] = NAN                      # one at the start
    x[3, size - 1] = NAN               # one at the end (last block of a looped row)
    x[4, :] = NAN                      # a whole row
    x[5, :] = -math.inf                # no NaN, all -inf: the max is -inf, not NaN
    return x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", ["amax", "amin"])
@pytest.mark.parametrize("size", [5, 37, 4096])     # unrolled, one block, looped over blocks
def test_max_and_min_over_a_row_with_nan_are_nan(device, op, size):
    b = ir.Builder(f"{op}_nan")
    x = b.input("x", F32, (8, size))
    prog = b.build([b.op(op, x, dims=[1], keepdim=False)])
    xv = _rows(8, size)
    want = ir.run(prog, xv.double())[0]
    cp = compile_program(prog, device, "float32")
    for _ in range(3):                 # the first (checked) call and two later ones
        _same_nan_and_values(cp([xv.to(device)])[0], want)
    assert not cp.report.fallbacks


@pytest.mark.parametrize("device", DEVICES)
def test_max_pool_window_with_nan_is_nan(device):
    b = ir.Builder("pool_nan")
    x = b.input("x", F32, (2, 3, 8, 8))
    prog = b.build([b.op("max_pool2d", x, kernel_size=[2, 2], stride=[2, 2])])
    g = torch.Generator().manual_seed(1)
    xv = torch.randn(2, 3, 8, 8, generator=g, dtype=F32)
    xv[0, 0, 1, 1] = NAN
    xv[1, 2, 6, 7] = NAN
    xv[0, 1, 4:6, 4:6] = NAN
    want = ir.run(prog, xv.double())[0]
    cp = compile_program(prog, device, "float32")
    for _ in range(3):
        _same_nan_and_values(cp([xv.to(device)])[0], want)
    assert int(torch.isnan(want).sum()) == 3


@pytest.mark.parametrize("device", DEVICES)
def test_softmax_of_a_row_with_nan_is_nan_on_that_row_only(device):
    b = ir.Builder("softmax_nan")
    x = b.input("x", F32, (8, 64))
    prog = b.build([b.op("softmax", x, dim=-1)])
    xv = _rows(8, 64)
    xv[5, :] = 0.0                     # softmax of an all -inf row is NaN in torch; keep it finite here
    want = ir.run(prog, xv.double())[0]
    cp = compile_program(prog, device, "float32")
    got = cp([xv.to(device)])[0].cpu()
    assert torch.equal(torch.isnan(got), torch.isnan(want))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op,attrs", [("relu", {}), ("clamp", {"min": -0.5, "max": 0.5})])
def test_relu_and_clamp_of_nan_are_nan(device, op, attrs):
    """relu and clamp lower to an elementwise max / min with a constant: NaN stays NaN, as in torch."""
    b = ir.Builder(f"{op}_nan")
    x = b.input("x", F32, (4, 33))
    prog = b.build([b.op(op, b.op("mul", x, x), **attrs)])   # a kernel of its own, not a bare copy
    xv = _rows(8, 33)[:4].contiguous()      # rows 1 to 3 hold a NaN
    want = ir.run(prog, xv.double())[0].float()      # x * x rounds once to float32; relu and clamp are exact
    cp = compile_program(prog, device, "float32")
    for _ in range(2):
        _same_nan_and_values(cp([xv.to(device)])[0], want)
