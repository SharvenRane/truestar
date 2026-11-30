"""Reference correctness follow ups of the 2026-11-25 audit (r1 review of 3e6724a).

IR-1: nearest upsample picks ATen's source pixel: float32 index arithmetic for float32 tensors
(in=26, out=44 picks 12, float64 math picks 13), the float64 rule for float64 tensors (3e6724a
had moved those to float32 too, which broke (26, 44) and (2, 82) in float64), and a scale factor
is honored (1 / factor, not in / out).

IR-2: the gradient of a vector norm at a zero vector is 0 (torch), not NaN, through a dedicated
rule; the forward value of a zero vector's norm is exactly 0 (3e6724a clamped it to 1e-38).
"""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from truestar import ir
from truestar.ir.autodiff import grad

F64 = torch.float64


class _Up(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.kw = kw

    def forward(self, x):
        return F.interpolate(x, mode="nearest", **self.kw)


@pytest.mark.parametrize("dt", [torch.float32, F64])
@pytest.mark.parametrize("shape,kw", [((1, 1, 26), dict(size=44)), ((1, 1, 30), dict(size=22)),
                                      ((1, 1, 2), dict(size=82)), ((1, 1, 7), dict(scale_factor=1.7)),
                                      ((1, 2, 26, 30), dict(size=(44, 22))),
                                      ((1, 1, 9, 7), dict(scale_factor=(1.7, 2.9)))],
                         ids=["26_44", "30_22", "2_82", "factor1d", "2d_26x30", "factor2d"])
def test_nearest_upsample_picks_atens_pixel(dt, shape, kw):
    n = 1
    for s in shape:
        n *= s
    x = torch.arange(n, dtype=dt).reshape(shape)
    m = _Up(**kw)
    (y,) = ir.run(ir.import_module(m, (x,)), x)
    assert torch.equal(y.to(dt), m(x))


def test_nearest_index_sweep_matches_torch():
    """Every in < 40, out < 90 in 1d (float32 and float64) and 2d float32."""
    from truestar.ir.importer_extra import _nearest_index
    for dt in (torch.float32, F64):
        for i in range(1, 40):
            src = torch.arange(i, dtype=dt)
            for o in range(1, 90):
                want = F.interpolate(src.reshape(1, 1, i), size=o).reshape(-1).long()
                assert torch.equal(_nearest_index(i, o, None, dt, 1), want), (dt, i, o)
                if dt == torch.float32:
                    want2 = F.interpolate(src.reshape(1, 1, 1, i), size=(1, o)).reshape(-1).long()
                    assert torch.equal(_nearest_index(i, o, None, dt, 2), want2), (i, o)


def _norm_prog(shape, ord_, dims, keepdim):
    b = ir.Builder("norm")
    x = b.input("x", F64, shape)
    y = b.op("vector_norm", x, ord=ord_, dims=dims, keepdim=keepdim)
    return b.build([y])


@pytest.mark.parametrize("ord_", [2.0, 3.0, 1.0, 1.5])
@pytest.mark.parametrize("keepdim", [False, True])
def test_vector_norm_grad_is_zero_at_a_zero_row(ord_, keepdim):
    xv = torch.randn(4, 6, dtype=F64, generator=torch.Generator().manual_seed(0))
    xv[1] = 0.0                       # a zero row: norm 0
    xv[2, 3] = 0.0                    # one zero entry in a nonzero row
    prog = _norm_prog((4, 6), ord_, [1], keepdim)
    gp = grad(prog, ["x"], seed="ones")
    y, gx = ir.run(gp, xv)
    xr = xv.clone().requires_grad_(True)
    w = torch.linalg.vector_norm(xr, ord=ord_, dim=1, keepdim=keepdim)
    (gw,) = torch.autograd.grad(w.sum(), xr)
    assert y[1 if not keepdim else (1, 0)].item() == 0.0          # exactly 0, not sqrt(tiny)
    assert torch.isfinite(gx).all()
    assert torch.allclose(gx, gw, rtol=1e-12, atol=1e-15)
    assert torch.equal(gx[1], torch.zeros(6, dtype=F64))


def test_normalize_with_a_zero_row_trains_like_torch():
    class Norm(nn.Module):
        def forward(self, x):
            return F.normalize(x, dim=-1).sum()

    xv = torch.randn(3, 5, dtype=F64, generator=torch.Generator().manual_seed(1))
    xv[0] = 0.0
    prog = ir.import_module(Norm(), (xv,))
    gp = grad(prog, [prog.inputs[0].name], seed="ones")
    _, gx = ir.run(gp, xv)
    xr = xv.clone().requires_grad_(True)
    (gw,) = torch.autograd.grad(Norm()(xr), xr)
    assert torch.isfinite(gx).all() and torch.allclose(gx, gw, rtol=1e-12, atol=1e-15)


def test_inf_norm_still_takes_the_lowering():
    xv = torch.randn(3, 5, dtype=F64, generator=torch.Generator().manual_seed(2))
    prog = _norm_prog((3, 5), float("inf"), [1], False)
    gp = grad(prog, ["x"], seed="ones")
    assert "vector_norm" not in [n.op for n in gp.nodes]
    _, gx = ir.run(gp, xv)
    xr = xv.clone().requires_grad_(True)
    (gw,) = torch.autograd.grad(torch.linalg.vector_norm(xr, ord=float("inf"), dim=1).sum(), xr)
    assert torch.allclose(gx, gw)
