"""Conv2d dilation, Conv3d, 1D and 3D pools and adaptive pools in truestar.nn (2026-11-25): values and
gradients (input and parameters) against the torch.nn layer of the same name in float64, eager and
compiled from one definition, plus compiled CPU float32 against float64."""

import pytest
import torch
import torch.nn as tnn

import truestar
from truestar import Tensor, nn, ops

F64 = torch.float64
G = torch.Generator().manual_seed(0)


def _native(layer, xshape, yshape, dtype="f64"):
    """loss(p, x, r) = sum(layer(p, x) * r) as a native function (built for each case)."""
    if layer.has_params:
        def f(p, x, r):
            return ops.sum(layer(p, x) * r)
        f.__annotations__ = {"p": layer.spec, "x": Tensor[(*xshape, dtype)], "r": Tensor[(*yshape, dtype)],
                             "return": Tensor[dtype]}
    else:
        def f(x, r):
            return ops.sum(layer(x) * r)
        f.__annotations__ = {"x": Tensor[(*xshape, dtype)], "r": Tensor[(*yshape, dtype)], "return": Tensor[dtype]}
    return f


def _copy_params(tl, p):
    with torch.no_grad():
        tl.weight.copy_(p["w"])
        if "b" in p:
            tl.bias.copy_(p["b"])


CASES = {
    "conv2d_dilation": (lambda: nn.Conv2d(4, 6, 3, stride=2, padding=2, groups=2, dtype="f64", dilation=2),
                        lambda: tnn.Conv2d(4, 6, 3, stride=2, padding=2, groups=2, dilation=2), (2, 4, 11, 9)),
    "conv3d": (lambda: nn.Conv3d(3, 4, 3, dtype="f64"), lambda: tnn.Conv3d(3, 4, 3), (2, 3, 6, 7, 5)),
    "conv3d_stride_pad_dil": (lambda: nn.Conv3d(4, 6, 2, stride=2, padding=1, groups=2, dilation=2, dtype="f64"),
                              lambda: tnn.Conv3d(4, 6, 2, stride=2, padding=1, groups=2, dilation=2), (1, 4, 7, 6, 6)),
    "maxpool3d": (lambda: nn.MaxPool3d(2), lambda: tnn.MaxPool3d(2), (2, 3, 6, 4, 6)),
    "maxpool3d_overlap": (lambda: nn.MaxPool3d(3, 2), lambda: tnn.MaxPool3d(3, 2), (1, 2, 7, 7, 5)),
    "avgpool3d": (lambda: nn.AvgPool3d(2), lambda: tnn.AvgPool3d(2), (2, 3, 4, 6, 4)),
    "maxpool1d": (lambda: nn.MaxPool1d(3, 2, 1), lambda: tnn.MaxPool1d(3, 2, 1), (2, 3, 11)),
    "avgpool1d": (lambda: nn.AvgPool1d(3), lambda: tnn.AvgPool1d(3), (2, 3, 12)),
    "adaptive_avg": (lambda: nn.AdaptiveAvgPool2d(3), lambda: tnn.AdaptiveAvgPool2d(3), (2, 3, 7, 8)),
    "adaptive_max": (lambda: nn.AdaptiveMaxPool2d(3), lambda: tnn.AdaptiveMaxPool2d(3), (2, 3, 7, 8)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_values_and_gradients_match_torch_float64(name):
    mk, mk_t, xshape = CASES[name]
    layer, tl = mk(), mk_t().double()
    x = torch.randn(*xshape, dtype=F64, generator=G)
    p = layer.init(seed=1) if layer.has_params else None
    if p is not None:
        _copy_params(tl, p)
    xt = x.clone().requires_grad_()
    yt = tl(xt)
    r = torch.randn(yt.shape, dtype=F64, generator=G)
    (yt * r).sum().backward()
    f = truestar.native(_native(layer, xshape, tuple(yt.shape)))
    args = (p, x, r) if p is not None else (x, r)
    v = f(*args)
    assert abs(float(v) - float((yt * r).sum())) <= 1e-12 * max(1.0, abs(float(v))), name
    assert abs(float(f.python(*args)) - float(v)) <= 1e-12 * max(1.0, abs(float(v)))      # eager, same source
    eager_y = layer(p, x) if p is not None else layer(x)
    assert torch.allclose(eager_y, yt.detach(), rtol=1e-13, atol=1e-13)
    wrt = ["p", "x"] if p is not None else "x"
    _, g = truestar.grad(f, wrt=wrt)(*args)
    gx = g[1] if p is not None else g
    assert torch.allclose(gx, xt.grad, rtol=1e-11, atol=1e-12), name
    if p is not None:
        assert torch.allclose(g[0]["w"], tl.weight.grad, rtol=1e-11, atol=1e-12)
        assert torch.allclose(g[0]["b"], tl.bias.grad, rtol=1e-11, atol=1e-12)


HAVE_NUMBA = __import__("importlib").util.find_spec("numba") is not None


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs numba (the compiled CPU executor computes in real float32)")
@pytest.mark.parametrize("name", ["conv3d_stride_pad_dil", "maxpool3d_overlap", "conv2d_dilation"])
def test_compiled_float32_against_float64(name):
    from truestar.compiler import CompiledExecutor

    mk, mk_t, xshape = CASES[name]
    l64 = mk()
    import dataclasses
    l32 = dataclasses.replace(l64, dtype="f32") if hasattr(l64, "dtype") and "dtype" in \
        {f.name for f in dataclasses.fields(l64)} else l64
    x = torch.randn(*xshape, dtype=F64, generator=G)
    p = l64.init(seed=1) if l64.has_params else None
    want = l64(p, x) if p is not None else l64(x)
    r = torch.randn(want.shape, dtype=F64, generator=G)
    f = truestar.native(_native(l32, xshape, tuple(want.shape), "f32"),
                        executor=CompiledExecutor("cpu", "float32", verify="off"))
    p32 = None if p is None else {k: v.float() for k, v in p.items()}
    got = f(p32, x.float(), r.float()) if p is not None else f(x.float(), r.float())
    ref = float((want * r).sum())
    assert abs(float(got) - ref) <= 1e-5 * max(1.0, float((want.abs() * r.abs()).sum())), (name, float(got), ref)
