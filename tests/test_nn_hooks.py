"""nn.hook and nn.capture: forward hooks and intermediate capture on truestar.nn layers (2026-11-25),
checked against torch.nn forward hooks on the same weights in float64: captured values, hooked
outputs and gradients through a hook."""

import torch
import torch.nn as tnn

import truestar
from truestar import Tensor, nn, ops

F64 = torch.float64
NET = nn.Sequential(nn.Linear(8, 16, dtype="f64"), nn.GELU(), nn.MLP(16, 32, dtype="f64"), nn.Linear(16, 4, dtype="f64"))


@nn.inline
def halve(y):
    return y * 0.5


def _torch_net(p):
    lin0, mlp, lin3 = tnn.Linear(8, 16), tnn.Sequential(tnn.Linear(16, 32), tnn.GELU(), tnn.Linear(32, 16)), \
        tnn.Linear(16, 4)
    m = tnn.Sequential(lin0, tnn.GELU(), mlp, lin3).double()
    with torch.no_grad():
        for mod, q in ((lin0, p["0"]), (mlp[0], p["2"]["fc1"]), (mlp[2], p["2"]["fc2"]), (lin3, p["3"])):
            mod.weight.copy_(q["w"])
            mod.bias.copy_(q["b"])
    return m


P = NET.init(seed=2)
X = torch.randn(5, 8, dtype=F64, generator=torch.Generator().manual_seed(3))


def test_capture_matches_torch_forward_hooks_eager_and_compiled():
    m = _torch_net(P)
    seen = {}
    m[0].register_forward_hook(lambda mod, i, o: seen.__setitem__("0", o.detach()))
    m[2][0].register_forward_hook(lambda mod, i, o: seen.__setitem__("2.fc1", o.detach()))
    m[2].register_forward_hook(lambda mod, i, o: seen.__setitem__("2", o.detach()))
    want = m(X)
    taps = nn.capture(NET, ["0", "2.fc1", "2"])
    assert taps.spec.keys() == NET.spec.keys()

    @truestar.native
    def fwd(p: NET.spec, x: Tensor[5, 8, "f64"]) -> Tensor[5, 4, "f64"]:
        return taps(p, x)

    for run in (lambda: taps(P, X), lambda: fwd(P, X)):
        with truestar.debug.capture() as got:
            y = run()
        assert [k for k, _ in got] == ["0", "2.fc1", "2"]
        for k, t in got:
            assert torch.allclose(t, seen[k], rtol=1e-13, atol=1e-14), k
        assert torch.allclose(y, want, rtol=1e-13, atol=1e-14)
    with truestar.debug.capture() as got:   # the original net is unchanged
        NET(P, X)
    assert got == []


def test_hook_replaces_the_output_and_is_differentiated():
    m = _torch_net(P)
    m[2][0].register_forward_hook(lambda mod, i, o: o * 0.5)
    hooked = nn.hook(NET, {"2.fc1": halve})

    @truestar.native
    def loss(p: NET.spec, x: Tensor[5, 8, "f64"]) -> Tensor["f64"]:
        return ops.sum(hooked(p, x) ** 2)

    (m(X) ** 2).sum().backward()
    v, g = truestar.grad(loss, wrt="p")(P, X)
    assert abs(float(v) - float((m(X) ** 2).sum())) < 1e-12 * float(v)
    assert torch.allclose(g["2"]["fc1"]["w"], m[2][0].weight.grad, rtol=1e-12, atol=1e-14)
    assert torch.allclose(g["0"]["w"], m[0].weight.grad, rtol=1e-12, atol=1e-14)
    assert torch.allclose(hooked(P, X), m(X), rtol=1e-13, atol=1e-14)   # eager


def test_bad_path_and_hook_refused():
    import pytest

    with pytest.raises(KeyError, match="no child layer '7'"):
        nn.hook(NET, {"7": halve})
    with pytest.raises(TypeError, match="hook for"):
        nn.hook(NET, {"0": lambda y: y})
