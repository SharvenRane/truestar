"""LoRA on an nn.Sequential trains its adapters. Before the fix in lora._rewrite, the wrapped Sequential
still ran its original Linear layers (Sequential.forward reads self.layers, the rewrite replaced only
the parts), so the adapters never entered the program: every adapter gradient was exactly zero and a
training step left them unchanged, with no error."""

import torch

import truestar
from truestar import Tensor, lora, nn, optim


def _setup():
    net = nn.Sequential(nn.Linear(8, 16, dtype="f64"), nn.GELU(), nn.Linear(16, 4, dtype="f64"))
    lm = lora.wrap(net, targets=("0", "2"), rank=2, alpha=4.0)
    p = net.init(seed=0)
    a = lm.init(seed=0)
    x = torch.randn(5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    y = torch.zeros(5, 4, dtype=torch.float64)

    @truestar.native
    def loss(a: lm.spec, p: lm.base_spec, x: Tensor["B", 8, "f64"], y: Tensor["B", 4, "f64"]) -> Tensor["f64"]:
        return nn.mse(lm(p, a, x), y)

    return net, lm, p, a, x, y, loss


def _by_hand(lm, p, a, x, y):
    s = [lin.scale for lin in lm.adapted.values()]
    A0, B0 = (a["0"][k].clone().requires_grad_(True) for k in ("lora_a", "lora_b"))
    A2, B2 = (a["2"][k].clone().requires_grad_(True) for k in ("lora_a", "lora_b"))
    h = x @ p["0"]["w"].T + p["0"]["b"] + (x @ A0.T) @ B0.T * s[0]
    h = torch.nn.functional.gelu(h)
    o = h @ p["2"]["w"].T + p["2"]["b"] + (h @ A2.T) @ B2.T * s[1]
    loss = torch.mean((o - y) ** 2)
    loss.backward()
    return loss, {"0": {"lora_a": A0.grad, "lora_b": B0.grad}, "2": {"lora_a": A2.grad, "lora_b": B2.grad}}


def test_adapter_gradients_of_a_wrapped_sequential_match_a_hand_written_lora():
    net, lm, p, a, x, y, loss = _setup()
    value, g = truestar.grad(loss, wrt="a")(a, lm.prepare_base(p), x, y)
    ref_value, ref = _by_hand(lm, p, a, x, y)
    assert abs(float(value) - float(ref_value)) <= 1e-13 * abs(float(ref_value))
    for k in ("0", "2"):
        for leaf in ("lora_a", "lora_b"):
            assert torch.allclose(g[k][leaf], ref[k][leaf], rtol=1e-10, atol=1e-14), (k, leaf)
    assert float(g["2"]["lora_b"].abs().max()) > 1e-4          # zero before the fix


def test_a_step_moves_the_adapters_and_the_adapters_change_the_output():
    net, lm, p, a, x, y, loss = _setup()
    base = lm.prepare_base(p)
    step = truestar.train_step(loss, optim.SGD(lr=0.5), params="a")
    ts, _ = step(step.init(a), base, x, y)
    assert float((ts.params["2"]["lora_b"] - a["2"]["lora_b"]).abs().max()) > 1e-5
    assert not torch.allclose(lm(base, ts.params, x), net(p, x))          # eager, through the adapters
    merged = lm.merge(base, ts.params)
    assert torch.allclose(net(merged, x), lm(base, ts.params, x), atol=1e-12)
