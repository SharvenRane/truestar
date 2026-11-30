"""Adafactor and parameter groups in truestar.optim (2026-11-25) against torch.optim in float64 over
30 compiled steps, eager and compiled from one definition, float32 compiled against float64."""

import pytest
import torch

import truestar
from truestar import Tensor, nn, optim

F64 = torch.float64


def _net(dt):
    return nn.Sequential(nn.Linear(5, 7, dtype=dt), nn.Activation("tanh"), nn.Linear(7, 3, dtype=dt))


NET, NET32 = _net("f64"), _net("f32")


@truestar.native
def mse_loss(p: NET.spec, x: Tensor["B", 5, "f64"], y: Tensor["B", 3, "f64"]) -> Tensor["f64"]:
    return nn.mse(NET(p, x), y)


@truestar.native
def mse_loss32(p: NET32.spec, x: Tensor["B", 5, "f32"], y: Tensor["B", 3, "f32"]) -> Tensor["f32"]:
    return nn.mse(NET32(p, x), y)


def _twin(p):
    m = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.Tanh(), torch.nn.Linear(7, 3)).double()
    with torch.no_grad():
        for i in (0, 2):
            m[i].weight.copy_(p[str(i)]["w"])
            m[i].bias.copy_(p[str(i)]["b"])
    return m


def _batches(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(8, 5, generator=g, dtype=F64), torch.randn(8, 3, generator=g, dtype=F64)) for _ in range(n)]


def _groups_torch(m, lr):
    return torch.optim.AdamW([
        {"params": [m[0].weight], "lr": lr * 0.1},
        {"params": [m[0].bias, m[2].bias], "weight_decay": 0.0},
        {"params": [m[2].weight]}], lr=lr, weight_decay=0.05)


CASES = {
    "adafactor": (optim.Adafactor(lr=1e-2), lambda m: torch.optim.Adafactor(m.parameters(), lr=1e-2)),
    "adafactor_wd_d_eps": (optim.Adafactor(lr=5e-2, beta2_decay=-0.5, eps1=1e-20, eps2=1e-4, d=2.0,
                                           weight_decay=0.01),
                           lambda m: torch.optim.Adafactor(m.parameters(), lr=5e-2, beta2_decay=-0.5, eps=(1e-20, 1e-4),
                                                           d=2.0, weight_decay=0.01)),
    # the 0.weight group comes first: "0.*" would otherwise also catch 0.b for the bias group
    "groups_adamw": (optim.param_groups(optim.AdamW(lr=1e-2, weight_decay=0.05),
                                        {"0.w": {"lr_scale": 0.1}, "*.b": {"weight_decay": 0.0}}),
                     lambda m: _groups_torch(m, 1e-2)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_compiled_step_matches_torch_for_30_steps(name):
    ours, theirs = CASES[name]
    p = NET.init(seed=4)
    step = truestar.train_step(mse_loss, ours)
    ts = step.init(p)
    m = _twin(p)
    to = theirs(m)
    worst = 0.0
    for x, y in _batches(30):
        ts, r = step(ts, x, y)
        to.zero_grad()
        loss = torch.nn.functional.mse_loss(m(x), y)
        loss.backward()
        to.step()
        worst = max(worst, abs(r.loss - loss.item()) / loss.item())
        for i in (0, 2):
            for k, t in (("w", m[i].weight), ("b", m[i].bias)):
                worst = max(worst, float((ts.params[str(i)][k] - t.detach()).abs().max() / t.detach().abs().max()))
    assert worst < 1e-12, (name, worst)


@pytest.mark.parametrize("name", list(CASES))
def test_eager_update_is_the_compiled_one(name):
    opt = CASES[name][0]
    p = NET.init(seed=2)
    step = truestar.train_step(mse_loss, opt)
    ts = step.init(p)
    q, st = p, opt.init(p)
    for k, (x, y) in enumerate(_batches(5, seed=3)):
        ts, _ = step(ts, x, y)
        _, g = truestar.grad(mse_loss, wrt="p")(q, x, y)
        q, st = opt.update(q, g, st, step=k)
    for i in ("0", "2"):
        for w in ("w", "b"):
            assert torch.allclose(ts.params[i][w], q[i][w], rtol=1e-13, atol=1e-15)


def test_adafactor_state_is_factored():
    st = optim.Adafactor().init({"w": torch.zeros(300, 200), "b": torch.zeros(300)})
    assert st["row"]["w"].shape == (300, 1) and st["col"]["w"].shape == (1, 200) and st["v"]["w"].numel() == 1
    assert st["v"]["b"].shape == (300,) and st["row"]["b"].numel() == 1
    n = sum(t.numel() for s in st.values() for t in s.values())
    assert n == 300 + 200 + 1 + 300 + 2          # Adam would keep 2 * (60000 + 300)


HAVE_NUMBA = __import__("importlib").util.find_spec("numba") is not None


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs numba (the compiled CPU executor computes in real float32)")
@pytest.mark.parametrize("name", list(CASES))
def test_float32_compiled_step_tracks_the_float64_update(name):
    opt = CASES[name][0]
    p64 = NET.init(seed=5)
    p32 = {i: {w: t.float() for w, t in d.items()} for i, d in p64.items()}
    s64, s32 = truestar.train_step(mse_loss, opt), truestar.train_step(mse_loss32, opt, executor="cpu")
    t64, t32 = s64.init(p64), s32.init(p32)
    for x, y in _batches(20, seed=6):
        t64, _ = s64(t64, x, y)
        t32, _ = s32(t32, x.float(), y.float())
    assert s32.executor.last.report.fallbacks == []
    for i in ("0", "2"):
        for w in ("w", "b"):
            ref = t64.params[i][w]
            err = float((t32.params[i][w].double() - ref).abs().max() / ref.abs().max())
            assert err < 1e-4, (name, i, w, err)


def test_bad_groups_refused():
    with pytest.raises(ValueError, match="slots"):
        optim.param_groups(optim.SGD(lr=0.1, momentum=0.9), {"*.b": {"momentum": 0.0}})
    with pytest.raises(ValueError, match="lr_scale"):
        optim.param_groups(optim.SGD(lr=0.1), {"*.b": {"lr": 0.5}})
    with pytest.raises(ValueError):
        optim.EMA(optim.param_groups(optim.SGD(lr=0.1), {}))


@pytest.mark.parametrize("opt", [optim.SGD(1e-2, momentum=0.9), optim.AdamW(1e-3), optim.Adafactor(lr=1e-2),
                                 optim.param_groups(optim.AdamW(1e-3), {"*.b": {"weight_decay": 0.0}})],
                         ids=["sgd", "adamw", "adafactor", "groups"])
def test_init_puts_the_slots_on_the_params_device(opt):
    """R3-4: Optimizer.init built the slots with torch.zeros(shape, dtype) on the CPU after the
    Adafactor slot_shape change (features2), so GPU params got CPU state: the first compiled step
    read host slots and the LoRA step replayed from a CUDA graph one step less. "meta" stands in
    for a device other than the CPU."""
    params = {"l": {"w": torch.zeros(3, 4, device="meta"), "b": torch.zeros(4, device="meta")}}
    state = opt.init(params)
    leaves = [t for s in state.values() for t in (s["l"]["w"], s["l"]["b"])]
    assert leaves and all(t.device.type == "meta" for t in leaves)
