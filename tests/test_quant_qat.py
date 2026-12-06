"""Quantization aware training (truestar.quant.qat): the in program fake quantizer equals the format's
quantizer bit for bit, the straight through gradient equals the float model's gradient at the fake
quantized weight, training runs and converts to exactly the codes the forward used, and the deployed
quantized model computes what the QAT model computes. CPU tests first (OVH), CUDA tests after."""

from __future__ import annotations

import pytest
import torch

import truestar
from truestar import Tensor, nn, ops, optim
from truestar.quant import formats as F
from truestar.quant import qat

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
F64 = torch.float64


def _w(N=32, K=128, seed=0, dtype=F64):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(N, K, generator=g, dtype=F64) * 0.05 + 0.01
    w[3] = 0.0                                                     # an all zero row (and groups)
    return w.to(dtype)


def _ties(spec):
    """A weight whose quotients w / s sit exactly on rounding ties of the format (and saturate)."""
    f = F.parse(spec)
    N, K = 8, 128
    s = 2.0 ** -6
    if f.kind == "int8":
        q = torch.arange(N * K, dtype=F64).view(N, K) % 50 - 25 + 0.5      # x.5: ties
        q[:, 0] = 127.0                                                     # amax gives s = 2^-6 exactly
        return q * s
    if f.kind == "int4":
        q = (torch.arange(N * K, dtype=F64).view(N, K) % 13) - 6.5          # x.5 ties within [-7, 7]
        q[:, ::f.group] = 7.0
        if f.zp:
            q[:, 1::f.group] = -8.0
        return q * s
    t = F.FP8[f.elem]
    mags = torch.tensor([v for v in t.values[: 1 << (t.bits - 1)] if v == v and abs(v) != float("inf")], dtype=F64)
    mids = (mags[1:] + mags[:-1]) / 2
    v = torch.cat([mids, -mids, mags])[: N * K]
    v = torch.cat([v, torch.zeros(N * K - v.numel(), dtype=F64)]).view(N, K)
    v[:, 0] = t.max_finite                                                  # amax / max = 1 per channel
    return v


@pytest.mark.parametrize("spec", qat.QAT_SPECS)
@pytest.mark.parametrize("dtype", ["f64", "f32"])
def test_fake_quant_equals_the_format_quantizer_bit_for_bit(spec, dtype):
    dt = {"f64": F64, "f32": torch.float32}[dtype]
    for w in (_w(dtype=dt), _ties(spec).to(dt)):
        want = F.quantize_weight(w, spec).dequantize().to(dt)
        got = qat.fake_quant(w, spec, dtype)
        assert torch.equal(got, want), (spec, int((got != want).sum()))


def _net(dtype="f64", bias=True):
    return nn.Sequential(nn.Linear(128, 64, bias=bias, dtype=dtype), nn.Linear(64, 32, bias=bias, dtype=dtype))


def _torch_ref(p, x, spec, y):
    """The QAT model written in plain torch (an independent reference): each layer multiplies by the
    format's dequantized weight (formats.quantize_weight) and, for FP8, by the activations rounded by
    the kernels' rule (quant.native.act_rule); both straight through, w + (fq(w) - w).detach().
    Returns (output, loss, {layer: (grad w, grad b)})."""
    from truestar.quant import native as QN
    f = F.parse(spec)
    h = x.clone()
    leaves = {}
    for k in sorted(p):
        w = p[k]["w"].double().clone().requires_grad_(True)
        b = p[k]["b"].double().clone().requires_grad_(True)
        leaves[k] = (w, b)
        wq = w + (F.quantize_weight(w.detach(), spec).dequantize() - w).detach()
        if f.activations:
            h = h + (QN.act_rule(h.detach(), f) - h).detach()
        h = torch.nn.functional.linear(h, wq, b)
    loss = torch.mean((h - y) ** 2)
    loss.backward()
    return h.detach(), float(loss), {k: (w.grad, b.grad) for k, (w, b) in leaves.items()}


@pytest.mark.parametrize("spec", ["int8", "int4:g32:zp", "fp8_e4m3:channel", "fp8_e5m2:tensor"])
def test_in_program_forward_and_straight_through_gradient_match_a_torch_reference(spec):
    net = _net()
    qm = qat.wrap(net, spec, skip=())
    p = net.init(seed=0)
    x = torch.randn(6, 128, generator=torch.Generator().manual_seed(3), dtype=F64)
    y = torch.randn(6, 32, generator=torch.Generator().manual_seed(4), dtype=F64)

    @truestar.native
    def f(p: qm.spec, x: Tensor["B", 128, "f64"]):
        return qm(p, x)

    @truestar.native
    def lq(p: qm.spec, x: Tensor["B", 128, "f64"], y: Tensor["B", 32, "f64"]) -> Tensor["f64"]:
        return ops.mean((qm(p, x) - y) ** 2)

    out, loss, grads = _torch_ref(p, x, spec, y)
    assert torch.allclose(qm(p, x), out, rtol=0, atol=1e-14)                 # eager
    got = f(p, x).double()
    assert torch.allclose(got, out, rtol=0, atol=1e-14), float((got - out).abs().max())
    v, g = truestar.grad(lq, wrt="p")(p, x, y)
    assert abs(float(v) - loss) <= 1e-14 * abs(loss)
    for k, (gw, gb) in grads.items():
        for got_, want in ((g[k]["w"], gw), (g[k]["b"], gb)):
            assert torch.allclose(got_.double(), want, rtol=0, atol=1e-13 * float(want.abs().max())), k
        assert float(gw.abs().max()) > 0                                      # the rounding does not stop it


def test_wrap_refuses_what_it_cannot_fake_quantize():
    with pytest.raises(qat.QATError, match="TS1896.*nvfp4"):
        qat.wrap(_net(), "nvfp4")
    with pytest.raises(qat.QATError, match="TS1896.*not a multiple"):
        qat.wrap(nn.Sequential(nn.Linear(96, 8)), "int4:g64")
    with pytest.raises(qat.QATError, match="TS1896.*no Linear"):
        qat.wrap(_net(), "int8", targets=("nothing",))
    net = _net()
    qm = qat.wrap(net, "int8", targets=("0",), skip=())
    assert list(qat.qat_layers(qm)) == ["0"] and qm.spec.keys() == net.spec.keys()


def _train(spec, dtype="f64", steps=8, executor=None, to=lambda t: t):
    net = _net(dtype)
    qm = qat.wrap(net, spec, skip=())
    p = net.init(seed=5)
    x = torch.randn(16, 128, generator=torch.Generator().manual_seed(6), dtype=F64)
    y = torch.tanh(x[:, :32] * 2.0)

    if dtype == "f64":
        @truestar.native(seed=3)
        def loss(p: qm.spec, x: Tensor["B", 128, "f64"], y: Tensor["B", 32, "f64"]) -> Tensor["f64"]:
            return ops.mean((qm(p, x) - y) ** 2)
    else:
        @truestar.native(seed=3)
        def loss(p: qm.spec, x: Tensor["B", 128, "f32"], y: Tensor["B", 32, "f32"]) -> Tensor["f32"]:
            return ops.mean((qm(p, x) - y) ** 2)

    kw = {} if executor is None else {"executor": executor}
    step = truestar.train_step(loss, optim.AdamW(lr=2e-3, weight_decay=0.0), **kw)
    ts = step.init(to(p))
    hist = []
    dt = F64 if dtype == "f64" else torch.float32
    xd, yd = to(x.to(dt)), to(y.to(dt))
    for _ in range(steps):
        ts, r = step(ts, xd, yd)
        hist.append(r.loss)
    return qm, ts, hist, xd


@pytest.mark.parametrize("spec", ["int8", "int4:g32", "fp8_e4m3:channel"])
def test_training_converts_to_the_codes_the_forward_used_and_deploys(spec):
    qm, ts, hist, x = _train(spec)
    assert hist[-1] < hist[0]
    weights = qat.convert(qm, ts.params)                             # TS1897 check inside, bit for bit
    assert set(weights) == {"0", "1"} and all(w.fmt.spec == spec for w in weights.values())
    dm, dp = qat.deploy(qm, ts.params)
    a = qm(ts.params, x)
    b = dm(dp, x)
    assert torch.allclose(b.double(), a.double(), rtol=0, atol=1e-13), float((a - b).abs().max())
    # a planted change of one stored code in the deployed tree moves the output
    leaf = dict(dp["1"])
    leaf["qdata"] = leaf["qdata"].clone()
    leaf["qdata"].view(torch.uint8)[0, 0] ^= 1
    dp2 = dict(dp, **{"1": leaf})
    assert not torch.allclose(dm(dp2, x).double(), a.double(), rtol=0, atol=1e-13)


def test_convert_names_a_weight_the_forward_did_not_use(monkeypatch):
    qm, ts, _, _ = _train("int8", steps=1)
    real = F.quantize_weight

    def off(w, spec):                                                 # a converter one code off
        qw = real(w, spec)
        qw.data = qw.data.clone()
        qw.data[0, 0] = qw.data[0, 0] + (1 if int(qw.data[0, 0]) < 127 else -1)
        return qw

    monkeypatch.setattr(F, "quantize_weight", off)
    with pytest.raises(qat.QATError, match="TS1897.*0:.*1 converted int8"):
        qat.convert(qm, ts.params)


def test_qat_training_replays_bitwise():
    _, ts1, h1, _ = _train("int4:g64:zp", steps=4)
    _, ts2, h2, _ = _train("int4:g64:zp", steps=4)
    assert h1 == h2
    for k in ts1.params:
        for leaf in ts1.params[k]:
            assert torch.equal(ts1.params[k][leaf], ts2.params[k][leaf])


# ----------------------------------------------------------------------------- CUDA


def _compiled_runs(device, spec, steps):
    from truestar.compiler import CompiledExecutor
    def to(t):
        if isinstance(t, dict):
            return {k: to(v) for k, v in t.items()}
        return t.cuda() if device == "cuda" else t
    runs = []
    for _ in range(2):
        qm, ts, hist, x = _train(spec, dtype="f32", steps=steps, executor=CompiledExecutor(device), to=to)
        runs.append((hist, ts.params))
    assert runs[0][0] == runs[1][0] and runs[0][0][-1] < runs[0][0][0]
    for k in runs[0][1]:
        for leaf in runs[0][1][k]:
            assert torch.equal(runs[0][1][k][leaf], runs[1][1][k][leaf])
    params = {k: {n: v.cpu() for n, v in d.items()} for k, d in runs[0][1].items()}
    # the trained float weights convert to the format's own codes (bit for bit against the eager quantizer)
    assert set(qat.convert(qm, params)) == {"0", "1"}


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_compiled_qat_step_on_cpu_runs_checked_and_replays_bitwise():
    """The compiled program computes the quantizer in the executor's float32; its rounding decisions
    near ties are replayed in the float64 reference (TS783), so the step is the reference step."""
    _compiled_runs("cpu", "int4:g32:zp", 2)


@cuda
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_compiled_qat_step_on_cuda_runs_checked_and_replays_bitwise():
    _compiled_runs("cuda", "int4:g32:zp", 3)
