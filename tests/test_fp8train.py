"""FP8 training linear layers (quant/fp8train.py, gap G22): every GEMM of the first step checked
against float64, planted errors at real bug size, determinism and a short training run."""

from __future__ import annotations

import pytest
import torch
from torch import nn

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 kernels need CUDA")
# below sm_89 the layer is refused with TS1890 before anything compiles (tests/test_fp8_cast_route.py)
pytestmark = pytest.mark.skipif(torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 9),
                                reason="FP8 kernels need sm_89; below it TS1890 (tests/test_fp8_cast_route.py)")


def _lin(n, k, dt, seed=0, bias=True):
    torch.manual_seed(seed)
    return nn.Linear(k, n, bias=bias).cuda().to(dt)


@cuda
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("M", [16, 200, 1024])
def test_first_step_checks_all_three_gemms(dt, M):
    from truestar.quant import fp8train as T
    T._Checked.seen.clear()
    lin = T.FP8TrainLinear(_lin(384, 512, dt))
    x = torch.randn(M, 512, device="cuda", dtype=dt, requires_grad=True)
    y = lin(x)
    (y.float() ** 2).mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(lin.weight.grad).all()
    assert (M, 384, 512, dt, dt) in T._Checked.seen        # all three checked, nothing raised


@cuda
def test_the_format_tracks_bf16_gradients():
    from truestar.quant import fp8train as T
    base = _lin(256, 512, torch.bfloat16, 1)
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    xa = x.clone().requires_grad_(True)
    (base(xa).float() ** 2).mean().backward()
    ref_w, ref_x = base.weight.grad.float().clone(), xa.grad.float().clone()
    base.weight.grad = None
    lin = T.FP8TrainLinear(base)
    xb = x.clone().requires_grad_(True)
    (lin(xb).float() ** 2).mean().backward()
    rel = lambda a, b: float((a - b).norm() / b.norm())
    assert rel(lin.weight.grad.float(), ref_w) < 0.15
    assert rel(xb.grad.float(), ref_x) < 0.15


@cuda
@pytest.mark.parametrize("dt,rel", [(torch.bfloat16, 2.0 ** -7), (torch.float16, 2.0 ** -9)])
@pytest.mark.parametrize("which,name", [("fwd", "forward"), ("dx", "input gradient"), ("dw", "weight gradient")])
def test_a_planted_error_at_real_bug_size_in_each_gemm_is_named(monkeypatch, which, name, dt, rel):
    """One GEMM's result off by 2^-7 relative in bfloat16 (unit roundoff 2^-8) or by 2^-9 in
    float16 (unit roundoff 2^-11): about 4 output roundings, the size of an epilogue scale read
    through a narrower mantissa, is TS460 on the first step, naming that GEMM."""
    from truestar.quant import fp8train as T
    from truestar.quant import kernels as Q
    from truestar.quant import verify as V
    T._Checked.seen.clear()
    real = Q.matmul_fp8
    calls = {"n": 0}
    order = {"fwd": 0, "dx": 1, "dw": 2}[which]

    def planted(xq, qw, out_dtype=torch.float16, inject=None):
        y = real(xq, qw, out_dtype, inject)
        hit = calls["n"] == order
        calls["n"] += 1
        return y * (1 + rel) if hit else y

    monkeypatch.setattr(Q, "matmul_fp8", planted)
    lin = T.FP8TrainLinear(_lin(256, 256, dt, 2))
    x = torch.randn(128, 256, device="cuda", dtype=dt, requires_grad=True)
    with pytest.raises(V.QuantKernelMismatchError) as e:
        (lin(x).float() ** 2).mean().backward()
    assert e.value.check.code == "TS460" and name in str(e.value)


@cuda
def test_an_injected_kernel_bug_is_caught():
    from truestar.quant import fp8train as T
    from truestar.quant import verify as V
    T._Checked.seen.clear()
    lin = T.FP8TrainLinear(_lin(256, 256, torch.float16, 3))
    lin.inject = {"dw": "fp16_accumulate"}                  # a float16 accumulator: overflows
    x = torch.randn(256, 256, device="cuda", dtype=torch.float16, requires_grad=True) * 8
    with pytest.raises(V.QuantKernelMismatchError):
        (lin(x).float() ** 2).mean().backward()


@cuda
def test_the_weight_quantizer_follows_the_format_rule():
    from truestar.quant import fp8train as T
    g = torch.Generator(device="cuda").manual_seed(4)
    w = (torch.randn(300, 257, device="cuda", generator=g) * torch.logspace(-3, 2, 257, device="cuda")).bfloat16()
    qw = T.quantize_tensor(w)
    assert T._check_tensor_quantizer(w, qw) == 0
    qw.data.view(torch.uint8)[3, 5] ^= 1                    # one code one step off
    assert T._check_tensor_quantizer(w, qw) == 1
    qt = T.quantize_tensor(w.t())                           # a strided view
    assert T._check_tensor_quantizer(w.t(), qt) == 0


@cuda
def test_steps_are_deterministic_and_rows_batch_invariant():
    from truestar.quant import fp8train as T
    lin = T.FP8TrainLinear(_lin(256, 512, torch.bfloat16, 5))
    x = torch.randn(300, 512, device="cuda", dtype=torch.bfloat16)

    def step(xx):
        xx = xx.clone().requires_grad_(True)
        lin.weight.grad = None
        y = lin(xx)
        (y.float() ** 2).mean().backward()
        return y.detach(), xx.grad, lin.weight.grad.clone()

    a, b = step(x), step(x)
    assert all(torch.equal(u, v) for u, v in zip(a, b))
    assert torch.equal(lin(x[:7]).detach(), a[0][:7])       # the forward rows of a smaller batch


@cuda
def test_a_short_training_run_learns():
    from truestar.quant import fp8train as T
    torch.manual_seed(6)
    model = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128)).cuda().bfloat16()
    T.convert(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    target = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = ((model(x).float() - target.float()) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.5 * losses[0], losses


@cuda
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("R,C", [(2048, 4096), (300, 257), (1, 128)])
def test_fused_quantizers_are_bit_exact_against_the_separate_passes(dt, R, C):
    """dual_quant (one amax pass, one pass writing both outputs) gives the codes and scales of
    quant_act_fp8, quantize_tensor and the transposes, bit for bit (negative zero included)."""
    from truestar.quant import fp8train as T
    from truestar.quant import kernels as Q
    g = torch.Generator(device="cuda").manual_seed(R + C)
    a = (torch.randn(R, C, device="cuda", generator=g)
         * torch.logspace(-4, 2, C, device="cuda", dtype=torch.float32)).to(dt)
    a[0, : min(C, 9)] = 0
    bits = lambda t: t.view(torch.uint8)
    q, s, qt, st = T.dual_quant(a, "row", "tensor")
    rows, ten = Q.quant_act_fp8(a, "e4m3"), T.quantize_tensor(a.t())
    assert torch.equal(bits(q), bits(rows.data)) and torch.equal(s, rows.scale)
    assert torch.equal(bits(qt), bits(ten.data)) and torch.equal(st, ten.scale)
    q, s, qt, st = T.dual_quant(a, "tensor", "tensor")
    ten = T.quantize_tensor(a)
    assert torch.equal(bits(q), bits(ten.data)) and torch.equal(s, ten.scale)
    assert torch.equal(bits(qt), bits(T._transpose(ten).data))
    q, s, qt, st = T.dual_quant(a, "row", "col")
    cols = Q.quant_act_fp8(a.t(), "e4m3")
    assert torch.equal(bits(q), bits(rows.data)) and torch.equal(s, rows.scale)
    assert torch.equal(bits(qt), bits(cols.data)) and torch.equal(st, cols.scale)
