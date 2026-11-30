"""fused_cross_entropy (EW-12, R1-2): the reference, the lowering, the CPU fallback and the CUDA
kernel agree with torch and with each other.

Covered: an ignored target in row 0 (the kernel once loaded logits[row*stride - 100]), every row
ignored under "mean" (0/0 = NaN, as torch), an ignore_index that is a class, int32 targets,
non contiguous logits, row offsets past 2**31 elements, float64 logits kept float64, -inf and NaN
logits, class counts past one chunk, forward mode (jvp) and a Hessian through the lowering, and
the reverse pass keeping the op whole.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import truestar.train  # noqa: F401  registers log_softmax
from truestar import ir
from truestar import train as T
from truestar.compiler import compile_program
from truestar.compiler.fused_ce import fused_cross_entropy
from truestar.ir.forward import hessian, jvp

F64 = torch.float64
CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _prog(n, c, reduction, ignore_index=-100, dtype=F64, tdtype=torch.int64):
    b = ir.Builder("ce")
    x = b.input("x", dtype, (n, c))
    t = b.input("t", tdtype, (n,))
    y = b.op("fused_cross_entropy", x, t, reduction=reduction, label_smoothing=0.0, ignore_index=ignore_index)
    return b.build([y])


def _cases():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 9, generator=g, dtype=F64) * 3
    yield "row0_ignored", x, torch.tensor([-100, 3, 8, -100, 0, 5]), -100
    yield "ignore_is_a_class", x, torch.tensor([2, 3, 2, 7, 0, 5]), 2
    yield "int32_target", x, torch.tensor([1, 3, 8, -100, 0, 5], dtype=torch.int32), -100


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("case", list(_cases()), ids=lambda c: c[0])
def test_reference_lowering_and_cpu_fallback_match_torch(case, reduction):
    _, x, t, ign = case
    want = F.cross_entropy(x, t.long(), reduction=reduction, ignore_index=ign)
    prog = _prog(*x.shape, reduction, ign, tdtype=t.dtype)
    (ref,) = ir.run(prog, x, t)
    got = fused_cross_entropy(x, t, reduction, ign)
    assert got.dtype == F64
    # float64 kept float64 (the fallback once computed in float32: about 1e-8 off)
    assert abs(got.item() - want.item()) <= 1e-14 * abs(want.item())
    assert abs(ref.item() - want.item()) <= 1e-14 * abs(want.item())
    # the lowering (forward mode reads it) computes the same loss
    (low,) = ir.run(jvp(prog, ["x"]), x, t, torch.zeros_like(x))[:1]
    assert abs(low.item() - want.item()) <= 1e-14 * abs(want.item())


def test_every_row_ignored_mean_is_nan_like_torch():
    x = torch.randn(4, 5, dtype=F64)
    t = torch.full((4,), -100)
    assert torch.isnan(F.cross_entropy(x, t, reduction="mean"))
    assert torch.isnan(fused_cross_entropy(x, t, "mean", -100))
    assert torch.isnan(ir.run(_prog(4, 5, "mean"), x, t)[0])
    assert fused_cross_entropy(x, t, "sum", -100).item() == 0.0


def test_jvp_and_hessian_of_cross_entropy_match_torch():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(5, 7, generator=g, dtype=F64)
    v = torch.randn(5, 7, generator=g, dtype=F64)
    t = torch.tensor([0, 3, -100, 6, 2])
    prog = _prog(5, 7, "mean")
    loss, tan = ir.run(jvp(prog, ["x"]), x, t, v)
    _, want_tan = torch.func.jvp(lambda a: F.cross_entropy(a, t), (x,), (v,))
    assert abs(tan.item() - want_tan.item()) <= 1e-12 * abs(want_tan.item())
    out = ir.run(hessian(prog, ["x"]), x, t)
    want_h = torch.func.hessian(lambda a: F.cross_entropy(a, t))(x)
    assert out[1].shape == want_h.shape
    assert float((out[1] - want_h).abs().max()) <= 1e-12 * float(want_h.abs().max())


def test_train_loss_uses_the_fused_op_and_the_reverse_pass_keeps_it_whole():
    b = ir.Builder("logits")
    x = b.input("x", F64, (5, 7))
    prog = b.build([b.op("mul", x, b.param("one", torch.tensor(1.0, dtype=F64)))])
    lp, _ = T.attach_loss(prog, T.CrossEntropy())
    assert "fused_cross_entropy" in [n.op for n in lp.nodes]
    gp = T.grad(lp, ["x"])
    ops = [n.op for n in gp.nodes]
    assert "fused_cross_entropy" in ops and "log_softmax" not in ops


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("t", [[0, 3, -100, 6, 2], [-100, 3, 1, 6, 2], [-100] * 5], ids=["mid", "row0", "all"])
def test_loss_and_grad_match_torch_interpreted_and_compiled_on_cpu(t, reduction):
    t = torch.tensor(t)
    b = ir.Builder("logits")
    x = b.input("x", F64, (5, 7))
    prog = b.build([b.op("mul", x, b.param("one", torch.tensor(1.0, dtype=F64)))])
    lp, _ = T.attach_loss(prog, T.CrossEntropy(reduction=reduction))
    gp = T.grad(lp, ["x"])
    xv = torch.randn(5, 7, dtype=F64, generator=torch.Generator().manual_seed(2))
    xr = xv.clone().requires_grad_(True)
    w = F.cross_entropy(xr, t, reduction=reduction)
    (gw,) = torch.autograd.grad(w, xr)
    cp = compile_program(gp, "cpu", "float32")
    for (loss, gx), tol in ((ir.run(gp, xv, t), 1e-14), (cp([xv.float(), t]), 1e-5)):
        if torch.isnan(w):
            assert torch.isnan(loss) and float(gx.abs().max()) == 0.0 == float(gw.abs().max())
            continue
        assert abs(loss.item() - w.item()) <= tol * max(abs(w.item()), 1.0)
        assert float((gx.double() - gw).abs().max()) <= tol


def test_smoothed_chain_zeroes_an_ignored_row_whose_index_is_a_class():
    """label_smoothing > 0 takes the unfused chain (train/losses.py); its nll term once kept the
    pick of an ignored row when ignore_index named a class."""
    b = ir.Builder("logits")
    x = b.input("x", F64, (4, 5))
    prog = b.build([b.op("mul", x, b.param("one", torch.tensor(1.0, dtype=F64)))])
    lp, _ = T.attach_loss(prog, T.CrossEntropy(label_smoothing=0.1, ignore_index=2))
    xv = torch.randn(4, 5, dtype=F64, generator=torch.Generator().manual_seed(3))
    t = torch.tensor([2, 0, 4, 2])
    (got,) = ir.run(lp, xv, t)
    want = F.cross_entropy(xv, t, label_smoothing=0.1, ignore_index=2)
    assert abs(got.item() - want.item()) <= 1e-14 * abs(want.item())


def test_shape_rule_refuses_smoothing_on_the_fused_op():
    b = ir.Builder("ce")
    x = b.input("x", F64, (2, 3))
    t = b.input("t", torch.int64, (2,))
    with pytest.raises(Exception, match="label_smoothing"):
        b.op("fused_cross_entropy", x, t, reduction="mean", label_smoothing=0.1, ignore_index=-100)


# ----------------------------------------------------------------------------- the CUDA kernel


def _want(x, t, reduction, ign):
    return F.cross_entropy(x.double(), t.long(), reduction=reduction, ignore_index=ign)


def _close(got, want, tol):
    got, want = got.double().item(), want.item()
    return abs(got - want) <= tol * abs(want)


@gpu
@pytest.mark.parametrize("dt,C,tol", [(torch.float32, 1000, 1e-5), (torch.float16, 1000, 2e-3),
                                      (torch.float16, 70000, 2e-3), (torch.bfloat16, 70000, 1e-2),
                                      (torch.float32, 9000, 1e-5)])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_kernel_matches_torch_with_row0_ignored(dt, C, tol, reduction):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(64, C, device="cuda", generator=g) * 3).to(dt)
    t = torch.randint(0, C, (64,), device="cuda", generator=g)
    t[::7] = -100          # row 0 included
    got = fused_cross_entropy(x, t, reduction, -100)
    assert got.dtype == dt
    assert _close(got, _want(x, t, reduction, -100), tol)
    torch.cuda.synchronize()


@gpu
def test_kernel_all_ignored_mean_is_nan_and_sum_is_zero():
    x = torch.randn(4, 10, device="cuda")
    t = torch.full((4,), -100, device="cuda")
    assert torch.isnan(fused_cross_entropy(x, t, "mean", -100))
    assert fused_cross_entropy(x, t, "sum", -100).item() == 0.0


@gpu
def test_kernel_reads_non_contiguous_logits_and_int32_targets():
    x = torch.randn(10, 16, device="cuda").t()     # [16, 10], strides (1, 16)
    t = torch.randint(0, 10, (16,), device="cuda", dtype=torch.int32)
    t[0] = -100
    for red in ("mean", "sum"):
        assert _close(fused_cross_entropy(x, t, red, -100), _want(x, t, red, -100), 1e-5)
    xs = torch.randn(8, 40, device="cuda")[:, ::3]  # column stride 3
    ts = torch.randint(0, xs.shape[1], (8,), device="cuda")
    assert _close(fused_cross_entropy(xs, ts, "sum", -100), _want(xs, ts, "sum", -100), 1e-5)


@gpu
def test_kernel_float64_stays_float64_and_ignore_index_can_be_a_class():
    g = torch.Generator(device="cuda").manual_seed(4)
    x = torch.randn(32, 300, device="cuda", dtype=F64, generator=g)
    t = torch.randint(0, 300, (32,), device="cuda", generator=g)
    t[::3] = 5
    got = fused_cross_entropy(x, t, "mean", 5)
    want = F.cross_entropy(x, t, ignore_index=5)
    assert got.dtype == F64 and _close(got, want, 1e-13)


@gpu
def test_kernel_inf_and_nan_logits_match_torch():
    x = torch.randn(4, 6000, device="cuda")
    x[0, :5000] = -float("inf")   # a first chunk that is all -inf: must not poison the running sum
    x[1, 7] = float("nan")
    x[2, :] = -float("inf")
    t = torch.tensor([5500, 3, 1, 2], device="cuda")
    got = torch.stack([fused_cross_entropy(x[i:i + 1], t[i:i + 1], "sum", -100) for i in range(4)])
    want = torch.stack([F.cross_entropy(x[i:i + 1], t[i:i + 1], reduction="sum") for i in range(4)])
    assert torch.isfinite(got[0]) and _close(got[0], want[0].double(), 1e-5)
    assert torch.isnan(got[1]) and torch.isnan(want[1])
    assert torch.isnan(got[2]) and torch.isnan(want[2])
    assert _close(got[3], want[3].double(), 1e-5)


@gpu
def test_kernel_empty_batch():
    x = torch.randn(0, 10, device="cuda")
    t = torch.zeros(0, dtype=torch.int64, device="cuda")
    assert fused_cross_entropy(x, t, "sum", -100).item() == 0.0
    assert torch.isnan(fused_cross_entropy(x, t, "mean", -100))


@gpu
def test_kernel_row_offsets_past_2_31_elements():
    """Row 2 starts 2**31 elements in with a row stride that fits 32 bits: a 32 bit row * stride
    wraps negative."""
    free, _ = torch.cuda.mem_get_info()
    need = (2 ** 31 + 64) * 2
    if free < need + (2 << 30):
        pytest.skip("needs about 6 GiB of free GPU memory")
    store = torch.empty(2 ** 31 + 64, dtype=torch.float16, device="cuda")
    x = store.as_strided((3, 64), (2 ** 30, 1))
    x.copy_(torch.randn(3, 64, device="cuda").half())
    t = torch.tensor([3, 60, 17], device="cuda")
    got = fused_cross_entropy(x, t, "sum", -100)
    want = _want(x.contiguous(), t, "sum", -100)
    del store, x
    torch.cuda.empty_cache()
    assert _close(got, want, 2e-3)
