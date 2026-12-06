"""The opt in Winograd F(2x2,3x3) input gradient (compiler/conv_winograd.py, TRUESTAR_CONV_WINOGRAD=1): the
transforms, the derived error bound (sound on the declared order, tight enough to refuse a planted error of 10x
the measured rounding), and on CUDA the kernel: within its bound, bitwise repeatable, batch invariant and tile
independent, checked on the first call of a compiled program, a broken kernel refused."""

import os

import pytest
import torch

from truestar.compiler import conv_winograd as WG


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")

# (N, O summed channels, C output channels, H = W of the input gradient, padding, operands)
CASES = [(1, 16, 8, 8, 1, "randn"), (2, 48, 16, 7, 1, "randn"), (1, 64, 8, 10, 0, "randn"),
         (1, 40, 8, 9, 1, "one_sign"), (1, 32, 8, 6, 2, "randn")]


def _data(N, O, C, H, pad, kind, seed=0, device="cpu"):
    g_ = torch.Generator().manual_seed(seed)
    draw = torch.randn if kind == "randn" else torch.rand
    w = draw(O, C, 3, 3, generator=g_)
    OH = H + 2 * pad - 2
    g = draw(N, O, OH, OH, generator=g_)
    return g.to(device), w.to(device)


def _direct64(g, w, pad, H, W):
    x = torch.zeros((g.shape[0], w.shape[1], H, W), dtype=torch.float64, requires_grad=True)
    out = torch.nn.functional.conv2d(x, w.double().cpu(), padding=pad)
    return torch.autograd.grad(out, x, g.double().cpu())[0]


def _emulate(g, w, pad, H, W, exact=False):
    """The kernel's declared order on the CPU: V as the kernel forms it (float32), m in BK channel blocks (one
    FMA rounding per step from zero, the block added to the running m), the outputs added in xi order. With
    ``exact`` every sum is float64 (only the float32 U and V of the kernel remain)."""
    q = WG._q(pad)
    x = g.float().cpu()
    N, CI = x.shape[:2]
    U = WG.filter_transform(w.cpu())
    CO = U.shape[2]
    pt = WG._patches(x, q, H, W)
    T = pt.shape[2]
    dt = torch.float64 if exact else torch.float32
    y = torch.zeros((4, N, CO, T), dtype=dt)
    for xi in range(16):
        a, b = divmod(xi, 4)
        V = WG._v32(pt, a, b)
        m = torch.zeros((N, CO, T), dtype=dt)
        for k0 in range(0, CI, WG.BK):
            p = torch.zeros_like(m)
            for k in range(k0, min(CI, k0 + WG.BK)):
                p = (p.double() + V[:, k, None, :].double() * U[xi, k][None, :, None].double()).to(dt)
            m = m + p
        for j in range(4):
            i0, j0 = divmod(j, 2)
            cj = WG.AT[i0][a] * WG.AT[j0][b]
            if cj:
                y[j] = y[j] + cj * m
    TW = -(-W // 2)
    out = torch.zeros((N, CO, 2 * (-(-H // 2)), 2 * TW), dtype=dt)
    for j in range(4):
        i0, j0 = divmod(j, 2)
        out[:, :, i0::2, j0::2] = y[j].reshape(N, CO, T // TW, TW)
    return out[:, :, :H, :W]


# --------------------------------------------------------------------------------------------- CPU

def test_switch_is_off_by_default(monkeypatch):
    from truestar import switches
    monkeypatch.delenv("TRUESTAR_CONV_WINOGRAD", raising=False)
    assert not WG.asked()
    monkeypatch.setenv("TRUESTAR_CONV_WINOGRAD", "1")
    assert WG.asked()
    assert switches.SWITCHES["TRUESTAR_CONV_WINOGRAD"].default == "0"


def test_reason_takes_only_the_float32_3x3_stride_1_input_gradient():
    ok = dict(stride=1, padding=1, dilation=1, groups=1)
    if WG.triton is None:
        pytest.skip("Triton is not installed")
    assert WG.reason("conv2d_input_grad", (8, 4, 3, 3), ok, torch.float32, False) is None
    assert WG.reason("conv2d_input_grad", (8, 4, 3, 3), ok, torch.float32, True)        # TF32
    assert WG.reason("conv2d_input_grad", (8, 4, 3, 3), ok, torch.bfloat16, False)
    assert WG.reason("conv2d_input_grad", (8, 4, 5, 5), ok, torch.float32, False)
    assert WG.reason("conv2d_input_grad", (8, 4, 3, 3), dict(ok, stride=2), torch.float32, False)
    assert WG.reason("conv2d_weight_grad", (8, 4, 3, 3), ok, torch.float32, False)


@pytest.mark.parametrize("case", CASES[:3])
def test_the_transforms_are_exact_in_float64(case):
    """With float64 sums the only differences from the direct float64 gradient are the float32 U and V the
    kernel forms, and those the bound computes exactly: the model equals the direct result to rounding of
    float64 when U and V are taken in float64 (here via the exact emulation against the bound's det term)."""
    N, O, C, H, pad, kind = case
    g, w = _data(*case)
    ref = _direct64(g, w, pad, H, H)
    model = _emulate(g, w, pad, H, H, exact=True)
    bound = WG.error_bound(g, w, ref, pad, "cpu")
    assert float(((model - ref).abs() / bound).max()) <= 1.0


@pytest.mark.parametrize("case", CASES)
def test_the_declared_order_stays_inside_its_bound(case):
    N, O, C, H, pad, kind = case
    g, w = _data(*case)
    ref = _direct64(g, w, pad, H, H)
    got = _emulate(g, w, pad, H, H)
    bound = WG.error_bound(g, w, ref, pad, "cpu")
    assert float(((got.double() - ref).abs() / bound).max()) <= 1.0


@pytest.mark.parametrize("case", CASES)
def test_a_channel_ten_roundings_off_is_over_the_bound(case):
    """Rule 19: one output channel plane (image 0, channel 1) moved by 10x the measured rms rounding of the
    declared order is over the bound somewhere; the correct output is not."""
    N, O, C, H, pad, kind = case
    g, w = _data(*case)
    ref = _direct64(g, w, pad, H, H)
    got = _emulate(g, w, pad, H, H).double()
    rms = float((got - ref).pow(2).mean().sqrt())
    bound = WG.error_bound(g, w, ref, pad, "cpu")
    bad = got.clone()
    bad[0, 1] += 10 * rms
    assert float(((got - ref).abs() / bound).max()) <= 1.0
    assert float(((bad - ref).abs() / bound).max()) > 1.0


# --------------------------------------------------------------------------------------------- CUDA

@needs_gpu
@pytest.mark.parametrize("case", CASES)
def test_kernel_is_inside_its_bound_and_repeats_bitwise(case):
    N, O, C, H, pad, kind = case
    g, w = _data(*case, device="cuda")
    ref = _direct64(g.cpu(), w.cpu(), pad, H, H)
    out = WG.input_grad(g, w, (H, H), pad)
    bound = WG.error_bound(g, w, ref.cuda(), pad, "cuda")
    assert float(((out.double() - ref.cuda()).abs() / bound).max()) <= 1.0
    assert torch.equal(out, WG.input_grad(g, w, (H, H), pad))


@needs_gpu
def test_kernel_bits_follow_neither_the_batch_nor_the_tiles():
    N, O, C, H, pad = 3, 40, 24, 12, 1
    g, w = _data(N, O, C, H, pad, "randn", device="cuda")
    full = WG.input_grad(g, w, (H, H), pad)
    assert torch.equal(full[1:2], WG.input_grad(g[1:2].contiguous(), w, (H, H), pad))
    for tiles in ((16, 32, 4, 2), (64, 16, 4, 3), (32, 128, 8, 2)):
        assert torch.equal(full, WG.input_grad(g, w, (H, H), pad, tiles=tiles)), tiles


def _prog(N, O, C, H, pad):
    from truestar.ir.core import Builder
    b = Builder("conv2d_input_grad")
    OH = H + 2 * pad - 2
    gv = b.input("g", torch.float32, (N, O, OH, OH))
    wv = b.input("w", torch.float32, (O, C, 3, 3))
    return b.build([b.op("conv2d_input_grad", gv, wv, input_size=[H, H], stride=1, padding=pad, dilation=1,
                         groups=1)])


@needs_gpu
def test_compiled_program_runs_winograd_and_checks_it(monkeypatch):
    from truestar import ir
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_CONV_WINOGRAD", "1")
    N, O, C, H, pad = 2, 48, 16, 14, 1
    g, w = _data(N, O, C, H, pad, "randn")
    cp = compile_program(_prog(N, O, C, H, pad), "cuda", "float32")
    out = cp([g.cuda(), w.cuda()])[0]
    assert cp.verified
    lib = cp.report.library
    assert len(lib) == 1 and "Winograd" in lib[0]["impl"], lib
    want = ir.run(_prog(N, O, C, H, pad), g.double(), w.double())[0]
    assert float((out.double().cpu() - want).norm() / want.norm()) < 1e-5
    assert torch.equal(out, cp([g.cuda(), w.cuda()])[0])


@needs_gpu
def test_the_default_keeps_the_direct_kernel(monkeypatch):
    from truestar.compiler import compile_program
    monkeypatch.delenv("TRUESTAR_CONV_WINOGRAD", raising=False)
    N, O, C, H, pad = 2, 16, 8, 10, 1
    cp = compile_program(_prog(N, O, C, H, pad), "cuda", "float32")
    g, w = _data(N, O, C, H, pad, "randn")
    cp([g.cuda(), w.cuda()])
    assert "Winograd" not in cp.report.library[0]["impl"]


@needs_gpu
@pytest.mark.parametrize("mult", [10.0, 1000.0])
def test_a_broken_winograd_kernel_is_refused(mult, monkeypatch):
    """A kernel whose output channel plane is off by 10x (and 1000x) the measured rounding fails the first call
    check."""
    from truestar.compiler import ProgramMismatchError, compile_program
    monkeypatch.setenv("TRUESTAR_CONV_WINOGRAD", "1")
    N, O, C, H, pad = 2, 48, 16, 14, 1
    g, w = _data(N, O, C, H, pad, "randn")
    good = WG.input_grad(g.cuda(), w.cuda(), (H, H), pad)
    ref = _direct64(g, w, pad, H, H)
    rms = float((good.double().cpu() - ref).pow(2).mean().sqrt())
    real = WG.input_grad

    def broken(*a, **k):
        y = real(*a, **k)
        y[0, 1] += mult * rms
        return y
    monkeypatch.setattr(WG, "input_grad", broken)
    cp = compile_program(_prog(N, O, C, H, pad), "cuda", "float32")
    with pytest.raises(ProgramMismatchError, match="Winograd order"):
        cp([g.cuda(), w.cuda()])


@pytest.mark.parametrize("case", CASES)
def test_the_fixed_conv_tolerance_would_pass_the_planted_channel(case):
    """Why the Winograd step has its own check: the fixed tolerance of a convolution gradient step (and the
    same times the transform growth 64/9, the 11-29 draft) accepts the channel plane 10x the rounding off that
    the derived bound refuses (test_a_channel_ten_roundings_off_is_over_the_bound)."""
    from types import SimpleNamespace
    from truestar.compiler import runtime as R
    from truestar.kernel import verify as KV
    N, O, C, H, pad, kind = case
    g, w = _data(*case)
    ref = _direct64(g, w, pad, H, H)
    got = _emulate(g, w, pad, H, H).double()
    rms = float((got - ref).pow(2).mean().sqrt())
    bad = got.clone()
    bad[0, 1] += 10 * rms
    node = _prog(N, O, C, H, pad).nodes[0]
    tol = R._conv_tolerance(node, SimpleNamespace(dtype="float32", allow_tf32=False, device="cuda"))
    assert KV.compare("x", bad.numpy(), ref.numpy(), tol).ok
    assert KV.compare("x", bad.numpy(), ref.numpy(), tol * 64 / 9).ok



# ------------------------------------------------------------------------- constant operands
# The review's probe (a development branch 6263822c, tests/test_review03b_wino.py): with g and w each one value
# and many summed channels every addend of the running channel sum is the same, so its roundings share a sign
# and size; the GPU fuses the running m into the dot's FMA chain (one running sum over all channels). The bound
# must hold there (rigorous tier), and still refuse a planted error.

CONST = [
    # (N, O summed, C, H, pad, g value, w value)
    (1, 256, 4, 6, 1, 0.1, 0.1),
    (1, 1024, 4, 6, 1, 0.1, 0.1),
    (1, 2048, 4, 6, 1, 0.1, 0.1),
    (1, 2048, 4, 6, 1, 1.0, 0.1),
    (1, 2048, 4, 6, 1, 0.3, 0.7),
]


def _const(N, O, C, H, pad, gv, wv, device="cpu"):
    OH = H + 2 * pad - 2
    g = torch.full((N, O, OH, OH), gv, dtype=torch.float32, device=device)
    w = torch.full((O, C, 3, 3), wv, dtype=torch.float32, device=device)
    return g, w


def _emulate_fused(g, w, pad, H, W):
    """The GPU's accumulation of the declared order: m += dot as ONE running float32 sum over every summed
    channel (each step an FMA rounded once), then the output adds in xi order."""
    q = WG._q(pad)
    x = g.float().cpu()
    N, CI = x.shape[:2]
    U = WG.filter_transform(w.cpu())
    CO = U.shape[2]
    pt = WG._patches(x, q, H, W)
    T = pt.shape[2]
    y = torch.zeros((4, N, CO, T), dtype=torch.float32)
    for xi in range(16):
        a, b = divmod(xi, 4)
        V = WG._v32(pt, a, b).double()
        m = torch.zeros((N, CO, T), dtype=torch.float32)
        for k in range(CI):
            m = (m.double() + V[:, k, None, :] * U[xi, k][None, :, None].double()).float()
        for j in range(4):
            i0, j0 = divmod(j, 2)
            cj = WG.AT[i0][a] * WG.AT[j0][b]
            if cj:
                y[j] = y[j] + cj * m
    TW = -(-W // 2)
    out = torch.zeros((N, CO, 2 * (-(-H // 2)), 2 * TW), dtype=torch.float32)
    for j in range(4):
        i0, j0 = divmod(j, 2)
        out[:, :, i0::2, j0::2] = y[j].reshape(N, CO, T // TW, TW)
    return out[:, :, :H, :W]


@pytest.mark.parametrize("case", CONST)
def test_constant_operands_stay_inside_the_bound_in_both_accumulations(case):
    N, O, C, H, pad, gv, wv = case
    g, w = _const(*case)
    ref = _direct64(g, w, pad, H, H)
    bound = WG.error_bound(g, w, ref, pad, "cpu")
    for got in (_emulate(g, w, pad, H, H), _emulate_fused(g, w, pad, H, H)):
        r = float(((got.double() - ref).abs() / bound).max())
        assert r <= 1.0, (case, r)


@pytest.mark.parametrize("case", CONST[1:3])
def test_constant_operands_a_planted_error_is_refused(case):
    """The rigorous tier is not a blanket: an output plane moved by 10x the fused accumulation's largest error
    is over the bound."""
    N, O, C, H, pad, gv, wv = case
    g, w = _const(*case)
    ref = _direct64(g, w, pad, H, H)
    got = _emulate_fused(g, w, pad, H, H).double()
    err = float((got - ref).abs().max())
    assert err > 0
    bound = WG.error_bound(g, w, ref, pad, "cpu")
    bad = got.clone()
    bad[0, 1] += 10 * err
    assert float(((got - ref).abs() / bound).max()) <= 1.0
    assert float(((bad - ref).abs() / bound).max()) > 1.0


@needs_gpu
@pytest.mark.parametrize("case", CONST)
def test_gpu_kernel_inside_bound_constant(case):
    N, O, C, H, pad, gv, wv = case
    g, w = _const(*case, device="cuda")
    ref = _direct64(g.cpu(), w.cpu(), pad, H, H)
    out = WG.input_grad(g, w, (H, H), pad)
    bound = WG.error_bound(g, w, ref.cuda(), pad, "cuda")
    r = float(((out.double() - ref.cuda()).abs() / bound).max())
    err = float((out.double() - ref.cuda()).abs().max())
    assert r <= 1.0, f"GPU kernel ratio {r:.3g} max err {err:.3g} case {case}"


@needs_gpu
def test_compiled_program_verifies_the_constant_case(monkeypatch):
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_CONV_WINOGRAD", "1")
    N, O, C, H, pad, gv, wv = CONST[2]
    g, w = _const(N, O, C, H, pad, gv, wv)
    cp = compile_program(_prog(N, O, C, H, pad), "cuda", "float32")
    cp([g.cuda(), w.cuda()])
    assert cp.verified
    assert "Winograd" in cp.report.library[0]["impl"]


# ------------------------------------------------------------------------- the transform check

@pytest.mark.parametrize("case", CASES[:2])
def test_a_wrong_kernel_filter_transform_is_not_absorbed(case, monkeypatch):
    """The kernel's transform 1e-4 off: the bound takes U from the raw weights itself, so the output of that
    transform is refused (before: the bound reused the kernel's transform and accepted it)."""
    N, O, C, H, pad, kind = case
    g, w = _data(*case)
    ref = _direct64(g, w, pad, H, H)
    real = WG.filter_transform64
    monkeypatch.setattr(WG, "filter_transform64", lambda w_: real(w_) * (1.0 + 1e-4))
    bad = _emulate(g, w, pad, H, H).double()
    bound = WG.error_bound(g, w, ref, pad, "cpu")
    assert float(((bad - ref).abs() / bound).max()) > 1.0


@pytest.mark.parametrize("case", CASES[:2])
def test_a_transform_bug_shared_with_the_bound_is_capped(case, monkeypatch):
    """A wrong input transform table shared by the bound's V and a kernel: the gap to the float64 direct sum is
    over its derived cap, so the bound does not widen to it (before: uncapped, the bound absorbed it and the
    wrong output passed)."""
    N, O, C, H, pad, kind = case
    g, w = _data(*case)
    ref = _direct64(g, w, pad, H, H)
    rows = list(WG.ROWS)
    rows[3] = (1, 3, 1)                       # d1 + d3 instead of d1 - d3
    monkeypatch.setattr(WG, "ROWS", tuple(rows))
    bad = _emulate(g, w, pad, H, H).double()
    bound = WG.error_bound(g, w, ref, pad, "cpu")
    assert float(((bad - ref).abs() / bound).max()) > 1.0


@pytest.mark.parametrize("case", CASES[:2])
def test_the_transform_gap_is_reported(case, monkeypatch):
    N, O, C, H, pad, kind = case
    g, w = _data(*case)
    ref = _direct64(g, w, pad, H, H)
    _, gap = WG.error_bound(g, w, ref, pad, "cpu", gap=True)
    assert gap == 0.0                         # the correct transform: no gap over the cap
    rows = list(WG.ROWS)
    rows[3] = (1, 3, 1)
    monkeypatch.setattr(WG, "ROWS", tuple(rows))
    _, gap = WG.error_bound(g, w, ref, pad, "cpu", gap=True)
    assert gap > 1.0


@pytest.mark.parametrize("case", CASES[:3])
def test_the_bounds_own_transform_rounds_to_the_kernels(case):
    """On float32 weights the bound's independent transform rounds to the kernel's U bit for bit."""
    g, w = _data(*case)
    assert torch.equal(WG.reference_filter64(w).float(), WG.filter_transform(w))


# ------------------------------------------------------------------------- operand dtypes

def _step(opts, gdt=torch.float32):
    from truestar.compiler import runtime as R
    from truestar.ir.core import Builder
    N, O, C, H, pad = 1, 16, 8, 8, 1
    b = Builder("conv2d_input_grad")
    gv = b.input("g", gdt, (N, O, H, H))
    wv = b.input("w", torch.float32, (O, C, 3, 3))
    prog = b.build([b.op("conv2d_input_grad", gv, wv, input_size=[H, H], stride=1, padding=pad, dilation=1,
                         groups=1)])
    return R.ConvGradStep("s", prog.nodes[0], [0, 1], 2, opts)


def test_a_mixed_program_with_a_16_bit_cotangent_keeps_the_direct_kernel(monkeypatch):
    from types import SimpleNamespace
    if WG.triton is None:
        pytest.skip("Triton is not installed")
    monkeypatch.setenv("TRUESTAR_CONV_WINOGRAD", "1")
    opts = SimpleNamespace(dtype="float32", allow_tf32=False, mixed=True)
    assert _step(opts).winograd
    assert not _step(opts, torch.bfloat16).winograd


def test_the_check_defers_when_the_direct_kernel_ran(monkeypatch):
    from types import SimpleNamespace
    from truestar.compiler import runtime as R
    seen = []
    monkeypatch.setattr(R.GroupCheck, "run", lambda self, plan, step, env, rt: seen.append(step))
    chk = R.WinogradCheck.__new__(R.WinogradCheck)
    step = SimpleNamespace(ran_winograd=False)
    R.WinogradCheck.run(chk, None, step, {}, None)
    assert seen == [step]


@needs_gpu
def test_a_bfloat16_cotangent_takes_the_direct_kernel_at_run_time(monkeypatch):
    """AMP: a bfloat16 g reaching a step planned for Winograd runs the direct kernel (the Winograd kernel and its
    bound are float32 only)."""
    from types import SimpleNamespace
    from truestar.compiler import conv_bwd
    monkeypatch.setenv("TRUESTAR_CONV_WINOGRAD", "1")
    step = _step(SimpleNamespace(dtype="float32", allow_tf32=False, mixed=False))
    assert step.winograd
    gen = torch.Generator().manual_seed(3)
    g = torch.randn(1, 16, 8, 8, generator=gen).to("cuda", torch.bfloat16)
    w = torch.randn(16, 8, 3, 3, generator=gen).cuda()
    env = {0: g, 1: w}
    step.run(env, SimpleNamespace(node=None, dims=None))
    assert not getattr(step, "ran_winograd", True)
    want = conv_bwd.conv_input_grad(g, w, (8, 8), **step.kw)
    assert env[2].dtype == want.dtype and torch.equal(env[2], want)
