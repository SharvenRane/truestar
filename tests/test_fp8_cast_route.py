"""Float8 codes do not depend on the GPU's float32 to float8 cast route (AWS L40S, 12-03).

Triton 3.7 casts float32 to float8 through float16 below sm_90 (a rounding to float16, then one to
float8) and directly from sm_90. Next to a float8 midpoint the two roundings pick the other code: on
the L40S (sm_89) the FP8 training layer's first call check found 552 activation codes off the
format's rule (M 300, K 512). The quantizers now round onto the float8 grid in float32 first, so the
cast is exact on either route. ``quant.kernels._CAST_VIA_F16`` makes the quantizers take the float16
route on any GPU, so the sm_89 route is checked here on the GPU at hand.

Below sm_89 the float8 kernels are refused with TS1890 before anything compiles (AWS A10G, 12-03:
a Triton CompilationError escaped from the FP8 training quantizer and the fp8 KV cache decode)."""

import pytest
import torch

from truestar.quant import formats as F

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
fp8_gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                             reason="float8 kernels need sm_89 (below it they are refused, tests below)")


def _hard_values(fmt):
    """Values right next to every midpoint of the format's grid (offsets far below half a float16
    step, so a first rounding to float16 lands on the midpoint), both signs, plus the grid itself."""
    mags = fmt.table(torch.device("cpu"))[: 1 << (fmt.bits - 1)].double()
    mags = mags[torch.isfinite(mags)]
    mags = mags[mags <= fmt.max_finite]
    mid = (mags[1:] + mags[:-1]) / 2
    vals = [mags, mid]
    for rel in (2.0 ** -14, 2.0 ** -20):
        vals += [mid * (1 + rel), mid * (1 - rel)]
    v = torch.cat(vals).float()                            # every one of these is a float32 value
    v = v[v > 0]
    return torch.cat([v, -v])


def _rows(fmt, width=128):
    """[R, width] float32 rows: column 0 holds the format's largest value, so every row and every
    group of 128 has the scale amax / max = 1 exactly and the quotient is the value itself."""
    v = _hard_values(fmt)
    per = width - 1
    R = -(-v.numel() // per)
    x = torch.zeros(R * per)
    x[: v.numel()] = v
    x = torch.cat([torch.full((R, 1), fmt.max_finite), x.view(R, per)], dim=1)
    return x.cuda()


def _bad(fmt, x, codes, scale=None):
    """Codes whose value is not the format's rounding of x / scale (scale per row, or one)."""
    x = x.double().cpu()
    if scale is not None:
        s = scale.double().cpu().reshape(-1, 1) if scale.numel() > 1 else scale.double().cpu().reshape(())
        x = torch.where(s > 0, x / s, torch.zeros_like(x))
    want = fmt.decode(fmt.encode(x))
    got = fmt.decode(codes.view(torch.uint8).long().cpu())
    return int((want != got).sum())


def test_the_float16_route_rounds_twice_next_to_the_midpoints():
    """What the sm_89 route does, on the CPU: a first rounding to float16 moves values next to an
    E4M3 midpoint onto it, and the second rounding then picks the even neighbour."""
    x = _hard_values(F.E4M3)
    direct = x.to(torch.float8_e4m3fn).float()
    via16 = x.half().to(torch.float8_e4m3fn).float()
    assert int((direct != via16).sum()) > 100
    want = F.E4M3.decode(F.E4M3.encode(x.double()))
    assert torch.equal(direct.double(), want)            # torch's own cast is the format's rule


_GRID_SCRIPT = r'''
import sys, torch, triton, triton.language as tl
from truestar.quant import kernels as Q

@triton.jit
def grid_k(x_ptr, y_ptr, n, FMAX: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    q = tl.load(x_ptr + r, mask=r < n, other=0.0)
    tl.store(y_ptr + r, Q._fp8_clamp_grid(q, FMAX), mask=r < n)

bad = 0
for name, dt, fmax in (("e4m3", torch.float8_e4m3fn, 448.0), ("e5m2", torch.float8_e5m2, 57344.0)):
    g = torch.Generator().manual_seed(3)
    grid = torch.arange(0, 1 << 8, dtype=torch.int32).to(torch.uint8).view(dt).float()
    grid = grid[torch.isfinite(grid) & (grid.abs() <= fmax)]
    bits = torch.cat([grid, (grid[1:] + grid[:-1]) / 2]).view(torch.int32)
    near = (bits[:, None] + torch.arange(-64, 65, dtype=torch.int32)[None, :]).reshape(-1).view(torch.float32)
    rnd = torch.exp2(torch.rand(200000, generator=g) * 40 - 26) * torch.sign(torch.randn(200000, generator=g))
    x = torch.cat([near, -near, rnd, torch.tensor([0.0, -0.0, fmax, -fmax, 1e-45, -1e-45, 2 * fmax, -2 * fmax,
                                                   float("inf"), float("-inf"), float("nan"), -float("nan")])])
    x = x.contiguous()
    y = torch.empty_like(x)
    grid_k[(triton.cdiv(x.numel(), 4096),)](x, y, x.numel(), FMAX=fmax, B=4096)
    nan = torch.isnan(x)
    want = torch.where(nan, x, x.clamp(-fmax, fmax)).to(dt).float()
    on_grid = y.half().to(dt).float()
    # saturating at +-max; a NaN stays a NaN (its payload is not compared)
    b1 = int(((y.view(torch.int32) != want.view(torch.int32)) & ~nan).sum() + (~torch.isnan(y[nan])).sum())
    b2 = int(((on_grid.view(torch.int32) != y.view(torch.int32)) & ~nan).sum() + (~torch.isnan(on_grid[nan])).sum())
    print(name, x.numel(), "values, not the format's rounding:", b1, "changed by the float16 route:", b2)
    bad += b1 + b2
sys.exit(1 if bad else 0)
'''


def test_the_grid_rounding_is_the_format_rule_and_survives_the_float16_route(tmp_path):
    """quant.kernels._fp8_clamp_grid in Triton's interpreter (CPU, no GPU): for every value within 64
    float32 steps of each E4M3 and E5M2 grid point and midpoint, and 200000 random magnitudes, the
    result is torch's correctly rounded cast bit for bit (signs of zero included), and casting it
    through float16 first changes nothing. Values past the range and infinities saturate, and a
    NaN stays a NaN (review 12-04: the clamp alone turned it into the code of -max or max)."""
    import os
    import subprocess
    import sys
    pytest.importorskip("triton")
    script = tmp_path / "grid_check.py"
    script.write_text(_GRID_SCRIPT)
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=src, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    print(p.stdout)
    assert "e4m3" in p.stdout and "e5m2" in p.stdout


@pytest.fixture(params=[False, True], ids=["direct", "via_float16"])
def route(request, monkeypatch):
    from truestar.quant import kernels as Q
    monkeypatch.setattr(Q, "_CAST_VIA_F16", request.param)
    return request.param


@fp8_gpu
def test_fp8_training_quantizers_follow_the_rule_on_both_routes(route):
    from truestar.quant import fp8train as T
    x = _rows(F.E4M3)
    q, s, qt, st = T.dual_quant(x, "row", "tensor")
    assert torch.equal(s, torch.ones_like(s)) and torch.equal(st, torch.ones_like(st))
    assert _bad(F.E4M3, x, q) == 0
    assert _bad(F.E4M3, x.t(), qt) == 0
    q, s, qt, st = T.dual_quant(x, "tensor", "col")
    assert _bad(F.E4M3, x, q, s) == 0 and _bad(F.E4M3, x.t(), qt, st) == 0
    qw = T.quantize_tensor(x)
    assert float(qw.scale) == 1.0 and _bad(F.E4M3, x, qw.data) == 0
    assert T._check_tensor_quantizer(x, qw) == 0


@fp8_gpu
@pytest.mark.parametrize("elem", ["e4m3", "e5m2"])
def test_fp8_activation_quantizers_follow_the_rule_on_both_routes(elem, route):
    from truestar.quant import kernels as Q
    fmt = F.FP8[elem]
    x = _rows(fmt)
    a = Q.quant_act_fp8(x, elem)
    assert torch.equal(a.scale, torch.ones_like(a.scale)) and _bad(fmt, x, a.data) == 0
    if elem == "e4m3":
        g = Q.quant_act_fp8_groups(x, 128)
        assert torch.equal(g.scale, torch.ones_like(g.scale)) and _bad(fmt, x, g.data) == 0


@fp8_gpu
def test_the_fp8_training_layer_first_call_passes_on_both_routes(route):
    """The AWS L40S failure itself: M 300, K 512, bfloat16, the first call checks every quantizer."""
    from torch import nn
    from truestar.quant import fp8train as T
    T._Checked.seen.clear()
    torch.manual_seed(5)
    lin = T.FP8TrainLinear(nn.Linear(512, 256).cuda().bfloat16())
    x = torch.randn(300, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    (lin(x).float() ** 2).mean().backward()
    assert (300, 256, 512, torch.bfloat16, torch.bfloat16) in T._Checked.seen


def _force_sm86(monkeypatch):
    """An A10G's capability, forced only after the inputs exist: nothing after it may compile
    (Triton reads the capability from torch and would build for sm_86)."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 6))


@cuda
def test_fp8_training_refuses_below_sm89_with_ts1890(monkeypatch):
    from torch import nn
    from truestar.quant import fp8train as T
    from truestar.quant.kernels import QuantKernelError
    lin = T.FP8TrainLinear(nn.Linear(512, 256).cuda().bfloat16())
    x = torch.randn(300, 512, device="cuda", dtype=torch.bfloat16)
    _force_sm86(monkeypatch)
    for call in (lambda: lin(x), lambda: T.quantize_tensor(x), lambda: T.dual_quant(x, "row", "tensor")):
        with pytest.raises(QuantKernelError, match=r"\[TS1890\].*sm_89.*sm_86"):
            call()


@cuda
@pytest.mark.parametrize("fmt", ["fp8", "int4", "nvfp4"])
def test_kv_cache_decode_with_float8_values_refuses_below_sm89_with_ts1890(fmt, monkeypatch):
    from truestar import kvquant as KQ
    g = torch.Generator(device="cuda").manual_seed(1)
    q = torch.randn(1, 4, 1, 128, device="cuda", generator=g).half()
    k, v = (torch.randn(1, 4, 300, 128, device="cuda", generator=g).half() for _ in range(2))
    kc, vc = KQ.quantize(k, fmt, 32), KQ.quantize(v, fmt, 32)
    _force_sm86(monkeypatch)
    with pytest.raises(KQ.KVQuantError, match=r"\[TS1890\].*sm_89.*sm_86") as e:
        KQ.decode_attention(q, kc, vc)
    assert e.value.code == "TS1890"


def _nan_rows(width=128, rows=4):
    g = torch.Generator(device="cuda").manual_seed(9)
    x = torch.randn(rows, width, device="cuda", generator=g)
    x[1, 5] = float("nan")
    return x


def _code_is_nan(codes, dt, r, c):
    return bool(torch.isnan(codes.view(dt)[r, c].float()))


@fp8_gpu
@pytest.mark.parametrize("elem", ["e4m3", "e5m2"])
def test_a_nan_input_stays_nan_in_the_activation_quantizers(elem, route):
    """Review 12-04: tl.minimum and tl.maximum drop a NaN, so the clamp wrote the code of -max or
    max for a NaN input (before this branch too). Now the code of that input is the format's NaN."""
    from truestar.quant import kernels as Q
    dt = torch.float8_e4m3fn if elem == "e4m3" else torch.float8_e5m2
    x = _nan_rows()
    a = Q.quant_act_fp8(x, elem)
    assert _code_is_nan(a.data, dt, 1, 5)
    assert not torch.isnan(a.data.view(dt)[0].float()).any()      # other rows untouched
    if elem == "e4m3":
        g = Q.quant_act_fp8_groups(x, 128)
        assert _code_is_nan(g.data, dt, 1, 5)


@fp8_gpu
def test_a_nan_input_stays_nan_in_the_training_quantizers(route):
    from truestar.quant import fp8train as T
    x = _nan_rows()
    dt = torch.float8_e4m3fn
    for row, tcol in (("row", "tensor"), ("tensor", "col")):
        q, _, qt, _ = T.dual_quant(x, row, tcol)
        assert _code_is_nan(q, dt, 1, 5) and _code_is_nan(qt, dt, 5, 1), (row, tcol)
    assert _code_is_nan(T.quantize_tensor(x).data, dt, 1, 5)


@fp8_gpu
def test_a_nan_nvfp4_block_scale_stays_nan(route):
    """NVFP4 (PC, RTX 5070 Ti, 12-04): a NaN input makes the per call tensor scale NaN (torch's amax
    keeps NaN), so every dequantized value of the call is NaN; the block scales divide by 1 then and
    stay finite (the block amax skips NaN). A block scale itself is NaN when an input is infinite
    (inf / 6 over an infinite tensor scale): the first form of this branch saturated that NaN to 448
    (review 12-04); now it is the E4M3 NaN code and the rest of that row's blocks are 0."""
    from truestar.quant import kernels as Q
    x = _nan_rows().half()
    a = Q.quant_act_fp4(x, "nvfp4")
    assert torch.isnan(a.tensor_scale).all()
    x[1, 5] = float("inf")
    a = Q.quant_act_fp4(x, "nvfp4")
    s = a.scale.float()
    assert torch.isinf(a.tensor_scale).all() and bool(torch.isnan(s[1, 0]))
    assert not torch.isnan(s[0]).any() and float(s[1, 1:].abs().max()) == 0.0
