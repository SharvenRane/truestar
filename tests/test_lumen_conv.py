"""The Lumen tap conv (lumen/conv.py) gives the Triton tap mode conv's bits.

Both sum every output as taps outer, channel steps of 16 inner, one m16n8k16 mma per step into a
float32 accumulator from +0, then one cvt.rn: the same chain, so the same bits for every schedule
of either. These tests compare them bit for bit over resnet18's 3 x 3 layers, random shapes and
every schedule of the sweep, check the compiled route takes the convs it should and keeps Triton
for the ones it cannot, and pin the bits of a fixed problem (a change of the chain fails here).
"""

import hashlib
import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_lumenconv_"))

from truestar.compiler import compile_program  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402
from truestar.kernel import compiler as kc  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0 and \
            torch.cuda.get_device_capability()[0] >= 8
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="the tap conv is an sm_80+ CUDA kernel")

# resnet18's 3 x 3 layers (C, O, H, stride) and random shapes (C, O, H, W, k, stride, pad, dil)
RESNET = {"l1": (64, 64, 56, 1), "l2s2": (64, 128, 56, 2), "l2": (128, 128, 28, 1),
          "l3s2": (128, 256, 28, 2), "l3": (256, 256, 14, 1), "l4s2": (256, 512, 14, 2), "l4": (512, 512, 7, 1)}
RANDOM = {"r1": (32, 40, 9, 11, 3, 1, 1, 1), "r2": (96, 24, 13, 6, 3, 2, 0, 1), "r3": (64, 136, 10, 10, 5, 1, 2, 1),
          "r4": (32, 8, 15, 9, 3, 1, 2, 2), "r5": (160, 72, 5, 5, 1, 1, 0, 1), "r6": (64, 64, 17, 17, 3, 3, 1, 1),
          "r7": (128, 16, 4, 20, 3, 1, 1, 1)}


def _prog(C, O, H, W, k, s, p, d, dt):
    b = Builder("tapconv")
    x = b.input("x", dt, ("B", C, H, W))
    w = b.input("w", dt, (O, C, k, k))
    return b.build([b.op("conv2d", x, w, None, stride=s, padding=p, dilation=d, groups=1)])


def _conv_cks(cp):
    return [s.ck for _, s in cp.plan.all_steps()
            if getattr(s, "ck", None) is not None and getattr(s.ck.art, "plan", None) is not None
            and s.ck.art.plan.kind == "conv"]


def _run(prog, dt, ins, route: bool, monkeypatch):
    from truestar.lumen import conv as LC
    monkeypatch.setattr(LC, "ROUTE", "all" if route else "off")
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    kc.clear_memory_cache()
    cp = compile_program(prog, "cuda", "bfloat16" if dt == torch.bfloat16 else "float16")
    outs = [cp(i)[0] for i in ins]
    return cp, outs


def _bits(t):
    return t.contiguous().view(torch.int16)


def _inputs(C, O, H, W, k, dt, batches, cl, seed):
    g = torch.Generator().manual_seed(seed)
    res = []
    for n in batches:
        x = torch.randn(n, C, H, W, generator=g).to(dt).cuda()
        if cl:
            x = x.to(memory_format=torch.channels_last)
        res.append([x, (torch.randn(O, C, k, k, generator=g) / (C * k * k) ** 0.5).to(dt).cuda()])
    return res


def _same_as_triton(shape, dt, cl, monkeypatch, expect_route=True):
    C, O, H, W, k, s, p, d = shape
    prog = _prog(C, O, H, W, k, s, p, d, dt)
    ins = _inputs(C, O, H, W, k, dt, (3, 5), cl, seed=C + O + H)
    _, want = _run(prog, dt, ins, False, monkeypatch)
    cp, got = _run(prog, dt, ins, True, monkeypatch)
    cks = _conv_cks(cp)
    assert cks
    launched = sum(getattr(ck, "lumen_launches", 0) for ck in cks)
    if expect_route:
        assert launched > 0, "the tap conv did not run"
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(_bits(a), _bits(b)), f"{int((_bits(a) != _bits(b)).sum())} outputs differ"
    r64 = torch.nn.functional.conv2d(ins[0][0].double(), ins[0][1].double(), stride=s, padding=p, dilation=d)
    assert torch.allclose(got[0].double(), r64, rtol=3e-2, atol=3e-2)
    return launched


@gpu
@pytest.mark.parametrize("layer", sorted(RESNET))
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_resnet18_layers_give_the_triton_bits(layer, dt, monkeypatch):
    C, O, H, s = RESNET[layer]
    _same_as_triton((C, O, H, H, 3, s, 1, 1), dt, True, monkeypatch)


@gpu
@pytest.mark.parametrize("case", sorted(RANDOM))
def test_random_shapes_give_the_triton_bits(case, monkeypatch):
    C, O, H, W, k, s, p, d = RANDOM[case]
    _same_as_triton((C, O, H, W, k, s, p, d), torch.bfloat16, True, monkeypatch)


# NCHW inputs (images over small_image at stride 1 are read in place): the register A path
NCHW = {"l1": (64, 64, 56, 56, 3, 1, 1, 1), "l2": (128, 128, 28, 28, 3, 1, 1, 1), "r1": (64, 32, 20, 20, 3, 1, 1, 1),
        "r2": (32, 40, 23, 19, 3, 1, 1, 1), "r3": (96, 64, 30, 30, 5, 1, 2, 1), "r4": (64, 16, 33, 33, 3, 1, 2, 2)}


@gpu
@pytest.mark.parametrize("case", sorted(NCHW))
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_an_nchw_input_runs_the_register_path_with_the_triton_bits(case, dt, monkeypatch):
    launched = _same_as_triton(NCHW[case], dt, False, monkeypatch)
    assert launched > 0


@gpu
@pytest.mark.parametrize("xc", [0, 1])
def test_the_register_and_copy_paths_agree(xc):
    """One problem through both A paths and several schedules: every result bitwise equal."""
    from truestar.lumen import conv as LC
    g = torch.Generator().manual_seed(11)
    B, C, O, H = 4, 64, 64, 21
    x = torch.randn(B, C, H, H, generator=g).to(torch.bfloat16).cuda()
    w = (torch.randn(3, 3, C, O, generator=g) / 24).to(torch.bfloat16).cuda()
    geo = LC.ConvGeom(C, O, H, H, H, H, 3, 3, 1, 1, 1, 1)
    xs = [x, x.contiguous(memory_format=torch.channels_last)]
    res = []
    for cfg in (LC.TapConfig(), LC.TapConfig(fragpipe=False), LC.TapConfig(64, 64, 32, 2, 2, 3),
                LC.TapConfig(128, 64, 64, 4, 2, 3)):
        for xx in (xs if xc else xs[:1]):
            if LC.takes(xx, w, torch.empty(B, O, H, H, dtype=x.dtype, device="cuda"), geo, cfg):
                continue
            out = torch.empty(B, O, H, H, dtype=x.dtype, device="cuda")
            LC.conv_fwd(xx, w, out, geo, cfg)
            res.append(out)
    torch.cuda.synchronize()
    assert len(res) >= 3
    for r in res[1:]:
        assert torch.equal(_bits(r), _bits(res[0]))


@gpu
def test_channels_not_a_multiple_of_32_keep_triton(monkeypatch):
    launched = _same_as_triton((48, 32, 8, 8, 3, 1, 1, 1), torch.bfloat16, True, monkeypatch, expect_route=False)
    assert launched == 0


@gpu
def test_every_schedule_gives_the_same_bits():
    """The tap conv's schedules (tiles, warps, stages, fragment pipeline) against each other and
    against the Triton kernel's every BK: one chain, one result."""
    from truestar.lumen import conv as LC
    B, C, O, H, s = 4, 128, 96, 12, 1
    geo = LC.ConvGeom(C, O, H, H, H, H, 3, 3, s, s, 1, 1)
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(B, C, H, H, device="cuda", generator=g).to(torch.bfloat16).to(memory_format=torch.channels_last)
    w = (torch.randn(3, 3, C, O, device="cuda", generator=g) / 30).to(torch.bfloat16)
    ref = None
    for cfg in [LC.TapConfig(128, 64, 32, 2, 2, 4), LC.TapConfig(64, 32, 32, 2, 1, 3, fragpipe=False),
                LC.TapConfig(64, 128, 64, 2, 2, 3), LC.TapConfig(128, 128, 32, 2, 4, 2),
                LC.TapConfig(256, 32, 32, 4, 1, 4)]:
        for out_cl in (False, True):
            out = torch.empty(B, O, H, H, device="cuda", dtype=torch.bfloat16)
            if out_cl:
                out = out.to(memory_format=torch.channels_last)
            assert LC.takes(x, w, out, geo, cfg) is None
            LC.conv_fwd(x, w, out, geo, cfg)
            if ref is None:
                ref = out.contiguous()
            assert torch.equal(_bits(out), _bits(ref)), (cfg, out_cl)


def _fixed_problem():
    """A fixed bfloat16 problem whose sums round differently in another order (no RNG)."""
    B, C, O, H = 4, 256, 64, 12
    i = torch.arange(B * C * H * H, dtype=torch.float64)
    x = (torch.sin(i * 0.731) * torch.exp2(torch.round(6 * torch.sin(i * 0.3)))).reshape(B, H, H, C).permute(0, 3, 1, 2)
    j = torch.arange(O * C * 9, dtype=torch.float64)
    w = (torch.sin(j * 1.37) * torch.exp2(torch.round(6 * torch.cos(j * 0.11)))).reshape(O, C, 3, 3)
    return x.to(torch.bfloat16), w.to(torch.bfloat16)


# sha256 (first 16 hex) of the bfloat16 output of _fixed_problem through the compiled program, per
# arch: recorded from the Triton conv on an L40S (sm_89) on 2026-12-07 before the tap conv existed
# (cuDNN, another order, gives 683d418c363cbba9 there: the problem is order sensitive)
GOLDEN = {"sm_89": "3e957b3029fb1fad"}


@gpu
def test_the_bits_of_a_fixed_problem_do_not_move(monkeypatch):
    from truestar.lumen import driver
    arch = driver.arch(0)
    if GOLDEN.get(arch) is None:
        pytest.skip(f"no recorded bits for {arch}")
    x, w = _fixed_problem()
    prog = _prog(256, 64, 12, 12, 3, 1, 1, 1, torch.bfloat16)
    for route in (False, True):
        cp, outs = _run(prog, torch.bfloat16, [[x.cuda().to(memory_format=torch.channels_last), w.cuda()]],
                        route, monkeypatch)
        h = hashlib.sha256(_bits(outs[0]).cpu().numpy().tobytes()).hexdigest()[:16]
        assert h == GOLDEN[arch], (route, h)
        if route:
            assert sum(getattr(ck, "lumen_launches", 0) for ck in _conv_cks(cp)) > 0


# ----------------------------------------------------------------------------- input gradient

# (C, O, H, kernel, stride, padding): resnet18's input gradients and random ones
DGRAD = {"l1": (64, 64, 56, 3, 1, 1), "l2s2": (64, 128, 56, 3, 2, 1), "l2": (128, 128, 28, 3, 1, 1),
         "l3s2": (128, 256, 28, 3, 2, 1), "l3": (256, 256, 14, 3, 1, 1), "l4s2": (256, 512, 14, 3, 2, 1),
         "l4": (512, 512, 7, 3, 1, 1), "r1": (24, 64, 11, 3, 1, 1), "r2": (40, 96, 12, 5, 2, 2),
         "r3": (8, 32, 9, 3, 1, 0), "r4": (16, 64, 10, 3, 2, 0)}


def _dgrad(g, w, H, s, p, on, monkeypatch):
    from truestar.compiler import conv_bwd
    from truestar.lumen import conv as LC
    monkeypatch.setattr(LC, "ROUTE", "all" if on else "off")
    return conv_bwd.conv_input_grad(g, w, (H, H), s, p)


@gpu
@pytest.mark.parametrize("case", sorted(DGRAD))
@pytest.mark.parametrize("cl", [False, True])
def test_input_gradient_gives_the_triton_bits(case, cl, monkeypatch):
    from truestar.compiler import conv_bwd
    C, O, H, k, s, p = DGRAD[case]
    OH = (H + 2 * p - k) // s + 1
    gen = torch.Generator().manual_seed(C + O + H + int(cl))
    for dt in (torch.bfloat16, torch.float16):
        g = torch.randn(3, O, OH, OH, generator=gen).to(dt).cuda()
        if cl:
            g = g.to(memory_format=torch.channels_last)
        w = (torch.randn(O, C, k, k, generator=gen) / (O * k * k) ** 0.5).to(dt).cuda()
        ref = _dgrad(g, w, H, s, p, False, monkeypatch)
        got = _dgrad(g, w, H, s, p, True, monkeypatch)
        torch.cuda.synchronize()
        assert got.dtype == ref.dtype and got.shape == ref.shape
        assert torch.equal(_bits(got), _bits(ref)), f"{dt}: {int((_bits(got) != _bits(ref)).sum())} differ"
        lumen = [p_ for p_ in conv_bwd._PLANS.values()
                 if any(isinstance(r, conv_bwd._LumenRun) for r in p_.runs) and p_.oshape == tuple(got.shape)]
        assert lumen, "no input gradient plan ran on the tap conv"


@gpu
def test_repeated_calls_take_the_bound_launch_with_the_same_bits(monkeypatch):
    """After the first (verified) calls a signature launches through the bound closure (_bind): every
    later call still gives the Triton bits and still runs the tap conv."""
    C, O, H, s = RESNET["l3"]
    prog = _prog(C, O, H, H, 3, s, 1, 1, torch.bfloat16)
    ins = _inputs(C, O, H, H, 3, torch.bfloat16, (4,), True, seed=5)
    _, want = _run(prog, torch.bfloat16, ins, False, monkeypatch)
    cp, _ = _run(prog, torch.bfloat16, ins, True, monkeypatch)
    cks = _conv_cks(cp)
    before = sum(ck.lumen_launches for ck in cks)
    for _ in range(6):
        got = cp(ins[0])[0]
        assert torch.equal(_bits(got), _bits(want[0]))
    assert sum(ck.lumen_launches for ck in cks) >= before + 6
    assert any(L.go is not None for ck in cks for L in ck._fast.values())


@gpu
def test_the_default_routes_only_the_measured_layers(monkeypatch):
    """lumen.conv.ROUTE "measured" (the default) runs the tap conv on the layers of LAYER_CONFIGS only."""
    from truestar.lumen import conv as LC
    for shape, want_route in (((256, 256, 14, 14, 3, 1, 1, 1), True), ((64, 64, 9, 9, 3, 1, 1, 1), False)):
        C, O, H, W, k, s, p, d = shape
        assert ((C, O, H, W, k, k, s, s) in LC.LAYER_CONFIGS) == want_route
        prog = _prog(C, O, H, W, k, s, p, d, torch.bfloat16)
        ins = _inputs(C, O, H, W, k, torch.bfloat16, (2,), True, seed=3)
        monkeypatch.setattr(LC, "ROUTE", "measured")
        monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
        kc.clear_memory_cache()
        cp = compile_program(prog, "cuda", "bfloat16")
        cp(ins[0])
        launched = sum(ck.lumen_launches for ck in _conv_cks(cp))
        assert (launched > 0) == want_route
