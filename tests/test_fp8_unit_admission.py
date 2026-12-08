"""Decision D6: a 13 bit FP8 matrix unit is refused with its probe record as the reason, never served in a
tolerance lane (truestar.quant.fp8units, docs/QUANT.md). CPU tests patch the device capability; the
CUDA tests run on the GPU at hand."""

import pytest
import torch

from truestar import codes
from truestar.quant import fp8units as U

CUDA = torch.cuda.is_available()


def test_the_13_bit_units_are_refused_and_their_width_comes_from_the_unit_model():
    from truestar.devsim.tensorcore import unit_for

    for cap, gen in (((8, 9), "ada"), ((9, 0), "h100")):
        r = U.record_for(cap)
        assert r.frac_bits == unit_for(gen, "e4m3").frac_bits == 13
        assert not r.admitted and r.code == "TS1891"
        assert "probe record" in r.evidence
    assert U.record_for((8, 9)).status == "contradicted"
    assert U.record_for((9, 0)).status == "published"


def test_the_25_bit_units_are_admitted_and_run_the_native_dot():
    for cap, status in (((12, 0), "validated"), ((10, 0), "published")):
        r = U.record_for(cap)
        assert r.admitted and r.code is None and r.frac_bits == 25 and r.status == status
        assert r.route == U.NATIVE


def test_a_gpu_without_a_probe_record_is_refused_and_widened():
    for cap in ((12, 1), (10, 3), (11, 0), (8, 6)):
        r = U.record_for(cap)
        assert not r.admitted and r.code == "TS1892" and r.route == U.WIDEN_F16
    r = U.record_for((12, 0), hip=True)          # ROCm reports AMD archs as capabilities: no NVIDIA record
    assert r.code == "TS1892" and r.route == U.WIDEN_F16


def test_truestar_kernels_route_around_the_refused_units(monkeypatch):
    from truestar.quant import kernels as Q

    routes = {(8, 9): (U.WIDEN_F16, True), (9, 0): (U.COMPILER_F16, False), (12, 0): (U.NATIVE, False),
              (10, 0): (U.NATIVE, False), (12, 1): (U.WIDEN_F16, True)}
    t = torch.zeros(1)
    for cap, (route, widen) in routes.items():
        monkeypatch.setattr(U, "_capability", lambda d, cap=cap: (cap, False))
        assert U.kernel_route("cpu") == route
        assert Q._widen8(t) is widen, cap


def test_require_admitted_refuses_with_the_probe_record(monkeypatch):
    for cap, code in (((8, 9), "TS1891"), ((9, 0), "TS1891"), ((12, 1), "TS1892")):
        monkeypatch.setattr(U, "_capability", lambda d, cap=cap: (cap, False))
        with pytest.raises(U.FP8UnitRefused) as ei:
            U.require_admitted("cpu", "a test GEMM")
        assert ei.value.code == code
        text = str(ei.value)
        assert text.startswith(f"[{code}] a test GEMM: refused on sm_{cap[0]}{cap[1]}")
        assert "probe record" in text and f"fix ({code})" in text
        if code == "TS1891":
            assert "13 fraction bits" in text and "tolerance lane" in text
    monkeypatch.setattr(U, "_capability", lambda d: ((12, 0), False))
    assert U.require_admitted("cpu", "x").unit == "sm120:e4m3"


def test_a_device_without_an_fp8_unit_is_not_refused():
    assert U.require_admitted("cpu", "x") is None
    assert U.kernel_route("cpu") == U.NATIVE


def test_the_cublas_fp8_arm_is_refused_before_the_library_runs(monkeypatch):
    from truestar import lpgemm as G

    def boom(*a, **k):
        raise AssertionError("torch._scaled_mm ran on a refused unit")

    monkeypatch.setattr(torch, "_scaled_mm", boom)
    a, b = torch.randn(8, 32), torch.randn(16, 32)
    g = G.RECIPES["fp8_hybrid"].fwd
    for cap, code in (((8, 9), "TS1891"), ((9, 0), "TS1891"), ((12, 1), "TS1892")):
        monkeypatch.setattr(U, "_capability", lambda d, cap=cap: (cap, False))
        with pytest.raises(U.FP8UnitRefused) as ei:
            G.gemm(a, b, g, "l0", "fwd")
        assert ei.value.code == code and "torch._scaled_mm" in str(ei.value)


def test_the_codes_are_registered_with_fixes():
    from truestar.code_fixes import FIXES

    for c in ("TS1891", "TS1892"):
        assert codes.CODES[c][0] == codes.ERROR and c in FIXES


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_gpu_record_of_this_device_matches_the_kernel_route():
    from truestar.quant import kernels as Q

    cap = tuple(torch.cuda.get_device_capability())
    rec = U.record_for(cap, torch.version.hip is not None)
    t = torch.zeros(1, device="cuda")
    assert U.kernel_route("cuda") == rec.route
    assert Q._widen8(t) is (rec.route == U.WIDEN_F16)
    if rec.admitted:
        assert U.require_admitted("cuda", "x") == rec
    else:
        with pytest.raises(U.FP8UnitRefused):
            U.require_admitted("cuda", "x")


@pytest.mark.skipif(not CUDA or torch.cuda.get_device_capability() < (8, 9), reason="needs an FP8 capable GPU")
def test_gpu_cublas_fp8_arm_refused_or_bounded():
    """On an admitted unit the cuBLASLt FP8 GEMM runs and passes its float64 verdict; on a refused one
    it raises before running."""
    from truestar import lpgemm as G

    g = torch.Generator().manual_seed(0)
    a = torch.randn(64, 512, generator=g).cuda()
    b = torch.randn(96, 512, generator=g).cuda()
    rec = U.record_for(tuple(torch.cuda.get_device_capability()), torch.version.hip is not None)
    if rec.admitted:
        y, r, _, _ = G.gemm(a, b, G.RECIPES["fp8_hybrid"].fwd, "l0", "fwd")
        assert r.ok, r
    else:
        with pytest.raises(U.FP8UnitRefused) as ei:
            G.gemm(a, b, G.RECIPES["fp8_hybrid"].fwd, "l0", "fwd")
        assert ei.value.code == rec.code
