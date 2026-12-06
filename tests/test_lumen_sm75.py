"""Older GPUs (sm_75 T4, sm_70): Lumen and Ozaki II refuse with a TS code, never crash.

The Kaggle T4 suite (2026-11-29, ebb10153) had 71 failures: ptxas and driver load errors on sm_80
PTX forms (cp.async, .bf16, .tf32, cvt f16x2), a bare KeyError 'sm_75' in the MMA emulator, and
tests that need sm_80 without a skip. Now every Lumen compile refuses an sm_80 form for an older
target with Unsupported TS1600 before ptxas (lumen.errors.require_sm80_forms), so the routes keep
Triton; the emulator refuses an unknown arch with TS1602; Ozaki II refuses with TS1430.

The GPU cases force the capability on this machine (lumen.driver.arch reports sm_75, ozaki2's
capability cache says (7, 5)), so they run on any CUDA GPU; the Kaggle T4 run checks the real one.
"""

import warnings

import numpy as np
import pytest
import torch

from truestar.lumen import driver, errors, mma
from truestar.lumen.errors import LumenError, Unsupported


def test_sm80_forms_refused_only_below_sm80():
    text = "cp.async.cg.shared.global [%r1], [%rd2], 16;\ncvt.rn.bf16.f32 %h1, %f1;"
    for arch in ("sm_75", "sm_70", "sm_61"):
        with pytest.raises(Unsupported) as e:
            errors.require_sm80_forms(text, arch, "probe")
        assert e.value.code == "TS1600" and "cp.async" in str(e.value) and arch in str(e.value)
    for arch in ("sm_80", "sm_86", "sm_89", "sm_90a", "sm_120"):
        errors.require_sm80_forms(text, arch, "probe")
    with pytest.raises(Unsupported, match=r"\.NaN"):
        errors.require_sm80_forms("max.NaN.f32 %f1, %f2, %f3;", "sm_75", "row max")
    errors.require_sm80_forms("fma.rn.f32 %f1, %f2, %f3, %f4;\ncvt.rn.f16.f32 %h1, %f1;", "sm_75", "fp16 rows")


def test_emulator_refuses_an_arch_without_a_tensor_core_model():
    a = np.ones((2, 16), dtype=np.float64)
    b = np.ones((16, 2), dtype=np.float64)
    with pytest.raises(LumenError) as e:
        mma.emulate_chain(a, b, mma.Native(), "sm_75", "f16")
    assert e.value.code == "TS1602"          # was a bare KeyError: 'sm_75'


def _gpu():
    try:
        return torch.cuda.is_available() and driver.available()
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu(), reason="needs CUDA and the CUDA driver library")


@pytest.fixture
def sm75(monkeypatch):
    """This GPU reported as sm_75 to Lumen (and fresh compile caches, so nothing compiled for the
    real arch is reused)."""
    from truestar.lumen import gemm, gemm_f32
    monkeypatch.setattr(driver, "arch", lambda device=0: "sm_75")
    monkeypatch.setattr(gemm, "_cache", {})
    monkeypatch.setattr(gemm_f32, "_cache", {})
    monkeypatch.setattr(gemm_f32, "_combines", {})
    monkeypatch.setattr(gemm_f32, "_tuned", {})
    monkeypatch.setenv("TRUESTAR_TUNE", "off")


@gpu
@pytest.mark.parametrize("precision", ["strict", "tf32"])
def test_float32_gemm_refuses_on_sm75(sm75, precision):
    from truestar.lumen import gemm_f32
    a = torch.randn(64, 256, device="cuda")
    b = torch.randn(256, 128, device="cuda")
    with pytest.raises(Unsupported) as e:
        gemm_f32.matmul(a, b, precision=precision)
    assert e.value.code == "TS1600" and "sm_75" in str(e.value)


@gpu
@pytest.mark.parametrize("K", [256, 1024])          # 1024 with A stored [K, M]: the split order (combine)
def test_bind_returns_none_on_sm75(sm75, K):
    """bind's docstring promises None for operands Lumen refuses; a TF32 bind on sm_75 raised
    TS1600 from its compile instead (compiler.py does not catch it)."""
    from truestar.lumen import gemm_f32
    a = torch.randn(64, K, device="cuda")
    b = torch.randn(K, 128, device="cuda")
    assert gemm_f32.bind(a, b, precision="tf32") is None
    at = torch.randn(K, 64, device="cuda").t()           # an A stored [K, M]
    gemm_f32._tuned[("fma", 64, 128, K, "kn", "km", gemm_f32.PLAIN)] = gemm_f32.SgemmConfig(64, 64, 16, 8, 4, 2, body="v2")
    assert gemm_f32.bind(at, b) is None


@gpu
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_half_gemm_refuses_on_sm75(sm75, dt):
    from truestar.lumen import gemm
    a = torch.randn(64, 256, device="cuda").to(dt)
    b = torch.randn(256, 128, device="cuda").to(dt)
    with pytest.raises(Unsupported) as e:
        gemm.matmul(a, b)
    assert e.value.code == "TS1600"


@gpu
def test_library_route_keeps_triton_on_sm75(sm75, monkeypatch):
    """TRUESTAR_LUMEN=1 float32 linear: the library slot's Lumen call refuses, Triton answers."""
    from truestar import kernel as K
    from truestar.kernel import ir as kir
    monkeypatch.setenv("TRUESTAR_LUMEN", "1")
    x, w = kir.buffer("x", (K.sym("M"), 256), "float32"), kir.buffer("w", (128, 256), "float32")
    m, n, k = K.axis("m", K.sym("M")), K.axis("n", 128), K.axis("k", 256)
    kern = kir.kernel("sm75_lin", [kir.output("y", (m, n), kir.reduce_sum(k, x[m, k] * w[n, k]))])
    fn = K.compile(kern, "cuda")
    xs, ws = torch.randn(64, 256, device="cuda"), torch.randn(128, 256, device="cuda")
    y = fn(xs, ws)                     # first call checks it against the float64 reference
    ref = xs.double() @ ws.double().t()
    assert torch.allclose(y.double(), ref, rtol=1e-4, atol=1e-4)


@gpu
@pytest.mark.parametrize("dt", ["bfloat16", "float32"])     # .bf16 forms; max.NaN of the row max
def test_row_kernel_falls_back_to_triton_on_sm75(sm75, monkeypatch, dt):
    """A routed softmax: Lumen refuses (TS1600), the route warns TS1610 and Triton runs it."""
    from truestar import kernel as K
    from truestar.lumen import backend
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N), dt)
    i, j = K.axis("i", M), K.axis("j", N)
    kern = K.kernel(f"sm75_softmax_{dt}", [K.output("y", (i, j), K.softmax_weight(x[i, j] * 0.125, over=j),
                                                    dt)])
    tk = K.compile(kern, "cuda")
    routed = backend.route(tk, kern, {})
    assert isinstance(routed, backend.Routed)
    xs = torch.randn(33, 1000, device="cuda").to(getattr(torch, dt))
    want = tk(xs)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = routed(xs)
    assert torch.equal(got, want) and routed.lumen_launches == 0
    assert any("TS1610" in str(m.message) and "sm_80" in str(m.message) for m in w)


@gpu
def test_ozaki2_refuses_on_sm75(monkeypatch):
    from truestar.kernel import ozaki2 as O
    a = torch.randn(64, 128, device="cuda", dtype=torch.float64)
    b = torch.randn(128, 32, device="cuda", dtype=torch.float64)
    monkeypatch.setitem(O._CAP, a.device, (7, 5))
    for call in (lambda: O.crt_matmul_f64(a, b), lambda: O.portable_matmul(a.half(), b.half())):
        with pytest.raises(O.Ozaki2Error) as e:
            call()
        assert e.value.code == "TS1430" and "sm_75" in str(e.value)
