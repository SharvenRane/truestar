"""Per call rigorous GEMM enclosure from one |A||B| GEMM (truestar.gemmbound, plan 0.4 insert 16a).

Fail before: truestar.gemmbound did not exist; Truestar's matmul bounds (opbounds.bound_matmul,
the derived tolerance) take |A||B| in float64 and are not evaluated with directed care.
After: enclose_matmul's radius, built from one float32 GEMM of absolute values, holds against the
exact error (rational arithmetic) on random, wide, adversarial and underflowing inputs, for a
sequential float32 dot, torch's matmul and Truestar's CPU executor; it is tight to within 0.8 on
the adversarial rows; the underflow terms are needed; and it sits within 1e-3 above opbounds'
worst case bound and above the probable one.
"""

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from truestar import gemmbound as G, opbounds
from truestar import slopecheck as S


def exact(a, b, bias=None):
    """Exact a @ b (+ bias) as Fractions (float32 values are exact as Fractions)."""
    A = [[Fraction(float(v)) for v in row] for row in a.tolist()]
    B = [[Fraction(float(v)) for v in row] for row in b.t().tolist()]
    out = [[sum((x * y for x, y in zip(ra, cb)), Fraction(0)) for cb in B] for ra in A]
    if bias is not None:
        out = [[v + Fraction(float(c)) for v, c in zip(row, bias.tolist())] for row in out]
    return out


def ratios(c_hat, enc, ex):
    """|c_hat - exact| / radius per element, compared exactly (the radius is a float64)."""
    out = []
    for i, row in enumerate(ex):
        for j, e in enumerate(row):
            err = abs(Fraction(float(c_hat[i, j])) - e)
            r = Fraction(float(enc.radius[i, j]))
            assert err <= r, (i, j, float(err), float(r))
            assert enc.lo[i, j] <= float(e) <= enc.hi[i, j]
            out.append(float(err / r) if r else 0.0)
    return out


def sequential(a, b, bias=None):
    p = (a.numpy()[:, :, None] * b.numpy()[None, :, :]).astype(np.float32)
    y = np.cumsum(p, axis=1, dtype=np.float32)[:, -1, :]
    if bias is not None:
        y = (y + bias.numpy()).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(y))


def draw(family, shape, g):
    if family == "gaussian":
        return torch.randn(shape, generator=g)
    if family == "positive":
        return torch.rand(shape, generator=g)
    mag = torch.exp2(torch.rand(shape, generator=g) * -40)                # wide
    return torch.where(torch.rand(shape, generator=g) < 0.5, -mag, mag).float()


@pytest.mark.parametrize("family", ["gaussian", "positive", "wide"])
@pytest.mark.parametrize("K", [1, 7, 256, 1000])
@pytest.mark.parametrize("with_bias", [False, True])
def test_the_radius_holds_against_the_exact_error(family, K, with_bias):
    g = torch.Generator().manual_seed(K * 7 + len(family))
    a, b = draw(family, (5, K), g), draw(family, (K, 3), g)
    bias = draw(family, (3,), g) if with_bias else None
    ex = exact(a, b, bias)
    for impl in ("sequential", "torch"):
        c = sequential(a, b, bias) if impl == "sequential" else (a @ b + (bias if with_bias else 0))
        enc = G.enclose_matmul(a, b, c, bias)
        assert enc.n == K + with_bias
        ratios(c, enc, ex)


def test_adversarial_rows_meet_the_bound_within_a_quarter():
    """Every add of the sequential dot rounds up: the error grows like the bound and reaches 0.75
    of it at every K, so the bound is sharp up to that factor."""
    rng = np.random.default_rng(0)
    for K in (16, 256, 2048):
        b = torch.from_numpy(S._adversarial_dot(K, rng, 3))
        a = torch.ones(2, K)
        c = sequential(a, b)
        rs = ratios(c, G.enclose_matmul(a, b, c), exact(a, b))
        assert 0.7 < max(rs) <= 1.0, (K, max(rs))


def test_underflowing_products_need_the_eta_terms():
    """Products near 2**-150 round to 0 or 2**-149: the radius holds, and without its K eta / 2
    terms (the gamma_n P_hat part alone) the error exceeds it."""
    g = torch.Generator().manual_seed(3)
    K = 64
    a = (torch.rand(4, K, generator=g) + 0.5) * 2.0 ** -75
    b = (torch.rand(K, 4, generator=g) + 0.5) * 2.0 ** -75
    c = sequential(a, b)
    enc = G.enclose_matmul(a, b, c)
    ex = exact(a, b)
    ratios(c, enc, ex)
    _, c1, _ = G.constants(K)
    gamma_only = [abs(Fraction(float(c[i, j])) - ex[i][j]) > Fraction(c1 * float(enc.p_hat[i, j]))
                  for i in range(4) for j in range(4)]
    assert any(gamma_only)


@pytest.mark.parametrize("acc", ["float32", "float64"])
def test_the_cpu_executor_model_bounds_compiled_linear_layers(monkeypatch, acc):
    """The compiled linear layer of each CPU contract against its model: the float32 default
    against cpu_executor_float32 (the any order float32 radius, gamma_n(2**-24)), and
    TRUESTAR_CPU_ACC=float64 against cpu_executor_float64 (gamma_n(2**-53) + u |c_hat|);
    ``cpu_executor`` takes the contract in force. The float64 model does not bound the float32
    contract's bits: some entry of the default's error exceeds that radius."""
    pytest.importorskip("numba")
    from truestar import ir
    from truestar.compiler import compile_program
    if acc == "float64":
        monkeypatch.setenv("TRUESTAR_CPU_ACC", "float64")
    else:
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    torch.manual_seed(4)
    lin = torch.nn.Linear(300, 6).eval()
    x = torch.randn(5, 300) * 4
    cp = compile_program(ir.import_module(lin, (x,)), "cpu", "float32")
    y = cp([x])[0]
    w, bias = lin.weight.detach(), lin.bias.detach()
    ex = exact(x, w.t(), bias)
    model = "cpu_executor_" + acc
    enc = G.enclose_matmul(x, w.t(), y, bias, model=model)
    rs = ratios(y, enc, ex)
    auto = G.enclose_matmul(x, w.t(), y, bias, model="cpu_executor")
    assert auto.model == model and torch.equal(auto.radius, enc.radius)
    anyo = G.enclose_matmul(x, w.t(), y, bias)          # the generic model holds too
    if acc == "float32":
        assert torch.equal(anyo.radius, enc.radius)
        tight = G.enclose_matmul(x, w.t(), y, bias, model="cpu_executor_float64")
        assert any(abs(Fraction(float(y[i, j])) - ex[i][j]) > Fraction(float(tight.radius[i, j]))
                   for i in range(5) for j in range(6))
    else:
        assert (anyo.radius >= enc.radius).all()
    print(f"\n{model} worst ratio {max(rs):.3f}; any order radius over its radius "
          f"median {float((anyo.radius / enc.radius).median()):.1f}")


def test_models_name_both_cpu_contracts(monkeypatch):
    assert {"cpu_executor", "cpu_executor_float32", "cpu_executor_float64"} <= set(G.MODELS)
    monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    assert G.constants(300, "cpu_executor") == G.constants(300, "cpu_executor_float32") == G.constants(300)
    monkeypatch.setenv("TRUESTAR_CPU_ACC", "float64")
    assert G.constants(300, "cpu_executor") == G.constants(300, "cpu_executor_float64") != G.constants(300)
    with pytest.raises(ValueError, match="TS023"):
        G.constants(8, "cpu")


def test_against_the_opbounds_matmul_bounds():
    """The per call radius equals opbounds' worst case gamma_K |A||B| (float64 |A||B|) to within
    1e-3 for normal values, above it; the probable bound is smaller by about sqrt(K)."""
    g = torch.Generator().manual_seed(5)
    for K in (64, 1024, 8192):
        a, b = torch.randn(4, K, generator=g), torch.randn(K, 4, generator=g)
        c = a @ b
        enc = G.enclose_matmul(a, b, c)
        lb = opbounds.bound_matmul(a, b, acc="float32")
        q = enc.radius / lb.worst
        assert (q >= 1).all() and (q <= 1 + 1e-3).all(), (K, float(q.min()), float(q.max()))
        assert (enc.radius > lb.probable).all()


def test_the_gemm_runs_with_float32_products_and_restores_the_precision():
    a, b = torch.randn(8, 40), torch.randn(40, 8)
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("medium")
    try:
        enc = G.enclose_matmul(a, b, a @ b)
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(before)
    assert torch.equal(enc.p_hat, a.abs() @ b.abs())


def test_specials_and_refusals():
    a, b = torch.randn(2, 4), torch.randn(4, 2)
    c = (a @ b).clone()
    c[0, 0], c[1, 1] = float("inf"), float("nan")
    enc = G.enclose_matmul(a, b, c)
    assert math.isinf(enc.radius[0, 0]) and math.isnan(enc.radius[1, 1])
    big = torch.full((2, 4), 3e38)
    assert torch.isinf(G.enclose_matmul(big, big.t(), big @ big.t()).radius).all()
    assert G.constants(2 ** 23) == (2 ** 23, None, None)
    with pytest.raises(ValueError, match="TS023"):
        G.enclose_matmul(a.double(), b, c)
    with pytest.raises(ValueError, match="TS023"):
        G.enclose_matmul(a, b, c, model="tf32")
    h = G.enclose_matmul(a.half(), b.half(), (a.half().float() @ b.half().float()))   # widened exactly
    assert torch.isfinite(h.radius).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("K", [256, 4096])
def test_the_radius_holds_for_a_cuda_float32_matmul_gpu(K):
    """A cuBLAS float32 GEMM with TF32 off is an any order float32 GEMM: the radius holds against
    the exact error. With TF32 on the model does not hold and some entries exceed it."""
    g = torch.Generator().manual_seed(K)
    a, b = torch.randn(16, K, generator=g), torch.randn(K, 8, generator=g)
    ex = exact(a, b)
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        c = (a.cuda() @ b.cuda()).cpu()
        enc = G.enclose_matmul(a.cuda(), b.cuda(), c)
        ratios(c, G.GemmEnclosure(enc.radius.cpu(), enc.lo.cpu(), enc.hi.cpu(), enc.p_hat.cpu(), enc.n, enc.model),
               ex)
        torch.backends.cuda.matmul.allow_tf32 = True
        c32 = (a.cuda() @ b.cuda()).cpu()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    r = enc.radius.cpu()
    over = sum(abs(Fraction(float(c32[i, j])) - ex[i][j]) > Fraction(float(r[i, j]))
               for i in range(16) for j in range(8))
    print(f"\nK={K}: TF32 entries outside the float32 model's radius: {over} of 128")
