"""The projection checks of contractions (kernel/gemmproject.py, docs/GEMM_VERIFY.md): the rounding
bound of the check itself, the prefilter's soundness against the elementwise bar, the later call
check's rule that no correct evaluation can fail it, the observed miss rates against the math, the
conv2d form and the exact integer check modulo 2**61 - 1."""

import math

import pytest
import platform as _platform

# torch's own CPU kernels on arm64 (torch 2.15 on a Graviton3, 0.6 J4, local_agents/DONE_06_L9.md):
# strict, so a torch that fixes them fails here and the mark is removed
_TORCH_ARM64 = pytest.mark.xfail(_platform.machine().lower() in ("arm64", "aarch64"), strict=True,
                                 reason="torch on arm64: " + "its F.linear 256 x 1024 x 1024 has 1.7x the x86_64 rms error (inside the bar, worst at 0.051 of it), so the prefilter defers it; plain repro tests/test_torch_arm64_repros.py::test_float32_linear_error_sends_it_past_the_gemm_prefilter")
import torch
import torch.nn.functional as F

from truestar.kernel import gemmproject as GP
from truestar.kernel import verify as KV

U32 = GP.UNIT[torch.float32]


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def _tol(K):
    return KV.BASE_TOL["float32"] * max(1.0, math.log2(K) / 4.0)


def test_gamma_and_the_correct_evaluation_bound():
    u = 2.0 ** -53
    assert GP.gamma(10, u) == pytest.approx(10 * u / (1 - 10 * u), rel=1e-15)
    assert GP.gamma(2 ** 60, 2.0 ** -24) == math.inf
    cw = GP.correct_bound(1024, U32)
    assert cw >= GP.gamma(1025, U32) and cw < 1.1 * 1026 * U32
    # TF32 operands: two more roundings of 2**-11 each
    assert GP.correct_bound(1024, U32, GP.TF32_UNIT) > 2 * GP.TF32_UNIT


def test_blocks_cover_the_columns():
    for n, b in ((1, 512), (511, 512), (512, 512), (513, 512), (4096, 512), (1000, 3)):
        bl = GP.blocks(n, b)
        assert bl[0].start == 0 and bl[-1].stop == n
        assert all(x.stop == y.start for x, y in zip(bl, bl[1:]))
        assert all(0 < s.stop - s.start <= b for s in bl)


@pytest.mark.parametrize("form", ["matmul", "linear_bias", "batched", "conv2d"])
def test_the_checks_own_rounding_is_within_its_bound(form):
    """Integer valued operands: the float64 product is exact, so the exact residual is 0 and every
    computed residual is the check's own rounding, which must be within ``own``."""
    g = _gen(1)

    def ints(*shape):
        return torch.randint(-8, 9, shape, generator=g).to(torch.float64)
    if form == "matmul":
        a, b = ints(64, 96), ints(96, 80)
        con = GP.contraction("matmul", [a, b], a @ b)
    elif form == "linear_bias":
        x, w, bias = ints(5, 7, 96), ints(80, 96), ints(80)
        con = GP.contraction("linear", [x, w, bias], x @ w.T + bias)
    elif form == "batched":
        a, b = ints(3, 32, 64), ints(3, 64, 48)
        con = GP.contraction("matmul", [a, b], a @ b)
    else:
        x, w, bias = ints(2, 6, 9, 9), ints(10, 6, 3, 3), ints(10)
        y = F.conv2d(x, w, bias, stride=2, padding=1)
        con = GP.contraction("conv2d", [x, w, bias], y, {"stride": [2, 2], "padding": [1, 1]})
    R = GP.probes(con.N, 8, seed=3) * 1000.0      # large probes: the float64 sums round
    P = GP.project(con, R, block=16)
    assert bool((P.s.abs() <= P.own).all())
    assert float(P.s.abs().max()) > 0.0           # the sums did round: the test is not vacuous


@_TORCH_ARM64
def test_the_prefilter_accepts_a_correct_float32_linear():
    g = _gen(2)
    x, w, bias = torch.randn(256, 1024, generator=g), torch.randn(1024, 1024, generator=g), torch.randn(1024, generator=g)
    y = torch.nn.functional.linear(x, w, bias)
    v = GP.prefilter(GP.contraction("linear", [x, w, bias], y), _tol(1024), KV.FLOOR_REDUCE, seed=4)
    assert v.accepted, v.reason
    assert v.miss <= GP.MISS * (1 + 1e-9) and v.ratio <= 1.0
    # the same output with one element moved just over the bar is never accepted
    ref = (x.double() @ w.double().T + bias.double())
    lo = min(KV.FLOOR_REDUCE * float(ref.pow(2).mean().sqrt()), float(ref.abs().max()))
    for seed in range(20):
        i, j = (seed * 37) % 256, (seed * 101) % 1024
        bad = y.clone()
        bad[i, j] += 1.01 * _tol(1024) * max(abs(float(ref[i, j])), lo) * (1 if seed % 2 else -1)
        v = GP.prefilter(GP.contraction("linear", [x, w, bias], bad), _tol(1024), KV.FLOOR_REDUCE, seed=100 + seed)
        assert not v.accepted


def test_the_prefilter_defers_what_it_cannot_judge():
    g = _gen(5)
    a, b = torch.randn(64, 128, generator=g), torch.randn(128, 64, generator=g)
    c = a @ b
    c[3, 4] = float("nan")
    v = GP.prefilter(GP.contraction("matmul", [a, b], c), _tol(128), KV.FLOOR_REDUCE)
    assert not v.accepted and "finite" in v.reason
    # a whole wrong output
    v = GP.prefilter(GP.contraction("matmul", [a, b], torch.randn(64, 64, generator=g)), _tol(128), KV.FLOOR_REDUCE)
    assert not v.accepted


def test_the_prefilter_miss_rate_is_within_its_bound():
    """One probe and a target of 1/4: an element 1.01 times over the bar is accepted in at most a
    quarter of the trials (observed about 0.06 to 0.12, docs/GEMM_VERIFY.md)."""
    g = _gen(6)
    a, b = torch.randn(128, 512, generator=g), torch.randn(512, 512, generator=g)
    c = a @ b
    ref = a.double() @ b.double()
    lo = min(KV.FLOOR_REDUCE * float(ref.pow(2).mean().sqrt()), float(ref.abs().max()))
    bad = c.clone()
    bad[7, 300] += 1.01 * _tol(512) * max(abs(float(ref[7, 300])), lo)
    con = GP.contraction("matmul", [a, b], bad)
    trials = 300
    missed = sum(GP.prefilter(con, _tol(512), KV.FLOOR_REDUCE, k=1, miss=0.25, seed=t).accepted for t in range(trials))
    assert missed / trials <= 0.25 + 4 * math.sqrt(0.25 * 0.75 / trials)


def test_per_probe_miss_formulas():
    assert GP.per_probe_miss("gaussian", 0.1, 1.0, 2.0) == pytest.approx(math.sqrt(2 / math.pi) * 0.1)
    assert GP.per_probe_miss("gaussian", 0.1, 3.0, 0.5) == pytest.approx(math.sqrt(2 / math.pi) * 0.2)
    assert GP.per_probe_miss("gaussian", 2.0, 1.0, 1.0) == 1.0
    # Rademacher: 1/2 in case A, Paley Zygmund in case B, whichever is larger
    assert GP.per_probe_miss("rademacher", 0.25, 1.0, 1.0) == pytest.approx(1 - (1 - 0.0625) ** 2 / 3)
    v = GP.prefilter(GP.contraction("matmul", [torch.eye(64), torch.eye(64)], torch.eye(64)), 1e-3, 2.0,
                     kind="rademacher", k=8)
    assert v.miss == pytest.approx(GP.per_probe_miss("rademacher", v.tau, v.delta, v.extra["rho"] / math.sqrt(v.extra["blocks"])) ** 8)


@pytest.mark.parametrize("case", ["linear_bias", "batched", "nonnegative", "float16", "bfloat16"])
def test_no_correct_evaluation_fails_the_later_call_check(case):
    for seed in range(3):
        g = _gen(10 + seed)
        u = U32
        if case == "linear_bias":
            x, w, bias = torch.randn(4, 50, 300, generator=g), torch.randn(700, 300, generator=g), torch.randn(700, generator=g)
            con = GP.contraction("linear", [x, w, bias], F.linear(x, w, bias))
        elif case == "batched":
            a, b = torch.randn(3, 100, 257, generator=g), torch.randn(3, 257, 90, generator=g)
            con = GP.contraction("matmul", [a, b], a @ b)
        elif case == "nonnegative":
            a, b = torch.rand(200, 2048, generator=g), torch.rand(2048, 600, generator=g)
            con = GP.contraction("matmul", [a, b], a @ b)
        else:
            dt = torch.float16 if case == "float16" else torch.bfloat16
            u = GP.UNIT[dt]
            a, b = torch.randn(64, 96, generator=g).to(dt), torch.randn(96, 128, generator=g).to(dt)
            con = GP.contraction("matmul", [a, b], a @ b)
        v = GP.fault_check(con, u, seed=seed)
        assert v.judged and v.ok, (case, seed, v.excess)


def test_the_later_call_check_catches_gross_faults():
    g = _gen(20)
    a, b = torch.randn(128, 1024, generator=g), torch.randn(1024, 1024, generator=g)
    c = a @ b
    # a whole wrong output
    v = GP.fault_check(GP.contraction("matmul", [a, b], torch.randn(128, 1024, generator=g) @ b), U32)
    assert not v.ok and v.excess > 1.0
    # one entry over the all ones probe's bound: caught on every draw of the other probes
    mag = a.double().abs() @ b.double().abs()
    T1 = GP.correct_bound(1024, U32) * float(mag[5].sum())
    bad = c.clone()
    bad[5, 17] += 1.5 * T1 + 4.0
    for seed in range(5):
        v = GP.fault_check(GP.contraction("matmul", [a, b], bad), U32, seed=seed)
        assert not v.ok and v.row == 5


def test_the_later_call_miss_rate_matches_the_math():
    """One wrong entry of size T (the bound's mean over its block), one Gaussian probe: the
    predicted miss is erf(1 / sqrt 2) = 0.683 (docs/GEMM_VERIFY.md, measured 0.680 in 2000 trials)."""
    g = _gen(21)
    a, b = torch.randn(64, 1024, generator=g), torch.randn(1024, 1024, generator=g)
    c = a @ b
    mag = a.double().abs() @ b.double().abs()
    cw = GP.correct_bound(1024, U32)
    i, j = 9, 600
    J = next(s for s in GP.blocks(1024, GP.BLOCK) if s.start <= j < s.stop)
    T = cw * math.sqrt(2 / math.pi) * float(mag[i, J].sum())
    assert T < cw * float(mag[i].sum())            # the all ones probe cannot see it
    bad = c.clone()
    bad[i, j] += T
    con = GP.contraction("matmul", [a, b], bad)
    trials = 400
    missed = sum(GP.fault_check(con, U32, k=1, seed=t).ok for t in range(trials))
    want = math.erf(1 / math.sqrt(2))
    assert abs(missed / trials - want) <= 4 * math.sqrt(want * (1 - want) / trials) + 0.02


def test_conv2d_as_an_implicit_gemm():
    g = _gen(30)
    x, w, bias = torch.randn(2, 32, 20, 20, generator=g), torch.randn(64, 32, 3, 3, generator=g), torch.randn(64, generator=g)
    attrs = {"stride": [1, 1], "padding": [1, 1], "dilation": [1, 1], "groups": 1}
    y = F.conv2d(x, w, bias, padding=1)
    con = GP.contraction("conv2d", [x, w, bias], y, attrs)
    assert (con.K, con.N, con.rows) == (32 * 9, 64, 2 * 20 * 20)
    tol = _tol(con.K)
    v = GP.prefilter(con, tol, KV.FLOOR_REDUCE, seed=1)
    assert v.accepted, v.reason
    bad = y.clone()
    bad[1, 5, 7, 7] += 0.5
    assert not GP.prefilter(GP.contraction("conv2d", [x, w, bias], bad, attrs), tol, KV.FLOOR_REDUCE, seed=2).accepted
    assert GP.contraction("conv2d", [x, w[:, :16], bias], y, dict(attrs, groups=2)) is None


def test_the_modular_product_is_exact():
    g = _gen(40)
    a = torch.randint(-2 ** 31, 2 ** 31 - 1, (5, 7), generator=g, dtype=torch.int64)
    v = torch.randint(0, GP.P61, (7, 3), generator=g, dtype=torch.int64)
    got = GP.matvec_mod_p(a, v)
    for i in range(5):
        for k in range(3):
            want = sum(int(a[i, j]) * int(v[j, k]) for j in range(7)) % GP.P61
            assert int(got[i, k]) == want


def test_the_exact_integer_check_modulo_a_prime():
    g = _gen(41)
    a = torch.randint(-127, 128, (64, 300), generator=g, dtype=torch.int8)
    b = torch.randint(-127, 128, (300, 48), generator=g, dtype=torch.int8)
    c = (a.to(torch.int32) @ b.to(torch.int32))          # int32 accumulation, exact at this K
    ok, bound = GP.exact_check_mod_p(a, b, c, seed=1)
    assert ok and bound == pytest.approx(float(GP.P61) ** -2)
    for delta in (1, -1, 2 ** 20):
        bad = c.clone()
        bad[10, 20] += delta
        assert not GP.exact_check_mod_p(a, b, bad, seed=2)[0]
    with pytest.raises(TypeError):
        GP.exact_check_mod_p(a.float(), b, c)
