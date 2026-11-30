"""Ozaki scheme II (kernel/ozaki2.py) on the CPU: the CRT theorem, the NumPy twin of the kernels
against exact rational arithmetic, and agreement with the existing exact paths where both are
exact by definition."""
import math
import random
from fractions import Fraction

import numpy as np
import pytest

from truestar.kernel import ozaki2 as O
from truestar.kernel import tcexact as T


def _round_dyadic(S: Fraction, p: int) -> float:
    """Correct rounding (nearest even, p bits) of a dyadic rational, normal range."""
    den = S.denominator
    T_ = den.bit_length() - 1
    assert den == 1 << T_
    return math.ldexp(O.round_int(S.numerator, p), -T_)


def _exact(a, b):
    a = [[Fraction(float(v)) for v in row] for row in a]
    b = [[Fraction(float(v)) for v in row] for row in b]
    K = len(b)
    return [[sum((a[i][k] * b[k][j] for k in range(K)), Fraction(0)) for j in range(len(b[0]))]
            for i in range(len(a))]


def test_bounds_and_counts():
    O.check_bounds()
    assert O.MODULI[:8] == (256, 255, 253, 251, 247, 241, 239, 233)
    assert O.gemm_count(64) == 7 and O.gemm_count(4096) == 7 and O.gemm_count(6500) == 7
    assert O.gemm_count(8192) == 8 and O.gemm_count(O.MAX_K) == 8
    with pytest.raises(O.Ozaki2Error) as e:
        O.moduli_for(O.MAX_K + 1, 21, 21)
    assert e.value.code == "TS1432"
    # float64 verification at the sliced path's accuracy (8 digits of 7 bits: 56 bits) and K 4096
    n = O.moduli_for(4096, 55, 55)
    assert n == 16 and n < 8 * 9 // 2


@pytest.mark.parametrize("n", [1, 2, 5, 7, 8, 9, 13, 20, 24])
def test_crt_reconstruction_exact(n):
    """T8: every |X| <= R_n comes back exactly from its residues, including both ends."""
    R = O.crt_range(n)
    rng = random.Random(n)
    xs = [0, 1, -1, R, -R] + [rng.randint(-R, R) for _ in range(300)]
    ms = O.MODULI[:n]
    cs = [np.array([x % m for x in xs], dtype=np.int64) for m in ms]
    got = O.rebuild_ints(O.garner(cs, n), n)
    assert [int(v) for v in got] == xs
    # one past the range on the side that ends there aliases to another integer
    lo = sum(O.bal_lo(m) * math.prod(ms[:j]) for j, m in enumerate(ms))
    hi = sum(O.bal_hi(m) * math.prod(ms[:j]) for j, m in enumerate(ms))
    out = [hi + 1, lo - 1]
    cs = [np.array([x % m for x in out], dtype=np.int64) for m in ms]
    assert [int(v) for v in O.rebuild_ints(O.garner(cs, n), n)] == [lo, hi]


def _halfs(rng, shape, spread=0):
    """float16 values whose rows and columns span at most 2**spread: exact at 21 bits."""
    m = rng.integers(1024, 2048, size=shape).astype(np.float64) / 1024.0
    s = rng.choice([-1.0, 1.0], size=shape)
    e = rng.integers(-spread, 1, size=shape) if spread else 0
    return (s * np.ldexp(m, e)).astype(np.float16).astype(np.float32)


@pytest.mark.parametrize("M,K,N", [(3, 64, 5), (4, 200, 3), (2, 7000, 2)])
def test_portable_is_correctly_rounded_when_exact(M, K, N):
    rng = np.random.default_rng(M * K + N)
    a = _halfs(rng, (M, K), 4)
    b = _halfs(rng, (K, N), 4)
    got = O.emulate_portable(a, b)
    ex = _exact(a, b)
    want = np.array([[_round_dyadic(v, 24) for v in row] for row in ex], dtype=np.float32)
    assert got.dtype == np.float32
    assert np.array_equal(got.view(np.int32), want.view(np.int32))


def test_portable_equals_digit_path_where_both_exact():
    """Small integers and dyadic values with few bits: both paths compute the exact result."""
    rng = np.random.default_rng(7)
    for M, K, N, scale in [(5, 64, 7, 1.0), (4, 300, 6, 0.25), (3, 1000, 4, 2.0 ** -6)]:
        a = (rng.integers(-8, 9, size=(M, K)) * scale).astype(np.float16).astype(np.float32)
        b = (rng.integers(-8, 9, size=(K, N)) * scale).astype(np.float16).astype(np.float32)
        crt = O.emulate_portable(a, b)
        dig = T.emulate_matmul(a, b)
        exact = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        assert np.array_equal(crt.view(np.int32), dig.view(np.int32))
        assert np.array_equal(crt.view(np.int32), exact.view(np.int32))


def test_portable_tf32_and_bfloat16():
    import torch
    rng = np.random.default_rng(3)
    a = rng.standard_normal((4, 96)).astype(np.float32)
    b = rng.standard_normal((96, 5)).astype(np.float32)
    got = O.emulate_portable(a, b, tf32=True)
    at, bt = O.round_tf32(a), O.round_tf32(b)
    ref = at.astype(np.float64) @ bt.astype(np.float64)
    assert np.abs(got - ref).max() <= 1e-5 * (np.abs(at) @ np.abs(bt)).max()
    ab = torch.tensor(a).bfloat16().float().numpy()
    bb = torch.tensor(b).bfloat16().float().numpy()
    got = O.emulate_portable(ab, bb)
    # bfloat16 values within 2**13 of the row maximum are exact: Gaussian rows here are
    ex = _exact(ab, bb)
    want = np.array([[_round_dyadic(v, 24) for v in row] for row in ex], dtype=np.float32)
    assert np.array_equal(got.view(np.int32), want.view(np.int32))


def test_portable_accuracy_gaussian():
    rng = np.random.default_rng(11)
    a = rng.standard_normal((16, 1024)).astype(np.float16).astype(np.float32)
    b = rng.standard_normal((1024, 16)).astype(np.float16).astype(np.float32)
    got = O.emulate_portable(a, b).astype(np.float64)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    P = np.abs(a).astype(np.float64) @ np.abs(b).astype(np.float64)
    assert (np.abs(got - ref) / P).max() < 1e-7          # digit path: 1.0e-7 at this size
    dig = T.emulate_matmul(a, b).astype(np.float64)
    assert np.abs(got - ref).max() <= np.abs(dig - ref).max()


def test_nonfinite_rows_give_nan():
    a = np.ones((3, 64), dtype=np.float32)
    a[1, 5] = np.inf
    b = np.ones((64, 2), dtype=np.float32)
    b[7, 1] = np.nan
    got = O.emulate_portable(a, b)
    assert np.isnan(got[1]).all() and np.isnan(got[:, 1]).all()
    assert got[0, 0] == 64.0 and got[2, 0] == 64.0


@pytest.mark.parametrize("out_f64", [False, True])
def test_exact_float64_operands_round_once(out_f64):
    """Operands with 40 and 50 bit significands: n > 8 moduli, multi limb reconstruction."""
    rng = np.random.default_rng(5 + out_f64)
    M, K, N = 4, 50, 3
    a = np.ldexp(rng.integers(-2 ** 40, 2 ** 40, size=(M, K)).astype(np.float64), -40)
    b = np.ldexp(rng.integers(-2 ** 50, 2 ** 50, size=(K, N)).astype(np.float64), -45)
    ba, bb = O.exact_bits(a, 1), O.exact_bits(b, 0)
    assert ba <= 41 and bb <= 51
    n = O.moduli_for(K, ba, bb)
    assert n > O.MAX_SINGLE
    got = O.emulate(a, b, ba, bb, True, False, out_f64)
    ex = _exact(a, b)
    p = 53 if out_f64 else 24
    want = np.array([[_round_dyadic(v, p) for v in row] for row in ex],
                    dtype=np.float64 if out_f64 else np.float32)
    assert np.array_equal(got, want)


def test_f64_integers_equal_native_and_sliced_definition():
    """Integer matrices: every path is exact, so the bits agree with numpy's integer product."""
    rng = np.random.default_rng(9)
    a = rng.integers(-1000, 1000, size=(6, 300)).astype(np.float64)
    b = rng.integers(-1000, 1000, size=(300, 5)).astype(np.float64)
    ba, bb = O.exact_bits(a, 1), O.exact_bits(b, 0)
    got = O.emulate(a, b, ba, bb, True, False, True)
    want = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float64)
    assert np.array_equal(got, want)


def test_exact_bits():
    a = np.array([[1.0, 0.5, 0.0], [3.0, 2.0 ** -20, 1.0]])
    assert O.exact_bits(a, 1) == 22         # row 1: max 3 < 2**2, lowest bit 2**-20
    assert O.exact_bits(np.array([[1.0], [2.0]]), 0) == 2
