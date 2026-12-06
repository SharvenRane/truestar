"""Integer IEEE arithmetic (truestar.tpu.ieeeint) against NumPy's IEEE float64 and float32."""

import math
from fractions import Fraction

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from truestar.tpu import ieeeint as S  # noqa: E402

N = 200_000


def _bits64(rng, n):
    """Random float64 bit patterns weighted towards hard cases: near exponents, subnormals,
    specials, short significands (ties)."""
    kinds = rng.integers(0, 6, n)
    out = rng.integers(0, 2 ** 63, n, dtype=np.uint64) | (rng.integers(0, 2, n, dtype=np.uint64) << np.uint64(63))
    near = rng.normal(0, 4, n).astype(np.float64) * np.exp2(rng.integers(-20, 20, n))
    out = np.where(kinds == 1, near.view(np.uint64), out)
    sub = rng.integers(0, 2 ** 52, n, dtype=np.uint64) | (rng.integers(0, 2, n, dtype=np.uint64) << np.uint64(63))
    out = np.where(kinds == 2, sub, out)
    short = (rng.integers(-64, 64, n).astype(np.float64) * np.exp2(rng.integers(-1074, 1000, n).astype(np.float64)))
    out = np.where(kinds == 3, short.view(np.uint64), out)
    spec = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 5e-324, 2.0 ** -1022,
                     np.finfo(np.float64).max]).view(np.uint64)
    out = np.where(kinds == 4, spec[rng.integers(0, len(spec), n)], out)
    tiny = (rng.normal(0, 1, n) * 2.0 ** -1050).view(np.uint64)
    return np.where(kinds == 5, tiny, out)


def _same(got, want, fmt_bits=64):
    got = np.asarray(got, dtype=np.uint64)
    want = np.asarray(want).view(np.uint64 if fmt_bits == 64 else np.uint32).astype(np.uint64)
    top = np.uint64((1 << (fmt_bits - 1)) - 1)
    inf = np.uint64(0x7FF0000000000000 if fmt_bits == 64 else 0x7F800000)
    gnan, wnan = (got & top) > inf, (want & top) > inf
    bad = ~((gnan & wnan) | ((got == want) & ~gnan & ~wnan))
    return int(bad.sum()), np.flatnonzero(bad)[:5]


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_float64_ops_match_ieee(op):
    rng = np.random.default_rng(1)
    a, b = _bits64(rng, N), _bits64(rng, N)
    # pair operands of close exponent too (cancellation)
    b[: N // 4] = (a[: N // 4].view(np.float64) * (1 + rng.normal(0, 1e-9, N // 4))).view(np.uint64)
    fa, fb = a.view(np.float64), b.view(np.float64)
    with np.errstate(all="ignore"):
        want = {"add": fa + fb, "sub": fa - fb, "mul": fa * fb, "div": fa / fb}[op]
    got = np.asarray(getattr(S, op)(a, b))
    nbad, idx = _same(got, want)
    assert nbad == 0, [(fa[i].hex(), fb[i].hex(), got[i].view(np.float64), want[i]) for i in idx]


def _bits32(rng, n):
    kinds = rng.integers(0, 4, n)
    out = rng.integers(0, 2 ** 32, n, dtype=np.uint64).astype(np.uint32)
    near = (rng.normal(0, 4, n) * np.exp2(rng.integers(-10, 10, n))).astype(np.float32).view(np.uint32)
    out = np.where(kinds == 1, near, out)
    sub = (rng.integers(0, 2 ** 23, n) | (rng.integers(0, 2, n) << 31)).astype(np.uint32)
    out = np.where(kinds == 2, sub, out)
    spec = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, 1e-45, 3.4e38], np.float32).view(np.uint32)
    return np.where(kinds == 3, spec[rng.integers(0, len(spec), n)], out)


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_float32_ops_match_ieee(op):
    rng = np.random.default_rng(2)
    a, b = _bits32(rng, N), _bits32(rng, N)
    fa, fb = a.view(np.float32), b.view(np.float32)
    with np.errstate(all="ignore"):
        want = {"add": fa + fb, "sub": fa - fb, "mul": fa * fb, "div": fa / fb}[op]
    got = np.asarray(getattr(S, op)(a.astype(np.uint64), b.astype(np.uint64), S.F32))
    nbad, idx = _same(got, want, 32)
    assert nbad == 0, [(float(fa[i]), float(fb[i]), int(got[i]), want[i]) for i in idx]


def _exact_f32(fr: Fraction) -> float:
    """Fraction rounded to nearest even float32 (normal and subnormal range), as a Python float."""
    if fr == 0:
        return 0.0
    s = -1 if fr < 0 else 1
    a = abs(fr)
    e = math.floor(math.log2(a.numerator) - math.log2(a.denominator))
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    lsb = max(e - 23, -149)
    q = a / Fraction(2) ** lsb
    n = q.numerator // q.denominator
    r = q - n
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n % 2 == 1):
        n += 1
    v = n * 2.0 ** lsb
    return s * (math.inf if v >= 2.0 ** 128 else v)


def test_fma32_matches_exact_rounding():
    rng = np.random.default_rng(3)
    n = 4000
    a = (rng.normal(0, 1, n) * np.exp2(rng.integers(-30, 30, n))).astype(np.float32)
    b = (rng.normal(0, 1, n) * np.exp2(rng.integers(-30, 30, n))).astype(np.float32)
    c = (-(a.astype(np.float64) * b) * (1 + rng.normal(0, 1e-6, n))).astype(np.float32)   # cancellation
    c[::3] = (rng.normal(0, 1, n)[::3] * 1e-40).astype(np.float32)                          # subnormal c
    got = np.asarray(S.fma32(a.view(np.uint32).astype(np.uint64), b.view(np.uint32).astype(np.uint64),
                             c.view(np.uint32).astype(np.uint64))).astype(np.uint32).view(np.float32)
    want = np.array([_exact_f32(Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z)))
                     for x, y, z in zip(a, b, c)], dtype=np.float32)
    bad = np.flatnonzero(got.view(np.uint32) != want.view(np.uint32))
    assert bad.size == 0, [(a[i], b[i], c[i], got[i], want[i]) for i in bad[:5]]


@pytest.mark.parametrize("dst", ["float32", "float16"])
def test_conversion_rounds_to_nearest_even(dst):
    rng = np.random.default_rng(4)
    x = _bits64(rng, N)
    x[: N // 2] = (rng.normal(0, 1, N // 2) * np.exp2(rng.integers(-30, 20, N // 2))).view(np.uint64)
    fx = x.view(np.float64)
    with np.errstate(all="ignore"):
        if dst == "float32":
            want, w = fx.astype(np.float32), 32
        else:
            want, w = fx.astype(np.float16).view(np.uint16).astype(np.uint32).view(np.float32), 32
    got = np.asarray(S.convert(x, S.F64, S.FORMATS[dst]))
    if dst == "float16":
        fin = np.isfinite(fx) & (np.abs(fx) < 65504.0)    # NumPy's float64 -> float16 double rounds via float32 elsewhere
        got, want = got[fin], want[fin]
    nbad, idx = _same(got, want, w)
    assert nbad == 0


def test_floor_and_compare():
    rng = np.random.default_rng(5)
    a = _bits64(rng, N)
    fa = a.view(np.float64)
    got = np.asarray(S.floor64(a))
    nbad, _ = _same(got, np.floor(fa))
    assert nbad == 0
    b = _bits64(rng, N)
    fb = b.view(np.float64)
    with np.errstate(invalid="ignore"):
        assert (np.asarray(S.lt(a, b)) == (fa < fb)).all()
        assert (np.asarray(S.eq(a, b)) == (fa == fb)).all()
