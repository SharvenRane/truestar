"""kernel/cpu_vexp.py: the vectorized exp of the generated CPU kernels returns cpu_math.exp's bits.

vexp (float64) and vexp32 (float32) are compared with Truestar's scalar exp (kernel/cpu_math.py,
float64 and its float32 form) bit for bit: about 1.2 million float64 and 1 million float32 inputs here, 12 million float64
inputs and every one of the 2^32 float32 inputs in the slow tier. The inputs cover the whole range
(uniform, and log uniform in magnitude), dense sweeps around the fast range's ends and the overflow,
underflow and subnormal thresholds, the neighbours of 0, integers and halves, and NaN (with payloads
and sign), infinities, zeros, subnormals and the largest doubles. The fallback fraction (lanes that
went to the scalar exp) is printed and bounded.

gelu32 (torch's erf GELU of a float32 value, rounded to float32) is compared with the scalar
expression through cpu_math.erf on 1.0e6 float32 inputs, and on every float32 input in the
slow tier.

Then the generated kernels: with vector math on, a flat loop computes exp through vexp / vexp32,
the GELU through gelu32, erf in a loop of its own and stores branch free, and gives the bits of
the scalar loop (cpu_backend.VEXP off), NaN and infinities included.
"""

from __future__ import annotations

import math

import pytest

numba = pytest.importorskip("numba")
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import cpu_backend as CB  # noqa: E402
from truestar.kernel import cpu_math as CM  # noqa: E402
from truestar.kernel import ir  # noqa: E402

pytestmark = pytest.mark.skipif(not CB._VEXP_PLATFORM,
                                reason="vector exp runs on 64 bit x86 and arm machines only")


def _vx():
    from truestar.kernel import cpu_vexp
    return cpu_vexp


@numba.njit(cache=False)
def _scalar(a, out):
    for i in range(a.size):
        out[i] = CM.exp(a[i])


def _inputs64(n_random: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = [
        rng.uniform(-750.0, 750.0, n_random),                                   # whole range
        rng.uniform(-30.0, 5.0, n_random // 2),                                 # softmax, SiLU
        np.copysign(np.exp2(rng.uniform(-1080.0, 10.0, n_random // 2)),
                    rng.uniform(-1, 1, n_random // 2)),                          # log uniform
        -(rng.standard_normal(n_random // 4) ** 2) * 0.5,                        # GELU backward
    ]
    per = max(2000, n_random // 100)
    for c in (_vx().LO, _vx().HI, 709.782712893384, -708.3964185322641, -745.1332191019411,
              -744.44007192138122, 0.0, 1.0, -1.0, math.log(2.0) / 256, -math.log(2.0) / 256):
        # dense around the threshold: the next doubles on both sides, and a window of 1e-6
        ulps = np.nextafter(np.full(per // 2, c), np.inf if c >= 0 else -np.inf)
        steps = np.arange(-(per // 4), per // 4, dtype=np.float64)
        sweep = c + steps * max(abs(c), 1e-300) * 2.0 ** -52
        parts += [sweep, c + rng.uniform(-1e-6, 1e-6, per // 2), ulps]
    parts.append(np.arange(-750.0, 750.5, 0.5))                                # integers, halves
    parts.append(np.arange(-1, 1, 2.0 ** -10))
    k = np.arange(1, 1075, dtype=np.float64)
    parts += [np.exp2(-k), -np.exp2(-k)]                                       # down to subnormal x
    nan_bits = np.array([0x7FF8000000000000, 0xFFF8000000000000, 0x7FF0000000000001,
                         0x7FF8DEADBEEF0000, 0xFFF0000000000001], dtype=np.uint64).view(np.float64)
    parts.append(nan_bits)
    parts.append(np.array([math.inf, -math.inf, 0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308,
                           -2.2250738585072014e-308, 1.7976931348623157e308, -1.7976931348623157e308]))
    return np.concatenate(parts).astype(np.float64)


def _compare64(xs: np.ndarray):
    V = _vx()
    ref, got, fast = np.empty_like(xs), np.empty_like(xs), np.empty_like(xs)
    _scalar(xs, ref)
    V.vexp(xs, got, xs.size)
    V.vexp_fast_only(xs, fast, xs.size)
    same = ref.view(np.uint64) == got.view(np.uint64)
    bad = np.flatnonzero(~same)[:5]
    assert same.all(), [(repr(xs[i]), ref[i].hex(), got[i].hex()) for i in bad]
    inside = (xs >= V.LO) & (xs <= V.HI)
    frac = float(np.isnan(fast[inside]).mean())
    print(f"vexp: {xs.size} inputs, all bits equal; fallback {frac:.4f} of {int(inside.sum())} in range")
    # the fast lanes are what the test proves: every one equals the scalar function's value
    lanes = ~np.isnan(fast)
    assert (fast[lanes].view(np.uint64) == ref[lanes].view(np.uint64)).all()
    return frac


def test_vexp_float64_bits_1m():
    # the fallback is the inputs outside [LO, HI] only: NaN, infinities and the edge sweeps
    _compare64(_inputs64(420_000, 1))


@pytest.mark.slow
def test_vexp_float64_bits_12m():
    for seed in (2, 3, 4):
        _compare64(_inputs64(1_600_000, seed))


def test_vexp_softmax_range_fallback_is_small():
    V = _vx()
    xs = np.random.default_rng(5).uniform(-20.0, 0.0, 1 << 18)
    fast = np.empty_like(xs)
    V.vexp_fast_only(xs, fast, xs.size)
    assert float(np.isnan(fast).mean()) == 0.0      # every lane in range is the scalar function's



def test_vexp_masked_scores_take_no_fallback():
    """A masked softmax score is -inf: exp(-inf) is +0 (C99 F.9.3.1), so the fast pass gives it (no
    scalar call) in both widths, bit for bit the scalar function's, while NaN, +inf and the other
    values outside the fast range still fall back."""
    V = _vx()
    xs = np.random.default_rng(6).uniform(-8.0, 0.0, 256)
    xs[64:] = -math.inf
    xs[3], xs[5], xs[7], xs[9] = math.nan, math.inf, -0.0, -800.0
    for dt, fast_fn, full in ((np.float64, V.vexp_fast_only, V.vexp), (np.float32, V.vexp32_fast_only, V.vexp32)):
        a = xs.astype(dt)
        fast, got, ref = np.empty_like(a), np.empty_like(a), np.empty_like(a)
        fast_fn(a, fast, a.size)
        lanes = np.isnan(fast)
        assert not lanes[64:].any()
        assert (fast[64:].view(np.uint64 if dt is np.float64 else np.uint32) == 0).all()   # +0, not -0
        assert lanes[3] and lanes[5] and lanes[9]
        full(a, got, a.size)
        _scalar(a, ref)
        u = np.uint64 if dt is np.float64 else np.uint32
        assert (got.view(u) == ref.view(u)).all()

def _every_float32(chunk=1 << 22):
    """Every float32 bit pattern, in order, as float32 arrays of chunk values. Chunks of 2^26 built
    from a uint64 arange peaked at about 1.8 GB per test (the arange, its uint32 copy and the three
    outputs of a comparison), enough to crash an xdist worker on a loaded box; 2^22 built in uint32
    keep a comparison under about 100 MB."""
    base = np.arange(chunk, dtype=np.uint32)
    for start in range(0, 1 << 32, chunk):
        yield (base + np.uint32(start)).view(np.float32)


def _compare32(xs: np.ndarray):
    V = _vx()
    ref, got, fast = np.empty_like(xs), np.empty_like(xs), np.empty_like(xs)
    _scalar(xs, ref)                       # cpu_math.exp of a float32: float32(exp64(x))
    V.vexp32(xs, got, xs.size)
    V.vexp32_fast_only(xs, fast, xs.size)
    same = ref.view(np.uint32) == got.view(np.uint32)
    bad = np.flatnonzero(~same)[:5]
    assert same.all(), [(repr(xs[i]), hex(ref.view(np.uint32)[i]), hex(got.view(np.uint32)[i])) for i in bad]
    return np.isnan(fast), (xs >= V.LO32) & (xs <= V.HI32)


def test_exp_nt_relative_error_under_2_to_minus_50():
    """cpu_vexp._exp_nt, the table free double part of vexp32 and of erf1p32's erfc form: within
    2^-50 relative of exp on [-87, 88] (vexp32's window) and on [-42.25, 0] (erf1p32's), measured
    against numpy's exp (within an ulp, so the check allows 2^-50 + 2^-52). The midpoint test
    of the callers assumes 2^-49."""
    V = _vx()
    f = V._exp_nt

    @numba.njit(cache=False)
    def run(a, out):
        for i in range(a.size):
            out[i] = f(a[i])

    rng = np.random.default_rng(11)
    xs = np.concatenate([rng.uniform(-87.0, 88.0, 200_000), rng.uniform(-42.25, 0.0, 200_000),
                         np.arange(-87.0, 88.0, 0.125), np.array([0.0, -0.0, -87.0, 88.0, -42.25]),
                         # both sides of each reduction boundary (n ln2 +- ln2 / 2)
                         ((np.arange(-126, 128) + 0.5)[:, None] * math.log(2.0)
                         + np.array([-1e-12, 0.0, 1e-12])[None, :]).ravel()])
    xs = xs[(xs >= -87.0) & (xs <= 88.0)]
    got = np.empty_like(xs)
    run(xs, got)
    want = np.exp(xs)
    rel = np.abs(got - want) / want
    assert float(rel.max()) < 2.0 ** -50 + 2.0 ** -52, (float(np.log2(rel.max())), xs[int(rel.argmax())])


def test_vexp32_bits_1m():
    rng = np.random.default_rng(6)
    parts = [rng.integers(0, 1 << 32, 600_000, dtype=np.uint64).astype(np.uint32).view(np.float32),
             rng.uniform(-100, 100, 200_000).astype(np.float32),
             (-(rng.standard_normal(200_000) ** 2) * 0.5).astype(np.float32)]
    for c in (-87.0, 88.0, 88.72283, -87.33654, -103.97208, 0.0):
        b = np.float32(c).view(np.uint32).astype(np.int64)
        parts.append((b + np.arange(-3000, 3000)).astype(np.uint32).view(np.float32))
    parts.append(np.array([math.nan, -math.nan, math.inf, -math.inf, 0.0, -0.0, 1e-45, -1e-45,
                           3.4028235e38, -3.4028235e38], dtype=np.float32))
    xs = np.concatenate(parts)
    fb, inside = _compare32(xs)
    print(f"vexp32: {xs.size} inputs, all bits equal; fallback {float(fb[inside].mean()):.4f} in range")
    assert float(np.isnan(_fast32(parts[2])).mean()) < 0.04      # GELU backward arguments: 2 percent


def _fast32(xs):
    out = np.empty_like(xs)
    _vx().vexp32_fast_only(xs, out, xs.size)
    return out


@pytest.mark.slow
@pytest.mark.host_memory(2)          # 1.7 GB peak measured on the CPU test box (tests/conftest.py)
def test_vexp32_every_float32():
    """All 2^32 float32 inputs, in chunks of 2^22 (_every_float32)."""
    total_fb = total_in = 0
    for xs in _every_float32():
        fb, inside = _compare32(xs)
        total_fb += int((fb & inside).sum())
        total_in += int(inside.sum())
    print(f"vexp32: every float32 input, all bits equal; fallback {total_fb / total_in:.4f} in range")


# ----------------------------------------------------------------------------- the erf GELU

@numba.njit(cache=False)
def _gelu_scalar(a, out):
    for i in range(a.size):
        x = a[i]
        out[i] = np.float32((0.5 * x) * (1.0 + CM.erf(x * 0.7071067811865475)))


def _compare_gelu(xs):
    V = _vx()
    ref, got, fast = np.empty_like(xs), np.empty_like(xs), np.empty_like(xs)
    _gelu_scalar(xs, ref)
    V.gelu32(xs, got, xs.size)
    V.gelu32_fast_only(xs, fast, xs.size)
    same = ref.view(np.uint32) == got.view(np.uint32)
    bad = np.flatnonzero(~same)[:5]
    assert same.all(), [(repr(xs[i]), hex(ref.view(np.uint32)[i]), hex(got.view(np.uint32)[i])) for i in bad]
    return np.isnan(fast)


def test_gelu32_bits_1m():
    rng = np.random.default_rng(7)
    normal = rng.standard_normal(300_000).astype(np.float32)
    parts = [rng.integers(0, 1 << 32, 500_000, dtype=np.uint64).astype(np.uint32).view(np.float32), normal,
             rng.uniform(-3.5, 10, 200_000).astype(np.float32)]
    for c in (-3.0, 0.0, 9.19, 2.0 ** -100, -(2.0 ** -100), 2.0 ** 100):
        b = np.float32(c).view(np.uint32).astype(np.int64)
        parts.append((b + np.arange(-3000, 3000)).astype(np.uint32).view(np.float32))
    parts.append(np.array([math.nan, -math.nan, math.inf, -math.inf, 0.0, -0.0, 1e-45, -1e-45,
                           3.4028235e38, -3.4028235e38], dtype=np.float32))
    fb = _compare_gelu(np.concatenate(parts))
    frac = float(np.isnan(_gelu_fast(normal)).mean())
    print(f"gelu32: {fb.size} inputs, all bits equal; fallback {frac:.4f} on N(0, 1) inputs")
    assert frac < 0.01          # x < -3 (0.13 percent of N(0, 1)) and the window


def test_gelu32_skips_pass_2_on_a_row_without_fallback_lanes():
    """gelu32 returns how many elements its scalar pass computed: 0 on a row of a linear layer's
    usual outputs (pass 2 skipped), the count of x < -3, NaN and tiny lanes otherwise, and every
    row keeps the scalar expression's bits, the planted lanes at the start, middle or end."""
    V = _vx()
    rng = np.random.default_rng(11)
    row = (rng.standard_normal(1024) * 0.5).clip(-2.5, 2.5).astype(np.float32)
    ref, got = np.empty_like(row), np.full_like(row, 5.0)
    _gelu_scalar(row, ref)
    assert V.gelu32(row, got, row.size) == 0
    assert np.array_equal(ref.view(np.uint32), got.view(np.uint32))
    for at in ((0,), (511,), (1023,), (3, 700, 1022)):
        for planted in (-3.5, math.nan, -math.nan, 1e-40, -math.inf):
            r = row.copy()
            r[list(at)] = planted
            want, out = np.empty_like(r), np.full_like(r, 5.0)
            _gelu_scalar(r, want)
            assert V.gelu32(r, out, r.size) == len(at), (at, planted)
            assert np.array_equal(want.view(np.uint32), out.view(np.uint32)), (at, planted)
    for n in (0, 1, 7, 17):         # short rows and the empty row
        out = np.full(max(n, 1), 5.0, np.float32)
        assert V.gelu32(row[:n], out, n) == 0
        assert np.array_equal(ref[:n].view(np.uint32), out[:n].view(np.uint32))


def test_gelu32_polynomial_is_fused():
    """The fast lane evaluates erfc's polynomial in fused multiply adds only (the multiply then add
    form had 8 more multiplies and 8 more adds in the lane's IR): faster, and every float32 input
    keeps the scalar expression's bits (test_gelu32_every_float32, slow tier; 1e6 inputs above)."""
    import re
    V = _vx()

    @numba.njit(cache=False, error_model="numpy")
    def lane(x):
        return V._gelu_lane(x, V.T_HI)

    lane(np.float32(0.5))
    ir = list(lane.inspect_llvm().values())[0]
    fmul, fadd = len(re.findall(r"= fmul ", ir)), len(re.findall(r"= fadd ", ir))
    assert fmul <= 14 and fadd <= 4, (fmul, fadd)
    xs = np.linspace(-3.0, 7.0, 4001).astype(np.float32)
    ref = np.empty_like(xs)
    _gelu_scalar(xs, ref)
    got = np.array([lane(x) for x in xs], dtype=np.float32)
    kept = ~np.isnan(got)
    assert kept.mean() > 0.99
    assert np.array_equal(got[kept].view(np.uint32), ref[kept].view(np.uint32))


def test_gelu32_series_form_error_bound():
    """Fails before (no series form): the series form's W, (0.5 x)(1 + a Q(a^2)), is within
    2^-46 of the true (0.5 x)(1 + erf(a)), a = fl(x GELU_C), measured against 110 bit mpmath values
    over [-2, 2] (both ends, small magnitudes), well inside the 2^-44 its window test assumes."""
    mp = pytest.importorskip("mpmath")
    V = _vx()

    @numba.njit(cache=False, error_model="numpy")
    def w_of(xs, out):
        for i in range(xs.size):
            out[i] = V._gelu_small_w(xs[i])

    rng = np.random.default_rng(17)
    xs = np.concatenate([np.linspace(-2, 2, 4001), rng.uniform(-2, 2, 3000), -2 + rng.uniform(0, 0.05, 1000),
                         2 - rng.uniform(0, 0.05, 1000),
                         np.exp(rng.uniform(-60, 0.69, 1000)) * rng.choice([-1, 1], 1000)]).astype(np.float32)
    xs = xs[(np.abs(xs) <= V.GELU_SMALL) & (np.abs(xs) >= 2.0 ** -100)]
    ws = np.empty(xs.size)
    w_of(xs, ws)
    worst = mp.mpf(0)
    with mp.workprec(110):
        for x, w in zip(xs.astype(np.float64), ws):
            a = float(x) * V.GELU_C
            true = mp.mpf(0.5) * mp.mpf(float(x)) * (1 + mp.erf(mp.mpf(a)))
            worst = max(worst, abs(mp.mpf(float(w)) / true - 1))
    assert worst < 2.0 ** -46, float(mp.log(worst, 2))


def test_gelu32_series_form_is_taken_per_block():
    """Fails before: a block of GELU_BLK elements whose every |x| is at most GELU_SMALL runs the
    series form (its narrower window keeps lanes the general form leaves to the scalar pass), one
    |x| above it (or a NaN) sends the whole block to the general form, the elements after the last
    whole block take the general form; every row keeps the scalar expression's bits, at any
    length."""
    V = _vx()
    B = V.GELU_BLK
    rng = np.random.default_rng(19)
    xs = rng.uniform(-2, 2, 400_000).astype(np.float32)

    @numba.njit(cache=False, error_model="numpy")
    def lanes(xs, g, s):
        for i in range(xs.size):
            g[i] = V._gelu_lane(xs[i], V.T_HI)
            s[i] = V._gelu_small_lane(xs[i])

    g, sm = np.empty_like(xs), np.empty_like(xs)
    lanes(xs, g, sm)
    pick = xs[np.isnan(g) & ~np.isnan(sm)][:B]       # in the general window, not the series one
    assert pick.size == B
    fast = np.empty_like(pick)
    V.gelu32_fast_only(pick, fast, B)
    assert not np.isnan(fast).any()                  # the series form
    for planted in (2.0078125, -2.0078125, math.nan):
        r = pick.copy()
        r[B // 2] = planted
        V.gelu32_fast_only(r, fast, B)
        assert np.isnan(fast).sum() >= B - 1         # the general form for the whole block
    long = np.concatenate([pick, pick])
    out = np.empty_like(long)
    V.gelu32_fast_only(long[:B + 5], out, B + 5)
    assert not np.isnan(out[:B]).any() and np.isnan(out[B:B + 5]).all()     # the tail: general form
    for n in (0, 1, 63, 64, 65, 127, 128, 1000, 1024):
        row = (rng.standard_normal(n) * 0.5).astype(np.float32)
        row[::97] = pick[: row[::97].size]
        _compare_gelu(row)


def _mid_distance(w):
    """The exact distance from the float64 w to the nearest float32 rounding midpoint (Fractions)."""
    from fractions import Fraction
    f = np.float32(w)
    mids = [(Fraction(float(f)) + Fraction(float(np.nextafter(f, np.float32(s))))) / 2 for s in (-np.inf, np.inf)]
    return min(abs(Fraction(w) - m) for m in mids)


def test_gelu32_midpoint_test_is_on_the_bits():
    """Fails before (no _far_from_mid32): the fast lane's certainty test is integer operations on
    w's bits, and it is sound: whenever it keeps w, w is farther than GELU_TOL |w| from every
    float32 midpoint (the bound the error analysis needs), checked exactly with Fractions near the
    midpoints, near powers of two from both sides, for both signs and over the binades a GELU
    takes; and it keeps w once that distance is 2^17 ulps of w (at most 4 times the bound)."""
    from fractions import Fraction
    import re
    V = _vx()

    @numba.njit(cache=False)
    def far(w):
        return V._far_from_mid32(w)

    rng = np.random.default_rng(13)
    ws = []
    for e in (-101, -60, -24, -9, -1, 0, 1, 3, 30, 99):
        for base in (1.0, 1.5, 1.9999999):
            f = np.float32(math.ldexp(base, e))
            for g in (np.nextafter(f, np.float32(-np.inf)), f):
                mid = (float(g) + float(np.nextafter(g, np.float32(np.inf)))) / 2
                u = math.ulp(mid)
                for d in list(range(-140000, 140001, 1997)) + [-65537, -65536, -65535, 65535, 65536, 65537]:
                    ws.append(mid + d * u)
        p = math.ldexp(1.0, e)                                  # around a power of two
        for d in rng.integers(-1 << 30, 1 << 30, 200):
            ws.append(p + int(d) * (math.ulp(p) if d >= 0 else math.ulp(p) / 2))
    ws += list(rng.standard_normal(3000))
    kept = 0
    for w in ws:
        for sw in (w, -w):
            dist = _mid_distance(sw)
            if far(sw):
                kept += 1
                assert dist > Fraction(abs(sw)) * Fraction(V.GELU_TOL), sw
            else:
                assert dist <= 2 ** 17 * Fraction(math.ulp(sw)), sw
    assert kept > len(ws)
    ir = list(far.inspect_llvm().values())[0]
    assert not re.search(r"= (fsub|fmul|fadd|fcmp) ", ir[ir.index("define"):])


def _gelu_fast(xs):
    out = np.empty_like(xs)
    _vx().gelu32_fast_only(xs, out, xs.size)
    return out


@pytest.mark.slow
@pytest.mark.host_memory(2)          # the same 2^26 chunks as vexp32 (tests/conftest.py)
def test_gelu32_every_float32():
    for xs in _every_float32():
        _compare_gelu(xs)


# ----------------------------------------------------------------------------- 1 + erf, rounded

@numba.njit(cache=False)
def _erf1p_scalar(a, out):
    for i in range(a.size):
        out[i] = np.float32(1.0 + np.float32(CM.erf64(np.float64(a[i]))))    # cpu_math.erf of a float32


def _compare_erf1p(xs):
    V = _vx()
    ref, got, fast = np.empty_like(xs), np.empty_like(xs), np.empty_like(xs)
    _erf1p_scalar(xs, ref)
    nb = V.erf1p32(xs, got, xs.size)
    V.erf1p32_fast_only(xs, fast, xs.size)
    same = (ref.view(np.uint32) == got.view(np.uint32)) | (np.isnan(ref) & np.isnan(got))
    bad = np.flatnonzero(~same)[:5]
    assert same.all(), [(repr(xs[i]), hex(ref.view(np.uint32)[i]), hex(got.view(np.uint32)[i])) for i in bad]
    lanes = ~np.isnan(fast)
    assert (fast[lanes].view(np.uint32) == ref[lanes].view(np.uint32)).all()
    assert nb == int((~lanes).sum())
    return ~lanes


def test_erf1p32_bits_1m():
    """float32(1.0 + cpu_math.erf(a)) from erf1p32 against the scalar expression: random bit patterns,
    GELU arguments of several scales, sweeps around the form split, the saturation of erf and 0,
    and the special values."""
    rng = np.random.default_rng(8)
    gelu = [(rng.standard_normal(100_000) * s * 0.7071067811865475).astype(np.float32) for s in (0.2, 0.6, 1.0, 3.0)]
    parts = [rng.integers(0, 1 << 32, 400_000, dtype=np.uint64).astype(np.uint32).view(np.float32)] + gelu
    for c in (0.0, 1.4142, -1.4142, 0.4769, -0.4769, 1.1631, 3.9, -3.9, 6.5, 2.0 ** -29, 2.0 ** -126):
        b = np.float32(c).view(np.uint32).astype(np.int64)
        parts.append((b + np.arange(-3000, 3000)).astype(np.uint32).view(np.float32))
    parts.append(np.array([math.nan, -math.nan, math.inf, -math.inf, 0.0, -0.0, 1e-45, -1e-45,
                           3.4028235e38, -3.4028235e38], dtype=np.float32))
    _compare_erf1p(np.concatenate(parts))
    kept = [1.0 - float(_compare_erf1p(p).mean()) for p in gelu]
    print("erf1p32: all bits equal; certain lanes per GELU scale 0.2, 0.6, 1, 3:", [round(f, 3) for f in kept])
    assert kept[0] > 0.6 and kept[1] > 0.3       # a linear layer's outputs mostly skip the erf call
    # with ERF_MID (W far from a float32 rounding midpoint fixes E) nearly every lane is certain:
    # the interval test alone kept 40 to 73 percent of the S7 training row's GELU backward lanes
    assert min(kept) > 0.999, kept


def test_erf1p32_mid_test_leaves_few_lanes():
    """ERF_MID: on GELU arguments of every scale fewer than 1 lane in 1000 takes the exact pass
    (before it, 27 to 60 percent of the S7 training row's lanes did), and every value is the scalar
    expression's."""
    rng = np.random.default_rng(10)
    for s in (0.1, 0.3, 0.6, 1.0, 2.0, 4.0):
        xs = (rng.standard_normal(200_000) * s).astype(np.float32)
        left = _compare_erf1p(xs)
        assert left.mean() < 1e-3, (s, float(left.mean()))


def test_erf1p32_interval_holds_every_erff_within_one_ulp():
    """The certainty test assumes the float32 erf's error bound only: a lane kept gives the same S
    for every float32 G within ERF32_ULP ulp of erf(a) (the float32 values around the float64 erf,
    as far as 1 ulp of the binade from it), so cpu_math.erf's float32 value, within 0.5 + 2^-28
    ulp, gives the kept value whichever way it rounds."""
    V = _vx()
    rng = np.random.default_rng(9)
    xs = (rng.standard_normal(200_000) * 0.5).astype(np.float32)
    fast = np.empty_like(xs)
    V.erf1p32_interval_only(xs, fast, xs.size)    # the lanes ERF_MID decides rest on erf64's bound
    for a, f in zip(xs[:20000], fast[:20000]):
        if f != f:
            continue
        v = math.erf(float(a))
        u = 2.0 ** (math.frexp(abs(v))[1] - 24) if v != 0 else 2.0 ** -149
        near = np.float32(v)
        cands = [g for g in (np.nextafter(near, np.float32(-math.inf)), near, np.nextafter(near, np.float32(math.inf)))
                 if abs(float(g) - v) <= u]
        assert len(cands) >= 2 or v == float(near)
        for gg in cands:
            assert np.float32(1.0 + float(gg)) == f, (a, gg, f)


@pytest.mark.slow
def test_erf1p32_every_float32():
    for start in range(0, 1 << 32, 1 << 26):
        xs = np.arange(start, start + (1 << 26), dtype=np.uint64).astype(np.uint32).view(np.float32)
        _compare_erf1p(xs)


# ----------------------------------------------------------------------------- generated kernels

def _both(k, monkeypatch):
    fs = []
    for on in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.VEXP", on != "0")
        fs.append(K.compile(k, "cpu"))
    monkeypatch.setattr("truestar.kernel.cpu_backend.VEXP", True)
    return fs


def _rows(shape, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    t = (torch.randn(*shape, generator=g) * 4).to(dtype)
    flat = t.view(-1)
    flat[:12] = torch.tensor([math.nan, math.inf, -math.inf, 0.0, -0.0, 100.0, -100.0, 720.0,
                              -760.0, 1e-30, 88.5, -88.0], dtype=dtype)
    return t


def _bits(t):
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.int64)


def test_flat_loop_exp_uses_vexp_same_bits(monkeypatch):
    """Softmax over 300 columns (float32 input, float64 exp argument: x - max) and exp of a
    float64 buffer: vexp before the loop, a branch free store, the bits of the scalar loop."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N = K.sym("M"), 300
    x = K.buffer("x", (M, N))
    z = K.buffer("z", (M, N), "float64")
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", N)
    mx = K.reduce_max(r, x[i, r])
    den = K.reduce_sum(r, K.exp(x[i, r] - mx))
    k = K.kernel("sm", [K.output("y", (i, j), K.exp(x[i, j] - mx) / den),
                        K.output("e", (i, j), K.exp(z[i, j] * 0.5), "float64")])
    old, new = _both(k, monkeypatch)
    assert "_vx.vexp(" not in old.art.source and "_vx.nan_bits" not in old.art.source
    assert "_vx.vexp(" in new.art.source and "_vx.nan_bits32(" in new.art.source, new.art.source
    assert "_vx.nan_bits64(" in new.art.source
    for m in (1, 7):
        ins = {"x": _rows((m, N), m), "z": _rows((m, N), m + 10, torch.float64) * 60}
        a, b = old(**ins), new(**ins)
        for n in ("y", "e"):
            assert torch.equal(_bits(a[n]), _bits(b[n])), n


def test_flat_loop_gelu_backward_uses_vexp32_same_bits(monkeypatch):
    """The GELU backward of a float32 MLP: exp of a float32 argument (expf) through vexp32 and
    erf in its own loop, so the loop itself has no call left; the bits of the scalar loop."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N = K.sym("M"), 1024
    g, x = K.buffer("g", (M, N)), K.buffer("x", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    xv = x[i, j]
    cdf = ir.round32(ir.round32(1.0 + ir.round32(ir.erf(ir.round32(xv * 0.7071067811865475)))) * 0.5)
    pdf = ir.round32(ir.round32(ir.exp(ir.round32(ir.round32(xv * xv) * -0.5))) * 0.3989422804014327)
    k = K.kernel("gelu_bwd", [K.output("y", (i, j), g[i, j] * ir.round32(cdf + ir.round32(xv * pdf)))])
    old, new = _both(k, monkeypatch)
    assert "_cm.exp(" in old.art.source and "_vx." not in old.art.source
    src = new.art.source
    # erf is used only as float32(1.0 + erf): cpu_vexp.erf1p32 gives that value for the row
    assert "_vx.vexp32(" in src and "_vx.erf1p32(" in src and "_vx.nan_bits32(" in src, src
    body = src[src.index("def kern"):]
    assert "_cm.exp(" not in body and "_cm.erf(" not in body
    for m in (1, 5):
        ins = {"g": _rows((m, N), 20 + m), "x": _rows((m, N), 30 + m)}
        a, b = old(**ins), new(**ins)
        assert torch.equal(_bits(a), _bits(b))


def test_flat_loop_gelu_backward_erf1p32_same_bits_any_thread_count(monkeypatch):
    """The GELU backward on a linear layer's outputs (small magnitudes, where most lanes are
    certain) and on wide ones, NaN and infinities planted: the bits of the scalar loop at 1, 2 and 3
    numba threads. An erf whose value is also used elsewhere keeps its cpu_math.erf loop."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N = K.sym("M"), 1024
    g, x = K.buffer("g", (M, N)), K.buffer("x", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    xv = x[i, j]
    erf = ir.erf(ir.round32(xv * 0.7071067811865475))
    cdf = ir.round32(ir.round32(1.0 + ir.round32(erf)) * 0.5)
    pdf = ir.round32(ir.round32(ir.exp(ir.round32(ir.round32(xv * xv) * -0.5))) * 0.3989422804014327)
    k = K.kernel("gelu_bwd1p", [K.output("y", (i, j), g[i, j] * ir.round32(cdf + ir.round32(xv * pdf)))])
    old, new = _both(k, monkeypatch)
    assert "_vx.erf1p32(" in new.art.source and "_cm.erf(" in old.art.source
    gen = torch.Generator().manual_seed(3)
    threads = numba.get_num_threads()
    try:
        for scale in (0.2, 0.6, 4.0):
            xs = torch.randn(7, N, generator=gen) * scale
            xs.view(-1)[:8] = torch.tensor([math.nan, math.inf, -math.inf, 0.0, -0.0, 1e-40, -3.9, 4.0])
            ins = {"g": torch.randn(7, N, generator=gen), "x": xs}
            want = _bits(old(**ins))
            for t in (1, 2, 3):
                numba.set_num_threads(min(t, numba.config.NUMBA_NUM_THREADS))
                assert torch.equal(want, _bits(new(**ins))), (scale, t)
    finally:
        numba.set_num_threads(threads)
    # the erf also read on its own (a second use): not the erf1p32 form, the same bits
    k2 = K.kernel("gelu_bwd1p_shared", [K.output("y", (i, j), g[i, j] * ir.round32(cdf + ir.round32(xv * pdf))
                                                 + ir.round32(erf))])
    old, new = _both(k2, monkeypatch)
    assert "_vx.erf1p32(" not in new.art.source and "_cm.erf(" in new.art.source
    ins = {"g": _rows((3, N), 61), "x": _rows((3, N), 62) * 0.1}
    assert torch.equal(_bits(old(**ins)), _bits(new(**ins)))


def test_vexp_switch_restores_the_old_key(monkeypatch):
    M = K.sym("M")
    x = K.buffer("x", (M, 256))
    i, j = K.axis("i", M), K.axis("j", 256)
    k = K.kernel("e", [K.output("y", (i, j), K.exp(x[i, j] * 2.0))])
    monkeypatch.setattr("truestar.kernel.cpu_backend.VEXP", False)
    key_old = K.kernel_key(k, "cpu")
    monkeypatch.setattr("truestar.kernel.cpu_backend.VEXP", True)
    assert key_old != K.kernel_key(k, "cpu")


def test_wrong_type_inference_is_a_compile_error():
    """as32 / as64 never convert: a float64 value where float32 was inferred is a typing error."""
    V = _vx()

    @numba.njit
    def f(a):
        return V.as32(a[0] * 2.0)

    with pytest.raises((TypeError, numba.core.errors.TypingError)):
        f(np.ones(2, np.float32))


def test_flat_loop_gelu_uses_gelu32_same_bits(monkeypatch):
    """torch's erf GELU of a float32 value, stored as float32 and rounded inside a product
    (round32): cpu_vexp.gelu32 before the loop, the bits of the scalar loop."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N = K.sym("M"), 512
    x, w = K.buffer("x", (M, N)), K.buffer("w", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    xv = ir.round32(x[i, j] * 3.0)

    def gelu(v):
        return (0.5 * v) * (1.0 + ir.erf(v * 0.7071067811865475))

    # one output per kernel: a flat loop each (a kernel with several outputs on the same axes is one
    # fused loop nest, cpu_backend.emit_fused, which keeps cpu_math.erf: checked for its bits below)
    ky = K.kernel("gelu_y", [K.output("y", (i, j), gelu(xv))])
    kz = K.kernel("gelu_z", [K.output("z", (i, j), ir.round32(gelu(xv)) * w[i, j])])
    for k, n in ((ky, "y"), (kz, "z")):
        old, new = _both(k, monkeypatch)
        assert "_cm.erf(" in old.art.source and "_vx." not in old.art.source
        src = new.art.source
        assert src.count("_vx.gelu32(") == 1, src
        body = src[src.index("def kern"):]
        assert "_cm.erf(" not in body
        for m in (1, 6):
            ins = {"x": _rows((m, N), 40 + m), "w": _rows((m, N), 50 + m)}
            ins = {name: v for name, v in ins.items() if name in {t.name for t in k.inputs}}
            a, b = old(**ins), new(**ins)      # one output: the tensor itself
            assert torch.equal(_bits(a), _bits(b)), n
    k2 = K.kernel("gelu_yz", [K.output("y", (i, j), gelu(xv)),
                              K.output("z", (i, j), ir.round32(gelu(xv)) * w[i, j])])
    old, new = _both(k2, monkeypatch)
    for m in (1, 6):
        ins = {"x": _rows((m, N), 40 + m), "w": _rows((m, N), 50 + m)}
        a, b = old(**ins), new(**ins)
        for n in ("y", "z"):
            assert torch.equal(_bits(a[n]), _bits(b[n])), n


def test_flat_loop_sigmoid_uses_vexp_same_bits(monkeypatch):
    """SiLU over 300 columns in float32 (vexp32 of -|x|) and float64 (vexp), and the SiLU of a
    linear layer's float32 rounded sums (the gate of decode's MLP, a shared contraction kernel):
    the exp of each sigmoid runs in cpu_vexp before the loop and the loop gives the bits of the
    scalar _sigmoid (cpu_backend.VEXP off), NaN, infinities, -0 and saturated values included."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N, R = K.sym("M"), 300, 64
    x = K.buffer("x", (M, N))
    z = K.buffer("z", (M, N), "float64")
    a, w = K.buffer("a", (M, R)), K.buffer("w", (N, R))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", R)
    h = ir.Unary("round32", K.reduce_sum(r, a[i, r] * w[j, r]))
    k = K.kernel("silu", [K.output("y", (i, j), x[i, j] * K.sigmoid(x[i, j]))])
    k64 = K.kernel("silu64", [K.output("e", (i, j), z[i, j] * K.sigmoid(z[i, j]), "float64")])
    kl = K.kernel("lin_silu", [K.output("y", (i, j), h * K.sigmoid(h))])
    for kk, names in ((k, ("y",)), (k64, ("e",)), (kl, ("y",))):
        old, new = _both(kk, monkeypatch)
        body_old, body_new = (f.art.source.split("def kern(")[1] for f in (old, new))
        assert "_sigmoid_e(" not in body_old and "_sigmoid(" in body_old
        assert "_sigmoid_e(" in body_new and "_vx.vexp" in body_new, body_new
        for m in (1, 5):
            ins = {"x": _rows((m, N), m), "z": _rows((m, N), m + 10, torch.float64) * 60,
                   "a": _rows((m, R), m + 20) * 0.1, "w": _rows((N, R), m + 30) * 0.1}
            ins = {nm: v for nm, v in ins.items() if nm in {b.name for b in kk.inputs}}
            ra, rb = old(**ins), new(**ins)
            if not isinstance(ra, dict):
                ra, rb = {names[0]: ra}, {names[0]: rb}
            for n in names:
                assert torch.equal(_bits(ra[n]), _bits(rb[n])), n


def test_softmax_row_computes_its_exp_once(monkeypatch):
    """A softmax row's sum and its output take exp of the same values: the row's vexp buffer of the
    sum is read back by the output loop (one vexp call per row, not two), with the scalar loop's bits;
    masked rows (-inf scores, the decode step's empty cache slots) included."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N = K.sym("M"), 256
    x = K.buffer("x", (M, N))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", N)
    mx = K.reduce_max(r, x[i, r])
    den = K.reduce_sum(r, K.exp(x[i, r] - mx))
    k = K.kernel("sm1", [K.output("y", (i, j), K.exp(x[i, j] - mx) / den)])
    old, new = _both(k, monkeypatch)
    body = new.art.source.split("def kern(")[1]
    assert body.count("_vx.vexp(") == 1, body
    for m in (1, 8):
        xs = _rows((m, N), m + 3)
        xs[:, 64:] = -math.inf
        assert torch.equal(_bits(old(x=xs)), _bits(new(x=xs))), m
