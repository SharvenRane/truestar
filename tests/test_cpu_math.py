"""kernel/cpu_math.py: Truestar's own exp, expm1, log, tanh, erf, sin and cos for the CPU kernels.

Three things are checked:

* accuracy against mpmath at 120 bits, on seeded inputs over each function's range plus the edges
  (subnormals, overflow and underflow thresholds, the switch points between methods, multiples of
  pi/2 and the double closest to one, huge arguments of sin and cos): within the bounds stated in
  the module docstring;
* the bits: tests/conformance/test_sem_elementwise.py (test_cpu_math_bits_are_the_same_everywhere)
  records a golden SHA256 of each function on seeded inputs, so CI on Linux and Windows proves the
  functions give the same bits on every system; the generated kernels call them;
* special values (C99 Annex F) and the typed entry points (a float32 argument gives the float64
  function rounded once to float32, other numbers a float64).
"""

from __future__ import annotations

import math

import pytest

numba = pytest.importorskip("numba")
np = pytest.importorskip("numpy")
mpmath = pytest.importorskip("mpmath")

from truestar.kernel import cpu_math as CM  # noqa: E402

BOUND = {"exp": 0.51, "expm1": 1.0, "log": 0.6, "tanh": 2.0, "erf": 2.0, "sin": 1.0, "cos": 1.0}
REF = {"exp": mpmath.exp, "expm1": mpmath.expm1, "log": mpmath.log, "tanh": mpmath.tanh,
       "erf": mpmath.erf, "sin": mpmath.sin, "cos": mpmath.cos}


def _inputs(name: str, n: int, seed: int) -> np.ndarray:
    # built with exact operations only (uniform draws, ldexp, nextafter): the same inputs on every
    # system, so a golden over them compares the functions alone (10.0 ** u calls the C library)
    rng = np.random.default_rng(seed)
    if name == "exp":
        xs = [rng.uniform(-745.0, 709.7, n), rng.uniform(-2.0, 2.0, n // 2)]
        edges = [CM.LO, CM.HI, 709.782712893384, -708.3964185322641, -745.1332191019411, 0.0]
    elif name == "expm1":
        xs = [rng.uniform(-50.0, 50.0, n), rng.uniform(-1.0, 1.0, n // 2),
              np.ldexp(rng.uniform(-0.4, 0.4, n // 2), -rng.integers(0, 40, n // 2))]
        edges = [CM.EXPM1_SMALL, -CM.EXPM1_SMALL, 40.0, -40.0, 709.0, 2.0 ** -54]
    elif name == "log":
        xs = [np.ldexp(rng.uniform(1.0, 2.0, n), rng.integers(-1020, 1023, n)), rng.uniform(0.5, 2.0, n // 2),
              np.ldexp(rng.uniform(1.0, 2.0, n // 4), rng.integers(-1074, -1022, n // 4))]
        edges = [CM.SQRT_HALF_2, CM.SQRT_HALF_2 / 2, 1.0, 2.0, 5e-324, 1.7976931348623157e308]
    elif name == "tanh":
        xs = [rng.uniform(-25.0, 25.0, n), rng.uniform(-1.0, 1.0, n // 2),
              np.ldexp(rng.uniform(-1.0, 1.0, n // 2), -rng.integers(0, 40, n // 2))]
        edges = [22.0, -22.0, 2.0 ** -28, 0.17, 0.5]
    elif name == "erf":
        xs = [rng.uniform(-7.0, 7.0, n), rng.uniform(-1.0, 1.0, n // 2),
              np.ldexp(rng.uniform(-0.6, 0.6, n // 2), -rng.integers(0, 40, n // 2))]
        edges = [CM.ERF_SMALL, CM.ERF_ONE, 5.855, -5.855, 0.75, 3.0, 5.9]
    else:
        xs = [rng.uniform(-100.0, 100.0, n), rng.uniform(-1.6e6, 1.6e6, n // 2),
              np.ldexp(rng.uniform(-1.0, 1.0, n // 2), rng.integers(20, 1023, n // 2))]
        # the double closest to a multiple of pi/2 (its remainder is about 2^-61), pi/2, pi, the
        # switch between the two reductions
        edges = [6381956970095103 * 2.0 ** 797, 1.5707963267948966, 3.141592653589793, CM.CW_MAX,
                 1.5999999e6, 1e22, 1.7976931348623157e308, 0.7853981633974483]
    e = np.array(edges, dtype=np.float64)
    near = np.concatenate([np.nextafter(e, np.inf), np.nextafter(e, -np.inf), e, -e])
    out = np.concatenate(xs + [near])
    if name == "log":
        out = np.abs(out)
        out = out[out > 0]
    return out


def _err_ulps(name: str, x: float) -> float:
    got = CM.FUNCTIONS[name](float(x))
    ref = REF[name](mpmath.mpf(float(x)))
    if not mpmath.isfinite(ref):
        return 0.0
    r = float(ref)
    if r == 0.0 and got == 0.0:
        return 0.0
    if not math.isfinite(r):          # rounds to an infinity: so must the function
        return 0.0 if got == r else math.inf
    u = math.ulp(abs(r)) if r != 0.0 else 5e-324
    return float(abs(mpmath.mpf(got) - ref) / u)


@pytest.mark.parametrize("name", sorted(CM.FUNCTIONS))
def test_error_within_the_stated_bound(name):
    mpmath.mp.prec = 120
    xs = _inputs(name, 3000, 11)
    worst, at = 0.0, None
    for x in xs:
        e = _err_ulps(name, x)
        # exp: 0.51 ulp in the normal range; one rounding more into the subnormal range
        bound = 1.0 if (name == "exp" and x < -708.39) else BOUND[name]
        if e > bound:
            pytest.fail(f"{name}({x!r}): {e:.3f} ulp > {bound}")
        if e > worst:
            worst, at = e, x
    print(f"{name}: {xs.size} inputs, worst {worst:.3f} ulp at {at!r}")


def _b(v: float) -> int:
    return int(np.array([v], dtype=np.float64).view(np.uint64)[0])


def test_special_values():
    nanp = np.array([0x7FF8DEADBEEF0000], dtype=np.uint64).view(np.float64)[0]
    snan = np.array([0x7FF0000000000001], dtype=np.uint64).view(np.float64)[0]
    for name, f in CM.FUNCTIONS.items():
        # a NaN operand comes back quieted with its payload
        assert _b(f(nanp)) == 0x7FF8DEADBEEF0000, name
        assert _b(f(snan)) == 0x7FF8000000000001, name
    inf = math.inf
    assert CM.exp64(-inf) == 0.0 and _b(CM.exp64(-inf)) == 0 and CM.exp64(inf) == inf
    assert CM.exp64(710.0) == inf and CM.exp64(-746.0) == 0.0 and CM.exp64(0.0) == 1.0
    assert CM.exp64(-745.0) == 5e-324
    assert CM.expm1_64(-inf) == -1.0 and CM.expm1_64(inf) == inf
    assert CM.log64(inf) == inf and CM.log64(0.0) == -inf and CM.log64(-0.0) == -inf
    assert _b(CM.log64(-1.0)) == 0xFFF8000000000000 and CM.log64(1.0) == 0.0
    for name in ("tanh", "erf"):
        f = CM.FUNCTIONS[name]
        assert f(inf) == 1.0 and f(-inf) == -1.0, name
    for name in ("sin", "cos"):
        f = CM.FUNCTIONS[name]
        assert _b(f(inf)) == 0xFFF8000000000000 and _b(f(-inf)) == 0xFFF8000000000000, name
    for name in ("expm1", "tanh", "erf", "sin"):         # odd functions keep the sign of zero
        f = CM.FUNCTIONS[name]
        assert _b(f(0.0)) == 0 and _b(f(-0.0)) == 0x8000000000000000, name
    assert CM.cos64(-0.0) == 1.0 and CM.exp64(-0.0) == 1.0


def test_typed_entry_points():
    """A float32 argument gives the float64 function rounded once to float32 (a float32 value);
    an int or a float64 gives the float64 function; called from Python, the float64 function."""
    names = sorted(CM.FUNCTIONS)

    @numba.njit
    def f32(x):
        return (CM.exp(x), CM.expm1(x), CM.log(x), CM.tanh(x), CM.erf(x), CM.sin(x), CM.cos(x))

    @numba.njit
    def f64(x):
        return (CM.exp(x), CM.expm1(x), CM.log(x), CM.tanh(x), CM.erf(x), CM.sin(x), CM.cos(x))

    order = ["exp", "expm1", "log", "tanh", "erf", "sin", "cos"]
    rng = np.random.default_rng(3)
    for x in rng.uniform(0.01, 9.0, 200).astype(np.float32):
        got = f32(x)
        for name, g in zip(order, got, strict=True):
            want = np.float32(CM.FUNCTIONS[name](float(x)))
            assert np.float32(g).view(np.uint32) == want.view(np.uint32) and g == float(want), (name, x)
        for name, g in zip(order, f64(float(x)), strict=True):
            assert g == CM.FUNCTIONS[name](float(x)), name
        for name, g in zip(order, f64(int(x) + 1), strict=True):
            assert g == CM.FUNCTIONS[name](float(int(x) + 1)), name
    (sig,) = f32.nopython_signatures
    assert str(sig.return_type) == "UniTuple(float32 x 7)", sig
    (sig,) = [s for s in f64.nopython_signatures if s.args == (numba.float64,)]
    assert str(sig.return_type) == "UniTuple(float64 x 7)", sig
    for name in names:
        assert getattr(CM, name)(0.5) == CM.FUNCTIONS[name](0.5)


def test_tables_come_from_exact_arithmetic():
    """The constants are derived at import from Decimal and Fraction arithmetic, never from the C
    library: check a few against mpmath."""
    mpmath.mp.prec = 200
    s = mpmath.mpf(CM.PIO2_1) + CM.PIO2_2 + CM.PIO2_3 + CM.PIO2_4
    assert abs(s - mpmath.pi / 2) < mpmath.mpf(2) ** -150
    two_over_pi = mpmath.mpf(0)
    for j, w in enumerate(CM.TWO_OVER_PI_WORDS[:6]):
        two_over_pi += mpmath.mpf(int(w)) * mpmath.mpf(2) ** (-32 * (j + 1))
    assert abs(two_over_pi - 2 / mpmath.pi) < mpmath.mpf(2) ** -190
    for j in (0, 1, 77, 127):
        t = mpmath.mpf(2) ** (mpmath.mpf(j) / 128)
        assert abs(mpmath.mpf(CM.T_HI[j]) + CM.T_LO[j] - t) < mpmath.mpf(2) ** -104
    assert float(mpmath.log(2)) == CM.LN2_HI + CM.LN2_LO


def test_fitted_polynomials_regenerate():
    """LOG_FIT and COS_FIT are Truestar's own minimax fits: tools/fit_cpu_math.py (a Remez exchange
    at 60 digits) gives exactly the literals in kernel/cpu_math.py, and their share of the error of
    log and cos stays far below an ulp."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "tools" / "fit_cpu_math.py"
    spec = importlib.util.spec_from_file_location("fit_cpu_math", path)
    fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    out = fit.fits()
    for name, (coefs, e_exact, e_round) in out.items():
        assert coefs == tuple(getattr(CM, name)), name
        assert e_exact <= fit.TARGET and e_round < mpmath.mpf(2) ** -58, name


def test_cuts_round_like_the_function():
    """The cuts of tanh and sin (derived in kernel/cpu_math.py) sit where the main path gives the
    same value: just past them both agree."""
    for x in (CM.TANH_ONE, np.nextafter(CM.TANH_ONE, 0.0), 21.0, 19.5):
        assert CM.tanh64(float(x)) == 1.0 and CM.tanh64(-float(x)) == -1.0
    for x in (CM.SIN_TINY, np.nextafter(CM.SIN_TINY, 1.0)):
        assert CM.sin64(float(x)) == float(x)
    for x in (2.0 ** -27, np.nextafter(2.0 ** -27, 0.0), 1e-300, 5e-324, 0.0, -0.0):
        assert CM.cos64(float(x)) == 1.0
