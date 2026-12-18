"""Round once elementwise math: exp, log, tanh, erf, rsqrt, sigmoid, expm1, cos and sin with portable bits.

Each function is evaluated in float64 by an algorithm written for Truestar that uses only
operations IEEE 754 defines as correctly rounded (+ - * /, sqrt, comparisons, selection) plus exact
operations (floor, negation, absolute value, scaling by a power of two built from its bits), in a
fixed order and with no fused multiply add. The float64 result is then rounded once to the output
format (float32, float16 or bfloat16) by an arithmetic rounding that is itself exact IEEE
arithmetic. Any device that runs the same sequence of correctly rounded float64 operations
therefore produces the same bits, whatever its native exp or tanh does.

One algorithm description drives three evaluators, so they cannot drift apart:

* torch tensors (``exp(x)``, ``value64("exp", x)``), on the CPU or any torch GPU;
* Triton source (``triton_source``), used by ``K.compile(..., math="round_once")``; those kernels
  launch with ``enable_fp_fusion=False`` so a*b+c is never contracted into one rounding;
* numba source (``numba_source``) for the 'cpu' kernel backend.

Two pitfalls measured while building this (docs/ROUND_ONCE.md): torch's float64 sqrt on the CPU
(torch 2.11, Windows, AVX512 build) is not correctly rounded for about 1.4 percent of inputs, so
the CPU evaluator takes its square root from NumPy; and torch on CUDA divides by a Python scalar as
a multiply by its reciprocal, so every division here is tensor by tensor.

Six float32 inputs (five for log, one for sigmoid) whose float64 value lies closer to a float32
rounding midpoint than the algorithm's error carry their exact answer (EXCEPTIONS); the exhaustive
float32 sweep found them. Every NaN result is one canonical quiet NaN, set on the integer bits.

Inputs must be float16, bfloat16 or float32 values (the algorithms rely on at most 24 significant
bits, for example to square exactly in erf). Correct rounding is proven exhaustively for float16
and bfloat16 against mpmath, and for float32 by an exhaustive sweep that is conditional on a
measured error bound; see docs/ROUND_ONCE.md for what is proven and what is sampled.
"""

from __future__ import annotations

import contextlib
import decimal
import math
from fractions import Fraction
from typing import Dict, Iterable, List, Sequence

# expm1 added 2026-12-07 (0.4): AdamW's bias correction 1 - b^t is -expm1(t ln b), so without it no
# same_bits (cross vendor) training program compiled. It comes last: fast_key hashes FUNCTIONS[:4].
FUNCTIONS = ("exp", "log", "tanh", "erf", "rsqrt", "sigmoid", "expm1", "cos", "sin")
MODES = ("default", "round_once")
# ops that are already correctly rounded natively; round once mode only asks for the IEEE form
NATIVE_EXACT = ("neg", "abs", "not", "sqrt", "round32", "rnd_bfloat16", "rnd_float16",
                "rnd_float8_e4m3fn")
DTYPES = ("float32", "float16", "bfloat16")

# precision p (with the hidden bit) and the exponent range of each output format
FORMATS = {"float32": (24, -126, 127), "float16": (11, -14, 15), "bfloat16": (8, -126, 127)}

# positive quiet NaN with no payload, as the integer view of each format
CANONICAL_NAN = {"float32": ("int32", 0x7FC00000), "float16": ("int16", 0x7E00),
                 "bfloat16": ("int16", 0x7FC0)}

INF = math.inf
NAN = math.nan


class RoundOnceError(ValueError):
    """TS1089 to TS1093: a round once request Truestar refuses; nothing falls back silently."""

    def __init__(self, code: str, msg: str):
        super().__init__(f"[{code}] {msg}")
        self.code = code


# ============================================================================ constants
# Derived here from exact rational arithmetic (fractions, decimal); no table is copied.

def _pi_fraction() -> Fraction:
    """pi = 16 atan(1/5) - 4 atan(1/239), each arctangent summed far past 2^-200."""
    def atan_inv(n: int, terms: int) -> Fraction:
        s, p = Fraction(0), Fraction(1, n)
        for k in range(terms):
            s += (p if k % 2 == 0 else -p) / (2 * k + 1)
            p /= n * n
        return s
    return 16 * atan_inv(5, 60) - 4 * atan_inv(239, 30)


def _constants() -> Dict[str, object]:
    ctx = decimal.Context(prec=90)
    ln2 = Fraction(ctx.ln(decimal.Decimal(2)))
    pi = _pi_fraction()
    pi_dec = ctx.divide(decimal.Decimal(pi.numerator), decimal.Decimal(pi.denominator))
    two_over_sqrtpi = Fraction(ctx.divide(decimal.Decimal(2), ctx.sqrt(pi_dec)))
    # ln 2 split: the high part has 32 significant bits, so k * LN2_HI is exact for |k| < 2^21
    hi = Fraction(round(ln2 * 2 ** 32), 2 ** 32)
    c = {
        "LN2_HI": float(hi), "LN2_LO": float(ln2 - hi), "INV_LN2": float(1 / ln2),
        "SQRT2": float(Fraction(ctx.sqrt(decimal.Decimal(2)))),
        "TWO_OVER_SQRTPI": float(two_over_sqrtpi),
    }
    # exp on |r| <= ln2/2: Taylor degree 13 (remainder below 2^-57 relative)
    c["EXP_C"] = [float(Fraction(1, math.factorial(n))) for n in range(14)]
    # log(m) = 2 atanh(s), |s| <= 0.1716: 2 sum s^(2n+1)/(2n+1), n = 0..12
    c["LOG_C"] = [float(Fraction(2, 2 * n + 1)) for n in range(13)]
    # expm1(u) = u * sum u^n/(n+1)!, 0 <= u < 1, n = 0..19 (remainder below 1/21!)
    c["EXPM1_C"] = [float(Fraction(1, math.factorial(n + 1))) for n in range(20)]
    # erf(a) = 2/sqrt(pi) a exp(-a^2) sum (2a^2)^n / (2n+1)!!  (all terms positive), a <= 4:
    # nested as 1 + (2a^2/3)(1 + (2a^2/5)(1 + ...)), 62 levels (tail below 2^-61 at a = 4)
    c["ERF_N"] = 62
    c["ERF_C"] = [0.0] + [float(Fraction(2, 2 * n + 1)) for n in range(1, 63)]
    return c


C = _constants()
LN2_HI, LN2_LO, INV_LN2 = C["LN2_HI"], C["LN2_LO"], C["INV_LN2"]
SQRT2, TWO_OVER_SQRTPI = C["SQRT2"], C["TWO_OVER_SQRTPI"]
EXP_C, LOG_C, EXPM1_C, ERF_C, ERF_N = C["EXP_C"], C["LOG_C"], C["EXPM1_C"], C["ERF_C"], C["ERF_N"]

EXP_CLAMP = 800.0      # exp(800) overflows float64 and exp(-800) underflows it: both exact limits
SIGMOID_C3 = float(Fraction(-1, 48))
SIGMOID_SMALL_LO = 2.0 ** -26  # below: x/4 is under a quarter ulp of 1/2 in float32, rounds to 1/2
SIGMOID_SMALL_HI = 2.0 ** -14  # above: the ordinary path (its one float32 hard case is in EXCEPTIONS)
TANH_CLAMP = 20.0      # tanh(20) is 1 - 8.5e-18: rounds to 1 in float64 and every output format
TANH_SMALL = 0.5       # below: expm1 series; above: (1 - e^-2a) / (1 + e^-2a)
ERF_ONE = 4.0          # erfc(4) = 1.5e-8 < half an ulp of 1 in float32 (2.98e-8): erf rounds to 1
EXPM1_SMALL = 0.5      # below: the expm1 series; above: exp - 1 (no cancellation past 1/2)


def _trig_constants() -> Dict[str, object]:
    """pi/2 in three parts for the reduction of cos and sin, 2/pi, and the series coefficients.

    P1 and P2 have 29 significant bits each, so k * P1 and k * P2 are exact float64 products for
    every integer |k| < 2^24; P3 is the next 53 bits. P1 + P2 + P3 differs from pi/2 by less than
    2^-110."""
    pio2 = _pi_fraction() / 2
    p1 = Fraction(round(pio2 * 2 ** 28), 2 ** 28)
    p2 = Fraction(round((pio2 - p1) * 2 ** 57), 2 ** 57)
    p3 = float(pio2 - p1 - p2)
    return {"PIO2_1": float(p1), "PIO2_2": float(p2), "PIO2_3": p3, "TWO_OVER_PI": float(1 / pio2),
            # sin(r) = r + r z S(z), z = r^2: S = sum (-1)^n z^(n-1) / (2n+1)!, n = 1..10
            "SIN_C": [float(Fraction((-1) ** n, math.factorial(2 * n + 1))) for n in range(1, 11)],
            # cos(r) = 1 - z/2 + z^2 C(z): C = sum (-1)^n z^(n-2) / (2n)!, n = 2..11
            "COS_C": [float(Fraction((-1) ** n, math.factorial(2 * n))) for n in range(2, 12)]}


TC = _trig_constants()
PIO2_1, PIO2_2, PIO2_3, TWO_OVER_PI = TC["PIO2_1"], TC["PIO2_2"], TC["PIO2_3"], TC["TWO_OVER_PI"]
SIN_C, COS_C = TC["SIN_C"], TC["COS_C"]
# cos and sin take |x| <= TRIG_MAX: there k = round(x 2/pi) stays below 2^24, so the reduction
# products are exact. A RoPE angle (a position times a frequency of at most 1) stays far below it.
# Beyond it (and for +-inf, NaN) the result is the canonical NaN: no float64 sequence of this form
# reduces a larger argument exactly.
TRIG_MAX = 2.0 ** 24


# ============================================================================ the algorithms
# F supplies the primitives (where, eq, ne, div, sqrt, floor, abs, signbit, pow2, frexp1); values
# support + - * and comparisons with values and Python floats. Each line is one IEEE operation,
# so the order of evaluation is the order written.

def _horner(coefs: Sequence[float], z):
    """((c_n z + c_{n-1}) z + ...) + c_0 with coefs = [c_0, ..., c_n]."""
    p = coefs[-1] * z + coefs[-2]
    for c in reversed(coefs[:-2]):
        p = p * z + c
    return p


def exp64(F, x):
    """The round once algorithm for exp in float64: range reduction by ln 2, a polynomial, two power of two scales.

    Args:
        F: the evaluator (torch, Triton source or numba source) supplying where, floor, div and the
            other operations, so one description gives every backend the same operation sequence.
        x: the input, holding float16, bfloat16 or float32 values in float64.

    Returns:
        exp(x) in float64; NaN stays NaN.
    """
    nan = F.ne(x, x)
    xs = F.where(nan, 0.0, x)
    xs = F.where(xs > EXP_CLAMP, EXP_CLAMP, xs)
    xs = F.where(xs < -EXP_CLAMP, -EXP_CLAMP, xs)
    k = F.floor(xs * INV_LN2 + 0.5)
    r = (xs - k * LN2_HI) - k * LN2_LO
    p = _horner(EXP_C, r)
    k1 = F.floor(k * 0.5)
    k2 = k - k1
    y = (p * F.pow2(k1)) * F.pow2(k2)
    return F.where(nan, x, y)


def log64(F, x):
    """The round once algorithm for log in float64: mantissa and exponent split, then an odd series in s = f / (m + 1).

    Args:
        F: the evaluator (torch, Triton source or numba source) supplying where, floor, div and the
            other operations, so one description gives every backend the same operation sequence.
        x: the input, holding float16, bfloat16 or float32 values in float64.

    Returns:
        log(x) in float64: -inf at 0, NaN below 0, inf at inf.
    """
    ok = (x > 0.0) & (x < INF)
    xs = F.where(ok, x, 1.0)
    m, e = F.frexp1(xs)                  # xs = m 2^e, 1 <= m < 2
    big = m > SQRT2
    m = F.where(big, m * 0.5, m)
    e = F.where(big, e + 1.0, e)
    f = m - 1.0                          # exact (Sterbenz)
    s = F.div(f, m + 1.0)                # m + 1 is exact for inputs of at most 24 bits
    z = s * s
    q = _horner(LOG_C, z)
    lm = s * q
    y = e * LN2_HI + (e * LN2_LO + lm)
    y = F.where(F.eq(x, 0.0), -INF, y)
    y = F.where(x < 0.0, NAN, y)
    y = F.where(F.eq(x, INF), INF, y)
    return F.where(F.ne(x, x), x, y)


def tanh64(F, x):
    """The round once algorithm for tanh in float64.

    An expm1 series near 0, ``(1 - t) / (1 + t)`` with ``t = exp(-2|x|)`` above.

    Args:
        F: the evaluator (torch, Triton source or numba source) supplying where, floor, div and the
            other operations, so one description gives every backend the same operation sequence.
        x: the input, holding float16, bfloat16 or float32 values in float64.

    Returns:
        tanh(x) in float64, sign of zero kept.
    """
    nan = F.ne(x, x)
    xs = F.where(nan, 0.0, x)
    a = F.abs(xs)
    a = F.where(a > TANH_CLAMP, TANH_CLAMP, a)
    u = a * 2.0
    em1 = u * _horner(EXPM1_C, u)
    small = F.div(em1, em1 + 2.0)
    t = exp64(F, -u)
    large = F.div(1.0 - t, 1.0 + t)
    y = F.where(a < TANH_SMALL, small, large)
    y = F.where(F.signbit(xs), -y, y)    # tanh(-0) = -0
    return F.where(nan, x, y)


def sigmoid64(F, x):
    """The round once algorithm for sigmoid in float64: ``1 / (1 + exp(-x))``, and near 0 the series
    ``1/2 + x/4 - x^3/48`` nudged one float64 ulp off a float32 rounding midpoint.

    Args:
        F: the evaluator (torch, Triton source or numba source) supplying where, floor, div and the
            other operations, so one description gives every backend the same operation sequence.
        x: the input, holding float16, bfloat16 or float32 values in float64.

    Returns:
        sigmoid(x) in float64.
    """
    e = exp64(F, -x)
    y = F.div(1.0, 1.0 + e)
    # Near 0, sigmoid(x) = 1/2 + x/4 - x^3/48 + ...: for a float32 x the leading part A = 1/2 + x/4
    # is exact in float64 and is often exactly a float32 rounding midpoint, while the true value
    # sits x^3/48 below it, far under float64's resolution. So: A + c with c = -x^3/48 (its next
    # term is x^2/10 smaller), and if that sum rounds back to A, step one float64 ulp towards c.
    # The result then lies strictly on the true value's side of every midpoint near A.
    ax = F.abs(x)
    a = x * 0.25 + 0.5
    c = ((x * x) * x) * SIGMOID_C3
    t = a + c
    _, et = F.frexp1(F.where(t > 0.0, t, 1.0))
    ulp = F.pow2(et - 52.0)
    t = F.where(F.eq(t, a) & (x > 0.0), t - ulp, t)
    t = F.where(F.eq(t, a) & (x < 0.0), t + ulp, t)
    small = (ax >= SIGMOID_SMALL_LO) & (ax < SIGMOID_SMALL_HI)
    return F.where(small, t, y)


def erf64(F, x):
    """The round once algorithm for erf in float64: a series times exp(-x^2), clamped to 1 past ``ERF_ONE``.

    Args:
        F: the evaluator (torch, Triton source or numba source) supplying where, floor, div and the
            other operations, so one description gives every backend the same operation sequence.
        x: the input, holding float16, bfloat16 or float32 values in float64.

    Returns:
        erf(x) in float64, sign of zero kept.
    """
    nan = F.ne(x, x)
    xs = F.where(nan, 0.0, x)
    ax = F.abs(xs)
    a = F.where(ax > ERF_ONE, ERF_ONE, ax)
    y2 = a * a                           # exact for inputs of at most 26 bits
    acc = (y2 * ERF_C[ERF_N]) + 1.0
    for n in range(ERF_N - 1, 0, -1):
        acc = (y2 * acc) * ERF_C[n] + 1.0
    v = ((a * TWO_OVER_SQRTPI) * exp64(F, -y2)) * acc
    v = F.where(ax >= ERF_ONE, 1.0, v)
    v = F.where(F.signbit(xs), -v, v)    # erf(-0) = -0
    return F.where(nan, x, v)


def expm1_64(F, x):
    """The round once algorithm for expm1 (e^x - 1) in float64: a series below ``EXPM1_SMALL``, exp
    minus one above.

    For |x| < 1/2 the value is x * sum x^n / (n+1)!, n = 0..19 (the tanh series' coefficients,
    remainder below 2^-80 relative), so it keeps its digits where e^x - 1 cancels: for x < 0 the
    terms alternate, but every Horner partial sum stays within [0.78, 1.3] times its leading
    coefficient, so nothing cancels. From 1/2 on, exp64(x) - 1 loses at most a factor 2.6
    (x >= 1/2) or 1.6 (x <= -1/2) of exp64's relative error. -inf gives -1, +inf gives +inf
    (exp64's clamps), x < -38 gives -1 exactly, the sign of zero is kept.

    Args:
        F: the evaluator (torch, Triton source or numba source) supplying where, floor, div and the
            other operations, so one description gives every backend the same operation sequence.
        x: the input, holding float16, bfloat16 or float32 values in float64.

    Returns:
        e^x - 1 in float64.
    """
    nan = F.ne(x, x)
    xs = F.where(nan, 0.0, x)
    small = xs * _horner(EXPM1_C, xs)
    big = exp64(F, xs) - 1.0
    y = F.where(F.abs(xs) < EXPM1_SMALL, small, big)
    return F.where(nan, x, y)


def rsqrt64(F, x):
    """The round once algorithm for rsqrt in float64: one correctly rounded division of 1 by sqrt(x).

    Args:
        F: the evaluator (torch, Triton source or numba source) supplying where, floor, div and the
            other operations, so one description gives every backend the same operation sequence.
        x: the input, holding float16, bfloat16 or float32 values in float64.

    Returns:
        1 / sqrt(x) in float64.
    """
    return F.div(1.0, F.sqrt(x))


def _trig64(F, x, odd: bool):
    """cos (odd False) or sin (odd True) of x in float64: x = k pi/2 + r, then a series in r.

    k = floor(x 2/pi + 1/2) is an integer of at most 24 bits for |x| <= TRIG_MAX, so k P1 and k P2
    are exact, x - k P1 is exact (Sterbenz: for k != 0 the two lie within a factor 2), and so is the
    next subtraction whenever r is small; r carries a relative error near 2^-53 plus an absolute
    one below 2^-84. The quadrant k mod 4 is computed exactly with floor. On |r| <= pi/4 + a little:
    sin r = r + (r z) S(z) and cos r = (1 - z/2) + z^2 C(z) with z = r^2, where 1 - z/2 is kept as
    its rounded value plus its exact rounding error, so cos keeps the digits of z/2.
    """
    inside = F.abs(x) <= TRIG_MAX                 # False for +-inf and NaN too
    xs = F.where(inside, x, 0.0)
    k = F.floor(xs * TWO_OVER_PI + 0.5)
    r = ((xs - k * PIO2_1) - k * PIO2_2) - k * PIO2_3
    q = k - F.floor(k * 0.25) * 4.0               # 0, 1, 2 or 3, exact
    z = r * r
    s = r + (r * z) * _horner(SIN_C, z)
    h = z * 0.5
    one = 1.0 - h
    err = (1.0 - one) - h                         # exact: the rounding error of 1 - h (h < 1)
    c = one + (err + (z * z) * _horner(COS_C, z))
    if odd:                                       # sin x: q = 0 sin r, 1 cos r, 2 -sin r, 3 -cos r
        y = F.where(F.eq(q, 0.0), s, F.where(F.eq(q, 1.0), c, F.where(F.eq(q, 2.0), -s, -c)))
        y = F.where(F.eq(xs, 0.0), xs, y)         # sin(-0) = -0
    else:                                         # cos x: q = 0 cos r, 1 -sin r, 2 -cos r, 3 sin r
        y = F.where(F.eq(q, 0.0), c, F.where(F.eq(q, 1.0), -s, F.where(F.eq(q, 2.0), -c, s)))
    return F.where(inside, y, NAN)


def cos64(F, x):
    """The round once algorithm for cos in float64 (``_trig64``): exact Cody Waite reduction by pi/2
    for |x| <= TRIG_MAX, Taylor series on the reduced argument; NaN beyond.

    Args:
        F: the evaluator (torch, Triton source or numba source) supplying where, floor, div and the
            other operations, so one description gives every backend the same operation sequence.
        x: the input, holding float16, bfloat16 or float32 values in float64.

    Returns:
        cos(x) in float64; NaN for |x| > TRIG_MAX, +-inf and NaN.
    """
    return _trig64(F, x, False)


def sin64(F, x):
    """The round once algorithm for sin in float64 (``_trig64``), sign of zero kept.

    Args:
        F: the evaluator (torch, Triton source or numba source) supplying where, floor, div and the
            other operations, so one description gives every backend the same operation sequence.
        x: the input, holding float16, bfloat16 or float32 values in float64.

    Returns:
        sin(x) in float64; NaN for |x| > TRIG_MAX, +-inf and NaN.
    """
    return _trig64(F, x, True)


# float32 inputs whose float64 value lies closer to a float32 rounding midpoint than the algorithm's
# error, found by the exhaustive float32 sweep (scripts/roundonce_measure.py sweep) and settled by
# the mpmath reference: input -> the correctly rounded float32 result (exact in float64). None of
# them is a float16 or bfloat16 value.
EXCEPTIONS = {
    "log": [(float.fromhex("0x1.827a74p-7"), float.fromhex("-0x1.1c2b1ep+2")),
            (float.fromhex("0x1.2f1fd6p+3"), float.fromhex("0x1.1fcbcep+1")),
            (float.fromhex("0x1.bacb4ap+25"), float.fromhex("0x1.1e0696p+4")),
            (float.fromhex("0x1.b121a6p+76"), float.fromhex("0x1.a9a3f2p+5")),
            (float.fromhex("0x1.6351d8p+95"), float.fromhex("0x1.08b512p+6"))],
    "sigmoid": [(float.fromhex("-0x1.250c02p-10"), float.fromhex("0x1.ffb6bep-2"))],
    # found by scripts/roundonce_measure.py trig (05-27a): the one float32 input pair of |x| <= 2^24
    # where sin lies within the algorithm error of a float32 midpoint (cos has none)
    "sin": [(float.fromhex("0x1.333330p+13"), float.fromhex("-0x1.63f4bap-2")),
            (float.fromhex("-0x1.333330p+13"), float.fromhex("0x1.63f4bap-2"))],
}


def evaluate(F, name: str, x, patched: bool = True):
    """name(x) in float64, with the EXCEPTIONS inputs replaced by their exact float32 answer and
    every NaN result made the one canonical quiet NaN (so NaN bits do not depend on how a device
    propagates NaN payloads and signs)."""
    y = ALGORITHMS[name](F, x)
    for xin, yout in (EXCEPTIONS.get(name, ()) if patched else ()):
        y = F.where(F.eq(x, xin), yout, y)
    return F.where(F.ne(y, y), NAN, y)


ALGORITHMS = {"exp": exp64, "log": log64, "tanh": tanh64, "erf": erf64, "rsqrt": rsqrt64,
              "sigmoid": sigmoid64, "expm1": expm1_64, "cos": cos64, "sin": sin64}


def round64(F, y, fmt: str):
    """y rounded to nearest even in format fmt, returned as a float64 holding that exact value.

    Adding C = 1.5 * 2^52 * ulp moves y's rounding point to the last bit of the sum, where
    float64's own round to nearest even does the rounding (C / ulp is even, so ties go to even
    multiples of ulp); subtracting C again is exact. ulp follows y's exponent, clamped at the
    format's subnormal exponent, and a result at 2^(emax+1) or beyond is an infinity."""
    p, emin, emax = FORMATS[fmt]
    a = F.abs(y)
    fin = (a < INF) & (a > 0.0)
    am = F.where(fin, a, 1.0)
    _, e = F.frexp1(am)
    e = F.where(e < float(emin), float(emin), e)
    e = F.where(e > float(emax), float(emax + 1), e)
    big = F.pow2(e + float(53 - p)) * 1.5
    ys = F.where(fin, y, 0.0)
    r = (ys + big) - big
    r = F.where(F.eq(r, 0.0) & F.signbit(ys), -r, r)   # a negative value rounded to zero is -0
    lim = 2.0 ** (emax + 1)
    r = F.where(r >= lim, INF, r)
    r = F.where(r <= -lim, -INF, r)
    return F.where(fin, r, y)


# ============================================================================ torch evaluator

class _TorchOps:
    def __init__(self, torch, cpu: bool):
        self.t = torch
        self.cpu = cpu

    def where(self, c, a, b):
        if not isinstance(a, self.t.Tensor) and not isinstance(b, self.t.Tensor):
            raise TypeError("internal: where of two constants")
        return self.t.where(c, a, b)

    def eq(self, a, b):
        return self.t.eq(a, b)

    def ne(self, a, b):
        return self.t.ne(a, b)

    def div(self, a, b):
        # tensor by tensor only: torch on CUDA turns a division by a Python scalar into a
        # multiply by the reciprocal, which is a different rounding
        if not isinstance(a, self.t.Tensor):
            a = self.t.full_like(b, a)
        if not isinstance(b, self.t.Tensor):
            b = self.t.full_like(a, b)
        return self.t.div(a, b)

    def sqrt(self, a):
        if self.cpu:
            # torch's CPU float64 sqrt is not correctly rounded on every build; NumPy's is
            import numpy as np
            with np.errstate(invalid="ignore", divide="ignore"):
                return self.t.from_numpy(np.sqrt(a.contiguous().numpy()))
        return self.t.sqrt(a)

    def floor(self, a):
        return self.t.floor(a)

    def abs(self, a):
        return self.t.abs(a)

    def signbit(self, a):
        return a.view(self.t.int64) < 0

    def pow2(self, k):
        t = self.t
        return ((k.to(t.int64) + 1023) << 52).view(t.float64)

    def frexp1(self, x):
        t = self.t
        b = x.view(t.int64)
        e = ((b >> 52) & 0x7FF) - 1023
        m = ((b & 0xFFFFFFFFFFFFF) | 0x3FF0000000000000).view(t.float64)
        return m, e.to(t.float64)


def _torch():
    import torch
    return torch


def _dtype_name(dt) -> str:
    return str(dt).replace("torch.", "")


def _check_name(name: str):
    if name not in ALGORITHMS:
        raise RoundOnceError("TS1092", f"round once math has no form of {name!r}; it covers "
                                       f"{', '.join(FUNCTIONS)}")


def value64(name: str, x, patched: bool = True):
    """The float64 value round once math computes for name(x), before the final rounding.

    x is a torch tensor of float16, bfloat16 or float32 values (a float64 tensor is accepted
    only if every value is a float32 value, which is not checked). patched=False skips the
    EXCEPTIONS table: the plain algorithm, accurate to a few float64 ulps everywhere, which the
    measurements use as a near exact value."""
    torch = _torch()
    _check_name(name)
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise RoundOnceError("TS1091", f"round once {name}: input dtype {_dtype_name(x.dtype)} is not "
                                       f"supported; use float16, bfloat16 or float32")
    x64 = x.to(torch.float64).contiguous()
    return evaluate(_TorchOps(torch, x64.device.type == "cpu"), name, x64, patched)


def round_to(y64, dtype):
    """Round a float64 tensor once, to nearest even, to float32, float16 or bfloat16."""
    torch = _torch()
    fmt = _dtype_name(dtype)
    if fmt not in FORMATS:
        raise RoundOnceError("TS1091", f"round once output dtype {fmt} is not supported; use "
                                       f"float32, float16 or bfloat16")
    r = round64(_TorchOps(torch, y64.device.type == "cpu"), y64, fmt)
    out = r.to(getattr(torch, fmt))
    # the cast of a NaN keeps or drops payload and sign bits differently on the CPU and on CUDA
    # (measured: every float16 NaN differs); every NaN becomes the format's canonical quiet NaN
    wide, bits = CANONICAL_NAN[fmt]
    w = getattr(torch, wide)
    canon = torch.full_like(out.view(w), bits)
    return torch.where(torch.isnan(out), canon, out.view(w)).view(getattr(torch, fmt))


def apply(name: str, x, dtype=None):
    """name(x) rounded once to dtype (default: x's dtype)."""
    out = x.dtype if dtype is None else dtype
    if _dtype_name(out) not in FORMATS:
        raise RoundOnceError("TS1091", f"round once {name}: output dtype {_dtype_name(out)} is not "
                                       f"supported; use float32, float16 or bfloat16")
    return round_to(value64(name, x), out)


def exp(x, dtype=None):
    """``exp(x)`` rounded once to ``dtype``, with the same bits on every device.

    Args:
        x: a float16, bfloat16 or float32 tensor.
        dtype: the output dtype (float32, float16 or bfloat16); None keeps ``x``'s dtype.

    Returns:
        The rounded tensor.

    Raises:
        RoundOnceError: TS1091 for an unsupported output dtype.
    """
    return apply("exp", x, dtype)


def log(x, dtype=None):
    """``log(x)`` rounded once to ``dtype``, with the same bits on every device.

    Args:
        x: a float16, bfloat16 or float32 tensor.
        dtype: the output dtype (float32, float16 or bfloat16); None keeps ``x``'s dtype.

    Returns:
        The rounded tensor.

    Raises:
        RoundOnceError: TS1091 for an unsupported output dtype.
    """
    return apply("log", x, dtype)


def tanh(x, dtype=None):
    """``tanh(x)`` rounded once to ``dtype``, with the same bits on every device.

    Args:
        x: a float16, bfloat16 or float32 tensor.
        dtype: the output dtype (float32, float16 or bfloat16); None keeps ``x``'s dtype.

    Returns:
        The rounded tensor.

    Raises:
        RoundOnceError: TS1091 for an unsupported output dtype.
    """
    return apply("tanh", x, dtype)


def erf(x, dtype=None):
    """``erf(x)`` rounded once to ``dtype``, with the same bits on every device.

    Args:
        x: a float16, bfloat16 or float32 tensor.
        dtype: the output dtype (float32, float16 or bfloat16); None keeps ``x``'s dtype.

    Returns:
        The rounded tensor.

    Raises:
        RoundOnceError: TS1091 for an unsupported output dtype.
    """
    return apply("erf", x, dtype)


def rsqrt(x, dtype=None):
    """``rsqrt(x)`` rounded once to ``dtype``, with the same bits on every device.

    Args:
        x: a float16, bfloat16 or float32 tensor.
        dtype: the output dtype (float32, float16 or bfloat16); None keeps ``x``'s dtype.

    Returns:
        The rounded tensor.

    Raises:
        RoundOnceError: TS1091 for an unsupported output dtype.
    """
    return apply("rsqrt", x, dtype)


def sigmoid(x, dtype=None):
    """``sigmoid(x)`` rounded once to ``dtype``, with the same bits on every device.

    Args:
        x: a float16, bfloat16 or float32 tensor.
        dtype: the output dtype (float32, float16 or bfloat16); None keeps ``x``'s dtype.

    Returns:
        The rounded tensor.

    Raises:
        RoundOnceError: TS1091 for an unsupported output dtype.
    """
    return apply("sigmoid", x, dtype)


def expm1(x, dtype=None):
    """``exp(x) - 1`` rounded once to ``dtype``, with the same bits on every device, accurate where
    ``exp(x)`` is close to 1.

    Args:
        x: a float16, bfloat16 or float32 tensor.
        dtype: the output dtype (float32, float16 or bfloat16); None keeps ``x``'s dtype.

    Returns:
        The rounded tensor.

    Raises:
        RoundOnceError: TS1091 for an unsupported output dtype.
    """
    return apply("expm1", x, dtype)


def cos(x, dtype=None):
    """``cos(x)`` rounded once to ``dtype``, with the same bits on every device, for |x| <= TRIG_MAX.

    Args:
        x: a float16, bfloat16 or float32 tensor (radians).
        dtype: the output dtype (float32, float16 or bfloat16); None keeps ``x``'s dtype.

    Returns:
        The rounded tensor; the canonical NaN where |x| > TRIG_MAX (2^24), +-inf or NaN.

    Raises:
        RoundOnceError: TS1091 for an unsupported output dtype.
    """
    return apply("cos", x, dtype)


def sin(x, dtype=None):
    """``sin(x)`` rounded once to ``dtype``, with the same bits on every device, for |x| <= TRIG_MAX.

    Args:
        x: a float16, bfloat16 or float32 tensor (radians).
        dtype: the output dtype (float32, float16 or bfloat16); None keeps ``x``'s dtype.

    Returns:
        The rounded tensor (sign of zero kept); the canonical NaN where |x| > TRIG_MAX (2^24), +-inf
        or NaN.

    Raises:
        RoundOnceError: TS1091 for an unsupported output dtype.
    """
    return apply("sin", x, dtype)


# ============================================================================ source evaluators

class _Val:
    """A traced value: each operation appends one line of source."""

    __slots__ = ("tr", "v")

    def __init__(self, tr: "_Trace", v: str):
        self.tr, self.v = tr, v

    def _bin(self, o, op, rev=False):
        a, b = self.v, self.tr.lit(o)
        if rev:
            a, b = b, a
        return self.tr.binop(op, a, b)

    def __add__(self, o): return self._bin(o, "+")
    def __radd__(self, o): return self._bin(o, "+", True)
    def __sub__(self, o): return self._bin(o, "-")
    def __rsub__(self, o): return self._bin(o, "-", True)
    def __mul__(self, o): return self._bin(o, "*")
    def __rmul__(self, o): return self._bin(o, "*", True)
    def __lt__(self, o): return self._bin(o, "<")
    def __le__(self, o): return self._bin(o, "<=")
    def __gt__(self, o): return self._bin(o, ">")
    def __ge__(self, o): return self._bin(o, ">=")
    def __and__(self, o): return self._bin(o, "&")
    def __or__(self, o): return self._bin(o, "|")
    def __neg__(self): return self.tr.neg(self.v)

    def __truediv__(self, o):
        raise TypeError("internal: divide with F.div")

    def __bool__(self):
        raise TypeError("internal: a traced value has no truth value")


class _Trace:
    def __init__(self, dialect: str):
        self.dialect = dialect
        self.lines = []
        self.n = 0

    def emit(self, code: str) -> _Val:
        name = f"v{self.n}"
        self.n += 1
        if self.dialect == "metal":
            self.lines.append(f"    const auto {name} = {code};")
        else:
            self.lines.append(f"    {name} = {code}")
        return _Val(self, name)

    # float64 operations of the Metal dialect: binary64 on ulong bits (softf64_metal.py)
    _METAL_BIN = {"+": "ts_dadd({a}, {b})", "-": "ts_dsub({a}, {b})", "*": "ts_dmul({a}, {b})",
                  "<": "ts_dlt({a}, {b})", "<=": "ts_dle({a}, {b})", ">": "ts_dlt({b}, {a})",
                  ">=": "ts_dle({b}, {a})", "&": "(({a}) && ({b}))", "|": "(({a}) || ({b}))"}

    def binop(self, op, a, b):
        if self.dialect == "metal":
            return self.emit(self._METAL_BIN[op].format(a=a, b=b))
        return self.emit(f"({a}) {op} ({b})")

    def neg(self, a):
        if self.dialect == "metal":
            return self.emit(f"ts_dneg({a})")
        return self.emit(f"-({a})")

    def lit(self, o) -> str:
        if isinstance(o, _Val):
            return o.v
        v = float(o)
        if self.dialect == "metal":
            import struct
            return f"0x{struct.unpack('<Q', struct.pack('<d', v))[0]:016X}ul" if not math.isnan(v) else "TS_DQNAN"
        if math.isnan(v):
            return "math.nan" if self.dialect == "numba" else "float('nan')"
        if math.isinf(v):
            if self.dialect == "numba":
                return "math.inf" if v > 0 else "(-math.inf)"
            return "float('inf')" if v > 0 else "float('-inf')"
        return repr(v)

    # the primitives
    def where(self, c, a, b):
        c, a, b = self.lit(c), self.lit(a), self.lit(b)
        if self.dialect == "metal":
            return self.emit(f"(({c}) ? ({a}) : ({b}))")
        if self.dialect == "numba":
            return self.emit(f"{a} if {c} else {b}")
        return self.emit(f"tl.where({c}, {a}, {b})")

    def eq(self, a, b):
        if self.dialect == "metal":
            return self.emit(f"ts_deq({self.lit(a)}, {self.lit(b)})")
        return self.emit(f"({self.lit(a)}) == ({self.lit(b)})")

    def ne(self, a, b):
        if self.dialect == "metal":
            return self.emit(f"ts_dne({self.lit(a)}, {self.lit(b)})")
        return self.emit(f"({self.lit(a)}) != ({self.lit(b)})")

    def div(self, a, b):
        if self.dialect == "metal":
            return self.emit(f"ts_ddiv({self.lit(a)}, {self.lit(b)})")
        return self.emit(f"({self.lit(a)}) / ({self.lit(b)})")

    def sqrt(self, a):
        if self.dialect == "metal":
            return self.emit(f"ts_dsqrt({self.lit(a)})")
        if self.dialect == "numba":
            return self.emit(f"math.sqrt({self.lit(a)})")
        if self.dialect == "hip":
            # Triton's HIP libdevice has no sqrt_rn (the kernel did not compile on a Radeon 780M);
            # tl.sqrt is LLVM's fsqrt, which the AMDGPU backend expands to an IEEE float64 sqrt
            return self.emit(f"tl.sqrt({self.lit(a)})")
        return self.emit(f"libdevice.sqrt_rn({self.lit(a)})")

    def floor(self, a):
        if self.dialect == "metal":
            return self.emit(f"ts_dfloor({self.lit(a)})")
        if self.dialect == "numba":
            return self.emit(f"np.float64(math.floor({self.lit(a)}))")
        return self.emit(f"libdevice.floor({self.lit(a)})")

    def abs(self, a):
        if self.dialect == "metal":
            return self.emit(f"ts_dabs({self.lit(a)})")
        if self.dialect == "numba":
            return self.emit(f"abs({self.lit(a)})")
        return self.emit(f"tl.abs({self.lit(a)})")

    def signbit(self, a):
        if self.dialect == "metal":
            return self.emit(f"ts_dsignbit({self.lit(a)})")
        if self.dialect == "numba":
            return self.emit(f"math.copysign(1.0, {self.lit(a)}) < 0.0")
        return self.emit(f"({self.lit(a)}).to(tl.int64, bitcast=True) < 0")

    def pow2(self, k):
        if self.dialect == "metal":
            return self.emit(f"ts_dpow2({self.lit(k)})")
        if self.dialect == "numba":
            return self.emit(f"math.ldexp(1.0, int({self.lit(k)}))")
        return self.emit(f"((({self.lit(k)}).to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True)")

    def frexp1(self, x):
        if self.dialect == "metal":
            xv = self.lit(x)
            return self.emit(f"ts_dfrexp_m({xv})"), self.emit(f"ts_dfrexp_e({xv})")
        if self.dialect == "numba":
            fr = self.emit(f"math.frexp({self.lit(x)})")
            m = self.emit(f"{fr.v}[0] * 2.0")
            e = self.emit(f"np.float64({fr.v}[1] - 1)")
            return m, e
        b = self.emit(f"({self.lit(x)}).to(tl.int64, bitcast=True)")
        e = self.emit(f"(((({b.v}) >> 52) & 0x7FF) - 1023).to(tl.float64)")
        m = self.emit(f"((({b.v}) & 0xFFFFFFFFFFFFF) | 0x3FF0000000000000).to(tl.float64, bitcast=True)")
        return m, e


def _helper(name: str, dialect: str, fname: str = "") -> str:
    tr = _Trace(dialect)
    if dialect == "metal":
        x = tr.emit("ts_dfromf32(x)")
        if name == "sqrt":       # float64 sqrt rounded to float32 is the correctly rounded float32 sqrt
            y = tr.sqrt(x)
        else:
            y = evaluate(tr, name, x)
        return (f"static inline float _ro_{name}(float x) {{\n" + "\n".join(tr.lines)
                + f"\n    return ts_dtof32({y.v});\n}}\n")
    if dialect == "numba":
        # the argument is the float32 value the GPU backend would see
        x = tr.emit("np.float64(np.float32(x))")
    else:
        x = tr.emit("x.to(tl.float64)")
    y = evaluate(tr, name, x)
    if dialect == "numba":
        ret = f"np.float32({y.v})"
    else:
        # LLVM may fold a float select between two NaNs, so the canonical NaN is set on the bits
        f = tr.emit(f"{y.v}.to(tl.float32)")
        b = tr.emit(f"tl.where({f.v} != {f.v}, 0x7FC00000, {f.v}.to(tl.int32, bitcast=True))")
        ret = f"{b.v}.to(tl.float32, bitcast=True)"
    deco = "@numba.njit(inline=\"always\", fastmath=False)" if dialect == "numba" else "@triton.jit"
    return f"{deco}\ndef {fname or '_ro_' + name}(x):\n" + "\n".join(tr.lines) + f"\n    return {ret}\n"


def triton_source(names: Iterable[str], hip: bool = False, fast: bool = True) -> str:
    """@triton.jit helpers _ro_<name>(x): float32 in, float32 out, evaluated round once.

    The module that holds them must be launched with enable_fp_fusion=False (the generated
    kernel module sets TS_FP_FUSION = False and triton_backend.prepare passes it). ``hip=True``
    writes them for Triton's AMD backend, whose float64 sqrt is spelled differently.

    With ``fast`` (the default) exp and log first run the certified float32 pair evaluation and
    take the float64 sequence (``_ro_exp_f64``, ``_ro_log_f64``) only for the elements it cannot
    certify; the bits are the float64 sequence's either way (docs/ROUND_ONCE.md, "Certified
    float32 pairs"). ``fast=False`` writes the float64 sequences alone, as before."""
    names = sorted(set(names))
    for n in names:
        _check_name(n)
    dialect = "hip" if hip else "triton"
    parts = []
    active = fast_functions()
    if fast and any(n in active for n in names):
        parts.append(_SURE_TRITON)
    if fast and "exp" not in names and ("tanh" in names or ("sigmoid" in names and "sigmoid" in active)):
        # the tanh and sigmoid pairs take e^(-2a), e^(-x) from the exp pair
        parts.append(_fast_triton("exp").split("\n\n\n@triton.jit\ndef _ro_exp(x):")[0] + "\n")
    for n in names:
        if fast and n in active:
            parts.append(_helper(n, dialect, f"_ro_{n}_f64"))
            parts.append(_fast_triton(n))
        else:
            parts.append(_helper(n, dialect))
    return "\n\n".join(parts)


def metal_source(names: Iterable[str]) -> str:
    """Metal helpers _ro_<name>(float x) -> float for the 'metal' kernel backend: the same IEEE
    float64 sequence, each operation done on the bits by softf64_metal (Apple GPUs have no float64).
    "sqrt" is added for the natively exact sqrt, whose Metal precise form is not documented as
    correctly rounded."""
    from .softf64_metal import SOURCE
    names = sorted(set(names))
    for n in names:
        if n != "sqrt":
            _check_name(n)
    return SOURCE + "\n" + "\n".join(_helper(n, "metal") for n in names)


def numba_source(names: Iterable[str]) -> str:
    """numba helpers _ro_<name>(x) for the 'cpu' kernel backend (needs math, numba, np)."""
    names = sorted(set(names))
    for n in names:
        _check_name(n)
    return "\n\n".join(_helper(n, "numba") for n in names)


# ============================================================================ certified float32 pairs
# The Triton forms of exp and log first run a float32 pair evaluation: the value as hi + lo, two
# float32 numbers, built only from IEEE float32 operations that are correctly rounded on every
# vendor (+ - *, fused multiply add, div_rn, floor, comparisons, selection) and integer bit steps.
# hi + lo is used with an error bound (FAST_BOUND, relative). FAST_BOUND is MEASURED, not derived
# by hand: the largest error of hi + lo over all 2^32 float32 inputs, with a margin of at least 4.
# If the distance from hi + lo to the nearest float32 rounding midpoint is larger than that bound,
# hi is the float32 the float64 sequence returns. What proves the bits equal is the exhaustive sweep
# (tests/test_roundonce_fast.py::test_all_float32_inputs: every float32 input through both forms,
# IEEE float32 operations, launched with no fused multiply add contraction), recorded with a hash
# of the generated source and the Triton version in docs/data/roundonce_fast_sweep.json; a default
# test fails when the source or the Triton version has no record. Every
# other element (outside the certified range, NaN, or too close to a midpoint) takes the float64
# sequence, and a block of elements runs the float64 code only if one of its elements needs it.
# Whether an element is certified is a property of its input alone (the same float32 operations
# everywhere), so the choice never depends on the block, the launch or the vendor.

def fast_source_sha256(name: str, hip: bool = False) -> str:
    """SHA256 of the generated Triton helpers of one fast function (pair, certificate, float64
    fallback, wrapper) for a dialect: the key of its exhaustive sweep record
    (docs/data/roundonce_fast_sweep.json)."""
    import hashlib
    return hashlib.sha256(triton_source([name], hip=hip).encode()).hexdigest()


_FAST_KEY: Dict[tuple, str] = {}


def fast_key() -> str:
    """The part of a round once Triton kernel's cache key (compiler._key_text) that names its fast
    helpers: FAST_VERSION, the functions in FAST_FUNCTIONS, FALLBACK_SINGLES and a SHA256 of the
    generated helper source of every function, CUDA and HIP. Before (2026-12-03) the key carried
    FAST_VERSION alone, so a process that changed FAST_FUNCTIONS (an A/B of the erf pair) reused
    the kernels another FAST_FUNCTIONS had compiled. Memoized per functions, fallback size and
    generator (a patched generator gets a key of its own)."""
    active = fast_functions()
    memo = (active, FAST_VERSION, FALLBACK_SINGLES, _fast_triton, _helper,
            tuple(fast_bound(n) for n in active))
    k = _FAST_KEY.get(memo)
    if k is None:
        import hashlib
        h = hashlib.sha256()
        # the four default pairs, and an opt in pair (FAST_OPT_IN) when it is active; with the
        # default settings the hashed text is the one from before the opt in pairs existed
        hashed = list(FUNCTIONS[:4]) + [n for n in FAST_OPT_IN if n in active]
        for hip in (False, True):
            h.update(triton_source(hashed, hip=hip).encode())
        k = _FAST_KEY[memo] = f"v{FAST_VERSION};{','.join(sorted(active))};fb{FALLBACK_SINGLES};{h.hexdigest()[:16]}"
    return k


def _f32(q: Fraction) -> float:
    """q rounded to the nearest float32 (ties to even), as an exact Python float; normal range."""
    if q == 0:
        return 0.0
    s = -1 if q < 0 else 1
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    # a = m 2^e with 1 <= m < 2; keep 24 bits
    scaled = a / Fraction(2) ** (e - 23)
    n, rem = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * rem
    if twice > scaled.denominator or (twice == scaled.denominator and n % 2 == 1):
        n += 1
    return s * math.ldexp(float(n), e - 23)


def _pair(q: Fraction):
    hi = _f32(q)
    return hi, _f32(q - Fraction(hi))


def _fast_constants() -> Dict[str, object]:
    ctx = decimal.Context(prec=90)
    ln2 = Fraction(ctx.ln(decimal.Decimal(2)))
    # ln 2 = L1 + L2 + L3: L1 has 16 significant bits, so k * L1 is exact for |k| < 2^8
    l1 = Fraction(round(ln2 * 2 ** 16), 2 ** 16)
    l2 = Fraction(_f32(ln2 - l1))
    l3 = Fraction(_f32(ln2 - l1 - l2))
    c = {"F_LN2_1": float(l1), "F_LN2_2": float(l2), "F_LN2_3": float(l3),
         "F_INV_LN2": _f32(1 / ln2)}
    # exp(r), |r| <= 0.3467: sum r^n / n!, n = 0..12 (the remainder is below 2^-51 relative);
    # n >= FAST_EXP_SPLIT in plain float32, the rest as float32 pairs
    c["F_EXP"] = [_pair(Fraction(1, math.factorial(n))) for n in range(13)]
    # log(m) = 2 s Q(s^2), Q(z) = sum z^n / (2n + 1), n = 0..9, |s| <= 0.1716 (remainder below
    # 2^-52 relative); n >= FAST_LOG_SPLIT in plain float32, the rest as pairs
    c["F_LOG"] = [_pair(Fraction(1, 2 * n + 1)) for n in range(10)]
    return c


FC = _fast_constants()
FAST_EXP_SPLIT = 7        # Taylor terms of exp from r^7 on in float32
FAST_LOG_SPLIT = 4        # terms of Q from z^4 on in float32
# Relative error bounds of hi + lo used by the certificate. Every float32 input was measured
# (tests/test_roundonce_fast.py, all 2^32 inputs against the float64 value): the largest error is
# exp 2^-46.07, log 2^-44.60, erf 2^-45.50 and tanh 2^-44.70, so each bound is at least 4 times the
# true maximum over all inputs
# (docs/ROUND_ONCE.md, "Certified float32 pairs").
FAST_BOUND = {"exp": 2.0 ** -43, "log": 2.0 ** -42, "erf": 2.0 ** -42, "tanh": 2.0 ** -42}
FAST_FUNCTIONS = ("exp", "log", "erf", "tanh")
# Derived certificate constants (kernel/pairbound.py, docs/ROUND_ONCE.md "Derived bounds"): for each
# pair a proven bound D on |h + l - f(x)| / |f(x)| over its certified range, widened for the
# certificate's own rounding (pairbound.cert_bound). pairbound.RECORDED holds D; the slow tests of
# tests/test_pairbound.py derive it again. The measured FAST_BOUND entries above are each at least
# DERIVED_CERT, so the default certificate is covered by the derivation too.
DERIVED_CERT = {"exp": 2.1316282072803006e-14, "log": 7.105427357601002e-14, "erf": 4.263256414560601e-14, "tanh": 7.105427357601002e-14, "rsqrt": 4.263256414560601e-14, "sigmoid": 5.684341886080802e-14}
# rsqrt and sigmoid have no measured bound: their certificate constant is the derived one
FAST_BOUND.update({"rsqrt": DERIVED_CERT["rsqrt"], "sigmoid": DERIVED_CERT["sigmoid"]})
# pairs that exist but are not in FAST_FUNCTIONS: no exhaustive GPU sweep of their source is on record
FAST_OPT_IN = ("rsqrt", "sigmoid")
BOUND_MODES = ("measured", "derived")
PAIR_MODES = ("default", "all")


def bounds_mode() -> str:
    """TRUESTAR_RO_BOUNDS: 'measured' (default, FAST_BOUND) or 'derived' (DERIVED_CERT)."""
    import os
    m = os.environ.get("TRUESTAR_RO_BOUNDS", "") or "measured"
    if m not in BOUND_MODES:
        raise RoundOnceError("TS1090", f"TRUESTAR_RO_BOUNDS={m!r}: use one of {', '.join(BOUND_MODES)}")
    return m


def fast_bound(name: str) -> float:
    """The certificate constant of a fast pair under the current TRUESTAR_RO_BOUNDS."""
    return DERIVED_CERT[name] if bounds_mode() == "derived" else FAST_BOUND[name]


def fast_functions() -> tuple:
    """FAST_FUNCTIONS, plus FAST_OPT_IN when TRUESTAR_RO_PAIRS=all."""
    import os
    m = os.environ.get("TRUESTAR_RO_PAIRS", "") or "default"
    if m not in PAIR_MODES:
        raise RoundOnceError("TS1090", f"TRUESTAR_RO_PAIRS={m!r}: use one of {', '.join(PAIR_MODES)}")
    fs = tuple(FAST_FUNCTIONS)
    if m == "all":
        fs += tuple(n for n in FAST_OPT_IN if n not in fs)
    return fs


@contextlib.contextmanager
def fast_settings(bounds: Dict[str, float] = None, functions: Iterable[str] = None):
    """Within the block, FAST_BOUND entries replaced by ``bounds`` and FAST_FUNCTIONS by
    ``functions`` (each left as is when None); restored afterwards."""
    global FAST_BOUND, FAST_FUNCTIONS
    old = FAST_BOUND, FAST_FUNCTIONS
    try:
        if bounds:
            FAST_BOUND = {**FAST_BOUND, **bounds}
        if functions is not None:
            FAST_FUNCTIONS = tuple(functions)
        yield
    finally:
        FAST_BOUND, FAST_FUNCTIONS = old
FAST_VERSION = "4"      # in the cache key of round once Triton kernels (compiler._key_text)
# float32 inputs certified at all: exp keeps a normal float32 result (no subnormal output, no
# overflow); log takes normal positive inputs. Below EXP_ZERO exp is +0, above EXP_INF +inf.
FAST_EXP_LO, FAST_EXP_HI = -87.0, 88.5
FAST_EXP_ZERO, FAST_EXP_INF = -104.0, 89.0


def _lit32(v: float) -> str:
    """A float32 value as a Python literal (exact: every value here is a float32)."""
    import struct
    assert struct.unpack("<f", struct.pack("<f", v))[0] == v, v
    return repr(float(v))


# Elements the pair cannot certify take the float64 sequence one input value at a time: while a block
# has at most FALLBACK_SINGLES such elements, each loop turn takes the smallest uncertified input bit
# pattern left, evaluates the float64 helper on that one value and writes its bits to every element
# with that input. Only a block with more uncertified elements runs the helper over the whole block.
# The value an element gets is the float64 helper's on its own input either way (an elementwise IEEE
# float64 sequence, no fused multiply add contraction), so the bits never depend on the path; before,
# one uncertified element made the whole block (8,192 elements in a 128 x 64 contraction epilogue)
# run the float64 sequence (reports/xvendor_profile_0.3.md, item 1).
FALLBACK_SINGLES = 8


def _fallback(name: str) -> List[str]:
    """Source lines of the float64 fallback of the fast form of ``name`` (FALLBACK_SINGLES)."""
    return [
        "    nbad = tl.sum(tl.where(ok, 0, 1))",
        "    if nbad != 0:",
        # selected on the integer bits (a float select between two NaNs may be folded either way)
        "        yb = y.to(tl.int32, bitcast=True)",
        f"        if nbad <= {FALLBACK_SINGLES}:",
        "            xb = x.to(tl.float32).to(tl.int32, bitcast=True)",
        "            todo = ok == 0",
        "            while tl.max(tl.where(todo, 1, 0)) != 0:",
        "                cur = tl.min(tl.where(todo, xb, 2147483647))",
        f"                vb = _ro_{name}_f64(cur.to(tl.float32, bitcast=True)).to(tl.int32, bitcast=True)",
        "                hit = todo & (xb == cur)",
        "                yb = tl.where(hit, vb, yb)",
        "                todo = todo & (hit == 0)",
        "        else:",
        f"            yb = tl.where(ok, yb, _ro_{name}_f64(x).to(tl.int32, bitcast=True))",
        "        y = yb.to(tl.float32, bitcast=True)",
    ]


def _fast_triton(name: str) -> str:
    """Triton source of _ro_<name>_pair (the certified pair) and _ro_<name> (pair, else float64)."""
    L = _lit32
    if name == "exp":
        C = FC["F_EXP"]
        n_top = len(C) - 1
        lines = [
            "@triton.jit",
            "def _ro_exp_pair(x):",
            "    # exp(x) = (h + l) 2^k, |l| <= ulp(h) / 2, relative error below FAST_BOUND['exp']",
            "    xf = x.to(tl.float32)",
            f"    live = (xf >= {L(FAST_EXP_LO)}) & (xf <= {L(FAST_EXP_HI)})",
            "    xs = tl.where(live, xf, 0.0)",
            f"    k = tl.floor(xs * {L(FC['F_INV_LN2'])} + 0.5)",
            # x - k ln2 as rh + rl: k * L1 exact and x - k * L1 exact (Sterbenz range, see the doc)
            f"    r1 = xs - k * {L(FC['F_LN2_1'])}",
            f"    p2 = k * {L(FC['F_LN2_2'])}",
            f"    p2e = tl.fma(k, {L(FC['F_LN2_2'])}, -p2)",
            "    s = r1 - p2",
            "    bb = s - r1",
            "    e0 = (r1 - (s - bb)) + ((-p2) - bb)",
            f"    e1 = e0 - (p2e + k * {L(FC['F_LN2_3'])})",
            "    rh = s + e1",
            "    bb = rh - s",
            "    rl = (s - (rh - bb)) + (e1 - bb)",
            # float32 Horner for the small terms
            f"    a = tl.fma(rh, {L(C[n_top][0])}, {L(C[n_top - 1][0])})",
        ]
        for n in range(n_top - 2, FAST_EXP_SPLIT - 1, -1):
            lines.append(f"    a = tl.fma(a, rh, {L(C[n][0])})")
        lines.append("    ah = a")
        lines.append("    al = tl.zeros_like(a)")
        for n in range(FAST_EXP_SPLIT - 1, -1, -1):
            ch, cl = C[n]
            lines += [
                # (ah, al) * rh + (ch, cl); |ch| > |(ah + al) rh|, so the sum is a fast two sum
                "    p = ah * rh",
                "    pe = tl.fma(ah, rh, -p)",
                "    pe = tl.fma(al, rh, pe)",
                f"    s = p + {L(ch)}",
                f"    e = p - (s - {L(ch)})",
                f"    e = e + (pe + {L(cl)})" if cl != 0.0 else "    e = e + pe",
                "    ah = s + e",
                "    al = e - (ah - s)",
            ]
        lines += [
            # exp(rh + rl) = exp(rh) (1 + rl + ...): rl is below 2^-25
            "    al = tl.fma(ah, rl, al)",
            "    h = ah + al",
            "    l = al - (h - ah)",
            "    return h, l, k, live",
            "",
            "",
            "@triton.jit",
            "def _ro_exp(x):",
            "    h, l, k, live = _ro_exp_pair(x)",
            f"    ok = live & _ro_sure(h, l, {L(fast_bound('exp'))})",
            "    ki = k.to(tl.int32)",
            "    k1 = ki >> 1",
            "    k2 = ki - k1",
            "    y = (h * ((k1 + 127) << 23).to(tl.float32, bitcast=True)) * ((k2 + 127) << 23).to(tl.float32, bitcast=True)",
            "    xf = x.to(tl.float32)",
            f"    zero = xf <= {L(FAST_EXP_ZERO)}",
            f"    inf = xf >= {L(FAST_EXP_INF)}",
            "    y = tl.where(zero, 0.0, y)",
            "    y = tl.where(inf, float('inf'), y)",
            "    ok = ok | zero | inf",
            *_fallback("exp"),
            # the result ends as the float64 helper's does, a select between the canonical NaN constant
            # and the value's bits: a kernel that adds a zero block afterwards (its broadcast) then
            # folds that add into the select and keeps 0x7FC00000; on an add that is not folded, an
            # NVIDIA GPU returns 0x7FFFFFFF (measured on an RTX 5060 with a float16 input)
            "    yb = tl.where(y != y, 0x7FC00000, y.to(tl.int32, bitcast=True))",
            "    return yb.to(tl.float32, bitcast=True)",
        ]
        return "\n".join(lines) + "\n"
    if name == "log":
        C = FC["F_LOG"]
        n_top = len(C) - 1
        lines = [
            "@triton.jit",
            "def _ro_log_pair(x):",
            "    # log(x) = h + l, |l| <= ulp(h) / 2, relative error below FAST_BOUND['log'], x normal > 0",
            "    xf = x.to(tl.float32)",
            "    live = (xf >= 1.1754943508222875e-38) & (xf < float('inf')) & (xf != 1.0)",
            "    xs = tl.where(live, xf, 2.0)",
            "    b = xs.to(tl.int32, bitcast=True)",
            "    ex = ((b >> 23) & 0xFF) - 127",
            "    m = ((b & 0x7FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)",
            "    big = m > 1.4142135381698608",
            "    m = tl.where(big, m * 0.5, m)",
            "    ex = tl.where(big, ex + 1, ex)",
            "    f = m - 1.0",                       # exact (m in [0.70, 1.42])
            "    gh = m + 1.0",
            "    gl = m - (gh - 1.0)",               # fast two sum: |1| >= |m|'s exponent
            "    sh = tl.math.div_rn(f, gh)",
            "    rem = tl.fma(-sh, gh, f)",          # exact remainder of a correctly rounded quotient
            "    rem = tl.fma(-sh, gl, rem)",
            "    sl = tl.math.div_rn(rem, gh)",
            "    sh2 = sh * 2.0",
            "    zh = sh * sh",
            "    zl = tl.fma(sh2, sl, tl.fma(sh, sh, -zh))",
            f"    a = tl.fma(zh, {L(C[n_top][0])}, {L(C[n_top - 1][0])})",
        ]
        for n in range(n_top - 2, FAST_LOG_SPLIT - 1, -1):
            lines.append(f"    a = tl.fma(a, zh, {L(C[n][0])})")
        lines.append("    ah = a")
        lines.append("    al = tl.zeros_like(a)")
        for n in range(FAST_LOG_SPLIT - 1, -1, -1):
            ch, cl = C[n]
            lines += [
                "    p = ah * zh",
                "    pe = tl.fma(ah, zh, -p)",
                "    pe = tl.fma(al, zh, pe)",
                "    pe = tl.fma(ah, zl, pe)",
                f"    s = p + {L(ch)}",
                f"    e = p - (s - {L(ch)})",
                f"    e = e + (pe + {L(cl)})" if cl != 0.0 else "    e = e + pe",
                "    ah = s + e",
                "    al = e - (ah - s)",
            ]
        lines += [
            # log(m) = 2 s Q: (sh2, 2 sl) * (ah, al)
            "    p = sh2 * ah",
            "    pe = tl.fma(sh2, ah, -p)",
            "    pe = tl.fma(sh2, al, pe)",
            "    pe = tl.fma(sl * 2.0, ah, pe)",
            "    mh = p + pe",
            "    ml = pe - (mh - p)",
            # + ex ln2: ex * L1 exact, ex * L2 as an exact product pair, ex * L3 rounded
            "    ef = ex.to(tl.float32)",
            f"    u = ef * {L(FC['F_LN2_1'])}",
            f"    v = ef * {L(FC['F_LN2_2'])}",
            f"    ve = tl.fma(ef, {L(FC['F_LN2_2'])}, -v)",
            f"    lo = (ml + ve) + ef * {L(FC['F_LN2_3'])}",
            # (u + v) exactly, then + mh exactly (two sums), then the low parts
            "    s = u + v",
            "    bb = s - u",
            "    e0 = (u - (s - bb)) + (v - bb)",
            "    t = s + mh",
            "    bb = t - s",
            "    e1 = (s - (t - bb)) + (mh - bb)",
            "    e = (e0 + e1) + lo",
            "    h = t + e",
            "    bb = h - t",
            "    l = (t - (h - bb)) + (e - bb)",
            "    return h, l, live",
            "",
            "",
            "@triton.jit",
            "def _ro_log(x):",
            "    h, l, live = _ro_log_pair(x)",
            f"    ok = live & _ro_sure(h, l, {L(fast_bound('log'))})",
            "    xf = x.to(tl.float32)",
            "    one = xf == 1.0",
            "    zero = xf == 0.0",
            "    inf = xf == float('inf')",
            "    y = tl.where(one, 0.0, h)",
            "    y = tl.where(zero, float('-inf'), y)",
            "    y = tl.where(inf, float('inf'), y)",
            "    ok = ok | one | zero | inf",
            *_fallback("log"),
            # the result ends as the float64 helper's does, a select between the canonical NaN constant
            # and the value's bits: a kernel that adds a zero block afterwards (its broadcast) then
            # folds that add into the select and keeps 0x7FC00000; on an add that is not folded, an
            # NVIDIA GPU returns 0x7FFFFFFF (measured on an RTX 5060 with a float16 input)
            "    yb = tl.where(y != y, 0x7FC00000, y.to(tl.int32, bitcast=True))",
            "    return yb.to(tl.float32, bitcast=True)",
        ]
        return "\n".join(lines) + "\n"
    if name == "erf":
        return _fast_triton_erf()
    if name == "tanh":
        return _fast_triton_tanh()
    if name == "rsqrt":
        return _fast_triton_rsqrt()
    if name == "sigmoid":
        return _fast_triton_sigmoid()
    raise ValueError(f"internal error: no fast Triton function {name!r}")


# ---------------------------------------------------------------------------- erf and tanh pairs

def _erf_constants() -> Dict[str, object]:
    """Exact (to 2^-250) Taylor coefficients of erf at the centres 1.0, 1.5, ..., 4.0, the series of
    erf at 0 and of tanh at 0, and 2/sqrt(pi); from decimal arithmetic and Fractions."""
    ctx = decimal.Context(prec=90)
    D = decimal.Decimal
    pi = _pi_fraction()
    sqrtpi = ctx.sqrt(ctx.divide(D(pi.numerator), D(pi.denominator)))
    k2 = Fraction(ctx.divide(D(2), sqrtpi))                       # 2 / sqrt(pi)

    def erf_at(c: Fraction) -> Fraction:
        # 2/sqrt(pi) e^(-c^2) sum (2c^2)^n / (2n+1)!!: positive terms, summed far past 2^-250
        s, term, n = Fraction(0), c, 0
        while True:
            s += term
            n += 1
            term = term * 2 * c * c / (2 * n + 1)
            if n > 20 and term < Fraction(1, 2 ** 260):
                break
        e = Fraction(ctx.exp(-D(c.numerator) * D(c.numerator) / (D(c.denominator) * D(c.denominator))))
        return k2 * e * s

    centres = [Fraction(2 + j, 2) for j in range(FAST_ERF_PIECES)]           # 1.0, 1.5, ..., 4.0
    pieces = []
    for c in centres:
        e = Fraction(ctx.exp(-D(c.numerator) * D(c.numerator) / (D(c.denominator) * D(c.denominator))))
        # d^n/dx^n e^(-x^2) = (-1)^n H_n(x) e^(-x^2), H the physicists' Hermite polynomials
        h = [Fraction(1), 2 * c]
        while len(h) < FAST_ERF_DEG + 1:
            k = len(h) - 1
            h.append(2 * c * h[k] - 2 * k * h[k - 1])
        co = [erf_at(c)]
        for n in range(1, FAST_ERF_DEG + 1):
            co.append(k2 * (-1) ** (n - 1) * h[n - 1] * e / math.factorial(n))
        pieces.append([_pair(q) for q in co])
    small = [_pair(Fraction((-1) ** n, math.factorial(n) * (2 * n + 1))) for n in range(15)]
    # tanh(a) = a sum tau_k a^(2k), tau_k = 2^(2n) (2^(2n) - 1) B_2n / (2n)!, n = k + 1
    B = [Fraction(1)]
    for m in range(1, 26):
        B.append(-sum(math.comb(m + 1, k) * B[k] for k in range(m)) / (m + 1))
    tau = []
    for k in range(11):
        n = k + 1
        tau.append(_pair(Fraction(2 ** (2 * n) * (2 ** (2 * n) - 1), math.factorial(2 * n)) * B[2 * n]))
    return {"K2": _pair(k2), "ERF_PIECES": pieces, "ERF_SMALL": small, "TANH_SMALL": tau}


FAST_ERF_PIECES = 7       # erf on [0.75, 4): Taylor pieces of width 1/2 at 1.0, 1.5, ..., 4.0
FAST_ERF_DEG = 16
FAST_ERF_PAIR = 9         # coefficients 0..8 of a piece as pairs, 9..16 float32
FAST_ERF_SMALL_PAIR = 8   # erf below 0.75: terms t^0..t^7 as pairs, t^8..t^14 float32
FAST_TANH_PAIR = 5        # tanh below 0.25: tau_0..tau_4 as pairs, tau_5..tau_10 float32
FAST_TINY = 2.0 ** -40    # erf and tanh certify |x| >= 2^-40 (0 is exact, the rest falls back)
EC = _erf_constants()


def _sel(masks, vals) -> str:
    """Source of a selection: vals[j] where masks[j - 1] holds (j >= 1), vals[0] otherwise."""
    L = _lit32
    s = L(vals[0])
    for m, v in zip(masks, vals[1:]):
        s = f"tl.where({m}, {L(v)}, {s})"
    return s


def _pair_step(lines, ch: str, cl: str, two_sum: bool, var: str = "zh", var_lo: str = ""):
    """(ah, al) = (ah, al) * (var, var_lo) + (ch, cl), as float32 pair operations."""
    lines += [f"    p = ah * {var}", f"    pe = tl.fma(ah, {var}, -p)", f"    pe = tl.fma(al, {var}, pe)"]
    if var_lo:
        lines.append(f"    pe = tl.fma(ah, {var_lo}, pe)")
    lines.append(f"    s = p + {ch}")
    if two_sum:
        lines += ["    bb = s - p", f"    e = (p - (s - bb)) + ({ch} - bb)"]
    else:
        lines.append(f"    e = p - (s - {ch})")
    lines += [f"    e = e + (pe + {cl})", "    ah = s + e", "    al = e - (ah - s)"]


def _fast_triton_erf() -> str:
    L = _lit32
    lines = [
        "@triton.jit",
        "def _ro_erf_pair(x):",
        "    # erf(|x|) = h + l for 2^-40 <= |x| < 4, relative error below FAST_BOUND['erf']",
        "    xf = x.to(tl.float32)",
        "    a = tl.abs(xf)",
        f"    live = (a >= {L(FAST_TINY)}) & (a < 4.0)",
        "    small = a < 0.75",
        "    h = tl.zeros_like(a)",
        "    l = tl.zeros_like(a)",
        # below 0.75: 2/sqrt(pi) a sum (-1)^n t^n / (n! (2n + 1)), t = a^2 as a pair
        "    if tl.max(tl.where(live & small, 1, 0)) != 0:",
        "        b = tl.where(small, a, 0.5)",
        "        zh = b * b",
        "        zl = tl.fma(b, b, -zh)",
    ]
    C = EC["ERF_SMALL"]
    top = len(C) - 1
    body = [f"    a2 = tl.fma(zh, {L(C[top][0])}, {L(C[top - 1][0])})"]
    for n in range(top - 2, FAST_ERF_SMALL_PAIR - 1, -1):
        body.append(f"    a2 = tl.fma(a2, zh, {L(C[n][0])})")
    body += ["    ah = a2", "    al = tl.zeros_like(a2)"]
    for n in range(FAST_ERF_SMALL_PAIR - 1, -1, -1):
        _pair_step(body, L(C[n][0]), L(C[n][1]), False, "zh", "zl")
    kh, kl = EC["K2"]
    body += [
        # times b (float32), then times 2/sqrt(pi) (a pair)
        "    p = ah * b", "    pe = tl.fma(ah, b, -p)", "    pe = tl.fma(al, b, pe)",
        f"    q = p * {L(kh)}", f"    qe = tl.fma(p, {L(kh)}, -q)", f"    qe = tl.fma(p, {L(kl)}, qe)",
        f"    qe = tl.fma(pe, {L(kh)}, qe)",
        "    sh = q + qe", "    sl = qe - (sh - q)",
        "    h = tl.where(small, sh, h)", "    l = tl.where(small, sl, l)",
    ]
    lines += ["    " + s for s in body]
    # 0.75 to 4: the Taylor piece at the nearest centre 1.0, 1.5, ..., 4.0
    P = EC["ERF_PIECES"]
    masks = [f"m{j}" for j in range(1, FAST_ERF_PIECES)]
    big = [
        "    if tl.max(tl.where(live & (small == 0), 1, 0)) != 0:",
        "        w = tl.minimum(tl.maximum(a, 0.75), 3.9999997615814209)",
        "        jf = tl.minimum(tl.maximum(tl.floor(w * 2.0 - 1.5), 0.0), %s)" % L(float(FAST_ERF_PIECES - 1)),
    ]
    for j in range(1, FAST_ERF_PIECES):
        big.append(f"        m{j} = jf == {L(float(j))}")
    big.append("        u = w - (jf * 0.5 + 1.0)")          # exact (Sterbenz: |u| <= 1/4, centre >= 1)
    sub = [f"    a2 = tl.fma(u, {_sel(masks, [P[j][FAST_ERF_DEG][0] for j in range(FAST_ERF_PIECES)])}, "
           f"{_sel(masks, [P[j][FAST_ERF_DEG - 1][0] for j in range(FAST_ERF_PIECES)])})"]
    for n in range(FAST_ERF_DEG - 2, FAST_ERF_PAIR - 1, -1):
        sub.append(f"    a2 = tl.fma(a2, u, {_sel(masks, [P[j][n][0] for j in range(FAST_ERF_PIECES)])})")
    sub += ["    ah = a2", "    al = tl.zeros_like(a2)"]
    for n in range(FAST_ERF_PAIR - 1, -1, -1):
        sub.append(f"    ch = {_sel(masks, [P[j][n][0] for j in range(FAST_ERF_PIECES)])}")
        sub.append(f"    cl = {_sel(masks, [P[j][n][1] for j in range(FAST_ERF_PIECES)])}")
        _pair_step(sub, "ch", "cl", True, "u")
    sub += ["    h = tl.where(small, h, ah)", "    l = tl.where(small, l, al)"]
    lines += big + ["    " + s for s in sub]
    lines += [
        "    return h, l, live",
        "",
        "",
        "@triton.jit",
        "def _ro_erf(x):",
        "    h, l, live = _ro_erf_pair(x)",
        f"    ok = live & _ro_sure(h, l, {L(fast_bound('erf'))})",
        "    xf = x.to(tl.float32)",
        "    a = tl.abs(xf)",
        "    one = (a >= 4.0) & (a == a)",
        # x = +-0 takes the float64 helper: its Triton form returns +0 for -0 (measured), which is kept
        "    y = tl.where(one, 1.0, h)",
        "    y = tl.where(xf < 0.0, -y, y)",
        "    ok = ok | one",
        *_fallback("erf"),
        "    yb = tl.where(y != y, 0x7FC00000, y.to(tl.int32, bitcast=True))",
        "    return yb.to(tl.float32, bitcast=True)",
    ]
    return "\n".join(lines) + "\n"


def _fast_triton_tanh() -> str:
    L = _lit32
    T = EC["TANH_SMALL"]
    top = len(T) - 1
    lines = [
        "@triton.jit",
        "def _ro_tanh_pair(x):",
        "    # tanh(|x|) = h + l for 2^-40 <= |x| < 10, relative error below FAST_BOUND['tanh']",
        "    xf = x.to(tl.float32)",
        "    a = tl.abs(xf)",
        f"    live = (a >= {L(FAST_TINY)}) & (a < 10.0)",
        "    small = a < 0.25",
        "    h = tl.zeros_like(a)",
        "    l = tl.zeros_like(a)",
        "    if tl.max(tl.where(live & small, 1, 0)) != 0:",
        "        b = tl.where(small, a, 0.125)",
        "        zh = b * b",
        "        zl = tl.fma(b, b, -zh)",
    ]
    body = [f"    a2 = tl.fma(zh, {L(T[top][0])}, {L(T[top - 1][0])})"]
    for n in range(top - 2, FAST_TANH_PAIR - 1, -1):
        body.append(f"    a2 = tl.fma(a2, zh, {L(T[n][0])})")
    body += ["    ah = a2", "    al = tl.zeros_like(a2)"]
    for n in range(FAST_TANH_PAIR - 1, -1, -1):
        _pair_step(body, L(T[n][0]), L(T[n][1]), False, "zh", "zl")
    body += ["    p = ah * b", "    pe = tl.fma(ah, b, -p)", "    pe = tl.fma(al, b, pe)",
             "    sh = p + pe", "    sl = pe - (sh - p)",
             "    h = tl.where(small, sh, h)", "    l = tl.where(small, sl, l)"]
    lines += ["    " + s for s in body]
    lines += [
        # 0.25 to 10: (1 - E) / (1 + E), E = e^(-2a) as a pair from the exp pair
        "    if tl.max(tl.where(live & (small == 0), 1, 0)) != 0:",
        "        w = tl.minimum(tl.maximum(a, 0.25), 10.0)",
        "        eh, el, ek, elive = _ro_exp_pair(-2.0 * w)",
        "        ki = ek.to(tl.int32)",
        "        sc = ((ki + 127) << 23).to(tl.float32, bitcast=True)",
        "        eh = eh * sc",
        "        el = el * sc",
        # n = 1 - E and d = 1 + E as pairs (two sums), then n / d as a pair
        "        nh = 1.0 - eh",
        "        bb = nh - 1.0",
        "        ne = (1.0 - (nh - bb)) + ((-eh) - bb) - el",
        "        dh = 1.0 + eh",
        "        bb = dh - 1.0",
        "        de = (1.0 - (dh - bb)) + (eh - bb) + el",
        "        qh = tl.math.div_rn(nh, dh)",
        "        r = tl.fma(-qh, dh, nh)",
        "        r = tl.fma(-qh, de, r + ne)",
        "        ql = tl.math.div_rn(r, dh)",
        "        th = qh + ql",
        "        tl_ = ql - (th - qh)",
        "        h = tl.where(small, h, th)",
        "        l = tl.where(small, l, tl_)",
        "    return h, l, live",
        "",
        "",
        "@triton.jit",
        "def _ro_tanh(x):",
        "    h, l, live = _ro_tanh_pair(x)",
        f"    ok = live & _ro_sure(h, l, {L(fast_bound('tanh'))})",
        "    xf = x.to(tl.float32)",
        "    a = tl.abs(xf)",
        "    one = (a >= 10.0) & (a == a)",
        # x = +-0 takes the float64 helper: its Triton form returns +0 for -0 (measured), which is kept
        "    y = tl.where(one, 1.0, h)",
        "    y = tl.where(xf < 0.0, -y, y)",
        "    ok = ok | one",
        *_fallback("tanh"),
        "    yb = tl.where(y != y, 0x7FC00000, y.to(tl.int32, bitcast=True))",
        "    return yb.to(tl.float32, bitcast=True)",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- rsqrt and sigmoid pairs
# Opt in (docs/ROUND_ONCE.md, "Derived bounds"): not in the default FAST_FUNCTIONS until an exhaustive
# GPU sweep of their source is on record. Their certificate constants are derived bounds
# (kernel/pairbound.py); there is no measured bound for them.

def _fast_triton_rsqrt() -> str:
    L = _lit32
    lines = [
        "@triton.jit",
        "def _ro_rsqrt_pair(x):",
        "    # rsqrt(x) = (h + l) 2^-j for x = m 4^j, m in [1, 4), x a positive normal float32",
        "    xf = x.to(tl.float32)",
        "    live = (xf >= 1.1754943508222875e-38) & (xf < float('inf'))",
        "    xs = tl.where(live, xf, 1.0)",
        "    b = xs.to(tl.int32, bitcast=True)",
        "    ex = ((b >> 23) & 0xFF) - 127",
        "    j = ex >> 1",
        "    m = ((b & 0x7FFFFF) | ((ex - 2 * j + 127) << 23)).to(tl.float32, bitcast=True)",
        # y = RN(1 / RN(sqrt m)), then eps = 1 - m y^2 from the exact square of y
        "    sq = tl.math.sqrt_rn(m)",
        "    y = tl.math.div_rn(1.0, sq)",
        "    yy = y * y",
        "    yye = tl.fma(y, y, -yy)",
        "    t = tl.fma(-m, yy, 1.0)",
        "    t = tl.fma(-m, yye, t)",
        # 1/sqrt(m) = y (1 - eps)^(-1/2) = y (1 + eps/2 + 3 eps^2/8 + ...), |eps| < 2^-21
        "    c = t * tl.fma(t, 0.375, 0.5)",
        "    l0 = y * c",
        "    h = y + l0",
        "    l = l0 - (h - y)",
        "    return h, l, j, live",
        "",
        "",
        "@triton.jit",
        "def _ro_rsqrt(x):",
        "    h, l, j, live = _ro_rsqrt_pair(x)",
        f"    ok = live & _ro_sure(h, l, {L(fast_bound('rsqrt'))})",
        # 0, negative, subnormal, inf and NaN inputs take the float64 helper
        "    y = h * ((127 - j) << 23).to(tl.float32, bitcast=True)",
        *_fallback("rsqrt"),
        "    yb = tl.where(y != y, 0x7FC00000, y.to(tl.int32, bitcast=True))",
        "    return yb.to(tl.float32, bitcast=True)",
    ]
    return "\n".join(lines) + "\n"


FAST_SIGMOID_LO, FAST_SIGMOID_HI = -87.0, 32.0   # certified: a normal result; above 32 it rounds to 1
FAST_SIGMOID_ZERO = -104.0                       # sigmoid(x) < e^x < 2^-150 here: +0


def _fast_triton_sigmoid() -> str:
    L = _lit32
    excl = " & ".join(f"(xf != {L(xin)})" for xin, _ in EXCEPTIONS.get("sigmoid", ()))
    lines = [
        "@triton.jit",
        "def _ro_sigmoid_pair(x):",
        "    # sigmoid(x) = (h + l) 2^-k = 2^-k / (2^-k + e^(-x) 2^-k), e^(-x) = (eh + el) 2^k from the exp pair",
        "    xf = x.to(tl.float32)",
        "    a = tl.abs(xf)",
        # the float64 sequence's small x path and its EXCEPTIONS input take the float64 helper
        f"    live = (xf >= {L(FAST_SIGMOID_LO)}) & (xf <= {L(FAST_SIGMOID_HI)}) & "
        f"((a < {L(SIGMOID_SMALL_LO)}) | (a >= {L(SIGMOID_SMALL_HI)}))" + (f" & {excl}" if excl else ""),
        "    xs = tl.where(live, xf, 0.0)",
        "    eh, el, ek, elive = _ro_exp_pair(-xs)",
        "    ki = ek.to(tl.int32)",
        "    c = ((127 - ki) << 23).to(tl.float32, bitcast=True)",
        # d = 2^-k + eh + el as a pair: two sum of (c, eh), its error plus el rounded once
        "    dh = c + eh",
        "    bb = dh - c",
        "    de = (c - (dh - bb)) + (eh - bb) + el",
        # 1 / d as a pair: exact remainder of the correctly rounded quotient
        "    qh = tl.math.div_rn(1.0, dh)",
        "    r = tl.fma(-qh, dh, 1.0)",
        "    r = tl.fma(-qh, de, r)",
        "    ql = tl.math.div_rn(r, dh)",
        "    h = qh + ql",
        "    l = ql - (h - qh)",
        "    return h, l, ki, live",
        "",
        "",
        "@triton.jit",
        "def _ro_sigmoid(x):",
        "    h, l, ki, live = _ro_sigmoid_pair(x)",
        f"    ok = live & _ro_sure(h, l, {L(fast_bound('sigmoid'))})",
        "    y = h * ((127 - ki) << 23).to(tl.float32, bitcast=True)",
        "    xf = x.to(tl.float32)",
        f"    one = xf > {L(FAST_SIGMOID_HI)}",
        f"    zero = xf <= {L(FAST_SIGMOID_ZERO)}",
        "    y = tl.where(one, 1.0, y)",
        "    y = tl.where(zero, 0.0, y)",
        "    ok = ok | one | zero",
        *_fallback("sigmoid"),
        "    yb = tl.where(y != y, 0x7FC00000, y.to(tl.int32, bitcast=True))",
        "    return yb.to(tl.float32, bitcast=True)",
    ]
    return "\n".join(lines) + "\n"


# _ro_sure(h, l, bound): True when h is the float32 nearest to every value within
# bound * |h| of h + l. h is a normal float32 with |h| >= 2^-102 and |l| <= ulp(h) / 2. The test is
# |l| + bound |h| < half the spacing on l's side of h; when h is a power of two the spacing on the
# side towards zero is half the other one. (On the side opposite to l the distance is at most
# bound |h|, far below any half spacing.) lhs is rounded at most a relative 2^-24, which the
# margin between FAST_BOUND and the measured error covers.
_SURE_TRITON = '''@triton.jit
def _ro_sure(h, l, bound):
    hb = h.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    be = hb >> 23
    towards = (l != 0.0) & ((l < 0.0) != (h < 0.0))
    half = tl.where(((hb & 0x7FFFFF) == 0) & towards, be - 25, be - 24)
    hs = (tl.maximum(half, 1) << 23).to(tl.float32, bitcast=True)
    lhs = tl.abs(l) + tl.abs(h) * bound
    return (lhs < hs) & (be >= 26) & (be < 255)
'''


# ============================================================================ kernel checks

def check_mode(mode: str) -> str:
    """Validate a math mode name.

    Args:
        mode: ``"default"`` or ``"round_once"``.

    Returns:
        The mode.

    Raises:
        RoundOnceError: TS1090 for an unknown mode.
    """
    if mode not in MODES:
        raise RoundOnceError("TS1090", f"unknown math mode {mode!r}; use one of {', '.join(MODES)}")
    return mode


def check_kernel(k, backend: str) -> None:
    """Refuse a kernel that round once mode cannot compile for backend (TS1089, TS1091, TS1092)."""
    from . import ir
    if backend not in ("triton", "numba", "metal"):
        raise RoundOnceError("TS1089", f"kernel {k.name}: round once math is generated for the "
                                       f"'cuda'/'rocm' (Triton), 'cpu' (numba) and 'metal' backends only, "
                                       f"not {backend!r}")
    for b in k.inputs:
        if b.dtype not in DTYPES:
            raise RoundOnceError("TS1091", f"kernel {k.name}: input {b.name} is {b.dtype}; round once "
                                           f"math takes float32, float16 or bfloat16 values")
    for o in k.outputs:
        if o.dtype is not None and o.dtype not in DTYPES:
            raise RoundOnceError("TS1091", f"kernel {k.name}: output {o.name} is {o.dtype}; round "
                                           f"once math writes float32, float16 or bfloat16")
        for n in ir.walk(o.expr):
            if isinstance(n, ir.Unary) and n.op not in FUNCTIONS and n.op not in NATIVE_EXACT:
                raise RoundOnceError("TS1092", f"kernel {k.name}: {n.op} has no round once form "
                                               f"(covered: {', '.join(FUNCTIONS)}); compile without "
                                               f"math='round_once' or remove it")


def used(k) -> list:
    """Round once functions kernel k uses."""
    from . import ir
    out = set()
    for o in k.outputs:
        for n in ir.walk(o.expr):
            if isinstance(n, ir.Unary) and n.op in FUNCTIONS:
                out.add(n.op)
    return sorted(out)
