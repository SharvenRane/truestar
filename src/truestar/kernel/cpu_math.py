"""Truestar's own float64 exp, expm1, log, tanh, erf, sin and cos for the generated CPU kernels.

The generated numba kernels used to call ``math.exp``, ``math.erf`` and the like, which numba lowers
to the platform's C library (glibc, the Windows CRT, Apple's libm) or, with Intel's SVML present, to
vector routines. Those return other bits on other systems: the Windows CRT's erf(-5.855) is -1.0
where glibc's is -0.9999999999999999, glibc 2.41 replaced several float functions with other
algorithms, and so on. The CPU goldens then changed with the machine, against Truestar's promise
that the CPU executor gives the same bits everywhere.

Every function here is written for Truestar and uses only operations IEEE 754 defines as correctly
rounded (+ - * /, fused multiply add, square root), exact operations (comparisons, selection,
negation, bit manipulation of the representation, integer arithmetic) and constants derived at
import with exact rational or decimal arithmetic (the decimal module is correctly rounded and
Python's float() of a Decimal or a Fraction is too, on every platform), except the two fitted
polynomials of log and cos, which are exact double literals written by tools/fit_cpu_math.py. No C library function is
called on a kernel's values, so the bits are the same on every x86_64 and arm64 system numba
supports. The kernels compile with fastmath off, so LLVM never reassociates or contracts these
operations; the fused multiply adds are explicit (llvm.fma, correctly rounded in hardware or in
software).

Error bounds (float64 results, in units in the last place of the exact value; tests/test_cpu_math.py
measures them against mpmath at 120 bits on random and edge inputs, docs/SEMANTICS.md SEM-ELEM-9):

========  ==================================================================  =========
function  method                                                              bound
========  ==================================================================  =========
exp       x = k ln2/128 + r, 2^(k/128) from a double double table, exp(r) by   0.51 ulp
          its series to r^7; the sums in double double (cpu_vexp's algorithm)
expm1     |x| < 0.34: x + x^2 Q(x), Q the series to x^16 / 16!; else the      1 ulp
          double double exp of x minus 1 by an exact two sum
log       x = 2^k m, m in [sqrt(1/2), sqrt(2)], log(m) = 2 v + v^3 A(v^2),     0.6 ulp
          v = (m - 1) / (m + 1) as a double double, A Truestar's own minimax
          fit (tools/fit_cpu_math.py); k ln2 in two parts, one final rounding
tanh      t / (t + 2) with t = expm1(2|x|), the sign of x; x for |x| < 2^-27,   2 ulp
          +-1 for |x| >= 20 (both cuts derived where tanh rounds there)
erf       |x| < 0.5: 2/sqrt(pi) x (1 + x^2 P(x^2)), the series to x^27;       2 ulp
          0.5 <= |x| < 6: 1 - erfc(|x|) with erfc(t) = exp(-t^2) g(t),
          g(t) = exp(t^2) erfc(t) from its Taylor series on 22 intervals of
          width 1/4 (coefficients from the equation g' = 2 t g - 2/sqrt(pi),
          at 80 digits); +-1 beyond
sin, cos  x = k pi/2 + r with r in double double: pi/2 in four parts for       1 ulp
          |x| < 1.6e6, else the bits of 2/pi (1280 of them) times the
          significand in integer arithmetic; sin by its series to r^21, cos as
          (1 - r^2/2 as an exact pair) + r^4 B(r^2), B Truestar's own minimax
          fit (tools/fit_cpu_math.py)
========  ==================================================================  =========

Special values follow C99 Annex F: a NaN operand comes back quieted with its payload (x + x), a NaN
made from a number (sin and cos of an infinity, log of a negative number) is the x86 default NaN
0xFFF8000000000000, exp(-inf) is
+0, expm1(-inf) is -1, tanh and erf of +-inf are +-1, signed zeros are kept where the function is
odd. The default NaN is set from its bits, so it is the same on arm64. The float32 forms (a float32 argument, as numba gives math.exp of a float32 its expf) are the
float64 function of the widened argument rounded once to float32: within 0.5 + 2^-28 ulp of float32.

The public names (exp, expm1, log, tanh, erf, sin, cos) are typed entry points for the generated
kernels: a float32 argument gives a float32, any other number a float64, as numba's math.* did, so
no float32 value of a kernel is widened by the change. Called from Python they run the compiled
float64 function. The key of every CPU kernel carries a hash of this file
(cpu_backend.MATH_VERSION), so a change here never reuses a kernel compiled before it.
"""

from __future__ import annotations

import math
from decimal import Context, Decimal, localcontext
from fractions import Fraction

import numba
import numpy as np
from numba import types as _nt
from numba.extending import intrinsic, overload

# ============================================================================ bit level primitives


@intrinsic
def _fma(typingctx, a, b, c):
    """a * b + c rounded once (llvm.fma.f64)."""
    sig = _nt.float64(_nt.float64, _nt.float64, _nt.float64)

    def codegen(context, builder, signature, args):
        return builder.fma(*args)
    return sig, codegen


@intrinsic
def _bits(typingctx, x):
    """The IEEE bits of a float64 as an int64."""
    sig = _nt.int64(_nt.float64)

    def codegen(context, builder, signature, args):
        from llvmlite import ir as _ir
        return builder.bitcast(args[0], _ir.IntType(64))
    return sig, codegen


@intrinsic
def _from_bits(typingctx, b):
    """The float64 whose IEEE bits are the int64 b."""
    sig = _nt.float64(_nt.int64)

    def codegen(context, builder, signature, args):
        from llvmlite import ir as _ir
        return builder.bitcast(args[0], _ir.DoubleType())
    return sig, codegen


_EXP_FIELD = 0x7FF0000000000000
_FRACTION = 0x000FFFFFFFFFFFFF
_INF = math.inf
# the NaN a function makes from a number (log of a negative number, sin and cos of an infinity): the
# x86 default NaN 0xFFF8000000000000, set from its bits (inf - inf gives 0x7FF8... on arm64, and LLVM
# folds a constant inf - inf to 0x7FF8... too)
_DEFAULT_NAN_BITS = -2251799813685248

# ============================================================================ constants
# Every constant is derived here from exact arithmetic, or fitted by tools/fit_cpu_math.py (LOG_FIT,
# COS_FIT); no table is copied from elsewhere.


def _pi_scaled(bits: int) -> int:
    """floor(pi * 2^bits) - (0 or 1): 16 atan(1/5) - 4 atan(1/239) in integer arithmetic with 64
    guard bits (each truncated term is off by less than one unit of 2^-(bits + 64))."""
    one = 1 << (bits + 64)

    def atan_inv(n: int) -> int:
        s, p, k, sign = 0, one // n, 0, 1
        while p:
            s += sign * (p // (2 * k + 1))
            p //= n * n
            k += 1
            sign = -sign
        return s
    return (16 * atan_inv(5) - 4 * atan_inv(239)) >> 64


def _round_bits(q: Fraction, bits: int, down: bool = False) -> float:
    """q > 0 rounded (down: truncated) to a double with at most `bits` significant bits."""
    m, e = math.frexp(float(q))
    scale = Fraction(2) ** (bits - e)
    return float(Fraction(math.floor(q * scale) if down else round(q * scale)) / scale)


def _split(q: Fraction, parts: int, bits: int):
    """q as `parts` doubles of `bits` significant bits each (the last one rounded to 53)."""
    out = []
    for i in range(parts):
        if q == 0:
            out.append(0.0)
            continue
        neg = q < 0
        a = abs(q)
        v = _round_bits(a, 53 if i == parts - 1 else bits, down=i < parts - 1)
        v = -v if neg else v
        out.append(v)
        q = q - Fraction(v)
    return out


_PI_BITS = 1400
_PI_INT = _pi_scaled(_PI_BITS)
PI = Fraction(_PI_INT, 1 << _PI_BITS)          # within 2^-1399 of pi
_CTX = Context(prec=80)


def _dec(q: Fraction) -> Decimal:
    return _CTX.divide(Decimal(q.numerator), Decimal(q.denominator))


# ---- exp: the double double table of 2^(j/128) and ln2/128 in two parts (cpu_vexp's derivation)
def _exp_tables():
    ln2 = Fraction(_CTX.ln(Decimal(2)))
    step = ln2 / 128
    l1 = _round_bits(step, 35, down=True)   # truncated: x - k * l1 is exact
    l2 = float(step - Fraction(l1))
    th = np.empty(128)
    tl = np.empty(128)
    for j in range(128):
        t = Fraction(_CTX.exp(_CTX.multiply(_CTX.divide(Decimal(j), Decimal(128)), _CTX.ln(Decimal(2)))))
        th[j] = float(t)
        tl[j] = float(t - Fraction(th[j]))
    return float(128 / ln2), l1, l2, th, tl, ln2


INV_STEP, STEP1, STEP2, T_HI, T_LO, _LN2 = _exp_tables()
SHIFT = 1.5 * 2.0 ** 52   # fma(x, c, SHIFT) - SHIFT rounds x * c to an integer for |x * c| < 2^51
LO, HI = -707.0, 708.0     # range of the table path: results normal (>= 2^-1021) and finite
EXP_OVER = 709.8           # above: +inf (exp(709.79) > the largest double)
EXP_UNDER = -746.0         # below: +0 (exp(-745.2) < half the smallest subnormal)

# ---- log: ln2 in a 42 bit head (k * LN2_HI exact for |k| < 2^11) and a tail
LN2_HI, LN2_LO = _split(_LN2, 2, 42)
SQRT_HALF_2 = float(Fraction(_CTX.sqrt(Decimal(2))))   # sqrt(2)
# The log kernel (log64 below has the derivation): with v = (m - 1) / (m + 1),
# log m = 2 v + v^3 A(v^2), A(w) = sum_{n >= 0} 2 w^n / (2n + 3); LOG_FIT is Truestar's own minimax
# fit of A on w in [0, 0.0295] (relative error), lowest degree first, made by tools/fit_cpu_math.py
# (rerun it to regenerate; tests/test_cpu_math.py checks that it still gives these values).
LOG_FIT = (float.fromhex('0x1.5555555555555p-1'), float.fromhex('0x1.9999999999a3bp-2'),
           float.fromhex('0x1.24924924765d6p-2'), float.fromhex('0x1.c71c72021aaebp-3'),
           float.fromhex('0x1.745cf8b501421p-3'), float.fromhex('0x1.3b1c4607ba8e6p-3'),
           float.fromhex('0x1.0fbcdc65e45b0p-3'), float.fromhex('0x1.0c1575e8528a8p-3'))
SUBNORMAL_LIFT = 2.0 ** 64   # a subnormal times this is normal (any power of two >= 2^52 works)

# ---- tanh: the cuts where tanh rounds to x or to +-1. tanh x = x (1 - x^2/3 + ...) rounds to x
# once x^2/3 < 2^-54 (half an ulp, relative, at worst): |x| < 2^-27 is the power of two below
# sqrt(3) 2^-27. 1 - tanh x = 2 / (exp(2x) + 1) < 2 exp(-2x) is below 2^-54 (half the ulp below 1)
# for x > 55 ln2 / 2 = 19.06: from 20 on, tanh rounds to 1.
TANH_TINY = 2.0 ** -27
TANH_ONE = 20.0

# ---- expm1 on |x| < 0.34: x + x^2 (1/2! + x/3! + ... + x^14/16!)
EXPM1_SMALL = 0.34
EXPM1_Q = tuple(float(Fraction(1, math.factorial(n))) for n in range(2, 17))

# ---- erf
_SQRTPI = _CTX.sqrt(_dec(PI))
_K = Fraction(_CTX.divide(Decimal(2), _SQRTPI))               # 2 / sqrt(pi)
ERF_KH = float(_K)
ERF_KL = float(_K - Fraction(ERF_KH))
# erf(x) = K x (1 + z P(z)), z = x^2, P(z) = sum_{n >= 1} (-1)^n z^(n-1) / (n! (2n + 1)), to n = 13
ERF_P = tuple(float(Fraction((-1) ** n, math.factorial(n) * (2 * n + 1))) for n in range(1, 14))
ERF_SMALL = 0.5
ERF_ONE = 6.0              # erfc(6) = 2.2e-17 < 2^-54: erf rounds to 1 from here on
ERFC_W = 0.25              # interval width of the g table
ERFC_NI = 22               # intervals [0.5 + i/4, 0.75 + i/4), i < 22: up to 6
ERFC_TERMS = 24


def _erfc_dec(c: Decimal) -> Decimal:
    """erfc(c) for 0 < c <= 6.5 at 80 digits: 1 - (2/sqrt(pi)) sum (-1)^n c^(2n+1) / (n! (2n+1))."""
    ctx = Context(prec=100)
    c2 = ctx.multiply(c, c)
    term = c                    # (-1)^n c^(2n+1) / n!
    s = Decimal(0)
    n = 0
    while True:
        add = ctx.divide(term, Decimal(2 * n + 1))
        s = ctx.add(s, add)
        if n > 10 and abs(add) < Decimal(10) ** -95:
            break
        n += 1
        term = ctx.divide(ctx.multiply(-term, c2), Decimal(n))
    k = ctx.divide(Decimal(2), ctx.sqrt(ctx.divide(Decimal(PI.numerator), Decimal(PI.denominator))))
    return ctx.subtract(Decimal(1), ctx.multiply(k, s))


def _erfc_table():
    """Taylor coefficients of g(t) = exp(t^2) erfc(t) about the centre of each interval:
    a_0 = g(c), a_1 = 2 c a_0 - K, a_(n+1) = (2 c a_n + 2 a_(n-1)) / (n + 1) (from g' = 2 t g - K),
    at 100 digits, rounded once to double. The terms past ERFC_TERMS are below 2^-60 of a_0 on the
    interval (checked here)."""
    ctx = Context(prec=100)
    k = Decimal(_K.numerator) / Decimal(_K.denominator)
    tab = np.zeros((ERFC_NI, ERFC_TERMS))
    h = Decimal(ERFC_W) / 2
    for i in range(ERFC_NI):
        c = Decimal(ERFC_W) * i + Decimal("0.5") + h
        a = [ctx.multiply(_erfc_dec(c), ctx.exp(ctx.multiply(c, c)))]
        a.append(ctx.subtract(ctx.multiply(2 * c, a[0]), k))
        for n in range(1, ERFC_TERMS + 4):
            a.append(ctx.divide(ctx.add(ctx.multiply(2 * c, a[n]), 2 * a[n - 1]), Decimal(n + 1)))
        tail = sum(abs(a[n]) * h ** n for n in range(ERFC_TERMS, ERFC_TERMS + 4))
        assert tail < abs(a[0]) * Decimal(2) ** -60, (i, tail)
        for n in range(ERFC_TERMS):
            tab[i, n] = float(a[n])
    return tab


with localcontext(Context(prec=100)):   # every Decimal operator below at 100 digits
    ERFC_G = _erfc_table()

# ---- sin, cos
_PIO2 = PI / 2
# pi/2 = P1 + P2 + P3 + P4 (+ < 2^-150): three 33 bit parts (k * Pi exact for k < 2^20), then 53 bits
PIO2_1, PIO2_2, PIO2_3, PIO2_4 = _split(_PIO2, 4, 33)
PIO2_H = float(_PIO2)
PIO2_L = float(_PIO2 - Fraction(PIO2_H))
TWO_OVER_PI = float(1 / _PIO2)
CW_MAX = 1.6e6              # Cody and Waite reduction below (k < 2^20), the integer one above
SIN_S = tuple(float(Fraction((-1) ** n, math.factorial(2 * n + 1))) for n in range(1, 11))   # r^3 .. r^21
# sin x = x (1 - x^2/6 + ...) rounds to x once x^2/6 < 2^-54: |x| < 2^-26, the power of two below
# sqrt(6) 2^-27
SIN_TINY = 2.0 ** -26
# The cos kernel (_cos_k below has the derivation): cos r = 1 - r^2/2 + r^4 B(r^2),
# B(w) = sum_{n >= 0} (-1)^n w^n / (2n + 4)!; COS_FIT is Truestar's own minimax fit of B on w in
# [0, 0.617] (relative error), lowest degree first, made by tools/fit_cpu_math.py.
COS_FIT = (float.fromhex('0x1.5555555555555p-5'), float.fromhex('-0x1.6c16c16c16c16p-10'),
           float.fromhex('0x1.a01a01a019d05p-16'), float.fromhex('-0x1.27e4fb77124aap-22'),
           float.fromhex('0x1.1eed8deab8535p-29'), float.fromhex('-0x1.9394b8c3cf7c7p-37'),
           float.fromhex('0x1.ab77a54cf7026p-45'))

# the fraction bits of 2/pi: word j holds bits 32j+1 .. 32j+32 after the binary point, most
# significant first (2/pi = 0.101000101111...b). 1024 + 256 bits cover every double's window.
_TOP = (1 << (2 * _PI_BITS + 1)) // _PI_INT          # 2/pi * 2^_PI_BITS, low bits off by a few units
TWO_OVER_PI_WORDS = np.array([(_TOP >> (_PI_BITS - 32 * (j + 1))) & 0xFFFFFFFF for j in range(40)],
                             dtype=np.int64)
assert _PI_BITS - 64 > 32 * 40
PH_WORDS = 8               # 256 bits of 2/pi per reduction


# ============================================================================ exp


@numba.njit(inline="always")
def exp_core(xs, th_t, tl_t):
    """exp(xs) = (h + lo) 2^n for xs in [-746, 710]: h in [0.99, 2.01] is the rounded sum, |lo| at
    most half its ulp, h + lo within 2^-67 of exp(xs) / 2^n. Branch free (vectorizes)."""
    kd = _fma(xs, INV_STEP, SHIFT) - SHIFT
    k = np.int64(kd)
    j = k & 127
    n = k >> 7
    a = _fma(-kd, STEP1, xs)            # exact
    r = _fma(-kd, STEP2, a)             # r + rl = a - kd * STEP2 within 2^-78
    rl = _fma(-kd, STEP2, a - r)
    r2 = r * r
    inner = _fma(r2 * r2, _fma(r, 1.0 / 5040.0, 1.0 / 720.0),
                 _fma(r2, _fma(r, 1.0 / 120.0, 1.0 / 24.0), _fma(r, 1.0 / 6.0, 0.5)))
    s = r2 * inner                      # exp(r) - 1 - r
    th = th_t[j]
    tl = tl_t[j]
    b = _fma(th, rl, tl) * (1.0 + r)    # (tl + th * rl) * (1 + r)
    m = th * r
    me = _fma(th, r, -m)                # th * r = m + me exactly
    w = _fma(th, s, me + b)
    h0 = th + m
    e0 = (th - h0) + m                  # Fast2Sum: th >= 1 > |m|
    t = e0 + w
    h = h0 + t
    lo = (h0 - h) + t                   # Fast2Sum: |h0| > 0.99 > |t|
    return h, lo, n


@numba.njit(inline="always")
def pow2(n):
    """2^n as a double for -1022 <= n <= 1023 (exact)."""
    return _from_bits((n + 1023) << 52)


@numba.njit(inline="always")
def exp_lane(xs, th_t, tl_t):
    """exp(xs) for xs in [LO, HI] (results normal and finite): h 2^n."""
    h, lo, n = exp_core(xs, th_t, tl_t)
    return h * pow2(n)


@numba.njit(cache=True)
def _exp_edge(x):
    """exp(x) outside [LO, HI]: NaN, infinities, overflow and the subnormal range."""
    if x != x:
        return x + x
    if x > EXP_OVER:
        return _INF
    if x < EXP_UNDER:
        return 0.0
    h, lo, n = exp_core(x, T_HI, T_LO)
    if n > 0:
        return (h * pow2(n - 1)) * 2.0          # overflows to +inf when h 2^n does
    return (h * pow2(n + 600)) * pow2(-600)     # one rounding into the subnormal range


@numba.njit(inline="always")
def exp64(x):
    """Truestar's float64 exp (module docstring)."""
    if x >= LO and x <= HI:
        return exp_lane(x, T_HI, T_LO)
    return _exp_edge(x)


# ============================================================================ expm1


@numba.njit(cache=True)
def _expm1_big(x):
    """expm1(x) for |x| >= EXPM1_SMALL (and NaN, infinities)."""
    if x != x:
        return x + x
    if x < -40.0:
        return -1.0 + exp64(x)       # -1 exactly unless exp(x) reaches half an ulp of 1
    if x > 709.0:
        return exp64(x) - 1.0
    h, lo, n = exp_core(x, T_HI, T_LO)
    p = pow2(n)
    u = h * p                         # exact scalings (n in [-58, 1023])
    v = lo * p
    s = u - 1.0                       # two sum of u and -1
    bb = s - u
    e = (u - (s - bb)) + (-1.0 - bb)
    return s + (e + v)


@numba.njit(inline="always")
def expm1_64(x):
    """Truestar's float64 expm1 (module docstring)."""
    ax = abs(x)
    if ax < EXPM1_SMALL:
        if ax < 2.0 ** -54:
            return x                  # x + x^2/2 rounds to x; keeps -0
        q = EXPM1_Q[14]
        for i in range(13, -1, -1):
            q = _fma(q, x, EXPM1_Q[i])
        x2 = x * x
        x2e = _fma(x, x, -x2)
        return x + _fma(x2, q, x2e * 0.5)
    return _expm1_big(x)


# ============================================================================ log


@numba.njit(inline="always")
def _two_sum(a, b):
    """a + b = s + t exactly, s the rounded sum (Knuth's six operation sum, any order of size)."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@numba.njit(inline="always")
def _log_fit(w):
    """LOG_FIT at w by Estrin's scheme: pairs, then pairs of pairs (shorter dependency chain than
    Horner's; every step a single rounding fma)."""
    c = LOG_FIT
    w2 = w * w
    lo = _fma(_fma(c[3], w, c[2]), w2, _fma(c[1], w, c[0]))
    hi = _fma(_fma(c[7], w, c[6]), w2, _fma(c[5], w, c[4]))
    return _fma(hi, w2 * w2, lo)


@numba.njit(cache=True)
def log64(x):
    """Truestar's float64 log for every x: -inf at +-0, NaN below 0 (the default NaN of
    0 * inf on x86), +inf at +inf, a NaN operand quieted.

    Derivation. Write x = 2^e m with m in [sqrt(1/2), sqrt(2)] (from the exponent field; m above
    sqrt 2 is halved and e raised), so log x = e ln2 + log m. Put u = m - 1 (exact, Sterbenz) and
    v = u / (2 + u), so that m = (1 + v) / (1 - v) and |v| <= 3 - 2 sqrt 2 < 0.1716. Then

        log m = log(1 + v) - log(1 - v) = 2 v + v^3 A(v^2),  A(w) = 2/3 + 2w/5 + 2w^2/7 + ...

    v is carried as a double double vh + vl: the divisor 2 + u is the exact pair dh + dl (Fast2Sum,
    2 >= |u|), vh = u / dh rounded, and the remainder u - vh dh is exact as one fma, so
    vl = (u - vh dh - vh dl) / dh leaves vh + vl within 2^-100 of v relative. 2 vh and 2 vl are
    exact. A comes from LOG_FIT, Truestar's own minimax fit (tools/fit_cpu_math.py), at w = vh^2:
    the tail v^3 A is below 1/100 of the result, so its rounding and fit errors stay under 0.01 ulp.
    The result is assembled as a sum of a head and small terms:

        head  = e LN2_HI + 2 vh               (a two sum: the exact pair big + err)
        small = err + (e LN2_LO + 2 vl) + vh^3 A(vh^2)

    and rounded once (big + small). e LN2_HI is exact (42 bit head, |e| < 1100); x near 1 has e = 0,
    so nothing cancels. Measured worst error over a dense sweep: docs/SEMANTICS.md SEM-ELEM-9."""
    if x != x:
        return x + x
    if x <= 0.0:
        if x == 0.0:
            return -_INF
        return _from_bits(np.int64(_DEFAULT_NAN_BITS))
    if x == _INF:
        return x
    rep = _bits(x)
    e = (rep >> 52) - 1023
    if e == -1023:                    # subnormal: lift into the normal range first
        rep = _bits(x * SUBNORMAL_LIFT)
        e = (rep >> 52) - 1023 - 64
    m = _from_bits((rep & _FRACTION) | (np.int64(1023) << 52))   # [1, 2)
    if m > SQRT_HALF_2:
        m = m * 0.5
        e += 1
    u = m - 1.0                       # exact
    dh = 2.0 + u
    dl = (2.0 - dh) + u               # 2 + u = dh + dl exactly
    vh = u / dh
    vl = (_fma(-vh, dh, u) - vh * dl) / dh
    w = vh * vh
    curve = (vh * w) * _log_fit(w)    # 2 atanh(v) - 2 v
    ed = np.float64(e)
    big, err = _two_sum(ed * LN2_HI, 2.0 * vh)
    return big + (err + (_fma(ed, LN2_LO, 2.0 * vl) + curve))


# ============================================================================ tanh


@numba.njit(cache=True)
def tanh64(x):
    """Truestar's float64 tanh (module docstring)."""
    if x != x:
        return x + x
    ax = abs(x)
    if ax < TANH_TINY:
        return x                      # tanh(x) = x (1 - x^2/3 ...) rounds to x; keeps -0
    if ax >= TANH_ONE:
        return 1.0 if x > 0 else -1.0
    t = expm1_64(2.0 * ax)
    d = t + 2.0
    de = (2.0 - d) + t                # t + 2 = d + de exactly (Fast2Sum: 2 >= t would need t <= 2;
    if t > 2.0:                       # above, the other order)
        de = (t - d) + 2.0
    y = t / d
    y = y + (_fma(-y, d, t) - y * de) / d   # one correction step: the quotient of t by t + 2
    return y if x > 0 else -y


# ============================================================================ erf


@numba.njit(inline="always")
def erfc_mid(t):
    """erfc(t) for 0.5 <= t < 6, relative error under 2^-50: exp(-t^2) g(t)."""
    i = np.int64((t - 0.5) * 4.0)
    i = min(max(i, 0), ERFC_NI - 1)
    h = t - (0.5 + 0.25 * i + 0.125)   # exact: t and the centre share the binade's grid
    g = ERFC_G[i, ERFC_TERMS - 1]
    for n in range(ERFC_TERMS - 2, -1, -1):
        g = _fma(g, h, ERFC_G[i, n])
    s = t * t
    se = _fma(t, t, -s)               # t^2 = s + se exactly
    e = exp64(-s)
    ge = g * e
    return ge - ge * se               # exp(-s - se) = exp(-s) (1 - se), |se| < 2^-48


@numba.njit(cache=True)
def erf64(x):
    """Truestar's float64 erf (module docstring)."""
    if x != x:
        return x + x
    ax = abs(x)
    if ax < ERF_SMALL:
        if x == 0.0:
            return x
        z = x * x
        p = ERF_P[12]
        for i in range(11, -1, -1):
            p = _fma(p, z, ERF_P[i])
        q = z * p                     # S(z) - 1
        hi = ERF_KH * x
        he = _fma(ERF_KH, x, -hi)     # K_h x = hi + he exactly
        return hi + (he + _fma(ERF_KL, x, hi * q))
    if ax >= ERF_ONE:
        return 1.0 if x > 0 else -1.0
    y = 1.0 - erfc_mid(ax)
    return y if x > 0 else -y


# ============================================================================ sin, cos


@numba.njit(cache=True)
def _reduce_big(ax):
    """ax mod pi/2 for a finite ax >= CW_MAX: (rh, rl, q) with ax = (q + 4j) pi/2 + rh + rl,
    |rh + rl| <= pi/4, from ax * 2/pi in integer arithmetic. ax = m 2^e with m < 2^53; the bits of
    2/pi before the window starting at word w0 add multiples of 4 to ax * 2/pi (e - 32 w0 >= 2),
    the 256 bit window gives the quadrant and at least 223 fraction bits, and the bits after it
    change the fraction by less than 2^-170 (the fraction of a double is never below 2^-63)."""
    b = _bits(ax)
    m = (b & _FRACTION) | (np.int64(1) << 52)
    e = ((b >> 52) & 0x7FF) - 1075
    w0 = (e - 2) // 32 if e >= 2 else 0
    ml = m & 0xFFFFFFFF
    mh = m >> 32
    acc = np.zeros(PH_WORDS + 3, dtype=np.int64)    # limbs of 32 bits, least significant first
    for i in range(PH_WORDS):
        wv = TWO_OVER_PI_WORDS[w0 + PH_WORDS - 1 - i]
        pl = ml * wv                  # < 2^64 as unsigned: split before it can overflow int64
        acc[i] += (pl & 0xFFFFFFFF)
        acc[i + 1] += ((pl >> 32) & 0xFFFFFFFF)
        ph = mh * wv                  # < 2^53
        acc[i + 1] += ph & 0xFFFFFFFF
        acc[i + 2] += ph >> 32
    for i in range(PH_WORDS + 2):
        acc[i + 1] += acc[i] >> 32
        acc[i] &= 0xFFFFFFFF
    S = 32 * (w0 + PH_WORDS) - e      # fraction bits of the product
    # quadrant: bits S and S + 1; the fraction: bits below S
    q = np.int64(0)
    for p in (S + 1, S):
        q = 2 * q + ((acc[p >> 5] >> (p & 31)) & 1)
    neg = ((acc[(S - 1) >> 5] >> ((S - 1) & 31)) & 1) == 1
    if neg:                           # fraction >= 1/2: take 1 - fraction, one quadrant up
        q += 1
        carry = np.int64(1)
        for i in range(PH_WORDS + 3):
            lo_bit = 32 * i
            if lo_bit >= S:
                acc[i] = 0
                continue
            v = (~acc[i]) & 0xFFFFFFFF
            if lo_bit + 32 > S:
                v &= (np.int64(1) << (S - lo_bit)) - 1
            v += carry
            carry = v >> 32
            acc[i] = v & 0xFFFFFFFF
    else:
        for i in range(PH_WORDS + 3):
            lo_bit = 32 * i
            if lo_bit >= S:
                acc[i] = 0
            elif lo_bit + 32 > S:
                acc[i] &= (np.int64(1) << (S - lo_bit)) - 1
    top = -1
    for p in range(S - 1, -1, -1):
        if (acc[p >> 5] >> (p & 31)) & 1:
            top = p
            break
    if top < 0:
        return 0.0, 0.0, q & 3
    fh = np.int64(0)
    for p in range(top, top - 53, -1):
        fh = 2 * fh + (((acc[p >> 5] >> (p & 31)) & 1) if p >= 0 else 0)
    fl = np.int64(0)
    for p in range(top - 53, top - 106, -1):
        fl = 2 * fl + (((acc[p >> 5] >> (p & 31)) & 1) if p >= 0 else 0)
    # fraction = fh 2^(top - 52 - S) + fl 2^(top - 105 - S); scale in two exact steps
    # (top >= S - 64 and S <= 288: both exponents are above -400, exact scalings)
    fhd = np.float64(fh) * pow2(top - 52 - S)
    fld = np.float64(fl) * pow2(top - 105 - S)
    rh = fhd * PIO2_H
    re = _fma(fhd, PIO2_H, -rh)
    rl = re + _fma(fhd, PIO2_L, fld * PIO2_H)
    s = rh + rl
    rl = rl - (s - rh)
    rh = s
    if neg:
        rh, rl = -rh, -rl
    return rh, rl, q & 3


@numba.njit(inline="always")
def _reduce(x):
    """x = k pi/2 + rh + rl (|rh + rl| <= pi/4 + a little), k mod 4. x finite, |x| >= pi/4."""
    ax = abs(x)
    if ax < CW_MAX:
        kd = _fma(ax, TWO_OVER_PI, SHIFT) - SHIFT
        a = _fma(-kd, PIO2_1, ax)     # exact (Sterbenz; k * P1 has 53 bits)
        hi, lo = _two_sum(a, -kd * PIO2_2)          # k * P2 exact
        hi, t = _two_sum(hi, -kd * PIO2_3)          # k * P3 exact
        lo = lo + t - kd * PIO2_4
        rh, rl = _two_sum(hi, lo)
        q = np.int64(kd) & 3
    else:
        rh, rl, q = _reduce_big(ax)
    if x < 0:
        return -rh, -rl, (4 - q) & 3
    return rh, rl, q


@numba.njit(inline="always")
def _sin_k(rh, rl):
    """sin(rh + rl), |rh| <= pi/4 + a little, |rl| <= ulp(rh)."""
    z = rh * rh
    p = SIN_S[9]
    for i in range(8, -1, -1):
        p = _fma(p, z, SIN_S[i])
    return rh + _fma(z * rh, p, rl * (1.0 - 0.5 * z))


@numba.njit(inline="always")
def _cos_fit(w):
    """COS_FIT at w by Estrin's scheme (as _log_fit)."""
    c = COS_FIT
    w2 = w * w
    lo = _fma(_fma(c[3], w, c[2]), w2, _fma(c[1], w, c[0]))
    hi = _fma(c[6], w2, _fma(c[5], w, c[4]))
    return _fma(hi, w2 * w2, lo)


@numba.njit(inline="always")
def _cos_k(rh, rl):
    """cos(rh + rl), |rh| <= pi/4 + a little, |rl| <= ulp(rh).

    Derivation. With r = rh + rl, cos r = 1 - r^2/2 + r^4 B(r^2), B(w) = 1/24 - w/720 + ...
    The square is taken as a double double: rh^2 = sq + sq_lo exactly (one fma), and
    r^2 = sq + (sq_lo + 2 rh rl) up to rl^2 (below 2^-104 of r^2). So

        cos r = (1 - sq/2) - (sq_lo/2 + rh rl) + sq^2 B(sq)   (+ under 2^-100)

    Half of sq is exact, and 1 - sq/2 (between 0.69 and 1) is taken as the exact pair from the two
    sum; the remaining terms are below 0.02 of the result, so they are summed in plain double
    and added to the pair's error before the one final rounding. The exact pair is forced by the
    accuracy goal: 1 - sq/2 rounded alone would already cost up to half an ulp. B comes from
    COS_FIT, Truestar's own minimax fit (tools/fit_cpu_math.py), evaluated at sq by Estrin's scheme;
    sq^2 B is below 0.016, so its errors stay under 0.01 ulp. For |r| < 2^-27, sq/2 < 2^-55 and
    the sum rounds to 1, so the kernel needs no special case for tiny arguments."""
    sq = rh * rh
    sq_lo = _fma(rh, rh, -sq)
    lead, lead_err = _two_sum(1.0, -0.5 * sq)
    bend = _fma(sq * sq, _cos_fit(sq), -_fma(rh, rl, 0.5 * sq_lo))
    return lead + (lead_err + bend)


@numba.njit(cache=True)
def sin64(x):
    """Truestar's float64 sin (module docstring)."""
    if x != x:
        return x + x
    if abs(x) == _INF:
        return _from_bits(np.int64(_DEFAULT_NAN_BITS))
    if abs(x) < 0.7853981633974483:
        if abs(x) < SIN_TINY:
            return x                  # sin(x) = x (1 - x^2/6 ...) rounds to x; keeps -0
        return _sin_k(x, 0.0)
    rh, rl, q = _reduce(x)
    if q == 0:
        return _sin_k(rh, rl)
    if q == 1:
        return _cos_k(rh, rl)
    if q == 2:
        return -_sin_k(rh, rl)
    return -_cos_k(rh, rl)


@numba.njit(cache=True)
def cos64(x):
    """Truestar's float64 cos (module docstring)."""
    if x != x:
        return x + x
    if abs(x) == _INF:
        return _from_bits(np.int64(_DEFAULT_NAN_BITS))
    if abs(x) < 0.7853981633974483:
        return _cos_k(x, 0.0)         # 1.0 for |x| < 2^-27, subnormals and zeros included
    rh, rl, q = _reduce(x)
    if q == 0:
        return _cos_k(rh, rl)
    if q == 1:
        return -_sin_k(rh, rl)
    if q == 2:
        return -_cos_k(rh, rl)
    return _sin_k(rh, rl)


# ============================================================================ typed entry points


def _typed(name, f64):
    """A Python function `name` calling the float64 function, and its numba overload: a float32
    argument gives float32(f64(x)), any other real number f64(float64(x))."""

    def stub(x):
        return f64(float(x))
    stub.__name__ = name
    stub.__qualname__ = name
    stub.__doc__ = f"Truestar's {name} (kernel/cpu_math.py): float32 in, float32 out; else float64."

    @overload(stub)
    def _impl(x):
        if x == _nt.float32:
            return lambda x: np.float32(f64(np.float64(x)))
        if isinstance(x, (_nt.Float, _nt.Integer, _nt.Boolean)):
            return lambda x: f64(np.float64(x))
        raise TypeError(f"internal error: cpu_math.{name} was typed with {x}, not a real number")
    return stub


exp = _typed("exp", exp64)
expm1 = _typed("expm1", expm1_64)
log = _typed("log", log64)
tanh = _typed("tanh", tanh64)
erf = _typed("erf", erf64)
sin = _typed("sin", sin64)
cos = _typed("cos", cos64)

FUNCTIONS = {"exp": exp64, "expm1": expm1_64, "log": log64, "tanh": tanh64, "erf": erf64,
             "sin": sin64, "cos": cos64}
