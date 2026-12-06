"""A vectorized exp for the generated CPU kernels that returns the C library's bits.

``math.exp`` in a numba kernel is a call of the C library (numba lowers it to ``llvm.exp.f64``, or
``llvm.exp.f32`` for a float32 value: glibc's exp and expf), one element at a time, and LLVM cannot
vectorize a loop around a call. ``vexp(a, out, n)`` (float64) and ``vexp32`` (float32) compute
``out[i] = math.exp(a[i])`` in two passes:

1. a branch free loop that LLVM vectorizes computes, per element, an approximation of exp(x) far
   more accurate than the result's precision and keeps its rounding only when it is CERTAIN to be
   what the C library returns (below); every other lane is set to NaN;
2. a scalar loop calls ``math.exp`` on every NaN lane: the lanes that failed the test, and every
   input outside the fast range (NaN, +inf, overflow, results near or below the smallest normal
   number). exp(-inf) is +0 (C99 F.9.3.1), so pass 1 gives it: a masked softmax score calls nothing. On softmax, SiLU and GELU arguments 4 percent of the float64 lanes and 2 percent
   of the float32 lanes fall back.

The certainty test. E bounds the C library's error: ``|G - V| <= E * ulp(V)`` for its result G and
the exact value V. glibc's exp (2.28 and later, every x86_64 variant) states a worst case of 0.511
ulp (0.509 with FMA) in its source comment; E = 0.52 here (LIBM_ULP; the largest error measured on
200000 inputs against 120 bit mpmath values was 0.506). glibc's expf states 0.502; E = 0.51
(LIBM_ULP32). The approximation is H + L with H the rounded result and |L| <= half a gap, within EPS
of V. Let u be the gap from H to the next value above it and d the gap below (d = u, or u / 2 when
H is a power of two). V lies below the midpoint H + u / 2, so ulp(V) <= u. G = H follows when both
neighbours are farther from V than E * ulp(V):

* above: (H + u) - V > E * u holds when L < (1 - E) * u - EPS;
* below, d = u: V - (H - u) > E * u holds when L > -((1 - E) * u - EPS);
* below, H a power of two: either V is above H, L > EPS, and V - (H - u / 2) > E * u needs
  L > (E - 1/2) * u + EPS; or V is below H, L < -EPS, ulp(V) = u / 2, and L > -((1 - E) * u / 2 - EPS).

Any value farther away is excluded the same way (E < 1). exp of a nonzero double is never a
rounding midpoint (it is transcendental) and exp(0) = 1 exactly, so ties do not arise.

The float64 approximation. x = k * ln2 / 128 + r with k the nearest integer to x * 128 / ln2,
|r| <= 0.0027078, |k| < 2^17; exp(x) = 2^(k >> 7) * T[k & 127] * exp(r) with T[j] = 2^(j / 128) a
double double table (Th + Tl, computed at import with the decimal module at 50 digits). ln2 / 128 =
STEP1 + STEP2 + 2^-96: STEP1 is truncated to 35 bits, so k * STEP1 is exact and x - k * STEP1 is exact
(Sterbenz: x and k * STEP1 are within a factor of 2, STEP1 being below ln2 / 128 by 2^-35.3 relative);
r = fl(a - k * STEP2) by FMA and rl = fl(fl(a - r) - k * STEP2) recovers its rounding error to 2^-78.
exp(r) = 1 + r + s with s = r^2 (1/2 + r/6 + ... + r^5/5040) by Estrin (relative error under
5.2 * 2^-53, so 2^-68.7 absolute; truncation r^8 / 8! < 2^-83.5). Then V / 2^n = Th + Th * r + Th * s
+ (Tl + Th * rl)(1 + r) + (terms below 2^-71.9): Th * r is split exactly by FMA, the sums of the
large terms are exact Fast2Sum steps, the two roundings of the small sums are 2^-70 each. The bound
sums to 2^-67.15 absolute on [0.99, 2.01]; EPS = 2^-64 keeps a factor of 8 over it.

The float32 approximation. The same reduction in double, exp(r) = 1 + r + r^2 (1/2 + r/6 + r^2/24),
y = Th (1 + q) scaled by 2^n: relative error under 2^-49 (truncation r^5 / 120 under 2^-49.6, Th
alone 2^-53); EPS = y * 2^-48. f = float32(y), and L = y - f is exact (Sterbenz).

gelu32 (end of the file) applies the same idea to torch's erf GELU of a float32 value rounded to
float32, a function of one float32 input.

The loops run with 512 bit vectors where the CPU has them (_wide_vectors), 8 doubles per
instruction instead of LLVM's default 4 on AVX-512: twice the speed, the same arithmetic per lane.

Evidence: tests/test_cpu_vexp.py compares vexp with math.exp bit for bit on about 1e6 inputs,
vexp32 with expf and gelu32 with the scalar GELU on 1e6 each (12.6e6 float64 inputs and every one
of the 2^32 float32 inputs for vexp32 and gelu32 in the slow tier), and the generated kernels with
and without it.

Gated by cpu_backend.vexp_enabled(): Linux x86_64 with glibc 2.28 or later, the C library whose
bounds are used. Elsewhere the generated kernels keep the scalar ``math.exp``. TRUESTAR_CPU_VEXP=0
turns it off.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from fractions import Fraction

import numba
import numpy as np
from numba import types as _nt
from numba.extending import intrinsic, overload

LIBM_ULP = 0.52          # E: bound on the C library's exp error, in ulp (glibc states 0.511)
EPS = 2.0 ** -64         # bound on |exp(x) / 2^n - (H + L)|, unscaled (error budget 2^-67.1)
LO, HI = -707.0, 708.0   # fast range of x: results normal (>= 2^-1021) and finite (< 2^1023)


def enabled() -> bool:
    """The generated kernels use vexp (cpu_backend.vexp_enabled: Linux x86_64 with glibc 2.28 or
    later, TRUESTAR_CPU_VEXP not 0)."""
    from .cpu_backend import vexp_enabled
    return vexp_enabled()


def _round_bits(q: Fraction, bits: int, down: bool = False) -> float:
    """q rounded (down: truncated) to a double with at most `bits` significant bits (q > 0)."""
    m, e = math.frexp(float(q))
    scale = Fraction(2) ** (bits - e)
    return float(Fraction(math.floor(q * scale) if down else round(q * scale)) / scale)


def _tables():
    getcontext().prec = 50
    ln2 = Fraction(Decimal(2).ln())
    step = ln2 / 128
    l1 = _round_bits(step, 35, down=True)   # truncated: x - k * l1 is exact (module docstring)
    l2 = float(step - Fraction(l1))
    th = np.empty(128)
    tl = np.empty(128)
    for j in range(128):
        t = Fraction((Decimal(j) / Decimal(128) * Decimal(2).ln()).exp())
        th[j] = float(t)
        tl[j] = float(t - Fraction(th[j]))
    inv = float(128 / ln2)
    return inv, l1, l2, th, tl


INV_STEP, STEP1, STEP2, T_HI, T_LO = _tables()
SHIFT = 1.5 * 2.0 ** 52   # fma(x, c, SHIFT) - SHIFT rounds x * c to an integer for |x * c| < 2^51
_C = 1.0 - LIBM_ULP
_D = LIBM_ULP - 0.5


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


@intrinsic
def _wide_vectors(typingctx):
    """Asks LLVM for 512 bit vectors in the calling function (the string attribute
    "prefer-vector-width"="512"; on AVX-512 it vectorizes 8 doubles per instruction instead of the
    default 4) and keeps the function out of line, so the attribute is not lost by inlining into a
    kernel. Lane by lane the arithmetic is the same at any width (no reassociation, explicit FMA),
    so the bits are too. When llvmlite refuses the attribute the function keeps the default width."""
    sig = _nt.void()

    def codegen(context, builder, signature, args):
        attrs = builder.function.attributes
        try:
            set.add(attrs, '"prefer-vector-width"="512"')
            attrs.add("noinline")
        except Exception:   # noqa: BLE001  (an llvmlite without plain set attributes: default width)
            pass
        return context.get_dummy_value()
    return sig, codegen


_EXP_FIELD = 0x7FF0000000000000
_FRACTION = 0x000FFFFFFFFFFFFF


@numba.njit(inline="always")
def _fast_lane(x, th_t, tl_t):
    """exp(x) when the rounding is certain to be the C library's, else NaN (branch free)."""
    # outside [LO, HI] (NaN included) the lane computes exp(0) and is discarded: the float to
    # integer conversion only ever sees an integer below 2^17 in magnitude
    inside = (x >= LO) & (x <= HI)
    xs = x if inside else 0.0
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
    hb = _bits(h)                       # h is in [0.99, 2.01]: normal
    ulp = _from_bits(hb & _EXP_FIELD) * 2.0 ** -52
    lim = _C * ulp - EPS
    pow2 = (hb & _FRACTION) == 0
    # h a power of two: the gap below is ulp / 2; the value either lies above h by more than
    # (E - 1/2) ulp, or below it (lo < -EPS), where ulp(V) is the smaller gap
    low_ok = ((lo > _D * ulp + EPS) | ((lo < -EPS) & (lo > EPS - _C * 0.5 * ulp))) if pow2 else (lo > -lim)
    ok = inside & (lo < lim) & low_ok
    if ok:
        return h * _from_bits((n + 1023) << 52)   # h * 2^n
    # exp(-inf) is +0 in the C library (C99 F.9.3.1): a masked score of softmax takes no fallback
    return 0.0 if x == -math.inf else math.nan


@numba.njit(cache=True, fastmath=False, boundscheck=False)
def vexp(a, out, n):
    """out[i] = math.exp(a[i]) for i < n, the same bits (a, out: contiguous float64)."""
    _wide_vectors()
    th_t, tl_t = T_HI, T_LO
    for i in range(n):
        out[i] = _fast_lane(a[i], th_t, tl_t)
    for i in range(n):
        v = out[i]
        if v != v:
            out[i] = math.exp(a[i])


@numba.njit(cache=True, fastmath=False, boundscheck=False)
def vexp_fast_only(a, out, n):
    """Pass 1 alone (NaN where vexp falls back to math.exp): tests count the fallback lanes."""
    _wide_vectors()
    th_t, tl_t = T_HI, T_LO
    for i in range(n):
        out[i] = _fast_lane(a[i], th_t, tl_t)


# ---------------------------------------------------------------- float32: math.exp of a float32
# numba lowers math.exp of a float32 value to the C library's expf. vexp32 computes exp(x) in
# double (relative error below 2^-49: |r| <= 0.00271, the series to r^4, its truncation r^5 / 120
# under 2^-49.6, and T_HI alone, whose own error is 2^-53), rounds it to float32 and keeps the lane
# under the same certainty test as above with float32 gaps: glibc's expf (2.28 and later) states a
# worst case of 0.502 ulp; E = 0.51 here. tests/test_cpu_vexp.py also checks every float32 input
# (slow tier).

LIBM_ULP32 = 0.51
LO32, HI32 = -87.0, 88.0   # results normal (>= 1.6e-38) and finite (< 1.7e38) in float32
_C32 = 1.0 - LIBM_ULP32
_D32 = LIBM_ULP32 - 0.5


@numba.njit(inline="always")
def _fast_lane32(xf, th_t):
    """expf(x) when the rounding is certain to be the C library's, else NaN (branch free)."""
    x = np.float64(xf)
    inside = (x >= LO32) & (x <= HI32)
    xs = x if inside else 0.0
    kd = _fma(xs, INV_STEP, SHIFT) - SHIFT
    k = np.int64(kd)
    n = k >> 7
    a = _fma(-kd, STEP1, xs)            # exact
    r = _fma(-kd, STEP2, a)
    q = _fma(r * r, _fma(r, _fma(r, 1.0 / 24.0, 1.0 / 6.0), 0.5), r)
    th = th_t[k & 127]
    y = _fma(th, q, th) * _from_bits((n + 1023) << 52)   # times 2^n, exact
    f = np.float32(y)
    fd = np.float64(f)
    d = y - fd                          # exact (Sterbenz)
    fb = _bits(fd)
    u = _from_bits(fb & _EXP_FIELD) * 2.0 ** -23        # float32 gap above f
    eps = y * 2.0 ** -48
    lim = _C32 * u - eps
    pow2 = (fb & 0x000FFFFFE0000000) == 0               # f is a power of two
    low_ok = ((d > _D32 * u + eps) | ((d < -eps) & (d > eps - _C32 * 0.5 * u))) if pow2 else (d > -lim)
    ok = inside & (d < lim) & low_ok
    if ok:
        return f
    # expf(-inf) is +0 (C99 F.9.3.1), as for vexp
    return np.float32(0.0) if x == -math.inf else np.float32(math.nan)


@numba.njit(cache=True, fastmath=False, boundscheck=False)
def vexp32(a, out, n):
    """out[i] = math.exp(a[i]) for i < n, the same bits (a, out: contiguous float32)."""
    _wide_vectors()
    th_t = T_HI
    for i in range(n):
        out[i] = _fast_lane32(a[i], th_t)
    for i in range(n):
        v = out[i]
        if v != v:
            out[i] = math.exp(a[i])


@numba.njit(cache=True, fastmath=False, boundscheck=False)
def vexp32_fast_only(a, out, n):
    """Pass 1 alone of vexp32 (NaN where it falls back)."""
    _wide_vectors()
    th_t = T_HI
    for i in range(n):
        out[i] = _fast_lane32(a[i], th_t)


# ---------------------------------------------------------------- typed stores of the generated code
# The generated kernel stores an exp argument into a buffer of the type cpu_backend inferred for it
# (vexp for float64, vexp32 for float32). as64 / as32 accept only a value of that type: a wrong
# inference is a typing error when numba compiles the kernel, never a silent conversion.

def as64(x):
    """x, which must be a float64 in compiled code (a typing error otherwise)."""
    return x


def as32(x):
    """x, which must be a float32 in compiled code (a typing error otherwise)."""
    return x


@overload(as64, inline="always")
def _as64_impl(x):
    if x == _nt.float64:
        return lambda x: x
    raise TypeError(f"cpu_vexp.as64: a float64 exp argument was expected, not {x}")


@overload(as32, inline="always")
def _as32_impl(x):
    if x == _nt.float32:
        return lambda x: x
    raise TypeError(f"cpu_vexp.as32: a float32 exp argument was expected, not {x}")


@intrinsic
def _bits32(typingctx, x):
    """The IEEE bits of a float32 as an int32."""
    sig = _nt.int32(_nt.float32)

    def codegen(context, builder, signature, args):
        from llvmlite import ir as _ir
        return builder.bitcast(args[0], _ir.IntType(32))
    return sig, codegen


@intrinsic
def _bits64(typingctx, x):
    """The IEEE bits of a float64 as an int64."""
    sig = _nt.int64(_nt.float64)

    def codegen(context, builder, signature, args):
        from llvmlite import ir as _ir
        return builder.bitcast(args[0], _ir.IntType(64))
    return sig, codegen


def nan_bits32(v):
    """The int32 bits a flat loop stores for v in a float32 output: float32(v), or the canonical
    quiet NaN 0x7FC00000 for a NaN (cpu_backend.store_flat)."""
    return v


def nan_bits64(v):
    """nan_bits32 for a float64 output: float64(v), or 0x7FF8000000000000 for a NaN."""
    return v


@overload(nan_bits32, inline="always")
def _nan_bits32_impl(v):
    def impl(v):
        f = np.float32(v)                 # the conversion the float store makes
        return np.int32(0x7FC00000) if f != f else _bits32(f)
    return impl


@overload(nan_bits64, inline="always")
def _nan_bits64_impl(v):
    def impl(v):
        f = np.float64(v)
        return np.int64(0x7FF8000000000000) if f != f else _bits64(f)
    return impl


# ---------------------------------------------------------------- the erf GELU of a float32 value
# torch's GELU on float32 lowers to G = (0.5 * X) * (1.0 + math.erf(X * GELU_C)) with X a float32
# value and G (float64, through the C library's erf) rounded to float32 where it is stored. gelu32
# computes float32(G) for a whole row: W = 0.5 x (1 + erf(a)), a = fl(x * GELU_C) as the scalar code
# has it, from erfc(t) = exp(-t^2) P((t - 2) / (t + 2)), t = |a| (P: Truestar's own fit of
# erfc(t) exp(t^2), degree 16, Chebyshev least squares at 400 nodes against 100 bit mpmath values;
# relative error 2^-43.0 on [0, 6.5]; beyond 6.5, erfc(t) < 2^-64 relative to 1 + erf(a) = 2) and
# exp(-t^2) as in vexp32 (2^-49; P is evaluated in fused multiply adds, Estrin's scheme, each step
# one rounding: fewer than the multiply then add form had). W is then within 2^-42 of the true
# value. The scalar G differs from the true value by its two roundings (2^-52) and the C library
# erf's error: for x >= -3, 1 + erf(a) >= 0.0027, so even an erf error of 16 ulp (fdlibm's erf, as
# glibc has it, states under 1) is 2^-40.5 relative. A lane is kept when W is farther than |W| * GELU_TOL = 2^-37 |W|
# from both float32 rounding midpoints next to it: then W, the true value and G round alike
# (_far_from_mid32 asks for 2^16 ulps of W, between 1 and 2 times that distance).
# Every other lane (x < -3, |x| < 2^-100, x > 2^100, NaN, the window) computes G itself.
# tests/test_cpu_vexp.py checks gelu32 against the scalar expression on every float32 input
# (slow tier) and on 1e6 of them.

GELU_C = 0.7071067811865475
GELU_TOL = 2.0 ** -37
_ERFCX = (0.25539567631049814, -0.4271858474139596, 0.24165819424474408, -0.07897858101399331,
          0.0037328922994298483, 0.006997461602183676, -0.0008471414678339169, -0.0009819737128868653,
          4.354228289630451e-05, 0.0001743263947909328, 2.7562164323603574e-05, -2.7406359306907488e-05,
          -1.3913839487833914e-05, 1.0188168032647757e-06, 3.301401964854668e-06, 1.2998635577609821e-06,
          1.8478064475562438e-07)
(_P0, _P1, _P2, _P3, _P4, _P5, _P6, _P7, _P8, _P9, _P10, _P11, _P12, _P13, _P14, _P15, _P16) = _ERFCX


@numba.njit(inline="always")
def _exp_neg(v, th_t):
    """exp(v) for v in [-42.25, 0], relative error under 2^-49 (vexp32's double part)."""
    kd = _fma(v, INV_STEP, SHIFT) - SHIFT
    k = np.int64(kd)
    a = _fma(-kd, STEP1, v)
    r = _fma(-kd, STEP2, a)
    q = _fma(r * r, _fma(r, _fma(r, 1.0 / 24.0, 1.0 / 6.0), 0.5), r)
    th = th_t[k & 127]
    return _fma(th, q, th) * _from_bits(((k >> 7) + 1023) << 52)


@numba.njit(inline="always", error_model="numpy")
def _gelu_lane(xf, th_t):
    """float32 of (0.5 x)(1 + erf(x GELU_C)) when certain, else NaN (branch free)."""
    x = np.float64(xf)
    ax = abs(x)
    inside = (x >= -3.0) & (x <= 2.0 ** 100) & (ax >= 2.0 ** -100)
    xs = x if inside else 1.0
    a = xs * GELU_C
    t = min(abs(a), 6.5)
    z = (t - 2.0) / (t + 2.0)            # t + 2 >= 2 (error_model numpy: no zero check)
    z2 = z * z
    z4 = z2 * z2
    z8 = z4 * z4
    # every step of P one fused multiply add (z2 p + q and the like as two roundings measured 8 to
    # 10 percent slower on 64 rows of 1024 on 2 threads)
    p0 = _fma(z2, _fma(z, _P3, _P2), _fma(z, _P1, _P0))
    p1 = _fma(z2, _fma(z, _P7, _P6), _fma(z, _P5, _P4))
    p2 = _fma(z2, _fma(z, _P11, _P10), _fma(z, _P9, _P8))
    p3 = _fma(z2, _fma(z, _P15, _P14), _fma(z, _P13, _P12))
    p = _fma(z8, _fma(z8, _P16, _fma(z4, p3, p2)), _fma(z4, p1, p0))
    ec = _exp_neg(-(t * t), th_t) * p      # erfc(t)
    s = (2.0 - ec) if a >= 0.0 else ec     # 1 + erf(a)
    w = (0.5 * xs) * s
    f = np.float32(w)
    ok = inside & _far_from_mid32(w)
    return f if ok else np.float32(math.nan)


@numba.njit(inline="always")
def _far_from_mid32(w):
    """Whether the float64 w (a normal float32 magnitude, 2^-126 <= |w| < 2^128) is farther than
    2^16 of its own ulps from every float32 rounding midpoint: more than 2^(e - 36) for |w| in
    [2^e, 2^(e + 1)), so more than GELU_TOL |w|. The 29 low fraction bits m of w are its offset
    above the float32 value below it (in ulps of w), the midpoint of that gap is m = 2^28, and every
    other midpoint is farther (one below 2^e, in the binade below, is 2^27 ulps under it). Integer
    operations on the bits: the gaps, the power of two case and the side of the float64 form above
    took about 30 percent of gelu32's time."""
    off = (_bits(w) & 0x1FFFFFFF) - 0x10000000
    return abs(off) > 0x10000


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def gelu32(a, out, n):
    """out[i] = float32((0.5 * a[i]) * (1.0 + math.erf(a[i] * GELU_C))) for a float32 row, the same
    bits (a, out: contiguous float32). Returns the number of elements pass 2 computed with the
    scalar expression: pass 1 counts the lanes it left (NaN), and a row with none skips pass 2,
    which would have read the whole row back to change nothing."""
    _wide_vectors()
    th_t = T_HI
    nb = 0      # a count (not a flag with an early exit), so the loop stays vectorized
    for i in range(n):
        v = _gelu_lane(a[i], th_t)
        out[i] = v
        nb += v != v
    if nb == 0:
        return 0
    for i in range(n):
        v = out[i]
        if v != v:
            x = a[i]
            out[i] = np.float32((0.5 * x) * (1.0 + math.erf(x * GELU_C)))
    return nb


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def gelu32_fast_only(a, out, n):
    """Pass 1 alone of gelu32 (NaN where it falls back)."""
    _wide_vectors()
    th_t = T_HI
    for i in range(n):
        out[i] = _gelu_lane(a[i], th_t)
