"""A vectorized exp for the generated CPU kernels that returns the bits of kernel/cpu_math.exp.

The generated kernels compute exp with Truestar's own function (kernel/cpu_math.py, no C library
call: the same bits on every system). Its scalar form is a function call per element with branches
for the edges of the range, which keeps LLVM from vectorizing the loop around it. ``vexp(a, out, n)``
(float64) and ``vexp32`` (float32) compute ``out[i] = cpu_math.exp(a[i])`` in two passes:

1. a branch free loop that LLVM vectorizes computes every lane whose result it can give with the
   scalar function's bits; every other lane is set to NaN;
2. a scalar loop calls cpu_math.exp on every NaN lane: NaN inputs, +inf, and the inputs outside the
   fast range (overflow, results near or below the smallest normal number). exp(-inf) is +0
   (C99 F.9.3.1), so pass 1 gives it: a masked softmax score calls nothing.

float64. On [LO, HI] cpu_math.exp is exactly cpu_math.exp_lane, branch free: pass 1 runs that same
function, so every lane in range is the scalar function's value by construction (the same IEEE
operations in the same order, explicit fused multiply adds, no reassociation at any vector width).
The algorithm (x = k ln2/128 + r, the double double table 2^(j/128), the series of exp(r), sums in
double double) and its error analysis are in cpu_math: within 2^-67 of exp(x) / 2^n before the final
rounding, so 0.51 ulp.

float32. numba gives math.exp of a float32 the float32 type, and so does cpu_math.exp: the float64
exp of the widened argument rounded once to float32. vexp32's pass 1 is cheaper than that: x = n ln2
+ r in double and exp(r) by a polynomial of degree 12 without a table (_exp_nt), y = exp(r) 2^n,
within 2^-50 relative of exp(x) (before 0.5 it used the table 2^(j/128) and a degree 4 series, 2^-49;
the table's gather and the float to integer conversion ran lane by lane on AVX2). The float64
value H the scalar function rounds is within 2^-52 relative of exp(x). A lane keeps float32(y) only
when y is farther than 2^-37 |y| from every float32 rounding midpoint (_far_from_mid32, integer
operations on its bits): then y, exp(x) and H lie between the same two midpoints and round to the
same float32. About 0.02 percent of the lanes in range fall back.

gelu32 (end of the file) applies the same idea to torch's erf GELU of a float32 value rounded to
float32, a function of one float32 input, with cpu_math.erf.

The loops run with 512 bit vectors where the CPU has them (_wide_vectors), 8 doubles per
instruction instead of LLVM's default 4 on AVX-512: twice the speed, the same arithmetic per lane.

Evidence: tests/test_cpu_vexp.py compares vexp with cpu_math.exp bit for bit on about 1e6 inputs,
vexp32 and gelu32 with the scalar expressions on 1e6 each (12.6e6 float64 inputs and every one of
the 2^32 float32 inputs for vexp32 and gelu32 in the slow tier), and the generated kernels with and
without it; tests/test_cpu_math.py checks cpu_math against mpmath.

Gated by cpu_backend.vexp_enabled(): every 64 bit x86 and arm machine. cpu_backend.VEXP = False turns it
off (the generated kernels then call the scalar cpu_math.exp in the loop: the same bits).
"""

from __future__ import annotations

import math

import numba
import numpy as np
from numba import types as _nt
from numba.extending import intrinsic, overload

from .cpu_math import HI, INV_STEP, LO, SHIFT, STEP1, STEP2, T_HI, T_LO, _EXP_FIELD, _bits, _fma, _from_bits, erf64, exp64, exp_lane  # noqa: F401
from .cpu_math import ERF_KH, ERF_KL, ERF_ONE, ERF_P, ERF_SMALL, ERFC_G, ERFC_NI, ERFC_TERMS

EPS = 2.0 ** -64         # bound on |exp(x) / 2^n - (H + L)| of cpu_math.exp_core, unscaled


def enabled() -> bool:
    """The generated kernels use vexp (cpu_backend.vexp_enabled: 64 bit x86 or arm,
    cpu_backend.VEXP on)."""
    from .cpu_backend import vexp_enabled
    return vexp_enabled()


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


@numba.njit(inline="always")
def _fast_lane(x, th_t, tl_t):
    """cpu_math.exp(x) for x in [LO, HI] and x = -inf, else NaN (branch free)."""
    # outside [LO, HI] (NaN included) the lane computes exp(0) and is discarded: the float to
    # integer conversion only ever sees an integer below 2^17 in magnitude
    inside = (x >= LO) & (x <= HI)
    xs = x if inside else 0.0
    v = exp_lane(xs, th_t, tl_t)
    if inside:
        return v
    # exp(-inf) is +0 (C99 F.9.3.1): a masked score of softmax takes no fallback
    return 0.0 if x == -math.inf else math.nan


@numba.njit(cache=True, fastmath=False, boundscheck=False)
def vexp(a, out, n):
    """out[i] = cpu_math.exp(a[i]) for i < n, the same bits (a, out: contiguous float64)."""
    _wide_vectors()
    th_t, tl_t = T_HI, T_LO
    for i in range(n):
        out[i] = _fast_lane(a[i], th_t, tl_t)
    for i in range(n):
        v = out[i]
        if v != v:
            out[i] = exp64(a[i])


@numba.njit(cache=True, fastmath=False, boundscheck=False)
def vexp_fast_only(a, out, n):
    """Pass 1 alone (NaN where vexp falls back to cpu_math.exp): tests count the fallback lanes."""
    _wide_vectors()
    th_t, tl_t = T_HI, T_LO
    for i in range(n):
        out[i] = _fast_lane(a[i], th_t, tl_t)


# ---------------------------------------------------------------- float32: exp of a float32

LO32, HI32 = -87.0, 88.0   # results normal (>= 1.6e-38) and finite (< 1.7e38) in float32


# The double part of pass 1 has no table and no float to integer conversion (_exp_nt): on AVX2,
# which has no packed float64 to int64 conversion, LLVM converted k lane by lane and read the table
# entry 2^(j/128) with a scalar load per lane, and the select of the clamped argument became a
# branch per lane (vexp32 2.6 ns per value on one thread of the AMD EPYC 7R13 of the S7 host). The
# integer n = round(x / ln2) is read from the low bits of fma(x, 1/ln2, SHIFT) (as cpu_math's k is
# the value of fma(x, c, SHIFT) - SHIFT), r = x - n ln2 in two fused multiply adds (LN2_HI has 45
# significant bits, so n LN2_HI is exact for |n| < 2^8), and exp(r), |r| <= 0.3467, is the Taylor
# polynomial of degree 12 (truncation r^13 / 13! < 2^-52.4) in Estrin's scheme, each step one fused
# multiply add. The value is within 2^-50 relative of exp(x) (measured 2^-50.8 against long double
# on 2^20 arguments of [-42.25, 0]), inside the 2^-49 that the tests below the window assume.

def _ln2_parts():
    from fractions import Fraction
    from .cpu_math import _LN2, _round_bits
    hi = _round_bits(_LN2, 45, down=True)
    return float(1 / _LN2), hi, float(_LN2 - Fraction(hi))


INV_LN2, LN2_HI, LN2_LO = _ln2_parts()
(_E0, _E1, _E2, _E3, _E4, _E5, _E6, _E7, _E8, _E9, _E10, _E11, _E12) = [1.0 / math.factorial(k) for k in range(13)]
_M52 = (1 << 52) - 1


@numba.njit(inline="always")
def _exp_nt(v):
    """exp(v) for v in [-708, 709] (a normal result), relative error under
    2^-50: no table, no float to integer conversion, branch free (the comment above)."""
    ks = _fma(v, INV_LN2, SHIFT)
    kd = ks - SHIFT
    kb = _bits(ks)
    r = _fma(-kd, LN2_HI, v)
    r = _fma(-kd, LN2_LO, r)
    r2 = r * r
    r4 = r2 * r2
    r8 = r4 * r4
    a0 = _fma(r, _E1, _E0)
    a1 = _fma(r, _E3, _E2)
    a2 = _fma(r, _E5, _E4)
    a3 = _fma(r, _E7, _E6)
    a4 = _fma(r, _E9, _E8)
    a5 = _fma(r, _E11, _E10)
    b0 = _fma(r2, a1, a0)
    b1 = _fma(r2, a3, a2)
    b2 = _fma(r2, a5, a4)
    p = _fma(r8, _fma(r4, _E12, b2), _fma(r4, b1, b0))
    # 2^n from the low bits of ks: n + 2^51 sits in its 52 fraction bits (n + 1023 > 0 here)
    e = np.uint64((kb & _M52) - (1 << 51) + 1023) << np.uint64(52)
    return p * _from_bits(np.int64(e & np.uint64(0x7FF0000000000000)))


@numba.njit(inline="always")
def _fast_lane32(xf, th_t):
    """cpu_math.exp(xf) of a float32 when the cheap value is certain to round alike, else NaN
    (branch free). ``th_t`` is not read (kept for the callers' signature)."""
    x = np.float64(xf)
    inside = (x >= LO32) & (x <= HI32)
    # outside [LO32, HI32] the lane is discarded; the clamp (not a select) keeps the loop free of
    # branches, and a NaN stays a NaN there
    y = _exp_nt(min(max(x, LO32), HI32))
    ok = inside & _far_from_mid32(y)
    # exp(-inf) is +0 (C99 F.9.3.1), as for vexp
    alt = np.float32(0.0) if x == -math.inf else np.float32(math.nan)
    return np.float32(y) if ok else alt


@numba.njit(cache=True, fastmath=False, boundscheck=False)
def vexp32(a, out, n):
    """out[i] = cpu_math.exp(a[i]) for i < n, the same bits (a, out: contiguous float32)."""
    _wide_vectors()
    th_t = T_HI
    for i in range(n):
        out[i] = _fast_lane32(a[i], th_t)
    for i in range(n):
        v = out[i]
        if v != v:
            out[i] = np.float32(exp64(np.float64(a[i])))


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
    raise TypeError(f"internal error: cpu_vexp.as64: a float64 exp argument was expected, not {x}")


@overload(as32, inline="always")
def _as32_impl(x):
    if x == _nt.float32:
        return lambda x: x
    raise TypeError(f"internal error: cpu_vexp.as32: a float32 exp argument was expected, not {x}")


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
# torch's GELU on float32 lowers to G = (0.5 * X) * (1.0 + erf(X * GELU_C)) with X a float32 value,
# erf Truestar's cpu_math.erf, and G (float64) rounded to float32 where it is stored. gelu32
# computes float32(G) for a whole row: W = 0.5 x (1 + erf(a)), a = fl(x * GELU_C) as the scalar code
# has it, from erfc(t) = exp(-t^2) P((t - 2) / (t + 2)), t = |a| (P: Truestar's own fit of
# erfc(t) exp(t^2), degree 16, Chebyshev least squares at 400 nodes against 100 bit mpmath values;
# relative error 2^-43.0 on [0, 6.5]; beyond 6.5, erfc(t) < 2^-64 relative to 1 + erf(a) = 2) and
# exp(-t^2) as in vexp32 (2^-49; P is evaluated in fused multiply adds, Estrin's scheme, each step
# one rounding: fewer than the multiply then add form had). W is then within 2^-42 of the true
# value. The scalar G differs from the true value by its two roundings (2^-52) and cpu_math.erf's
# error: for x >= -3, 1 + erf(a) >= 0.0027, so even an erf error of 16 ulp (cpu_math.erf states 2)
# is 2^-40.5 relative. A lane is kept when W is farther than |W| * GELU_TOL = 2^-37 |W|
# from both float32 rounding midpoints next to it: then W, the true value and G round alike
# (_far_from_mid32 asks for 2^16 ulps of W, between 1 and 2 times that distance).
# Every other lane (x < -3, |x| < 2^-100, x > 2^100, NaN, the window) computes G itself.
# tests/test_cpu_vexp.py checks gelu32 against the scalar expression on every float32 input
# (slow tier) and on 1e6 of them.
#
# The series form (_gelu_small_lane) takes a block of GELU_BLK elements whose every |x| is at most
# GELU_SMALL = 2 (a linear layer's outputs mostly are): 1 + erf(a) = 1 + a Q(a^2) in one fused
# multiply add, Q Truestar's own fit of erf(a) / a in u = a^2 on [0, 2.001], degree 13, Chebyshev
# least squares at 600 nodes against 120 bit mpmath values weighted for relative error (relative
# error 2^-52.7 with the float64 coefficients), evaluated by Estrin's scheme in fused multiply
# adds: no exp, no table and no division. For a >= 0, 1 + erf(a) >= 1; for a < 0 down to
# -1.4143, 1 + erf(a) >= 0.0455 and |erf(a)| / (1 + erf(a)) <= 21, so Q's relative error (its fit
# and its evaluation, a few float64 roundings of terms under 2.7 in sum) is amplified 21 times at
# most: the largest relative error of W against 110 bit values measured on 75000 inputs of
# [-2, 2] (edges and small magnitudes included) is 2^-46.9. G's error is smaller there than at
# x = -3: an erf error of 1 ulp of erf(a) is at most 21 2^-53 relative to 1 + erf(a), so with the
# two roundings G is within 2^-47.2 of the true value, and |W - G| < 2^-46. The series form keeps
# a lane when W is farther than GELU_TOL_S |W| = 2^-43 |W| from both float32 rounding midpoints
# (_far_from_mid32_s, 2^10 ulps of W): 8 times that bound (an erf error of 8 ulp would still be
# covered), and 64 times fewer lanes left to the scalar pass than the window above. Every other
# lane computes G itself, so a block of either form has the scalar expression's bits.

GELU_C = 0.7071067811865475
GELU_TOL = 2.0 ** -37
GELU_TOL_S = 2.0 ** -43   # the series form's window (_gelu_small_lane)
_ERFCX = (0.25539567631049814, -0.4271858474139596, 0.24165819424474408, -0.07897858101399331,
          0.0037328922994298483, 0.006997461602183676, -0.0008471414678339169, -0.0009819737128868653,
          4.354228289630451e-05, 0.0001743263947909328, 2.7562164323603574e-05, -2.7406359306907488e-05,
          -1.3913839487833914e-05, 1.0188168032647757e-06, 3.301401964854668e-06, 1.2998635577609821e-06,
          1.8478064475562438e-07)
(_P0, _P1, _P2, _P3, _P4, _P5, _P6, _P7, _P8, _P9, _P10, _P11, _P12, _P13, _P14, _P15, _P16) = _ERFCX
GELU_SMALL = 2.0     # |x| bound of the series form
GELU_BLK = 64        # elements per block of the form choice (8 and 16 measured slower: not vectorized)
_ERFQ = (1.1283791670955126, -0.37612638903183193, 0.11283791670937544, -0.026866170642933073,
         0.005223977611029002, -0.000854832645474099, 0.00012055318378103215, -1.492539457371219e-05,
         1.6458974094341004e-06, -1.6338476715707695e-07, 1.4637916240363552e-08, -1.1557849318579655e-09,
         7.272425573122491e-11, -2.6681331064626422e-12)
(_Q0, _Q1, _Q2, _Q3, _Q4, _Q5, _Q6, _Q7, _Q8, _Q9, _Q10, _Q11, _Q12, _Q13) = _ERFQ


@numba.njit(inline="always")
def _exp_neg(v, th_t):
    """exp(v) for v in [-42.25, 0], relative error under 2^-49 (_exp_nt; ``th_t`` is not read)."""
    return _exp_nt(v)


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


@numba.njit(inline="always", error_model="numpy")
def _gelu_small_w(xf):
    """(0.5 x)(1 + erf(a)), a = fl(x GELU_C), by the series form, for |x| <= GELU_SMALL (float64)."""
    x = np.float64(xf)
    a = x * GELU_C
    u = a * a
    u2 = u * u
    u4 = u2 * u2
    u8 = u4 * u4
    r0 = _fma(u2, _fma(u, _Q3, _Q2), _fma(u, _Q1, _Q0))
    r1 = _fma(u2, _fma(u, _Q7, _Q6), _fma(u, _Q5, _Q4))
    r2 = _fma(u2, _fma(u, _Q11, _Q10), _fma(u, _Q9, _Q8))
    r3 = _fma(u, _Q13, _Q12)
    q = _fma(u8, _fma(u4, r3, r2), _fma(u4, r1, r0))
    return (0.5 * x) * _fma(a, q, 1.0)


@numba.njit(inline="always", error_model="numpy")
def _gelu_small_lane(xf):
    """float32 of the GELU when certain, else NaN, for |x| <= GELU_SMALL (branch free)."""
    w = _gelu_small_w(xf)
    ok = (abs(np.float64(xf)) >= 2.0 ** -100) & _far_from_mid32_s(w)
    return np.float32(w) if ok else np.float32(math.nan)


@numba.njit(inline="always", error_model="numpy")
def _gelu_pass1(a, out, n, th_t):
    """Pass 1 of gelu32: each block of GELU_BLK elements in the series form when every |x| of it
    is at most GELU_SMALL (a NaN is not), else in _gelu_lane's. Returns whether a lane is NaN, from
    a scan of out after the loops (a count inside them made the series form 20 percent slower)."""
    nblk = n // GELU_BLK
    for c in range(nblk):
        b = c * GELU_BLK
        small = True
        for i in range(GELU_BLK):
            small &= abs(a[b + i]) <= np.float32(GELU_SMALL)
        if small:
            for i in range(GELU_BLK):
                out[b + i] = _gelu_small_lane(a[b + i])
        else:
            for i in range(GELU_BLK):
                out[b + i] = _gelu_lane(a[b + i], th_t)
    for i in range(nblk * GELU_BLK, n):     # the last elements in _gelu_lane's form
        out[i] = _gelu_lane(a[i], th_t)
    bad = False
    for i in range(n):
        bad |= out[i] != out[i]
    return bad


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


@numba.njit(inline="always")
def _far_from_mid32_s(w):
    """_far_from_mid32 at 2^10 ulps of w: farther than GELU_TOL_S |w| (the series form's test)."""
    off = (_bits(w) & 0x1FFFFFFF) - 0x10000000
    return abs(off) > 0x400


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def gelu32(a, out, n):
    """out[i] = float32((0.5 * a[i]) * (1.0 + cpu_math.erf(a[i] * GELU_C))) for a float32 row, the same
    bits (a, out: contiguous float32). Returns the number of elements pass 2 computed with the
    scalar expression: pass 1 counts the lanes it left (NaN), and a row with none skips pass 2,
    which would have read the whole row back to change nothing. Pass 2 lists the lanes left and
    computes them with erf64_lane (the scalar erf's operations, branch free: vectorized), a NaN
    argument with the scalar erf itself."""
    _wide_vectors()
    if not _gelu_pass1(a, out, n, T_HI):
        return 0
    at = np.empty(n, dtype=np.int32)
    nb = 0
    for i in range(n):
        v = out[i]
        at[nb] = i
        nb += np.int64(v != v)
    xs = np.empty(nb, dtype=np.float64)
    for q in range(nb):
        xs[q] = np.float64(a[at[q]])
    ys = np.empty(nb, dtype=np.float32)
    _gelu_exact_rows(xs, ys, nb)
    for q in range(nb):
        i = at[q]
        x = a[i]
        if x != x:
            out[i] = np.float32((0.5 * x) * (1.0 + erf64(np.float64(x) * GELU_C)))
        else:
            out[i] = ys[q]
    return nb


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def gelu32_fast_only(a, out, n):
    """Pass 1 alone of gelu32 (NaN where it falls back)."""
    _wide_vectors()
    _gelu_pass1(a, out, n, T_HI)


# ---------------------------------------------------------------- 1 + erf of a float32 value, rounded
# The GELU backward on float32 lowers to S = float32(1.0 + E), E = cpu_math.erf(A) of a float32 A:
# Truestar's float64 erf of the widened argument rounded once to float32, widened exactly and added
# in float64. E is within 0.5 + 2^-28 ulp of the exact V = erf(A) (erf64 is within 2 float64 ulps),
# but near a float32 rounding midpoint E does not follow from an approximation of erf. S does, on
# most lanes: s(G) = float32(float64(1 + G)) is nondecreasing in G, and the test takes E's error
# as at most ERF32_ULP = 1 ulp (u, the float32 gap at V), twice its bound. Every such E
# lies in [V - u, V + u], so when s takes one value at both ends of that interval, S is that value
# whatever E is: the test assumes the error bound alone, nothing about how E rounds. 1 + G drops
# low bits of G (one for |G| in [0.5, 1), two in [0.25, 0.5) and so on), which is what lets both
# ends round alike (on the GELU arguments of the S7 training row, 40 and 73 percent of the lanes of
# its two layers); for G below -0.5 none drop and those lanes always take the scalar pass.
#
# V is approximated by W: for |A| <= ERF_SPLIT, A Q(A^2) with gelu32's series fit Q of erf(a) / a
# (relative error 2^-52.7); above, 1 - exp(-t^2) P((t - 2) / (t + 2)) with gelu32's erfc fit P
# (2^-43 relative to erfc, under 0.0455 there, so under 2^-47 relative to erf, above 0.95; t^2 is
# exact for a float32 t, and t is capped at 6.5 where erfc < 2^-64). |W - V| <= ERF_EPS |W| = 2^-44
# |W|, a factor of 8 over those bounds. The interval used is W -+ R, R = u' (1 + 2^-20) + ERF_EPS
# |W|, with u' the float32 gap in the binade of |W| (1 + 2^-40), so at least the gap at V, and at
# least 2^-149: it contains [V - u, V + u], and the float64 roundings of its ends are far inside the
# 2^-20 margin. A block of ERF_BLK elements whose every |A| is at most ERF_SPLIT computes the series
# form alone (a NaN is not at most it). A lane keeps s(W - R) when it equals s(W + R); every other
# lane (NaN, and the uncertain ones) computes S with cpu_math.erf. tests/test_cpu_vexp.py checks
# erf1p32 against the scalar expression on every float32 input (slow tier) and on 1e6 of them.
#
# ERF_MID, a second test on the lanes the first leaves: E = float32(erf64(A)) and erf64 is within
# 2 float64 ulps of V (cpu_math's table), so |erf64(A) - W| <= (ERF_EPS + 2^-51) |W| (1 + 2^-40),
# under 2^-43 |W|. When W is farther than 2^16 of its own float64 ulps (more than 2^-37 |W|) from
# every float32 rounding midpoint (_far_from_mid32, gelu32's test, |W| >= 2^-100 so it is a normal
# float32 magnitude), no midpoint lies between W and erf64(A): both round to the same float32, so E
# is float32(W) and S is float32(1.0 + float64(float32(W))), the scalar expression's operations on
# that E. On normal inputs of standard deviation 0.2 to 2 (1e6 of each) it leaves under 0.05 percent
# of the lanes to the exact pass, where the interval test alone left 37 to 91 percent (for |G| under
# 0.5 no low bits of G drop in 1 + G); erf1p32 went from 7.6 to 18.6 ns per value to 4.9 to 9.6 on
# one thread of the AMD EPYC 7R13 of the S7 host. tests/test_cpu_vexp.py checks under 0.1 percent.

ERF32_ULP = 1.0          # the bound taken on E's error, in ulp (cpu_math's float32 erf: 0.5 + 2^-28)
ERF_EPS = 2.0 ** -44     # bound on |W - erf(A)| relative to |W|
ERF_SPLIT = 1.4142       # series form up to here (Q's fit covers a^2 <= 2.001)
ERF_BLK = 64             # elements per block of the form choice (as GELU_BLK)


@numba.njit(inline="always", error_model="numpy")
def _erf_series(t):
    """t Q(t^2) for 0 <= t <= ERF_SPLIT: erf(t) to 2^-52.7 relative (float64)."""
    u = t * t
    u2 = u * u
    u4 = u2 * u2
    u8 = u4 * u4
    r0 = _fma(u2, _fma(u, _Q3, _Q2), _fma(u, _Q1, _Q0))
    r1 = _fma(u2, _fma(u, _Q7, _Q6), _fma(u, _Q5, _Q4))
    r2 = _fma(u2, _fma(u, _Q11, _Q10), _fma(u, _Q9, _Q8))
    r3 = _fma(u, _Q13, _Q12)
    return t * _fma(u8, _fma(u4, r3, r2), _fma(u4, r1, r0))


@numba.njit(inline="always", error_model="numpy")
def _erf_far(t, th_t):
    """1 - erfc(t) for t >= ERF_SPLIT (t capped at 6.5): erf(t) to 2^-47 relative (float64)."""
    tl = min(t, 6.5)
    z = (tl - 2.0) / (tl + 2.0)          # tl + 2 >= 3.4 (error_model numpy: no zero check)
    z2 = z * z
    z4 = z2 * z2
    z8 = z4 * z4
    p0 = _fma(z2, _fma(z, _P3, _P2), _fma(z, _P1, _P0))
    p1 = _fma(z2, _fma(z, _P7, _P6), _fma(z, _P5, _P4))
    p2 = _fma(z2, _fma(z, _P11, _P10), _fma(z, _P9, _P8))
    p3 = _fma(z2, _fma(z, _P15, _P14), _fma(z, _P13, _P12))
    p = _fma(z8, _fma(z8, _P16, _fma(z4, p3, p2)), _fma(z4, p1, p0))
    return 1.0 - _exp_neg(-(tl * tl), th_t) * p


@numba.njit(inline="always", error_model="numpy")
def _erf1p_pick(x, w):
    """float32(1.0 + E) from W = w (within ERF_EPS |w| of erf(x)) when the interval test
    (_erf1p_interval) or ERF_MID makes it certain, else NaN (branch free)."""
    lo = _erf1p_interval(x, w)
    e = np.float32(w)
    sm = np.float32(1.0 + np.float64(e))
    mid = (abs(w) >= 2.0 ** -100) & _far_from_mid32(w) & (x == x)
    return lo if lo == lo else (sm if mid else np.float32(math.nan))


@numba.njit(inline="always", error_model="numpy")
def _erf1p_interval(x, w):
    """float32(1.0 + E) from W = w (within ERF_EPS |w| of erf(x)) when certain for every float32 E
    within ERF32_ULP of erf(x), cpu_math.erf's float32 value among them, else NaN (branch free)."""
    aw = abs(w)
    gb = _bits(aw * (1.0 + 2.0 ** -40)) & _EXP_FIELD
    u = max(_from_bits(gb) * 2.0 ** -23, 2.0 ** -149)    # the float32 gap in that binade
    r = u * (ERF32_ULP * (1.0 + 2.0 ** -20)) + aw * ERF_EPS
    lo = np.float32(1.0 + (w - r))
    hi = np.float32(1.0 + (w + r))
    return lo if (lo == hi) & (x == x) else np.float32(math.nan)


@numba.njit(inline="always", error_model="numpy")
def _erf1p_small_lane(xf):
    """_erf1p_lane for |x| <= ERF_SPLIT (the series form alone)."""
    x = np.float64(xf)
    w = _erf_series(abs(x))
    return _erf1p_pick(x, -w if x < 0.0 else w)


@numba.njit(inline="always", error_model="numpy")
def _erf1p_lane(xf, th_t):
    """float32(1.0 + cpu_math.erf(x)) when certain, else NaN (branch free; both forms computed)."""
    x = np.float64(xf)
    t = abs(x)
    ws = _erf_series(min(t, ERF_SPLIT))
    wl = _erf_far(max(t, ERF_SPLIT), th_t)
    w = ws if t <= ERF_SPLIT else wl
    return _erf1p_pick(x, -w if x < 0.0 else w)


@numba.njit(inline="always", error_model="numpy")
def _erf1p_pass1(a, out, n, th_t):
    nblk = n // ERF_BLK
    for c in range(nblk):
        b = c * ERF_BLK
        small = True
        for i in range(ERF_BLK):
            small &= abs(a[b + i]) <= np.float32(ERF_SPLIT)
        if small:
            for i in range(ERF_BLK):
                out[b + i] = _erf1p_small_lane(a[b + i])
        else:
            for i in range(ERF_BLK):
                out[b + i] = _erf1p_lane(a[b + i], th_t)
    for i in range(nblk * ERF_BLK, n):
        out[i] = _erf1p_lane(a[i], th_t)


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def erf1p32(a, out, n):
    """out[i] = float32(1.0 + cpu_math.erf(a[i])) for a float32 row (cpu_math.erf of a float32 is
    float32(erf64(a[i]))), the same bits (a, out: contiguous float32). Returns the number of
    elements computed with the scalar expression."""
    _wide_vectors()
    _erf1p_pass1(a, out, n, T_HI)
    # the lanes left are listed without a branch, then computed: a test per lane mispredicted on
    # about half of them (the uncertain lanes are spread evenly), which cost more than the erf calls.
    # The list is computed with erf64_lane (the scalar erf's operations, branch free: a vectorized
    # loop over the gathered arguments); a NaN argument takes the scalar erf itself.
    at = np.empty(n, dtype=np.int32)
    nb = 0
    for i in range(n):
        v = out[i]
        at[nb] = i
        nb += np.int64(v != v)
    xs = np.empty(nb, dtype=np.float64)
    for q in range(nb):
        xs[q] = np.float64(a[at[q]])
    ys = np.empty(nb, dtype=np.float32)
    _erf1p_exact_rows(xs, ys, nb)
    for q in range(nb):
        i = at[q]
        x = xs[q]
        if x != x:
            out[i] = np.float32(1.0 + np.float32(erf64(x)))
        else:
            out[i] = ys[q]
    return nb


# ---------------------------------------------------------------- cpu_math.erf, without a call per lane
# The fallback passes of erf1p32 and gelu32 used to call cpu_math.erf64 on every lane they left, a
# call with branches per lane (about 24 ns on the Xeon 8488C: on the S7 training row 27 to 60
# percent of the GELU backward's lanes). They now list those lanes and compute erf64 over the list
# with the same IEEE operations in the same order (explicit fused multiply adds, no reassociation,
# fastmath off), so every result has erf64's bits, in vectorized loops:
#
# * _erf_list sorts the list by the form erf64 takes, by counting: the series form (|x| <
#   ERF_SMALL), 1 - erfc_mid(|x|) on each of the ERFC_NI intervals of [ERF_SMALL, ERF_ONE) of the
#   g table, and +-1 (|x| >= ERF_ONE). Each group runs one form in a branch free loop; on an
#   interval the 24 table coefficients are the same for every lane (loop invariant, no gathers).
#   The interval of a lane is erfc_mid's own index, computed the same way.
# * exp of -s, s = t^2 in [0.25, 36), is cpu_math.exp_lane: exp64 runs that same function on
#   [LO, HI]. The tables are read as globals (constants of the compiled code): as arguments, LLVM
#   could not rule out that the stores change them and left the loops scalar.
# * x = 0 keeps x (erf64 returns it), so -0.0 stays -0.0.
#
# A NaN argument is not computed here (it sorts with the saturated group and gets a number): the
# callers compute those lanes with erf64 itself. tests/test_cpu_erf_lane.py compares _erf_list
# with erf64 bit for bit on every float32 argument of [-8, 8] at a stride, on float64 arguments
# over every binade, at the form and interval edges, and through erf1p32 and gelu32.

ERFC_GF = np.ascontiguousarray(ERFC_G.reshape(-1))     # ERFC_G[i, n] at i * ERFC_TERMS + n
ERF_GROUPS = ERFC_NI + 2       # 0: series form; 1 + i: interval i of erfc_mid; ERFC_NI + 1: +-1
assert ERFC_TERMS == 24 and len(ERF_P) == 13 and ERFC_NI == 22


@numba.njit(inline="always", error_model="numpy")
def _erf_small_exact(x):
    """erf64's series form (|x| < ERF_SMALL), the same operations; x itself for x = 0."""
    z = x * x
    p = ERF_P[12]
    p = _fma(p, z, ERF_P[11])
    p = _fma(p, z, ERF_P[10])
    p = _fma(p, z, ERF_P[9])
    p = _fma(p, z, ERF_P[8])
    p = _fma(p, z, ERF_P[7])
    p = _fma(p, z, ERF_P[6])
    p = _fma(p, z, ERF_P[5])
    p = _fma(p, z, ERF_P[4])
    p = _fma(p, z, ERF_P[3])
    p = _fma(p, z, ERF_P[2])
    p = _fma(p, z, ERF_P[1])
    p = _fma(p, z, ERF_P[0])
    q = z * p
    hi = ERF_KH * x
    he = _fma(ERF_KH, x, -hi)
    y = hi + (he + _fma(ERF_KL, x, hi * q))
    return x if x == 0.0 else y


@numba.njit(inline="always", error_model="numpy")
def _erfc_interval(t):
    """cpu_math.erfc_mid's table interval of t, computed as it computes it."""
    i = np.int64((t - 0.5) * 4.0)
    return min(max(i, 0), ERFC_NI - 1)


@numba.njit(inline="always", error_model="numpy")
def _erfc_mid_at(t, i, th_t, tl_t, g_t):
    """cpu_math.erfc_mid(t) for t in [ERF_SMALL, ERF_ONE) whose interval is i, the same operations
    (g_t: ERFC_GF)."""
    h = t - (0.5 + 0.25 * i + 0.125)
    b = i * 24
    g = g_t[b + 23]
    g = _fma(g, h, g_t[b + 22])
    g = _fma(g, h, g_t[b + 21])
    g = _fma(g, h, g_t[b + 20])
    g = _fma(g, h, g_t[b + 19])
    g = _fma(g, h, g_t[b + 18])
    g = _fma(g, h, g_t[b + 17])
    g = _fma(g, h, g_t[b + 16])
    g = _fma(g, h, g_t[b + 15])
    g = _fma(g, h, g_t[b + 14])
    g = _fma(g, h, g_t[b + 13])
    g = _fma(g, h, g_t[b + 12])
    g = _fma(g, h, g_t[b + 11])
    g = _fma(g, h, g_t[b + 10])
    g = _fma(g, h, g_t[b + 9])
    g = _fma(g, h, g_t[b + 8])
    g = _fma(g, h, g_t[b + 7])
    g = _fma(g, h, g_t[b + 6])
    g = _fma(g, h, g_t[b + 5])
    g = _fma(g, h, g_t[b + 4])
    g = _fma(g, h, g_t[b + 3])
    g = _fma(g, h, g_t[b + 2])
    g = _fma(g, h, g_t[b + 1])
    g = _fma(g, h, g_t[b + 0])
    s = t * t
    se = _fma(t, t, -s)
    e = exp_lane(-s, th_t, tl_t)
    ge = g * e
    return ge - ge * se


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def _erf_list(xs, es, n):
    """es[q] = cpu_math.erf64(xs[q]) for q < n, xs[q] not a NaN (the section above)."""
    _wide_vectors()
    th_t, tl_t, g_t = T_HI, T_LO, ERFC_GF
    grp = np.empty(n, dtype=np.int32)
    for q in range(n):
        ax = abs(xs[q])
        mid = (ax >= ERF_SMALL) & (ax < ERF_ONE)
        i = _erfc_interval(ax if mid else ERF_SMALL)
        g = np.int32(1) + np.int32(i)
        g = g if mid else np.int32(ERF_GROUPS - 1)
        grp[q] = np.int32(0) if ax < ERF_SMALL else g
    start = np.zeros(ERF_GROUPS + 1, dtype=np.int64)
    for q in range(n):
        start[grp[q] + 1] += 1
    for c in range(ERF_GROUPS):
        start[c + 1] += start[c]
    pos = start[:ERF_GROUPS].copy()
    srt = np.empty(n, dtype=np.float64)
    idx = np.empty(n, dtype=np.int32)
    for q in range(n):
        c = grp[q]
        o = pos[c]
        pos[c] = o + 1
        srt[o] = xs[q]
        idx[o] = q
    res = np.empty(n, dtype=np.float64)
    # each group through slices indexed from 0 (an index read from start could be negative for
    # numba's wraparound rule, which turned the contiguous reads into gathers)
    sx = srt[start[0]:start[1]]
    sr = res[start[0]:start[1]]
    for k in range(sx.size):
        sr[k] = _erf_small_exact(sx[k])
    for i in range(ERFC_NI):
        sx = srt[start[1 + i]:start[2 + i]]
        sr = res[start[1 + i]:start[2 + i]]
        for k in range(sx.size):
            x = sx[k]
            y = 1.0 - _erfc_mid_at(abs(x), i, th_t, tl_t, g_t)
            sr[k] = y if x > 0 else -y
    sx = srt[start[ERF_GROUPS - 1]:start[ERF_GROUPS]]
    sr = res[start[ERF_GROUPS - 1]:start[ERF_GROUPS]]
    for k in range(sx.size):
        sr[k] = 1.0 if sx[k] > 0 else -1.0
    for o in range(n):
        es[idx[o]] = res[o]


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def _erf1p_exact_rows(xs, ys, n):
    """ys[q] = float32(1.0 + float32(erf64(xs[q]))) for xs[q] not a NaN (erf1p32's pass 2)."""
    es = np.empty(n, dtype=np.float64)
    _erf_list(xs, es, n)
    for q in range(n):
        ys[q] = np.float32(1.0 + np.float32(es[q]))


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def _gelu_exact_rows(xs, ys, n):
    """ys[q] = float32((0.5 x) (1.0 + erf64(x GELU_C))), x = xs[q] a widened float32 that is not a
    NaN (gelu32's pass 2: 0.5 times the float32 x is that product in float64, as the scalar
    expression computes it, and x GELU_C the float64 product it passes to erf)."""
    xg = np.empty(n, dtype=np.float64)
    for q in range(n):
        xg[q] = xs[q] * GELU_C
    es = np.empty(n, dtype=np.float64)
    _erf_list(xg, es, n)
    for q in range(n):
        ys[q] = np.float32((0.5 * xs[q]) * (1.0 + es[q]))


def erf64_rows(xs, ys, n):
    """ys[q] = erf64(xs[q]) for xs[q] not a NaN, through _erf_list (tests)."""
    _erf_list(xs, ys, n)


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def erf1p32_interval_only(a, out, n):
    """The interval test alone of pass 1 (NaN where it does not decide; tests)."""
    _wide_vectors()
    for i in range(n):
        x = np.float64(a[i])
        t = abs(x)
        ws = _erf_series(min(t, ERF_SPLIT))
        wl = _erf_far(max(t, ERF_SPLIT), T_HI)
        w = ws if t <= ERF_SPLIT else wl
        out[i] = _erf1p_interval(x, -w if x < 0.0 else w)


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def erf1p32_fast_only(a, out, n):
    """Pass 1 alone of erf1p32 (NaN where it falls back)."""
    _wide_vectors()
    _erf1p_pass1(a, out, n, T_HI)


# ---------------------------------------------------------------- gelu32 as an external symbol
# kernel/cpu_mm32's fused epilogue (mm32_pnl_ep) calls gelu32 through the symbol
# truestar_vexp_gelu32 (need_gelu32), not by inlining it: numba's disk cache of a cfunc is keyed to
# its own file, so a gelu32 compiled into cpu_mm32's entries would stay as it was after a change
# here. This cfunc's cache is keyed to this file.

@intrinsic
def _p32(typingctx, addr):
    """The float32 pointer at an integer address."""
    def codegen(context, builder, signature, args):
        from llvmlite import ir as _ir
        return builder.inttoptr(args[0], _ir.FloatType().as_pointer())
    return _nt.CPointer(_nt.float32)(_nt.int64), codegen


def _c_gelu32(pa, pout, n):
    gelu32(numba.carray(_p32(pa), (n,)), numba.carray(_p32(pout), (n,)), n)


GELU32_SYMBOL = "truestar_vexp_gelu32"
_GELU32_CF = []


def need_gelu32():
    """Compile (or load from numba's cache) the cfunc gelu32(a, out, n) on addresses (int64 each)
    and register it as GELU32_SYMBOL."""
    if not _GELU32_CF:
        import llvmlite.binding as llb
        f = numba.cfunc(_nt.void(_nt.int64, _nt.int64, _nt.int64), cache=True)(_c_gelu32)
        llb.add_symbol(GELU32_SYMBOL, f.address)
        _GELU32_CF.append(f)
    return _GELU32_CF[0]
