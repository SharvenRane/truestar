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
exp of the widened argument rounded once to float32. vexp32's pass 1 is cheaper than that: the same
reduction in double and exp(r) = 1 + r + r^2 (1/2 + r/6 + r^2/24), y = Th (1 + q) scaled by 2^n,
within 2^-49 relative of exp(x) (truncation r^5 / 120 under 2^-49.6, Th alone 2^-53). The float64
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

Gated by cpu_backend.vexp_enabled(): every 64 bit x86 and arm machine. TRUESTAR_CPU_VEXP=0 turns it
off (the generated kernels then call the scalar cpu_math.exp in the loop: the same bits).
"""

from __future__ import annotations

import math

import numba
import numpy as np
from numba import types as _nt
from numba.extending import intrinsic, overload

from .cpu_math import HI, INV_STEP, LO, SHIFT, STEP1, STEP2, T_HI, T_LO, _bits, _fma, _from_bits, erf64, exp64, exp_lane  # noqa: F401

EPS = 2.0 ** -64         # bound on |exp(x) / 2^n - (H + L)| of cpu_math.exp_core, unscaled


def enabled() -> bool:
    """The generated kernels use vexp (cpu_backend.vexp_enabled: 64 bit x86 or arm,
    TRUESTAR_CPU_VEXP not 0)."""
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


@numba.njit(inline="always")
def _fast_lane32(xf, th_t):
    """cpu_math.exp(xf) of a float32 when the cheap value is certain to round alike, else NaN
    (branch free)."""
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
    ok = inside & _far_from_mid32(y)
    if ok:
        return np.float32(y)
    # exp(-inf) is +0 (C99 F.9.3.1), as for vexp
    return np.float32(0.0) if x == -math.inf else np.float32(math.nan)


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
    """out[i] = float32((0.5 * a[i]) * (1.0 + cpu_math.erf(a[i] * GELU_C))) for a float32 row, the same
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
            out[i] = np.float32((0.5 * x) * (1.0 + erf64(np.float64(x) * GELU_C)))
    return nb


@numba.njit(cache=True, fastmath=False, boundscheck=False, error_model="numpy")
def gelu32_fast_only(a, out, n):
    """Pass 1 alone of gelu32 (NaN where it falls back)."""
    _wide_vectors()
    th_t = T_HI
    for i in range(n):
        out[i] = _gelu_lane(a[i], th_t)
