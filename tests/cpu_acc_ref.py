"""The CPU contraction contracts in exact arithmetic, independent of the kernels that implement them.

float32 contract (TRUESTAR_CPU_ACC=float32, the default): one float32 accumulator per output from
+0.0, updated by fma(a, b, acc) per product in increasing order of the flattened reduction index,
each fma the exact value a * b + acc rounded once to float32, to nearest even (IEEE 754 fusedMultiplyAdd).
Here a * b + acc is a Fraction and the rounding is done on its integer numerator and denominator,
so no float64 step can round twice.

float64 contract (TRUESTAR_CPU_ACC=float64, 0.3.0): a float64 accumulator from +0.0 adding the
exact product of the widened float32 operands (48 significant bits fit a float64), k in order, one
float64 rounding per add, then one rounding to float32.

Special values follow IEEE 754: a NaN operand, inf * 0 and inf - inf give NaN, an infinite product
gives the infinity of its sign, an exact zero result is +0 unless both the product and the
accumulator are -0 (round to nearest), a nonzero result that rounds to zero keeps its sign.

Only numpy and the standard library; the kernels' tests compare against these values bitwise.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

_EMIN = -126          # exponent of the smallest normal float32
_P = 24               # significand bits
_MAXF = (2 - 2.0 ** -23) * 2.0 ** 127


def round32(x: Fraction) -> float:
    """x rounded to the nearest float32, ties to even, overflow to infinity (a Python float holding
    that float32 value). x is a nonzero Fraction or zero (returned as +0.0)."""
    if x == 0:
        return 0.0
    neg = x < 0
    x = -x if neg else x
    n, d = x.numerator, x.denominator
    # e with 2**e <= x < 2**(e+1)
    e = n.bit_length() - d.bit_length()
    if Fraction(n, d) < Fraction(2) ** e:
        e -= 1
    q = max(e, _EMIN) - (_P - 1)          # spacing of float32 values near x is 2**q
    # m = x / 2**q rounded to an integer, ties to even
    if q >= 0:
        num, den = n, d * (1 << q)
    else:
        num, den = n * (1 << -q), d
    m, rem = divmod(num, den)
    if 2 * rem > den or (2 * rem == den and m % 2 == 1):
        m += 1
    v = math.ldexp(m, q) if m.bit_length() + q <= 1024 else math.inf
    if v > _MAXF:
        v = math.inf
    return -v if neg else v


def fma32(a: float, b: float, c: float) -> float:
    """fusedMultiplyAdd(a, b, c) in float32 for float32 values a, b, c (Python floats)."""
    if a != a or b != b or c != c:
        return math.nan
    ainf, binf, cinf = math.isinf(a), math.isinf(b), math.isinf(c)
    if ainf or binf:
        if a == 0 or b == 0:
            return math.nan                          # inf * 0
        p = math.inf if (a > 0) == (b > 0) else -math.inf
        if cinf and c != p:
            return math.nan                          # inf - inf
        return p
    if cinf:
        return c
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact == 0:
        pneg = (math.copysign(1.0, a) < 0) != (math.copysign(1.0, b) < 0)
        prod_zero = a == 0 or b == 0
        if prod_zero and c == 0 and pneg and math.copysign(1.0, c) < 0:
            return -0.0
        return 0.0
    return round32(exact)


def dot32(xs, ws) -> float:
    """The float32 contract over paired float32 values, in the given order."""
    acc = 0.0
    for a, b in zip(xs, ws):
        acc = fma32(float(a), float(b), acc)
    return acc


def dot64(xs, ws) -> float:
    """The float64 contract: exact products added to a float64 accumulator in order, then rounded
    once to float32 (overflow to infinity)."""
    acc = 0.0
    for a, b in zip(xs, ws):
        acc = acc + float(a) * float(b)        # float32 * float32 is exact in float64
    return float(np.float32(acc)) if acc == acc else math.nan


def matmul(a: np.ndarray, b: np.ndarray, contract: str = "float32") -> np.ndarray:
    """a [..., M, K] @ b [..., K, N] (batch dims equal), float32 out, under one contract."""
    dot = dot32 if contract == "float32" else dot64
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    lead = a.shape[:-2]
    M, K = a.shape[-2:]
    N = b.shape[-1]
    out = np.zeros(lead + (M, N), np.float32)
    for ix in np.ndindex(*lead):
        for i in range(M):
            for j in range(N):
                out[ix + (i, j)] = dot(a[ix + (i,)], b[ix + (slice(None), j)])
    return out


def conv2d(x: np.ndarray, w: np.ndarray, stride=1, padding=0, dilation=1, groups=1,
           contract: str = "float32") -> np.ndarray:
    """x [N, C, H, W] correlated with w [O, C / groups, kH, kW], zero padding, float32 out.
    float32: the reduction index is (input channel of the group, kernel row, kernel column),
    flattened in that order into one accumulator. float64 (0.3.0): nested float64 sums, one
    accumulator per channel of kernel rows, one per kernel row of kernel columns, rounded once."""
    x, w = np.asarray(x, np.float32), np.asarray(w, np.float32)
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    dh, dw = (dilation, dilation) if isinstance(dilation, int) else dilation
    N, C, H, W = x.shape
    O, Cg, KH, KW = w.shape
    OH = (H + 2 * ph - dh * (KH - 1) - 1) // sh + 1
    OW = (W + 2 * pw - dw * (KW - 1) - 1) // sw + 1
    Og = O // groups
    out = np.zeros((N, O, OH, OW), np.float32)
    for n in range(N):
        for o in range(O):
            g = o // Og
            for i in range(OH):
                for j in range(OW):
                    xs, ws = [], []
                    for c in range(Cg):
                        for u in range(KH):
                            for v in range(KW):
                                h, ww = i * sh + u * dh - ph, j * sw + v * dw - pw
                                inside = 0 <= h < H and 0 <= ww < W
                                xs.append(x[n, g * Cg + c, h, ww] if inside else np.float32(0.0))
                                ws.append(w[o, c, u, v])
                    if contract == "float32":
                        out[n, o, i, j] = dot32(xs, ws)
                        continue
                    a1, t = 0.0, 0
                    for c in range(Cg):
                        a2 = 0.0
                        for u in range(KH):
                            a3 = 0.0
                            for v in range(KW):
                                a3 = a3 + float(xs[t]) * float(ws[t])
                                t += 1
                            a2 = a2 + a3
                        a1 = a1 + a2
                    out[n, o, i, j] = np.float32(a1)
    return out


def add32(s: np.ndarray, b) -> np.ndarray:
    """s + b rounded once to float32 elementwise (a bias epilogue)."""
    s = np.asarray(s, np.float32)
    b = np.broadcast_to(np.asarray(b, np.float32), s.shape)
    out = np.empty(s.shape, np.float32)
    for ix in np.ndindex(*s.shape):
        x, y = float(s[ix]), float(b[ix])
        if x != x or y != y or math.isinf(x) or math.isinf(y):
            out[ix] = np.float32(x + y)
        elif x + y == 0 and x == 0 and y == 0:
            out[ix] = np.float32(x + y)
        else:
            out[ix] = np.float32(round32(Fraction(x) + Fraction(y)))
    return out


def same_bits(got: np.ndarray, want: np.ndarray) -> bool:
    """Equal NaN positions and equal float32 bits everywhere else (-0.0 and +0.0 differ)."""
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    if got.shape != want.shape:
        return False
    gn, wn = np.isnan(got), np.isnan(want)
    if not np.array_equal(gn, wn):
        return False
    return bool(np.array_equal(got[~gn].view(np.int32), want[~wn].view(np.int32)))


# ----------------------------------------------------------------------------- array forms
#
# fma32 above takes one element at a time in rational arithmetic; the sizes of the conformance
# corpus (37 x 300 x 130) need it over whole arrays. fma32_array gives the same bits (checked
# against fma32 element by element in tests/test_cpu_acc32.py) without a Fraction: the product of
# two float32 values is exact in float64, TwoSum gives the exact error e of the float64 sum
# s = p + c, and s moved to its odd neighbour towards e when e != 0 is the exact value rounded to
# odd at 53 bits, which rounds to float32 (24 bits, 53 >= 24 + 2) as the exact value would
# (Boldo and Melquiond, "Emulation of FMA and correctly rounded sums: proved algorithms using
# rounding to odd", IEEE TC 2008). No float64 step overflows or underflows: |p| <= 2^256 and every
# nonzero |p| >= 2^-298.


def fma32_array(a, b, c) -> np.ndarray:
    """fusedMultiplyAdd(a, b, c) in float32, elementwise over broadcast float32 arrays."""
    a64 = np.asarray(a, np.float32).astype(np.float64)
    b64 = np.asarray(b, np.float32).astype(np.float64)
    c64 = np.asarray(c, np.float32).astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        p = a64 * b64
        s = p + c64
        bb = s - p
        e = (p - (s - bb)) + (c64 - bb)
        fin = np.isfinite(s) & np.isfinite(e)
        even = (s.view(np.int64) & 1) == 0
        move = fin & (e != 0) & even
        s = np.where(move, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
        return s.astype(np.float32)


def matmul_array(a, b, contract: str = "float32") -> np.ndarray:
    """matmul above over broadcast batch dims, every output at once (one fma32_array, or one
    float64 add of the exact products, per k): the same bits as matmul."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    lead = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = np.broadcast_to(a, lead + a.shape[-2:])
    b = np.broadcast_to(b, lead + b.shape[-2:])
    K = a.shape[-1]
    if contract == "float32":
        acc = np.zeros(lead + (a.shape[-2], b.shape[-1]), np.float32)
        for k in range(K):
            acc = fma32_array(a[..., :, k:k + 1], b[..., k:k + 1, :], acc)
        return acc
    acc = np.zeros(lead + (a.shape[-2], b.shape[-1]), np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        for k in range(K):
            acc = acc + a[..., :, k:k + 1].astype(np.float64) * b[..., k:k + 1, :].astype(np.float64)
        return acc.astype(np.float32)
