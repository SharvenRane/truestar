"""Derived error bounds of the certified float32 pairs (docs/ROUND_ONCE.md, "Derived bounds").

The Triton fast forms of the round once functions compute f(x) as h + l, two float32 numbers, and
certify h when |l| + B |h| is below half a float32 spacing. This module proves, for each pair, a
bound D with |h + l - f(x)| <= D |f(x)| for every float32 x of the certified range, by a forward
error analysis in exact rational arithmetic (``fractions``):

* The certified range is cut into pieces (binades, the reduction's integer k, the erf centres,
  then a few equal parts). On a piece every intermediate is enclosed in a rational interval.
* A rounded float32 operation whose exact result has magnitude at most M adds an error of at most
  half an ulp at M's float32 exponent, 2^(max(e(M), -126) - 24) (the floor covers subnormal
  results). An operation shown exact (Sterbenz, k L1, an error free product or sum whose
  conditions the enclosures prove) adds nothing; a condition the enclosures cannot prove stops the
  derivation with an error rather than assuming it.
* Pair steps (h, l) * z + c follow the algebra of the generated source, in which the error free
  parts cancel exactly; each lemma is written next to its code below.
* Every constant is compared with its true value: the float32 (or pair) coefficient against the
  exact series coefficient (exact rationals for exp, log, the small erf series and tanh; for the
  erf centres and 2/sqrt(pi) an enclosure from pi by Machin's series with its remainder and Python's
  correctly rounded decimal exp and sqrt, widened by several decimal ulps).
* The truncated series is bounded by its Lagrange remainder or, for alternating series with
  decreasing terms, by the first omitted term; argument reduction by |k| |L1 + L2 + L3 - ln 2|.

The result per function is DERIVED_BOUND[f] (the largest relative bound over all pieces) and
CERT_BOUND[f], the float32 constant to put in the certificate: it absorbs the certificate's own
rounding (``_ro_sure`` rounds |h| B and |l| + |h| B; with |h| B normal, B (1 - 2^-24) |h| is what the
test can lose) and the step from |f| to |h|. See ``certificate_ok``.

Each derivation is tied to the exact generated pair source it analyses: DERIVED_FOR[f] holds the
SHA256 of the ``_ro_<f>_pair`` text, and tests/test_pairbound.py fails when the source changes and
the derivation was not rerun. The derivation itself runs in tests marked slow (about a minute per
function on one core).

Nothing here is copied from a proof tool or a math library: the lemmas are the textbook facts about
IEEE 754 round to nearest (Sterbenz's lemma, Dekker's and Knuth's error free sums, the exact error of
a product and of a correctly rounded quotient, the exact square root remainder), applied by hand.
"""

from __future__ import annotations

import decimal
import hashlib
import math
from fractions import Fraction as Q
from typing import Dict, List, Tuple

# ============================================================================ rational intervals

_BITS = 96     # interval endpoints are rounded outward to 96 significant bits


def _out(q: Q, up: bool) -> Q:
    if q == 0:
        return Q(0)
    n, d = q.numerator, q.denominator
    shift = _BITS - (abs(n).bit_length() - d.bit_length())
    if shift >= 0:
        m, r = divmod(n << shift, d)
    else:
        m, r = divmod(n, d << -shift)
    if up and r:
        m += 1
    return Q(m, 1 << shift) if shift >= 0 else Q(m << -shift)


class Iv:
    """A closed rational interval [lo, hi], endpoints rounded outward."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo = Q(lo)
        hi = lo if hi is None else Q(hi)
        if lo > hi:
            raise ValueError("internal error: empty interval")
        self.lo, self.hi = _out(lo, False), _out(hi, True)

    def __add__(self, o):
        o = _iv(o)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-_iv(o))

    def __rsub__(self, o):
        return _iv(o) - self

    def __mul__(self, o):
        o = _iv(o)
        c = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return Iv(min(c), max(c))

    __rmul__ = __mul__

    def recip(self):
        """The interval of 1/v for v in this interval (which must not contain 0)."""
        if self.lo <= 0 <= self.hi:
            raise ArithmeticError("division by an interval holding 0")
        return Iv(1 / self.hi, 1 / self.lo)

    def __truediv__(self, o):
        return self * _iv(o).recip()

    def widen(self, e) -> "Iv":
        """This interval widened by e on both sides."""
        return Iv(self.lo - e, self.hi + e)

    def mag(self) -> Q:
        """The largest |v| over the interval."""
        return max(abs(self.lo), abs(self.hi))

    def mig(self) -> Q:
        """The smallest |v| over the interval (0 when it contains 0)."""
        return Q(0) if self.lo <= 0 <= self.hi else min(abs(self.lo), abs(self.hi))

    def zero(self) -> bool:
        """True when the interval is exactly {0}."""
        return self.lo == 0 and self.hi == 0

    def hull(self, o) -> "Iv":
        """The smallest interval containing this one and o."""
        return Iv(min(self.lo, o.lo), max(self.hi, o.hi))

    def __repr__(self):
        return f"[{float(self.lo):.17g}, {float(self.hi):.17g}]"


def _iv(v) -> Iv:
    return v if isinstance(v, Iv) else Iv(v)


def flog2(q: Q) -> int:
    """floor(log2 |q|), q != 0."""
    q = abs(Q(q))
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if Q(2) ** e > q:
        e -= 1
    return e


def hu(m: Q) -> Q:
    """Largest error of rounding to nearest float32 any real t with |t| <= m: half an ulp at m's
    float32 exponent (the subnormal spacing below 2^-126); 0 for m = 0. When m is a power of two
    2^e, every t below it has exponent e - 1 and t = 2^e is exact, so the bound is 2^(e - 25)."""
    if m == 0:
        return Q(0)
    e = flog2(m)
    if m == Q(2) ** e:
        e -= 1
    return Q(2) ** (max(e, -126) - 24)


def _f32_edge(q: Q, up: bool) -> Q:
    """The float32 nearest to q at or below it (up: at or above), q in float32's finite range."""
    if q == 0:
        return Q(0)
    e = max(flog2(q), -126) - 23
    g = Q(2) ** e
    n = q / g
    k = math.ceil(n) if up else math.floor(n)
    return k * g


def rnd(t: Iv) -> Iv:
    """An enclosure of RN32(v) for every real v in t: RN is monotone and keeps float32 values."""
    return Iv(_f32_edge(t.lo, False), _f32_edge(t.hi, True))


class NotProven(ArithmeticError):
    """TS2280: a step whose exactness or range condition the enclosures cannot prove."""

    code = "TS2280"


def _fast2sum_ok(a: Iv, b: Iv) -> bool:
    """Dekker's fast two sum s = RN(a + b), z = s - a, t = b - z is exact (s + t = a + b) when the
    exponent of a is at least the exponent of b, or b = 0 (radix 2, round to nearest, no overflow)."""
    if b.zero():
        return True
    if a.mig() == 0:
        return False
    return flog2(a.mig()) >= flog2(b.mag())


def f2s_err(a: Iv, bm) -> Q:
    """Error of Dekker's fast two sum s = RN(a + b), z = RN(s - a), t = RN(b - z) as a pair:
    0 when it is exact (``_fast2sum_ok``); otherwise s + t = a + b + d with
    |d| <= hu(|b| + hu(|a| + |b|)) + hu(hu(|a| + |b|) + that), the roundings of z and t
    (|s - a| <= |b| + |s - (a + b)| and |b - z| <= |a + b - s| + |z - (s - a)|)."""
    bm = Q(bm)
    if _fast2sum_ok(a, Iv(-bm, bm)):
        return Q(0)
    F2S_INEXACT[0] += 1
    r = hu(a.mag() + bm)
    dz = hu(bm + r)
    return dz + hu(r + dz)


F2S_INEXACT = [0]       # fast two sums the enclosures could not show exact (their error is counted)


def _two_prod_exact(a: Iv, b: Iv) -> bool:
    """p = RN(a b) and fma(a, b, -p) = a b - p exactly: a b - p is a multiple of
    ulp(a) ulp(b) = 2^(e(a) + e(b) - 46), representable when that is at least 2^-149 (then the
    remainder, below half an ulp of p, has at most 24 significant bits)."""
    if a.zero() or b.zero():
        return True
    if a.mig() == 0 or b.mig() == 0:
        return False
    return flog2(a.mig()) + flog2(b.mig()) - 46 >= -149


# ============================================================================ constants with enclosures

def _atan_inv(n: int, terms: int) -> Iv:
    """atan(1/n) by its alternating series, with the first omitted term as the remainder."""
    s, p = Q(0), Q(1, n)
    for k in range(terms):
        s += (p if k % 2 == 0 else -p) / (2 * k + 1)
        p /= n * n
    t = p / (2 * terms + 1)
    return Iv(s - t, s + t)


def _pi() -> Iv:
    return 16 * _atan_inv(5, 80) - 4 * _atan_inv(239, 40)


def _dec(q: Q, ctx) -> decimal.Decimal:
    return ctx.divide(decimal.Decimal(q.numerator), decimal.Decimal(q.denominator))


_CTX = decimal.Context(prec=100)
_DULP = Q(1, 10 ** 95)     # 10^5 decimal ulps at 100 digits, relative: covers correctly rounded steps


def _widen_rel(q: Q, rel: Q = _DULP) -> Iv:
    return Iv(q - abs(q) * rel, q + abs(q) * rel)


def _ln2() -> Iv:
    return _widen_rel(Q(_CTX.ln(decimal.Decimal(2))))


def _k2() -> Iv:
    """2 / sqrt(pi)."""
    pi = _pi()
    lo = Q(_CTX.divide(decimal.Decimal(2), _CTX.sqrt(_dec(pi.hi, _CTX))))
    hi = Q(_CTX.divide(decimal.Decimal(2), _CTX.sqrt(_dec(pi.lo, _CTX))))
    return Iv(lo - lo * _DULP, hi + hi * _DULP)


def _exp_neg(q: Q) -> Iv:
    """e^(-q) for a rational q >= 0 (decimal exp is correctly rounded; widened)."""
    return _widen_rel(Q(_CTX.exp(-_dec(q, _CTX))))


def _exp_iv(x: Iv) -> Iv:
    """e^x on an interval with |x| <= 1, by Taylor sums of 40 terms and the remainder bound
    3 |x|^41 / 41! (e^|x| <= 3); e^x is increasing."""
    if x.mag() > 1:
        raise NotProven("exp enclosure needs |x| <= 1")

    def bounds(t: Q):
        s, term = Q(0), Q(1)
        for n in range(41):
            s += term
            term = term * t / (n + 1)
        rem = 3 * abs(term)
        return s - rem, s + rem
    return Iv(bounds(x.lo)[0], bounds(x.hi)[1])


LN2 = _ln2()
PI = _pi()
K2 = _k2()


# ============================================================================ abstract values

class AV:
    """A float32 value of the computation: ``comp`` encloses the computed value, ``ideal`` the value
    the same formula has with exact operations, exact constants and exact inputs, and
    |computed - ideal| <= ``err``."""

    __slots__ = ("comp", "ideal", "err")

    def __init__(self, comp: Iv, ideal: Iv, err):
        self.comp, self.ideal, self.err = comp, ideal, Q(err)


def var(iv: Iv) -> AV:
    """An exactly known float32 input (its own ideal)."""
    return AV(iv, iv, 0)


def const(c32: float, true: Iv) -> AV:
    """A float32 constant c32 of the source standing for the true value enclosed by true."""
    c = Q(c32)
    return AV(Iv(c), true, max(abs(c - true.lo), abs(c - true.hi)))


def fma(a: AV, b: AV, c: AV, exact: bool = False) -> AV:
    """RN(a b + c): computed a_c b_c + c_c = a_i b_i + c_i + (a_c - a_i) b_c + a_i (b_c - b_i) + ..."""
    t = a.comp * b.comp + c.comp
    d = Q(0) if exact else hu(t.mag())
    err = a.comp.mag() * b.err + a.err * b.ideal.mag() + c.err + d
    return AV(t if exact else rnd(t), a.ideal * b.ideal + c.ideal, err)


def mul(a: AV, b: AV, exact: bool = False) -> AV:
    """A rounded float32 product (exact=True: proven exact by the caller)."""
    return fma(a, b, var(Iv(0)), exact)


def add(a: AV, b: AV, exact: bool = False) -> AV:
    """A rounded float32 sum (exact=True: proven exact by the caller)."""
    t = a.comp + b.comp
    d = Q(0) if exact or a.comp.zero() or b.comp.zero() else hu(t.mag())
    return AV(t if d == 0 else rnd(t), a.ideal + b.ideal, a.err + b.err + d)


class AP:
    """A float32 pair (hi, lo): ``s`` encloses the computed hi + lo, ``hi`` and ``lo`` the parts,
    ``ideal`` the exact value, |hi + lo - ideal| <= ``err``."""

    __slots__ = ("s", "hi", "lo", "ideal", "err")

    def __init__(self, s: Iv, hi: Iv, lo: Iv, ideal: Iv, err):
        self.s, self.hi, self.lo, self.ideal, self.err = s, hi, lo, ideal, Q(err)


def normalized(ideal: Iv, err, comp: Iv = None) -> AP:
    """The pair (RN(v), v - RN(v)) of a computed value v with |v - ideal| <= err."""
    s = ideal.widen(err) if comp is None else comp
    hi = rnd(s)
    m = hu(s.mag())
    return AP(s, hi, Iv(-m, m), ideal, err)


def from_av(a: AV) -> AP:
    """(a, 0): the pair a float32 Horner value starts the pair steps with (al = zeros_like(a))."""
    return AP(a.comp, a.comp, Iv(0), a.ideal, a.err)


def pair_step(V: AP, zh: Iv, z_ideal: Iv, z_err, zl: Iv, ch: float, cl: float, c_true: Iv,
              two_sum: bool) -> AP:
    """(ah, al) * (zh, zl) + (ch, cl), as the generated source writes it::

        p = ah * zh; pe = fma(ah, zh, -p); pe = fma(al, zh, pe); [pe = fma(ah, zl, pe)]
        s = p + ch; e = <exact error of s> ; e = e + (pe + cl); ah = s + e; al = e - (ah - s)

    Lemma: with p + pe0 = ah zh exactly (error free product, condition checked; otherwise its
    rounding counted), s + e0 = p + ch exactly (fast two sum with |ch| >= |p| by exponent, or the
    six operation two sum), and ah + al = s + e (fast two sum, checked), the computed sum is

        ah' + al' = (ah + al) zh + ah zl + ch + cl + d = V Z - al zl + C + d,   Z = zh + zl,

    where d is the sum of the roundings of fma(al, zh, .), fma(ah, zl, .), pe + cl and e0 + w. Its
    distance to the ideal V_i z + c is at most |V| err_Z + err_V |z_i| + |al| |zl| + |C - c| + |d|.
    ``zl`` is Iv(0) for a step without a low part of the variable; z_err bounds |zh + zl - z_i|."""
    p_exact = V.hi * zh
    p = rnd(p_exact)
    pe0 = hu(p_exact.mag())
    d = Q(0)
    if not _two_prod_exact(V.hi, zh):
        d += hu(pe0)
        pe0 += hu(pe0)
    m1 = V.lo.mag() * zh.mag() + pe0
    d1 = Q(0) if V.lo.zero() else hu(m1)
    pe = m1 + d1
    if not zl.zero():
        m2 = V.hi.mag() * zl.mag() + pe
        d2 = hu(m2)
        pe = m2 + d2
    else:
        d2 = Q(0)
    s_exact = p + Q(ch)
    s = rnd(s_exact)
    d0 = Q(0) if two_sum else f2s_err(Iv(ch), p.mag())
    e0 = hu(s_exact.mag()) + d0
    if cl != 0.0:
        m3 = pe + abs(Q(cl))
        d3 = hu(m3)
        w = m3 + d3
    else:
        d3, w = Q(0), pe
    m4 = e0 + w
    d4 = hu(m4)
    d5 = f2s_err(s, m4 + d4)
    c_rep = Q(ch) + Q(cl)
    rep = max(abs(c_rep - c_true.lo), abs(c_rep - c_true.hi))
    z_true_mag = z_ideal.mag()
    err = (V.s.mag() * Q(z_err) + V.err * z_true_mag + V.lo.mag() * zl.mag() + rep
           + d + d0 + d1 + d2 + d3 + d4 + d5)
    ideal = V.ideal * z_ideal + c_true
    return normalized(ideal, err)


def float_horner(z: AV, coefs: List[Tuple[float, Iv]]) -> AV:
    """a = fma(z, c_n, c_{n-1}); a = fma(a, z, c_k) for k = n-2 down: coefs = [(c32, true), ...]
    from the lowest kept index up to n."""
    top = len(coefs) - 1
    a = fma(z, const(*coefs[top]), const(*coefs[top - 1]))
    for k in range(top - 2, -1, -1):
        a = fma(a, z, const(*coefs[k]))
    return a


def pair_horner(start: AV, steps, zh: Iv, z_ideal: Iv, z_err, zl: Iv, two_sum: bool) -> AP:
    """steps = [(ch, cl, true), ...] from the highest index down to 0."""
    V = from_av(start)
    for ch, cl, true in steps:
        V = pair_step(V, zh, z_ideal, z_err, zl, ch, cl, true, two_sum)
    return V


def rel(err, fmin: Q) -> Q:
    """err / fmin, rounded up; fmin must be at least 2^-70 (the certificate lemma needs |h| B
    normal, ``certificate_covers``)."""
    if fmin < Q(1, 1 << 70):
        raise NotProven("no lower bound of |f| above 2^-70 on a piece")
    return _out(Q(err) / fmin, True)


# ============================================================================ piece boundaries

def _ord(bits):
    """float32 bits (int64 array) to a key that orders like the float values, and back."""
    import numpy as np
    b = np.asarray(bits, dtype=np.int64) & 0xFFFFFFFF
    b = np.where(b >= 0x80000000, b - (1 << 32), b)
    return np.where(b < 0, -(b & 0x7FFFFFFF) - 1, b)


def _unord(keys):
    import numpy as np
    k = np.asarray(keys, dtype=np.int64)
    b = np.where(k < 0, (-(k + 1)) | 0x80000000, k)
    return (b & 0xFFFFFFFF).astype(np.uint32).view(np.float32)


def runs(g, lo: float, hi: float, grid: int = 1 << 15):
    """[(value, xlo, xhi), ...]: the maximal runs of float32 x in [lo, hi] on which the integer
    valued, non decreasing function g (vectorized over float32 arrays) is constant. g is evaluated on
    a grid and every change is located by bisection; monotone g makes the runs exact."""
    import numpy as np
    klo = int(_ord(np.array([np.float32(lo)]).view(np.int32).astype(np.int64))[0])
    khi = int(_ord(np.array([np.float32(hi)]).view(np.int32).astype(np.int64))[0])
    keys = np.unique(np.linspace(klo, khi, grid).astype(np.int64))
    keys[0], keys[-1] = klo, khi
    vals = np.asarray(g(_unord(keys))).astype(np.int64)
    if np.any(np.diff(vals) < 0):
        raise NotProven("piece index is not monotone")
    cuts = []
    for i in np.nonzero(np.diff(vals))[0]:
        a, b = int(keys[i]), int(keys[i + 1])        # g(a) < g(b)
        va = int(vals[i])
        while b - a > 1:
            m = (a + b) // 2
            if int(np.asarray(g(_unord([m])))[0]) == va:
                a = m
            else:
                b = m
        cuts.append(b)
    out, start = [], klo
    for c in cuts + [khi + 1]:
        v = int(np.asarray(g(_unord([start])))[0])
        out.append((v, float(_unord([start])[0]), float(_unord([c - 1])[0])))
        start = c
    # merge equal neighbours (a grid change of two steps at once is split by the bisection)
    merged = []
    for v, a, b in out:
        if merged and merged[-1][0] == v:
            merged[-1] = (v, merged[-1][1], b)
        else:
            merged.append((v, a, b))
    return merged


def _split(lo: Q, hi: Q, n: int):
    """n equal closed parts of [lo, hi] (as real intervals; float32 inputs in [lo, hi] are covered)."""
    step = (hi - lo) / n
    return [(lo + i * step, lo + (i + 1) * step) for i in range(n)]


def _binades(lo: Q, hi: Q, n: int):
    """[lo, hi] with 0 < lo cut at the powers of two, each binade in n equal parts."""
    out = []
    a = lo
    while a < hi:
        b = min(Q(2) ** (flog2(a) + 1), hi)
        out += _split(a, b, n)
        a = b
    return out


# ============================================================================ the pairs

def _mirror(names):
    from . import pairmirror
    return pairmirror.module(names)


def _r():
    from . import roundonce
    return roundonce


# ---------------------------------------------------------------------------- exp

def _exp_k_runs(lo: float, hi: float):
    import numpy as np
    from . import pairmirror
    ns = _mirror(["exp"])
    return runs(lambda x: np.asarray(pairmirror.call(ns, "_ro_exp_pair", x)[2]), lo, hi)


def exp_core(k: int, X: Iv) -> Dict[str, object]:
    """The exp pair for float32 x in X, all with reduction integer k. Returns the enclosure of
    e^r (r = x - k ln 2), of the computed h + l (unscaled) and the bound on |h + l - e^r|.

    Reduction lemma (source lines r1 .. rl): k L1 is exact (L1 has 16 significant bits, |k| < 2^8);
    r1 = x - k L1 is exact (checked: both are multiples of g = min(ulp(x), 2^-16) and |r1| < 2^24 g);
    p2 + p2e = k L2 exactly; s + e0 = r1 - p2 exactly (two sum); t = RN(p2e + RN(k L3)),
    e1 = RN(e0 - t), rh + rl = s + e1 exactly (two sum). So rh + rl = x - k (L1 + L2 + L3) + d with
    |d| the three roundings, and |rh + rl - r| <= |k| |L - ln 2| + |d|.

    Final lemma (al = fma(ah, rl, al); h, l = fast two sum (ah, al)): h + l = V + ah rl + d4 with
    V = ah + al ~ P(rh), so with t = rl + (r - rh - rl):
    h + l - e^r = (V - P(rh)) + (P(rh) - e^rh) + rl (ah - e^rh) + d4 - e^rh (e^t - 1 - t)
                  - e^rh (r - rh - rl), and |e^t - 1 - t| <= t^2 / 2 * e^|t|."""
    R = _r()
    FC = R.FC
    L1, L2, L3 = (Q(FC[n]) for n in ("F_LN2_1", "F_LN2_2", "F_LN2_3"))
    kq = Q(k)
    if abs(k) >= 256:
        raise NotProven("|k| >= 2^8")
    kL1 = kq * L1
    r1 = X - kL1
    if k != 0:
        if X.mig() == 0:
            raise NotProven("x range with k != 0 holds 0")
        g = min(Q(2) ** (flog2(X.mig()) - 23), Q(1, 1 << 16))
        if not (r1.mag() < (1 << 24) * g and g >= Q(2) ** -149):
            raise NotProven("x - k L1 not exact")
    kL2 = abs(kq * L2)
    p2 = rnd(Iv(kq * L2))
    if not _two_prod_exact(Iv(kq), Iv(L2)):
        raise NotProven("k L2 product error")
    p2e = hu(kL2)
    s_ex = r1 - p2
    s = rnd(s_ex)
    e0 = hu(s_ex.mag())
    kl3 = abs(kq * L3)
    dA = hu(kl3)
    tm = p2e + kl3 + dA
    dB = hu(tm) if p2e and kl3 else Q(0)
    e1m = e0 + tm + dB
    dC = hu(e1m) if tm else Q(0)
    Ltot = L1 + L2 + L3
    red = abs(kq) * (LN2 - Ltot).mag() + dA + dB + dC
    Rr = X - kq * LN2                           # the exact reduced argument
    rhrl = Rr.widen(red)
    rh = rnd(rhrl)
    rl = hu(rhrl.mag())
    # Horner in rh: float32 terms from FAST_EXP_SPLIT, pairs below
    C = FC["F_EXP"]
    S = R.FAST_EXP_SPLIT
    true = [Iv(Q(1, math.factorial(n))) for n in range(len(C))]
    a = float_horner(var(rh), [(C[n][0], true[n]) for n in range(S, len(C))])
    V = pair_horner(a, [(C[n][0], C[n][1], true[n]) for n in range(S - 1, -1, -1)],
                    rh, rh, 0, Iv(0), False)
    # final: al2 = fma(ah, rl, al); h = ah + al2 (fast two sum)
    m = V.hi.mag() * rl + V.lo.mag()
    d4 = hu(m)
    d4 += f2s_err(V.hi, m + d4)
    erh = _exp_iv(rh)
    n_top = len(C)
    # Lagrange: |e^rh - sum_{n < n_top} rh^n / n!| <= |rh|^n_top / n_top! e^|rh|
    trunc = rh.mag() ** n_top / math.factorial(n_top) * _exp_iv(Iv(rh.mag())).hi
    t = rl + red
    err = (V.err + trunc + rl * (V.lo.mag() + V.err + trunc) + d4
           + erh.hi * (t * t / 2 * _exp_iv(Iv(t)).hi) + erh.hi * red)
    er = _exp_iv(Rr)
    H = er.widen(err)
    h = rnd(H)
    return {"er": er, "H": H, "err": err, "h": h, "l": hu(H.mag()), "rel": rel(err, er.lo)}


def derive_exp(parts: int = 6, lo: float = None, hi: float = None):
    """The exp pair's bound over its certified range (or [lo, hi]): pieces per run of k, split at r = 0."""
    R = _r()
    lo = R.FAST_EXP_LO if lo is None else lo
    hi = R.FAST_EXP_HI if hi is None else hi
    pieces = []
    for k, xa, xb in _exp_k_runs(lo, hi):
        for a, b in _k_parts(k, Q(xa), Q(xb), parts):
            res = exp_core(k, Iv(a, b))
            pieces.append((float(a), float(b), res["rel"], res["h"].mig()))
    return pieces


def _k_parts(k: int, lo: Q, hi: Q, parts: int, extra=()):
    """Pieces of a run of the exp reduction integer k: split where r = x - k ln 2 crosses 0 (so the
    pair's e^r stays on one side of 1, one float32 binade) and at the ``extra`` points, each part in
    ``parts`` pieces; around k = 0 by binades of |x| (``_zero_parts``). Any split is sound: the
    pieces only have to cover [lo, hi]."""
    if k == 0:
        return _zero_parts(lo, hi)
    cuts = sorted({c for c in [k * LN2.lo, *extra] if lo < c < hi})
    out = []
    for a, b in zip([lo] + cuts, cuts + [hi]):
        out += _split(a, b, parts)
    return out


def _zero_parts(lo: Q, hi: Q):
    """Pieces around 0: binades of |x| down to 2^-20 on each side, then one piece across 0."""
    t = Q(1, 1 << 20)
    out = [(-t, t)]
    if hi > t:
        out += _binades(t, hi, 2)
    if lo < -t:
        out += [(-b, -a) for a, b in _binades(t, -lo, 2)]
    return out


# ---------------------------------------------------------------------------- log

_SQ2_32 = 1.4142135381698608          # the float32 the source compares m with


def log_core(M: Iv) -> Dict[str, object]:
    """log m = 2 s Q(s^2), s = (m - 1) / (m + 1), for float32 m in M (inside (S/2, S], m != 1).

    Division lemma: gh + gl = m + 1 exactly (fast two sum, 1 >= m by exponent); rem1 = f - sh gh is
    exact (the remainder of a correctly rounded quotient: a multiple of ulp(sh) ulp(gh) below
    ulp(sh) |gh| / 2, so of at most 24 bits); rem2 = RN(rem1 - sh gl); sl = RN(rem2 / gh). With
    g = gh + gl: sh + sl - f / g = rem2 gl / (gh g) + d1 / g + d2.
    Square: zh + zl = (sh + sl)^2 - sl^2 + d3 (zl = RN(2 sh sl + (sh^2 - zh)), the inner part exact).
    Product: mh + ml = 2 (sh + sl) V - 2 sl al + d (the M lines), so
    |M - log m| <= 2 |S - s| |V| + 2 |s| err_V + 2 |sl| |al| + |d| + 2 |s| T, T the series tail."""
    R = _r()
    F = M - 1
    G = M + 1
    if not _fast2sum_ok(Iv(1), M):
        raise NotProven("m + 1 fast two sum")
    gh = rnd(G)
    gl = hu(G.mag())
    q = F / gh
    sh = rnd(q)
    if not _two_prod_exact(sh, gh):
        raise NotProven("division remainder")
    rem1 = hu(q.mag()) * gh.mag()
    m = rem1 + sh.mag() * gl
    d1 = hu(m)
    rem2 = m + d1
    ql = rem2 / gh.mig()
    d2 = hu(ql)
    sl = ql + d2
    s_id = Iv((M.lo - 1) / (M.lo + 1), (M.hi - 1) / (M.hi + 1))      # increasing in m
    Es = rem2 * gl / (gh.mig() * G.mig()) + d1 / G.mig() + d2
    S = s_id.widen(Es)
    # zh = RN(sh * sh), zl = RN(fma(sh2, sl, fma(sh, sh, -zh)))
    if not _two_prod_exact(sh, sh):
        raise NotProven("sh^2 product error")
    sq = Iv(sh.mig() ** 2, sh.mag() ** 2)
    zh = rnd(sq)
    m5 = 2 * sh.mag() * sl + hu(sq.mag())
    d3 = hu(m5)
    zl = m5 + d3
    z_id = Iv(s_id.mig() ** 2, s_id.mag() ** 2)
    errZ = Es * (S.mag() + s_id.mag()) + sl * sl + d3
    C = R.FC["F_LOG"]
    Sp = R.FAST_LOG_SPLIT
    true = [Iv(Q(1, 2 * n + 1)) for n in range(len(C))]
    zav = AV(zh, z_id, errZ + zl)
    a = float_horner(zav, [(C[n][0], true[n]) for n in range(Sp, len(C))])
    V = pair_horner(a, [(C[n][0], C[n][1], true[n]) for n in range(Sp - 1, -1, -1)],
                    zh, z_id, errZ, Iv(-zl, zl), False)
    # p = RN(sh2 ah); pe = fma(sh2, ah, -p); pe = fma(sh2, al, pe); pe = fma(sl*2, ah, pe); mh, ml
    sh2 = Iv(2) * sh
    p_ex = sh2 * V.hi
    p = rnd(p_ex)
    pe0 = hu(p_ex.mag())
    dd = Q(0)
    if not _two_prod_exact(sh2, V.hi):
        dd += hu(pe0)
        pe0 += hu(pe0)
    m6 = sh2.mag() * V.lo.mag() + pe0
    d6 = hu(m6)
    m7 = 2 * sl * V.hi.mag() + m6 + d6
    d7 = hu(m7)
    d7 += f2s_err(p, m7 + d7)
    zmax = z_id.mag()
    tail = zmax ** len(C) / (2 * len(C) + 1) / (1 - zmax)
    errM = (2 * Es * V.s.mag() + 2 * s_id.mag() * V.err + 2 * sl * V.lo.mag() + dd + d6 + d7
            + 2 * s_id.mag() * tail)
    # log m: 2 s Q(z), Q(z) in [1, 1 / (1 - z)] for 0 <= z < 1 (terms z^n / (2n + 1) <= z^n)
    lm = Iv(2) * s_id * Iv(1, 1 / (1 - zmax))
    Mv = lm.widen(errM)
    mh = rnd(Mv)
    ml = hu(Mv.mag())
    return {"lm": lm, "errM": errM, "M": Mv, "mh": mh, "ml": ml, "s": s_id}


def log_final(core, ex: int) -> Q:
    """Relative bound of h + l for x = m 2^ex (the lines from ``ef`` on). With u = ex L1 (exact),
    v + ve = ex L2 (error free product), the two sums (u, v), (s, mh), (t, e) exact:
    h + l = ex (L1 + L2 + L3) + mh + ml + d, d the roundings of ex L3, ml + ve, (ml + ve) + ex L3,
    e0 + e1 and (e0 + e1) + lo (each 0 when an operand is exactly 0)."""
    R = _r()
    L1, L2, L3 = (Q(R.FC[n]) for n in ("F_LN2_1", "F_LN2_2", "F_LN2_3"))
    e = Q(ex)
    lm, errM, mh, ml = core["lm"], core["errM"], core["mh"], core["ml"]
    if ex == 0:
        # u = v = ve = 0, every sum adds an exact 0: h + l = mh + ml
        err = errM
        fmin = (2 * core["s"]).mig()           # |log m| >= 2 |s|
        return rel(err, fmin)
    u = abs(e * L1)
    v_ex = abs(e * L2)
    v = v_ex + hu(v_ex)
    if not _two_prod_exact(Iv(e), Iv(L2)):
        raise NotProven("ex L2")
    ve = hu(v_ex)
    l3 = abs(e * L3)
    da = hu(l3)
    mb = ml + ve
    db = hu(mb)
    mc = mb + db + l3 + da
    dc = hu(mc)
    lo = mc + dc
    s1 = u + v
    s1 = s1 + hu(s1)
    e0 = hu(s1)
    t = s1 + mh.mag()
    t = t + hu(t)
    e1 = hu(t)
    md = e0 + e1
    dd = hu(md)
    me = md + dd + lo
    de = hu(me)
    err = abs(e) * (LN2 - (L1 + L2 + L3)).mag() + errM + da + db + dc + dd + de
    lx = e * LN2 + lm
    return rel(err, lx.mig())


def _log_m_pieces(parts: int):
    """float32 m of the source's range (S/2, S], as real pieces, excluding m = 1."""
    S = Q(_SQ2_32)
    lo_m = (S + Q(1, 1 << 23)) / 2         # the next float32 above S, halved
    pos = [(1 + a, 1 + b) for a, b in _binades(Q(1, 1 << 23), S - 1, parts)]
    neg = [(1 - b, 1 - a) for a, b in _binades(Q(1, 1 << 24), 1 - lo_m, parts)]
    return neg + pos


def derive_log(parts: int = 4):
    """The log pair's bound over every positive normal float32: pieces per binade of m."""
    pieces = []
    for a, b in _log_m_pieces(parts):
        core = log_core(Iv(a, b))
        worst, wex = Q(0), None
        exs = range(-126, 128) if a >= 1 else range(-125, 129)
        for ex in exs:
            r_ = log_final(core, ex)
            if r_ > worst:
                worst, wex = r_, ex
        pieces.append((float(a), float(b), worst, wex))
    # m = 1 (x a power of two, x != 1): s = 0, every step of the m part is exactly 0
    core1 = {"lm": Iv(0), "errM": Q(0), "M": Iv(0), "mh": Iv(0), "ml": Q(0), "s": Iv(0)}
    worst = max(log_final(core1, ex) for ex in range(-126, 128) if ex != 0)
    pieces.append((1.0, 1.0, worst, None))
    return pieces


# ---------------------------------------------------------------------------- erf and tanh

def _square_pair(B: Iv):
    """zh = RN(b b), zl = fma(b, b, -zh): zh + zl = b^2 exactly (error free product, checked)."""
    if not _two_prod_exact(B, B):
        raise NotProven("b^2 product error")
    sq = Iv(B.mig() ** 2, B.mag() ** 2)
    zh = rnd(sq)
    zl = hu(sq.mag())
    return zh, Iv(-zl, zl), sq


def _times_b(V: AP, B: Iv):
    """p = RN(ah b); pe = fma(ah, b, -p); pe = fma(al, b, pe): p + pe = (ah + al) b + d."""
    p_ex = V.hi * B
    p = rnd(p_ex)
    pe0 = hu(p_ex.mag())
    d = Q(0)
    if not _two_prod_exact(V.hi, B):
        d += hu(pe0)
        pe0 += hu(pe0)
    m = V.lo.mag() * B.mag() + pe0
    d1 = hu(m)
    return p, m + d1, d + d1


def erf_small_core(B: Iv) -> Q:
    """erf(a), 2^-40 <= a < 0.75: 2/sqrt(pi) a S(a^2), S(t) = sum (-1)^n t^n / (n! (2n + 1)).
    After the pair steps: (p, pe) = V b + d (times b), then (q, qe) by 2/sqrt(pi) as the pair
    (kh, kl): q + qe = (p + pe)(kh + kl) - pe kl + d', fast two sum to (h, l). The tail of the
    alternating series with decreasing terms (t < 1) is at most its first omitted term."""
    R = _r()
    EC = R.EC
    zh, zl, sq = _square_pair(B)
    Cs = EC["ERF_SMALL"]
    sp = R.FAST_ERF_SMALL_PAIR
    true = [Iv(Q((-1) ** n, math.factorial(n) * (2 * n + 1))) for n in range(len(Cs))]
    a = float_horner(AV(zh, sq, zl.mag()), [(Cs[n][0], true[n]) for n in range(sp, len(Cs))])
    V = pair_horner(a, [(Cs[n][0], Cs[n][1], true[n]) for n in range(sp - 1, -1, -1)], zh, sq, 0, zl, False)
    p, pe, dB = _times_b(V, B)
    errB = B.mag() * V.err + dB
    kh, kl = EC["K2"]
    q_ex = p * Q(kh)
    q = rnd(q_ex)
    qe0 = hu(q_ex.mag())
    d = Q(0)
    if not _two_prod_exact(p, Iv(Q(kh))):
        d += hu(qe0)
        qe0 += hu(qe0)
    m1 = p.mag() * abs(Q(kl)) + qe0
    d1 = hu(m1)
    m2 = pe * abs(Q(kh)) + m1 + d1
    d2 = hu(m2)
    d2 += f2s_err(q, m2 + d2)
    Kp = Q(kh) + Q(kl)
    bV = B * V.ideal
    tmax = sq.mag()
    n = len(Cs)
    tail = tmax ** n / (math.factorial(n) * (2 * n + 1))
    err = (errB * abs(Kp) + bV.mag() * (K2 - Kp).mag() + pe * abs(Q(kl)) + d + d1 + d2
           + K2.hi * B.mag() * tail)
    fmin = K2.lo * B.lo * (1 - B.lo ** 2 / 3)
    return rel(err, fmin)


def _hermite(n: int) -> List[int]:
    """Coefficients (lowest first) of the physicists' Hermite polynomial H_n."""
    h0, h1 = [1], [0, 2]
    if n == 0:
        return h0
    for k in range(1, n):
        nxt = [0] + [2 * c for c in h1]
        for i, c in enumerate(h0):
            nxt[i] -= 2 * k * c
        h0, h1 = h1, nxt
    return h1


def _poly_iv(coefs, X: Iv) -> Iv:
    acc = Iv(coefs[-1])
    for c in reversed(coefs[:-1]):
        acc = acc * X + c
    return acc


def _erf_point(c: Q) -> Iv:
    """erf(c), c > 0: 2/sqrt(pi) e^(-c^2) c sum (2c^2)^n / (2n+1)!!, positive terms; the tail after
    term N is below term_N r / (1 - r), r = 2 c^2 / (2N + 3) once r < 1."""
    s, term, n = Q(0), c, 0
    while True:
        s += term
        n += 1
        term = term * 2 * c * c / (2 * n + 1)
        r = 2 * c * c / (2 * n + 3)
        if r < Q(1, 2) and term < Q(1, 1 << 200):
            break
    tail = term / (1 - r)
    return K2 * _exp_neg(c * c) * Iv(s, s + tail)


_ERF_TRUE: Dict[int, list] = {}


def erf_centre_coefs(j: int) -> List[Iv]:
    """Enclosures of the Taylor coefficients erf^(n)(c) / n! at c = 1 + j/2, n = 0..FAST_ERF_DEG:
    erf'(x) = 2/sqrt(pi) e^(-x^2) and d^m/dx^m e^(-x^2) = (-1)^m H_m(x) e^(-x^2)."""
    if j not in _ERF_TRUE:
        R = _r()
        c = 1 + Q(j, 2)
        e = _exp_neg(c * c)
        co = [_erf_point(c)]
        for n in range(1, R.FAST_ERF_DEG + 1):
            hn = sum(Q(k) * c ** i for i, k in enumerate(_hermite(n - 1)))
            co.append(K2 * e * Q((-1) ** (n - 1)) * hn / math.factorial(n))
        _ERF_TRUE[j] = co
    return _ERF_TRUE[j]


def _erf_j(a):
    """The source's piece index jf for float32 a in [0.75, 4) (NumPy float32, the same operations:
    w = min(max(a, 0.75), 3.9999997615814209); floor(RN(RN(w 2) - 1.5)) clamped to [0, 6])."""
    import numpy as np
    R = _r()
    a = np.asarray(a, dtype=np.float32)
    w = np.minimum(np.maximum(a, np.float32(0.75)), np.float32(3.9999997615814209))
    jf = np.floor(w * np.float32(2.0) - np.float32(1.5))
    return np.minimum(np.maximum(jf, np.float32(0.0)), np.float32(R.FAST_ERF_PIECES - 1)).astype(np.int64)


def erf_big_core(j: int, A: Iv) -> Q:
    """erf(a) for float32 a in A, all in piece j: u = a - c exact (Sterbenz, c/2 <= a <= 2c), the
    Taylor polynomial of degree FAST_ERF_DEG at c (float32 Horner above FAST_ERF_PAIR, two sum pair
    steps below) and its Lagrange remainder |u|^17 / 17! max |erf^(17)|, erf^(17) = 2/sqrt(pi)
    H_16 e^(-x^2)."""
    R = _r()
    c = 1 + Q(j, 2)
    if not (c / 2 <= A.lo and A.hi <= 2 * c):
        raise NotProven("u = a - c not exact")
    U = A - c
    P = R.EC["ERF_PIECES"][j]
    true = erf_centre_coefs(j)
    sp = R.FAST_ERF_PAIR
    a = float_horner(var(U), [(P[n][0], true[n]) for n in range(sp, len(P))])
    V = pair_horner(a, [(P[n][0], P[n][1], true[n]) for n in range(sp - 1, -1, -1)], U, U, 0, Iv(0), True)
    deg = R.FAST_ERF_DEG
    Xi = Iv(c - U.mag(), c + U.mag())
    hmax = _poly_iv([Q(k) for k in _hermite(deg)], Xi).mag()
    lo_x = Xi.lo
    trunc = U.mag() ** (deg + 1) / math.factorial(deg + 1) * K2.hi * hmax * _exp_neg(lo_x * lo_x).hi
    err = V.err + trunc
    fmin = _erf_point(A.lo).lo
    return rel(err, fmin)


def tanh_small_core(B: Iv) -> Q:
    """tanh(a), 2^-40 <= a < 0.25: a sum tau_k a^(2k) with tau_k from the Bernoulli numbers (exact
    rationals). |tau_k| = 2 (4^n - 1) zeta(2n) / pi^(2n) < 3 (4 / pi^2)^n (n = k + 1), so the tail
    after k = 10 is below 3 (4/pi^2)^12 t^11 / (1 - 4 t / pi^2); tanh(a) >= a - a^3 / 3."""
    R = _r()
    T = R.EC["TANH_SMALL"]
    zh, zl, sq = _square_pair(B)
    sp = R.FAST_TANH_PAIR
    Bn = [Q(1)]
    for mm in range(1, 2 * len(T) + 2):
        Bn.append(-sum(math.comb(mm + 1, k) * Bn[k] for k in range(mm)) / (mm + 1))
    true = []
    for k in range(len(T)):
        n = k + 1
        true.append(Iv(Q(2 ** (2 * n) * (2 ** (2 * n) - 1), math.factorial(2 * n)) * Bn[2 * n]))
    a = float_horner(AV(zh, sq, zl.mag()), [(T[n][0], true[n]) for n in range(sp, len(T))])
    V = pair_horner(a, [(T[n][0], T[n][1], true[n]) for n in range(sp - 1, -1, -1)], zh, sq, 0, zl, False)
    p, pe, dB = _times_b(V, B)
    dB += f2s_err(p, pe)
    q4 = 4 / PI.lo ** 2
    t = sq.mag()
    n = len(T)
    tail = 3 * q4 ** (n + 1) * t ** n / (1 - q4 * t)
    err = B.mag() * V.err + dB + B.mag() * tail
    fmin = B.lo - B.lo ** 3 / 3
    return rel(err, fmin)


def _div_pair(nh: Iv, ne, dh: Iv, de, add_ne: bool = True):
    """qh = div_rn(nh, dh); r = fma(-qh, dh, nh) (exact remainder); r = fma(-qh, de, r + ne);
    ql = div_rn(r, dh); (qh, ql) normalized by a fast two sum. With N = nh + ne, D = dh + de:
    qh + ql - N / D = r3 de / (dh D) + d_c + (d_a + d_b) / D. Returns (bound, qh, ql bound)."""
    q = nh / dh
    qh = rnd(q)
    if not _two_prod_exact(qh, dh):
        raise NotProven("division remainder")
    r1 = hu(q.mag()) * dh.mag()
    ma = r1 + ne
    da = hu(ma) if add_ne else Q(0)       # sigmoid: no ne, r = fma(-qh, de, r) directly
    mb = ma + da + qh.mag() * de
    db = hu(mb)
    r3 = mb + db
    mc = r3 / dh.mig()
    dc = hu(mc)
    ql = mc + dc
    dq = f2s_err(qh, ql)
    Dmin = dh.mig() - de
    return r3 * de / (dh.mig() * Dmin) + dc + (da + db) / Dmin + dq, qh, ql


def tanh_big_core(k: int, X: Iv) -> Q:
    """tanh(a) for a = -x/2, float32 x in X (the exp pair's argument -2a, reduction integer k):
    E = (eh + el) 2^k (eh scaled exactly, a normal result; el scaled with at most 2^-150 error),
    N = nh + ne = 1 - E + d1 (two sum of 1 - eh, then ne = RN(te - el)), D = 1 + E + d2 likewise,
    the pair quotient (``_div_pair``), and N/D - n/d = (eps_N d - n eps_D) / (D d)."""
    ex = exp_core(k, X)
    sc = Q(2) ** k
    E_true = ex["er"] * sc
    Ee = ex["err"] * sc + Q(2) ** -150
    eh = ex["h"] * sc
    if eh.mig() < Q(2) ** -126:
        raise NotProven("scaled e^(-2a) not normal")
    el = ex["l"] * sc + Q(2) ** -150
    n_ex = 1 - eh
    nh = rnd(n_ex)
    te = hu(n_ex.mag())
    d1 = hu(te + el)
    ne = te + el + d1
    d_ex = 1 + eh
    dh = rnd(d_ex)
    td = hu(d_ex.mag())
    d2 = hu(td + el)
    de = td + el + d2
    qerr, qh, ql = _div_pair(nh, ne, dh, de)
    epsN = Ee + d1
    epsD = Ee + d2
    n_i = 1 - E_true
    d_i = 1 + E_true
    Dmin = d_i.mig() - epsD
    nd = (epsN * d_i.mag() + n_i.mag() * epsD) / (Dmin * d_i.mig())
    err = qerr + nd
    fmin = (n_i / d_i).mig()
    return rel(err, fmin)


def derive_erf(parts: int = 4):
    """The erf pair's bound on [2^-40, 4): the small series below 0.75, then per centre."""
    R = _r()
    pieces = []
    for a, b in _binades(Q(R.FAST_TINY), Q(3, 4), parts):
        pieces.append((float(a), float(b), erf_small_core(Iv(a, b)), "small"))
    for j, xa, xb in runs(_erf_j, 0.75, 3.9999997615814209):
        for a, b in _split(Q(xa), Q(xb), 2 * parts):
            pieces.append((float(a), float(b), erf_big_core(j, Iv(a, b)), j))
    return pieces


def derive_tanh(parts: int = 4):
    """The tanh pair's bound on [2^-40, 10): the series below 0.25, then the exp quotient per run of k."""
    R = _r()
    pieces = []
    for a, b in _binades(Q(R.FAST_TINY), Q(1, 4), parts):
        pieces.append((float(a), float(b), tanh_small_core(Iv(a, b)), "small"))
    # a in [0.25, 10): the exp pair runs on x = -2a in (-20, -0.5]
    for k, xa, xb in _exp_k_runs(-20.0, -0.5):
        for a, b in _k_parts(k, Q(xa), Q(xb), parts):
            pieces.append((float(-b / 2), float(-a / 2), tanh_big_core(k, Iv(a, b)), k))
    return pieces


# ---------------------------------------------------------------------------- rsqrt and sigmoid

def _sqrt_dn(q: Q) -> Q:
    """A rational at most sqrt(q), q >= 0, within 2^-100 relative."""
    if q == 0:
        return Q(0)
    sh = 2 * (110 - flog2(q) // 2)
    n = q * Q(2) ** sh
    return Q(math.isqrt(n.numerator // n.denominator), 1) / Q(2) ** (sh // 2)


def _sqrt_iv(X: Iv) -> Iv:
    lo = _sqrt_dn(X.lo)
    hi = _sqrt_dn(X.hi)
    hi = hi + hi * Q(1, 1 << 100) + Q(1, 1 << 200)
    while hi * hi < X.hi:
        hi += hi * Q(1, 1 << 100)
    return Iv(lo, hi)


U32 = Q(1, 1 << 24)


def rsqrt_core(M: Iv) -> Q:
    """rsqrt(m), float32 m in M inside [1, 4) (the result is then scaled by 2^-j exactly).

    sq = RN(sqrt m) = sqrt(m)(1 + a) and y = RN(1/sq) = (1 + b)/sq with |a|, |b| <= 2^-24, so
    m y^2 = ((1 + b)/(1 + a))^2 and eps = 1 - m y^2 lies in a fixed interval, |eps| < 2^-21.8.
    yy + yye = y^2 exactly (error free product); t1 = RN(1 - m yy) = RN(eps + m yye);
    t2 = RN(t1 - m yye) = eps + d1 + d2. Then c = RN(t RN(0.375 t + 0.5)) ~ eps/2 + 3 eps^2/8,
    l0 = RN(y c), (h, l) = fast two sum (y, l0): h + l = y + l0. With 1/sqrt(m) = y (1 - eps)^(-1/2)
    and (1 - e)^(-1/2) = 1 + e/2 + 3e^2/8 + r, |r| <= |e|^3 / (1 - |e|) (coefficients <= 1):
    |h + l - 1/sqrt(m)| <= |l0 - y (eps/2 + 3 eps^2/8)| + |y| |r|."""
    ep_lo = 1 - ((1 + U32) / (1 - U32)) ** 2
    ep_hi = 1 - ((1 - U32) / (1 + U32)) ** 2
    EPS = Iv(ep_lo, ep_hi)
    S = _sqrt_iv(M)
    sq = rnd(S)
    yq = sq.recip()
    Y = rnd(yq)
    if not _two_prod_exact(Y, Y):
        raise NotProven("y^2 product error")
    y2 = Iv(Y.mig() ** 2, Y.mag() ** 2)
    yy = rnd(y2)
    yye = hu(y2.mag())
    m1 = EPS.mag() + M.mag() * yye
    d1 = hu(m1)
    d2 = hu(EPS.mag() + d1)
    t = AV(EPS.widen(d1 + d2), EPS, d1 + d2)
    g = fma(t, const(0.375, Iv(Q(3, 8))), const(0.5, Iv(Q(1, 2))))
    c = mul(t, g)
    l0 = mul(var(Y), c)
    d = f2s_err(Y, l0.comp.mag())
    e = EPS.mag()
    r = e ** 3 / (1 - e)
    err = l0.err + d + Y.mag() * r
    fmin = _sqrt_iv(M).recip().lo
    return rel(err, fmin)


def derive_rsqrt(parts: int = 16):
    """The rsqrt pair's bound over every positive normal float32: pieces of m in [1, 4)."""
    pieces = []
    for a, b in _binades(Q(1), Q(4), parts):
        pieces.append((float(a), float(b), rsqrt_core(Iv(a, b)), None))
    return pieces


def sigmoid_core(k: int, T: Iv) -> Q:
    """sigmoid(x) 2^k = 1 / (2^-k + e^r) for float32 t = -x in T (exp pair argument, reduction k).
    dh + te = c + eh exactly (two sum, c = 2^-k), de = RN(te + el): D = c + eh + el + d1 and
    |D - (c + e^r)| <= err_E + d1; then the pair quotient 1 / D (``_div_pair`` with no ne)."""
    ex = exp_core(k, T)
    c = Q(2) ** -k
    eh, el = ex["h"], ex["l"]
    d_ex = eh + c
    dh = rnd(d_ex)
    # the two sum's error: at most half an ulp, and at most the smaller operand (eh itself is a
    # float32 candidate for RN(c + eh), and c one when c is the larger)
    te = min(hu(d_ex.mag()), min(c, eh.mag()))
    d1 = hu(te + el)
    de = te + el + d1
    qerr, qh, ql = _div_pair(Iv(1), Q(0), dh, de, add_ne=False)
    Di = ex["er"] + c
    epsD = ex["err"] + d1
    Dmin = Di.mig() - epsD
    err = qerr + epsD / (Dmin * Di.mig())
    fmin = Di.recip().lo
    return rel(err, fmin)


def derive_sigmoid(parts: int = 4):
    """The sigmoid pair's bound on [-87, 32]: pieces per run of k, split where 2^-k + e^r crosses 1."""
    R = _r()
    pieces = []
    # t = -x for x in [FAST_SIGMOID_LO, FAST_SIGMOID_HI] (the small x band and the exceptions are
    # excluded from the certified range by the source; covering them too is harmless)
    for k, ta, tb in _exp_k_runs(-R.FAST_SIGMOID_HI, -R.FAST_SIGMOID_LO):
        # also where 2^-k + e^r crosses 1 (r = ln(1 - 2^-k)), so D stays in one binade
        extra = [k * LN2.lo + Q(math.log1p(-2.0 ** -k))] if k >= 1 else []
        for a, b in _k_parts(k, Q(ta), Q(tb), parts, extra):
            pieces.append((float(-b), float(-a), sigmoid_core(k, Iv(a, b)), k))
    return pieces


# ============================================================================ results

DERIVATIONS = {
    "exp": (derive_exp, {"parts": 3}),
    "log": (derive_log, {"parts": 4}),
    "erf": (derive_erf, {"parts": 4}),
    "tanh": (derive_tanh, {"parts": 3}),
    "rsqrt": (derive_rsqrt, {"parts": 16}),
    "sigmoid": (derive_sigmoid, {"parts": 3}),
}


def pair_text(name: str) -> str:
    """The generated source the derivation of ``name`` analyses: its ``_ro_<name>_pair`` function,
    and for tanh and sigmoid also ``_ro_exp_pair`` (they call it). The certificate constant is not
    part of it (it lives in the wrapper ``_ro_<name>``)."""
    R = _r()

    def one(n):
        src = R._fast_triton(n)
        return src.split(f"\n\n\n@triton.jit\ndef _ro_{n}(x):")[0]
    text = one(name)
    if name in ("tanh", "sigmoid"):
        text = one("exp") + "\n" + text
    return text


def pair_sha256(name: str) -> str:
    """SHA256 of the analysed generated pair text (pair_text), recorded in RECORDED."""
    return hashlib.sha256(pair_text(name).encode()).hexdigest()


def derive(name: str) -> Dict[str, object]:
    """Run the derivation of one pair: the largest relative bound over all pieces (an exact
    rational rounded up), the piece where it is reached, the piece count and how many fast two sums
    the enclosures could not show exact (their error is in the bound)."""
    fn, kw = DERIVATIONS[name]
    F2S_INEXACT[0] = 0
    pieces = fn(**kw)
    worst = max(pieces, key=lambda p: p[2])
    bound = _out(Q(worst[2]), True)
    return {"function": name, "bound": bound, "bound_log2": math.log2(bound), "pieces": len(pieces),
            "worst_piece": [worst[0], worst[1]], "fast_two_sums_counted": F2S_INEXACT[0],
            "pair_sha256": pair_sha256(name), "all": pieces}


def cert_bound(D) -> float:
    """The float32 certificate constant B for a proven relative bound D: the smallest float32 with
    3 significant bits such that D (1 + 2^-24) / (1 - D) <= B (1 - 2^-24) (``certificate_covers``)."""
    D = Q(D)
    need = D * (1 + U32) / ((1 - D) * (1 - U32))
    e = flog2(need)
    for m in (4, 5, 6, 7, 8):
        b = Q(m, 4) * Q(2) ** e
        if b >= need:
            return float(b)
    raise AssertionError


def certificate_covers(D, B) -> bool:
    """True when the certificate ``_ro_sure(h, l, B)`` is sound for a pair whose relative error is
    at most D. Lemma: _ro_sure passes only if RN(|l| + RN(|h| B)) < hs, hs the half spacing on l's
    side of h (a power of two); RN is monotone and keeps hs, so |l| + RN(|h| B) < hs, and
    RN(|h| B) >= |h| B (1 - 2^-24) while |h| B is normal (|h| >= 2^-70 on every certified range,
    B >= 2^-50). With |v - f| <= D |f|, v = h + l, |f| <= |h| (1 + 2^-24) / (1 - D), so
    D |f| <= B (1 - 2^-24) |h| and f lies strictly inside h's rounding interval on l's side; on the
    other side D |f| < 2^-26 |h| is below the smaller half spacing, 2^-25 |h|. So RN32(f) = h."""
    D, B = Q(D), Q(B)
    return (D * (1 + U32) / (1 - D) <= B * (1 - U32)) and B <= Q(1, 1 << 26) and B >= Q(1, 1 << 50)


# The derivation's results for the generated source on record (``derive``; the slow tests of
# tests/test_pairbound.py rerun it and compare): bound = the proven relative bound D rounded up to a
# float64, cert = cert_bound(D) (roundonce.DERIVED_CERT), pair_sha256 = the analysed source.
RECORDED = {
    "exp": {"bound": float.fromhex("0x1.4eac12678ef3ep-46"), "bound_log2": -45.613, "cert": 2.1316282072803006e-14,
            "pieces": 1595, "pair_sha256": "7442d3aeb84cfb847c18850fdcfe4ddda023634b28821f374810c45f580e88bd"},
    "log": {"bound": float.fromhex("0x1.3e3bcad745f20p-44"), "bound_log2": -43.686, "cert": 7.105427357601002e-14,
            "pieces": 181, "pair_sha256": "6c3fbea54a0f944da24ecec9c85c656e0c56239ed7af4588ae77f3ee9ba6cae4"},
    "erf": {"bound": float.fromhex("0x1.436b838388d73p-45"), "bound_log2": -44.663, "cert": 4.263256414560601e-14,
            "pieces": 216, "pair_sha256": "09e398196c260202e4ce46edd8176b30aa42557d5af4b353047959e00a8db7eb"},
    "tanh": {"bound": float.fromhex("0x1.24262c7273256p-44"), "bound_log2": -43.809, "cert": 7.105427357601002e-14,
            "pieces": 285, "pair_sha256": "a7e45da04ca70c69d3bebe879a0d758801cf96ec3ab73ee25a93778a1ef496e1"},
    "rsqrt": {"bound": float.fromhex("0x1.49d940644a67fp-45"), "bound_log2": -44.634, "cert": 4.263256414560601e-14,
            "pieces": 32, "pair_sha256": "754a09566d799395428909b4a98ffa7b7579ede46d2863b538079b885a00d3ef"},
    "sigmoid": {"bound": float.fromhex("0x1.c2a5f442b87e4p-45"), "bound_log2": -44.184, "cert": 5.684341886080802e-14,
            "pieces": 1478, "pair_sha256": "05451f069ff7a3da86d70c4f73825c68885c8d0a8ae2684f54104ab8420da4d7"},
}
