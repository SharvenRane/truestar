"""Importer lowerings of erfc, lgamma and digamma onto existing IR ops (coverage 3, 2026-11-28).

No new IR op, so the float64 reference, the derivative rules and the kernels are the existing ones.
The coefficients are our own fits (scripts/fit_special_functions.py, 60 digit arithmetic).

* ``erfc``: 1 - erf(x) below 1/2. From 1/2 on exp(-x^2) P(s) / (1 + 2x) with s = 7 / (x + 3) - 1 in
  (-1, 1], so the tail keeps its relative accuracy down to the underflow. exp(-x^2) is
  exp(-z^2) exp(-(x - z)(x + z)) with z = x cut to 1/16, whose square is exact: the rounding of x^2
  alone costs 500 units in the last place at x = 26.
* ``lgamma`` of a = abs(x): on [1, 3) u (u + 1) P(u) with u = a - 2, which is exact, so the zeros at 1
  and 2 keep relative accuracy; below 1 the value at a + 1 less log(a); on [3, 8) the value at
  a - k plus the log of (a - 1) ... (a - k), all terms positive; from 8 Stirling's series. Below zero
  the reflection log(pi / abs(sin(pi r))) - lgamma(1 + a), r = a less an integer, exact.
* ``digamma`` the same way, with (a - r0) Q(u) on [1, 3), r0 the positive root held in two parts, so
  the value near the root keeps relative accuracy; below zero digamma(1 + a) + pi cot(pi r).

On the negative axis both functions have a zero between each pair of poles; there the two terms of
the reflection cancel and the error is absolute (about 1e-15 of the larger term), not relative.
"""

from __future__ import annotations

import math

from .core import Value
from .importer import aten
from .importer_current import _floatv, _stored, floor_value
from .importer_extra import _f, _op

ERFC = (
    1.2329951186255526, 0.12216847723549219, -0.003496013513368038,
    -0.0466545853467421, -0.04180651066502489, -0.02280179959886874,
    -0.008073603938175784, -0.001392061249454098, 0.00024740376448686123,
    0.00019788759716667242, 1.7479106593904733e-05, -1.8863222935535367e-05,
    -4.577269092079202e-06, 1.9136503491626945e-06, 7.238739104902653e-07,
    -2.410820745924068e-07, -1.0511438493965513e-07, 3.8721429616343525e-08,
    1.448219496903576e-08, -7.211389633963752e-09, -1.7665958819602618e-09,
    1.336870386119782e-09, 1.6242483762069316e-10, -2.0194772612135376e-10,
    -7.839796597428872e-12, 1.7273984377393314e-11,
)
LGAMMA = (
    0.42278433509846713, -0.10031730167435392, 0.032965000621155836,
    -0.012384192193371299, 0.004998641164696715, -0.002108130833954658,
    0.0009153769222717087, -0.00040570739753732597, 0.0001825526387211675,
    -8.30951258765637e-05, 3.816889305732298e-05, -1.766168035172593e-05,
    8.222164230016273e-06, -3.847299775488993e-06, 1.8082209960847713e-06,
    -8.530588921679552e-07, 4.033299153431353e-07, -1.9135383548164654e-07,
    9.216002892648523e-08, -4.417937653643152e-08, 1.9122592347208117e-08,
    -8.85673983156576e-09, 6.950364235408589e-09, -3.6527367497672266e-09,
    -8.83068874937703e-10, 6.503899924558798e-10, 1.5065893444238337e-09,
    -8.356672299780578e-10, -4.3369551935947436e-10, 2.407947451986785e-10,
    1.1443096735005408e-10, -5.949586068189167e-11,
)
DIGAMMA = (
    0.7853075386041053, -0.2607389546830014, 0.10899991701762839,
    -0.049551032917673925, 0.023447309597566905, -0.011338432553257146,
    0.0055522541759602554, -0.0027395728854161324, 0.0013581421200416438,
    -0.0006753133354705331, 0.0003364330195220022, -0.00016781550126021382,
    8.377584523023742e-05, -4.184436676050535e-05, 2.0907146382172207e-05,
    -1.0448576834669518e-05, 5.22510019034254e-06, -2.612682919727492e-06,
    1.299101230857619e-06, -6.47944957592456e-07, 3.3942031117345956e-07,
    -1.723853722447111e-07, 6.088036998741216e-08, -2.7005185457868396e-08,
    4.431471473545576e-08, -2.5362604667289022e-08, -1.4812831980139014e-08,
    9.525045656289954e-09, 1.2694050539722018e-08, -7.286314222339352e-09,
    -3.821034498917867e-09, 2.1609946459156967e-09, 8.45745562640674e-10,
    -4.532336432167383e-10,
)
STIRLING = (
    0.08333333333333333, -0.002777777777777778, 0.0007936507936507937,
    -0.0005952380952380953, 0.0008417508417508417, -0.0019175269175269176,
    0.00641025641025641, -0.029550653594771242, 0.17964437236883057,
    -1.3924322169059011, 13.402864044168393,
)
PSI_TAIL = (
    0.08333333333333333, -0.008333333333333333, 0.003968253968253968,
    -0.004166666666666667, 0.007575757575757576, -0.021092796092796094,
    0.08333333333333333, -0.4432598039215686, 3.0539543302701198,
    -26.456212121212122, 281.46014492753625,
)

_ROOT_HI = 1.4616321325302124                  # a float32 number, so it is exact in both precisions
_ROOT_LO = 1.2438149938918909e-08     # the root less _ROOT_HI
_HALF_LOG_2PI_M_HALF = 0.4189385332046727      # log(2 pi) / 2 - 1/2
_NO_FRACTION = 2.0 ** 52


def _poly(c, co, v: Value) -> Value:
    acc = _f(c, co[-1], v)
    for k in co[-2::-1]:
        acc = _op(c, "add", _f(c, k, v), _op(c, "mul", v, acc))
    return acc


def _where(c, cond, a, b):
    return _op(c, "where", cond, a, b)


@aten("aten.erfc.default", "aten.special_erfc.default")
def _erfc(c, a):
    x = _floatv(c, c.tensor(a["self"]))
    one, half = _f(c, 1.0, x), _f(c, 0.5, x)
    head = _op(c, "lt", x, half)
    # the tail's argument: 1/2 where the head is taken; 28 and above give exp(-784) = 0
    t = _stored(c, _op(c, "clamp", _where(c, head, half, x), min=None, max=28.0))
    s = _stored(c, _op(c, "sub", _op(c, "div", _f(c, 7.0, x), _op(c, "add", t, _f(c, 3.0, x))), one))
    g = _op(c, "div", _poly(c, ERFC, s), _op(c, "add", one, _op(c, "mul", _f(c, 2.0, x), t)))
    z = _stored(c, _op(c, "mul", floor_value(c, _op(c, "mul", t, _f(c, 16.0, x))), _f(c, 1.0 / 16, x)))
    e1 = _op(c, "exp", _op(c, "neg", _op(c, "mul", z, z)))
    e2 = _op(c, "exp", _op(c, "neg", _op(c, "mul", _op(c, "sub", t, z), _op(c, "add", t, z))))
    tail = _op(c, "mul", e1, _op(c, "mul", e2, g))
    return _where(c, head, _op(c, "sub", one, _op(c, "erf", x)), tail)


class _Parts:
    """The pieces lgamma and digamma share, for a = abs(x)."""

    def __init__(self, c, x: Value, finite: bool = False):
        def f(v):
            return _f(c, v, x)
        self.one = one = f(1.0)
        self.neg = _op(c, "lt", x, f(0.0))
        # not abs(x): its derivative at zero is 0, which would hide the infinite slope there
        a = self.a = _where(c, self.neg, _op(c, "neg", x), x)
        self.small = small = _op(c, "lt", a, one)
        self.big = big = _op(c, "ge", a, f(8.0))
        m = _where(c, big, f(2.0), a)                  # every branch reads finite arguments
        k, prod, harmonic = f(0.0), one, f(0.0)
        for j in range(1, 6):
            d = _op(c, "sub", m, f(float(j)))          # exact: m is below 8
            on = _op(c, "ge", d, f(2.0))
            d = _where(c, on, d, one)
            k = _op(c, "add", k, _where(c, on, one, f(0.0)))
            prod = _op(c, "mul", prod, d)
            harmonic = _op(c, "add", harmonic, _where(c, on, _op(c, "div", one, d), f(0.0)))
        self.prod, self.harmonic = _stored(c, prod), _stored(c, harmonic)
        y = _op(c, "sub", m, k)
        self.u = _stored(c, _where(c, small, _op(c, "sub", m, one), _op(c, "sub", y, f(2.0))))
        self.u1 = _stored(c, _where(c, small, m, _op(c, "sub", y, one)))
        # lgamma sets its value at inf itself: Stirling's derivative there is inf * 0
        far = _op(c, "logical_and", big, _op(c, "ne", a, f(math.inf))) if finite else big
        self.ab = _stored(c, _where(c, far, a, f(8.0)))
        self.w = _stored(c, _op(c, "div", one, self.ab))
        self.w2 = _stored(c, _op(c, "mul", self.w, self.w))
        self.log_ab = _stored(c, _op(c, "log", self.ab))
        self.a_ge1 = _where(c, small, one, a)
        # r = a less an integer (exact; 0 from 2^52 on, where every float is an integer), read below
        # zero only
        whole = _op(c, "ge", a, f(_NO_FRACTION))
        b = _where(c, _op(c, "logical_or", whole, _op(c, "logical_not", self.neg)), f(0.25), a)
        near = floor_value(c, _op(c, "add", b, f(0.5)))
        self.r = _stored(c, _where(c, _op(c, "logical_and", whole, self.neg), f(0.0), _op(c, "sub", b, near)))
        self.pr = _op(c, "mul", self.r, f(math.pi))


@aten("aten.lgamma.default", "aten.special_gammaln.default")
def _lgamma(c, a):
    x = _floatv(c, c.tensor(a["self"]))
    p = _Parts(c, x, finite=True)

    def f(v):
        return _f(c, v, x)
    core = _op(c, "mul", _op(c, "mul", p.u, p.u1), _poly(c, LGAMMA, p.u))      # below 1: lgamma(1 + a)
    core = _op(c, "add", core, _op(c, "log", p.prod))
    stirling = _op(c, "add", _op(c, "mul", _op(c, "sub", p.ab, f(0.5)), _op(c, "sub", p.log_ab, p.one)),
                   _op(c, "add", f(_HALF_LOG_2PI_M_HALF), _op(c, "mul", p.w, _poly(c, STIRLING, p.w2))))
    up = _stored(c, _where(c, p.big, stirling, core))                          # from 1 on: lgamma(a)
    below_one = _op(c, "logical_and", p.small, _op(c, "logical_not", p.neg))
    # x itself (not the stored a): -0.0 keeps its sign, so the slope is +inf there and -inf at 0.0
    pos = _op(c, "sub", up, _op(c, "log", _where(c, below_one, x, p.one)))
    g1 = _op(c, "add", up, _op(c, "log", _where(c, p.neg, p.a_ge1, p.one)))    # lgamma(1 + a)
    pole = _op(c, "logical_and", p.neg, _op(c, "eq", p.r, f(0.0)))
    # sin(pi r) / pi is r below 1e-8 (and pi r of a subnormal r would round)
    ar = _op(c, "abs", _where(c, pole, f(0.25), p.r))
    near = _op(c, "lt", ar, f(1e-8))
    sine = _where(c, near, ar, _op(c, "sin", _op(c, "mul", ar, f(math.pi))))
    refl = _op(c, "sub", _op(c, "sub", _where(c, near, f(0.0), f(math.log(math.pi))), _op(c, "log", sine)), g1)
    r = _where(c, p.neg, refl, pos)
    # the ends, each an expression with the value and the derivative of the function there: x * x at
    # inf (inf, inf) and at nan; 1 / y^2 of y = 0 at a pole of the negative axis and at -inf (inf,
    # with no derivative: nan)
    top = _op(c, "logical_or", _op(c, "eq", x, f(math.inf)), _op(c, "ne", x, x))
    xs = _where(c, top, x, f(1.0))
    r = _where(c, top, _op(c, "mul", xs, xs), r)
    minus_inf = _op(c, "eq", x, f(-math.inf))
    fin = _where(c, _op(c, "logical_and", pole, _op(c, "logical_not", minus_inf)), x, f(1.0))
    y = _where(c, minus_inf, _op(c, "div", p.one, _where(c, minus_inf, x, p.one)),
               _where(c, pole, _op(c, "sub", fin, _op(c, "frozen", fin)), p.one))
    return _where(c, pole, _op(c, "div", p.one, _op(c, "mul", y, y)), r)


@aten("aten.digamma.default", "aten.special_digamma.default", "aten.special_psi.default")
def _digamma(c, a):
    x = _floatv(c, c.tensor(a["self"]))
    p = _Parts(c, x)

    def f(v):
        return _f(c, v, x)
    off = _op(c, "sub", _op(c, "sub", p.u1, f(_ROOT_HI - 1.0)), f(_ROOT_LO))   # argument less the root
    core = _op(c, "add", _op(c, "mul", off, _poly(c, DIGAMMA, p.u)), p.harmonic)
    tail = _op(c, "sub", p.log_ab, _op(c, "add", _op(c, "mul", f(0.5), p.w),
                                       _op(c, "mul", p.w2, _poly(c, PSI_TAIL, p.w2))))
    up = _stored(c, _where(c, p.big, tail, core))
    below_one = _op(c, "logical_and", p.small, _op(c, "logical_not", p.neg))
    # x itself keeps the sign of -0.0, so 1 / x is -inf there and the value +inf, as in torch
    pos = _op(c, "sub", up, _where(c, below_one, _op(c, "div", p.one, _where(c, below_one, x, p.one)), f(0.0)))
    big_neg = _op(c, "logical_and", p.neg, _op(c, "logical_not", p.small))
    g1 = _op(c, "add", up, _where(c, big_neg, _op(c, "div", p.one, p.a_ge1), f(0.0)))      # digamma(1 + a)
    pole = _op(c, "logical_and", p.neg, _op(c, "eq", p.r, f(0.0)))
    safe = _where(c, pole, f(0.25 * math.pi), p.pr)
    cot = _op(c, "div", _op(c, "cos", safe), _op(c, "sin", safe))
    r = _where(c, p.neg, _op(c, "add", g1, _op(c, "mul", f(math.pi), cot)), pos)
    # nan, with a nan derivative, at the poles of the negative axis, at -inf and at nan
    none = _op(c, "logical_or", pole, _op(c, "ne", x, x))
    return _where(c, none, _op(c, "mul", _where(c, none, x, p.one), f(math.nan)), r)
