"""Interval enclosures of a ReLU network's outputs over declared input ranges, under three models
of its arithmetic (docs/ROUNDING_MODEL.md, "Declared ranges"). Standard library only.

* ``exported``: the arithmetic the exported rounding model states. Each sequential sum adds its
  terms in a published order with a named rounding after every step. Rounding to nearest is
  monotone (a <= b implies R(a) <= R(b)), addition is monotone in each operand, and a product
  x * w is monotone in x with the direction of w's sign, so the computed neuron (sum, bias, store
  rounding, ReLU) is a monotone function of each input with a known direction. Its smallest and
  largest values over a box of inputs are therefore its values at two corners of the box, each
  evaluated with exactly the model's roundings (evaluate.py). For one layer this is the exact
  range of the bits that run; through several layers the usual interval looseness enters (each
  neuron's range is taken over the whole box independently), but every bound stays sound for the
  executed arithmetic, assuming the exported model matches the run, which verify_export checks
  on the inputs it is given.
* ``any_order_float32``: what a verifier must assume when it knows only that the network runs in
  float32: any summation order, each product rounded to float32 or fused into an add. Bound
  (Higham's dot product bound with gradual underflow): |computed - exact| <= gamma_{K+1} (|b| +
  sum |x_k w_k|) + 2 (K + 1) 2**-150, gamma_n = n u / (1 - n u), u = 2**-24, around the exact
  real interval; then the ends are moved inward to the nearest float32 values (the result is a
  float32). Exact rational arithmetic throughout (fractions).
* ``real``: interval arithmetic in exact real numbers, no rounding: what a verifier that ignores
  floating point proves. Not sound for any float execution; listed for context.

None of this is a certification: it is an interval bound, computed exactly, under a stated model.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple

from . import evaluate as E

MODES = ("exported", "any_order_float32", "real")
U32 = Fraction(1, 2 ** 24)
ETA32 = Fraction(1, 2 ** 150)


class EnclosureError(ValueError):
    """TS1960: the model has an op whose enclosure rule is not defined here (refused)."""

    code = "TS1960"

    def __init__(self, msg: str):
        super().__init__(f"TS1960: {msg}")


def round_fraction(v: Fraction, fmt: E.Format, up: bool) -> float:
    """v rounded up (toward +inf) or down to fmt, as a float (no overflow handling beyond inf)."""
    if v == 0:
        return 0.0
    neg = v < 0
    a = -v if neg else v
    toward_inf = up != neg          # magnitude rounded away from zero
    top = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** top > a:
        top -= 1
    q = max(top, fmt.emin) - fmt.p + 1
    scaled = a / (Fraction(2) ** q)
    m = scaled.numerator // scaled.denominator
    if toward_inf and m * scaled.denominator != scaled.numerator:
        m += 1
    if m and m.bit_length() + q - 1 > fmt.emax:
        r = math.inf if toward_inf else math.ldexp((1 << fmt.p) - 1, fmt.emax - fmt.p + 1)
    else:
        r = math.ldexp(m, q)
    return -r if neg else r


def _check(model: Dict) -> None:
    E.check_model(model)
    for op in model["ops"]:
        if op["op"] not in ("linear", "relu", "reshape"):
            raise EnclosureError(f"op {op['op']!r}: enclosures are defined for linear, relu and reshape only")
        if op["op"] == "linear" and op["sum"]["kind"] != "sequential":
            raise EnclosureError(f"linear {op['output']!r} with a {op['sum']['kind']} sum: the corner rule needs "
                                 "a sequential sum (the grid of an order free sum or an exact block follows "
                                 "the block maximum, so its result is not monotone in each term)")


def enclose(model: Dict, params: Dict[str, E.Tensor], lo: Sequence[float], hi: Sequence[float],
            mode: str = "exported") -> Tuple[List, List]:
    """(lower, upper) per output element for every input element in [lo_i, hi_i] (one input, its
    flattened elements; lo and hi are float32 values for the float modes). Returns floats for the
    float modes and Fractions for ``real``."""
    if mode not in MODES:
        raise ValueError(f"TS023: mode {mode!r}: one of {MODES}")
    _check(model)
    fmts = E.formats_of(model)
    if len(model["inputs"]) != 1:
        raise EnclosureError("enclosures take a model with one input")
    name = model["inputs"][0]["name"]
    shape = tuple(model["inputs"][0]["shape"])
    env = {name: (shape, list(lo), list(hi))}
    for op in model["ops"]:
        xs, xlo, xhi = env[op["inputs"][0]]
        if op["op"] == "reshape":
            env[op["output"]] = (tuple(op["shape"]), xlo, xhi)
            continue
        if op["op"] == "relu":
            if mode == "real":
                env[op["output"]] = (xs, [max(v, Fraction(0)) for v in xlo], [max(v, Fraction(0)) for v in xhi])
            else:
                env[op["output"]] = (xs, [E.maximum(v, 0.0) for v in xlo], [E.maximum(v, 0.0) for v in xhi])
            continue
        w = params[op["inputs"][1]]
        b = params[op["inputs"][2]] if len(op["inputs"]) > 2 and op["inputs"][2] is not None else None
        K, N = xs[-1], w.shape[0]
        rows = len(xlo) // K
        olo, ohi = [], []
        for r in range(rows):
            l, h = xlo[r * K:(r + 1) * K], xhi[r * K:(r + 1) * K]
            for n in range(N):
                wr = w.data[n * K:(n + 1) * K]
                bn = b.data[n] if b is not None else None
                lo_v, hi_v = _neuron(op, fmts, wr, bn, l, h, mode)
                olo.append(lo_v)
                ohi.append(hi_v)
        env[op["output"]] = (xs[:-1] + (N,), olo, ohi)
    out = model["outputs"][0]["name"]
    return env[out][1], env[out][2]


def _corner_value(op, fmts, wr, bn, xs) -> float:
    acc = E.dot(xs, wr, op["sum"], fmts)
    if bn is not None:
        acc = E.add(acc, bn, fmts[op["bias"]["format"]])
    v = E.round_float(acc, fmts[op["store"]["format"]])
    if v != v:
        raise EnclosureError("a corner evaluation gave NaN (an infinity met its opposite): no bound")
    return v


def _neuron(op, fmts, wr, bn, l, h, mode):
    if mode == "exported":
        down = [li if wk >= 0 else hi for wk, li, hi in zip(wr, l, h)]
        up = [hi if wk >= 0 else li for wk, li, hi in zip(wr, l, h)]
        return _corner_value(op, fmts, wr, bn, down), _corner_value(op, fmts, wr, bn, up)
    lo_r = Fraction(bn) if bn is not None else Fraction(0)
    hi_r = lo_r
    mag = abs(lo_r)
    for wk, li, hi in zip(wr, l, h):
        fw = Fraction(wk)
        a, c = fw * Fraction(li), fw * Fraction(hi)
        lo_r += min(a, c)
        hi_r += max(a, c)
        mag += max(abs(a), abs(c))
    if mode == "real":
        return lo_r, hi_r
    n = len(wr) + 1
    gam = n * U32 / (1 - n * U32)
    err = gam * mag + 2 * n * ETA32
    f32 = fmts["binary32"]
    return round_fraction(lo_r - err, f32, up=True), round_fraction(hi_r + err, f32, up=False)


def box(x0: Sequence[float], eps: float, f32: E.Format) -> Tuple[List[float], List[float]]:
    """The float32 inputs within eps (L infinity) of x0 lie in [RU32(x0 - eps), RD32(x0 + eps)]."""
    e = Fraction(eps)
    return ([round_fraction(Fraction(v) - e, f32, up=True) for v in x0],
            [round_fraction(Fraction(v) + e, f32, up=False) for v in x0])


def proves_class(lo: Sequence, hi: Sequence, c: int) -> bool:
    """True when the enclosure keeps class c strictly above every other class."""
    return all(lo[c] > hi[j] for j in range(len(lo)) if j != c)


def certified_radius(model: Dict, params: Dict[str, E.Tensor], x0: Sequence[float], c: int, mode: str,
                     eps_max: float = 1.0, steps: int = 30) -> float:
    """The largest eps (bisection to 2**-steps of eps_max) whose box the enclosure proves class c for
    under mode, or -1.0 when even the point x0 alone (eps = 0) is not proven. The result is a bound of the enclosure method under the stated model, not a certificate."""
    f32 = E.formats_of(model)["binary32"]

    def ok(eps):
        lo, hi = box(x0, eps, f32)
        a, b = enclose(model, params, lo, hi, mode)
        return proves_class(a, b, c)

    if not ok(0.0):
        return -1.0
    good, bad = 0.0, eps_max
    if ok(bad):
        return bad
    for _ in range(steps):
        mid = (good + bad) / 2
        if ok(mid):
            good = mid
        else:
            bad = mid
    return good
