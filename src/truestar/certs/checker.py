"""The checker of error certificates (docs/CERTIFICATES.md).

A certificate (``proofs/certs/*.json``, schema ``truestar.errcert`` 1) states a model of a computation
(which values are rounded, by which unit, which are exact sums), hypotheses, and a proof: a list of
steps, each one application of a rule below to facts already established. A fact is one of

* ``["dist", a, b]``: ``|a - b| <= bound``;
* ``["abs", a]``: ``|a| <= bound``;
* ``["rel", a, b]``: ``|a / b - 1| <= bound``;
* ``["le", X]``: the scale ``X`` is at most ``bound``;

with ``bound`` a form (forms.Form) over the certificate's scales. For every point of the
certificate's parameter grid the checker evaluates every coefficient exactly (``Fraction``), applies
each step's rule to the facts it names, checks the rule's side conditions, and checks that the bound
the step claims is at least what the rule gives. The last step's fact is then compared with the bound
the running code uses, which a link (``truestar.certs.links``) reads from the code itself at that grid
point: the certificate fails when the code's bound is below the proven one anywhere on the grid.

The rules are the elementary lemmas of rounding error analysis, each a few lines here, each with its
source in RULES and a brute force test in tests/test_certs.py on small formats.
"""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .forms import CertError, Form, evaluate, gamma, ln2_enclosure, mono_text

SCHEMA = "truestar.errcert"
SCHEMA_VERSION = 1
BAD_PROOF, DRIFT, MALFORMED = "TS221", "TS222", "TS223"
LN2 = ln2_enclosure()

Fact = Tuple[str, Tuple[str, ...]]
KINDS = {"dist": 2, "abs": 1, "rel": 2, "le": 1}


# ------------------------------------------------------------------------------------------ the model

@dataclass
class Model:
    """The definitions of a certificate: name -> record ({"op": ..., ...})."""
    defs: Dict[str, Dict[str, Any]]

    def get(self, name: str, where: str, ops: Sequence[str]) -> Dict[str, Any]:
        """The definition `name`, which must be one of `ops`; TS221 otherwise."""
        d = self.defs.get(name)
        if d is None:
            raise CertError(BAD_PROOF, where, f"{name!r} is not defined in the model")
        if d["op"] not in ops:
            raise CertError(BAD_PROOF, where, f"{name!r} is a {d['op']}, the rule needs {' or '.join(ops)}")
        return d

    def normal(self, name: str, depth: int = 0) -> Dict[Tuple[str, ...], Fraction]:
        """``name`` as a polynomial with rational coefficients over atoms (anything that is not an exact
        add, sub or mul of defined names): the identity rule compares two of these."""
        if depth > 64:
            raise CertError(MALFORMED, "model", "definitions nest too deep (a cycle?)")
        d = self.defs.get(name)
        if d is None or d["op"] not in ("add", "sub", "mul"):
            return {(name,): Fraction(1)}
        a, b = (self.normal(x, depth + 1) for x in d["args"])
        if d["op"] == "mul":
            out: Dict[Tuple[str, ...], Fraction] = {}
            for m1, v1 in a.items():
                for m2, v2 in b.items():
                    m = tuple(sorted(m1 + m2))
                    out[m] = out.get(m, Fraction(0)) + v1 * v2
        else:
            out = dict(a)
            sign = 1 if d["op"] == "add" else -1
            for m, v in b.items():
                out[m] = out.get(m, Fraction(0)) + sign * v
        return {m: v for m, v in out.items() if v}


# ------------------------------------------------------------------------------------------ rules

@dataclass
class Ctx:
    """What one step of a proof is checked against: the model, the parameter point, earlier facts."""
    model: Model
    env: Dict[str, Fraction]
    facts: Dict[str, Tuple[Fact, Form]]
    consts: Dict[str, Tuple[Fraction, Fraction]]      # name -> enclosure [lo, hi]
    where: str = ""

    def ev(self, expr) -> Fraction:
        """Evaluate an expression exactly in this point's environment."""
        try:
            return evaluate(expr, self.env)
        except (ValueError, ZeroDivisionError) as e:
            raise CertError(MALFORMED, self.where, str(e)) from None

    def need(self, ok: bool, what: str) -> None:
        """Refuse the step (TS221) unless the side condition `ok` holds."""
        if not ok:
            raise CertError(BAD_PROOF, self.where, f"side condition fails: {what}")

    def fact(self, ref: str, kind: str) -> Tuple[Tuple[str, ...], Form]:
        """The form of an earlier fact `ref`, which must be of `kind`; TS221 otherwise."""
        if ref not in self.facts:
            raise CertError(BAD_PROOF, self.where, f"uses {ref!r}, which is not an earlier step or hypothesis")
        (k, names), form = self.facts[ref]
        if k != kind:
            raise CertError(BAD_PROOF, self.where, f"{ref!r} is a {k} fact, the rule needs a {kind} fact")
        return names, form


def _uses(step, n: int, where: str) -> List[str]:
    u = step.get("uses", [])
    if len(u) != n:
        raise CertError(BAD_PROOF, where, f"rule {step['rule']!r} uses {n} facts, the step names {len(u)}")
    return list(u)


def _dist_pair(names, a, b) -> bool:
    return tuple(names) in ((a, b), (b, a))


def r_sum_any_order(c: Ctx, step) -> Tuple[Fact, Form]:
    """A sum of exact terms (each with an optional absolute error ``eta`` from its own rounding below
    the normal range), every term passing through at most ``n`` roundings of unit ``u`` in any order or
    tree: ``|s_hat - s| <= gamma_n(u) S + (1 + gamma_n(u)) count eta``. Source: Lean T4 (tree_bound,
    pow_sub_one_le_gamma, proofs/lean-analysis/TreeBound.lean); a product rounded before the sum is one
    more rounding on its leaf (Higham, Accuracy and Stability, Lemma 3.1, eq. 3.4)."""
    _uses(step, 0, c.where)
    name = step["args"]["def"]
    d = c.model.get(name, c.where, ("sum_rounded",))
    n, u = c.ev(d["n"]), c.ev(d["u"])
    c.need(n >= 0 and u > 0 and n * u < 1, f"n u < 1 (n = {n}, u = {u})")
    g = gamma(n, u)
    form = Form.scale(d["scale"], g)
    if d.get("eta") is not None:
        form = form + Form.const((1 + g) * c.ev(d["count"]) * c.ev(d["eta"]))
    return ("dist", (name, d["of"])), form


def r_nonneg_lower(c: Ctx, step) -> Tuple[Fact, Form]:
    """The computed sum ``s_hat`` (value scale ``V``) of nonnegative terms, each through at most ``n``
    roundings of unit ``u`` that never raise a nonnegative value's size below ``(1 - u)`` times it,
    each term with an absolute error of at most ``eta`` (a product below the normal range): every
    partial sum stays nonnegative, so ``V >= (1 - u)^n S - count eta >= (1 - n u) S - count eta``,
    that is ``S <= (V + count eta) / (1 - n u)``. Source: Bernoulli's inequality and monotone rounding
    (gemmbound.py docstring, Rump 2012)."""
    _uses(step, 0, c.where)
    name = step["args"]["def"]
    d = c.model.get(name, c.where, ("sum_rounded",))
    c.need(bool(d.get("nonneg")), f"{name!r} is declared a sum of nonnegative terms")
    n, u = c.ev(d["n"]), c.ev(d["u"])
    c.need(n >= 0 and u > 0 and n * u < 1, f"n u < 1 (n = {n}, u = {u})")
    k = 1 / (1 - n * u)
    form = Form.scale(d["value_scale"], k)
    if d.get("eta") is not None:
        form = form + Form.const(k * c.ev(d["count"]) * c.ev(d["eta"]))
    return ("le", (d["scale"],)), form


def _round_unit(c: Ctx, d) -> Fraction:
    if "unit" in d:          # the standard model with a stated unit: |fl(x) - x| <= unit |x|
        u = c.ev(d["unit"])
        c.need(u >= 0, f"unit {u} >= 0")
        return u
    mode, p = d.get("mode", "nearest"), c.ev(d["p"])
    c.need(p.denominator == 1 and p >= 1, f"precision p = {p} is a positive integer")
    if mode == "nearest":
        return Fraction(1, 2 ** int(p))
    if mode == "toward_zero":
        return Fraction(2, 2 ** int(p))
    raise CertError(MALFORMED, c.where, f"rounding mode {mode!r}: nearest or toward_zero")


def r_round(c: Ctx, step) -> Tuple[Fact, Form]:
    """One rounding of ``x`` to ``p`` significant bits: ``|fl(x) - x| <= u |x| (+ eta)``, ``u = 2^-p`` to
    nearest, ``2^(1-p)`` toward zero (Higham Thm 2.2; brute forced in tests/test_certs.py), ``eta``
    the absolute error below the normal range when the model allows it."""
    name = step["args"]["def"]
    d = c.model.get(name, c.where, ("round",))
    (ref,) = _uses(step, 1, c.where)
    names, m = c.fact(ref, "abs")
    if names != (d["of"],):
        raise CertError(BAD_PROOF, c.where, f"needs a bound on |{d['of']}|, {ref!r} bounds |{names[0]}|")
    form = m * _round_unit(c, d)
    if d.get("eta") is not None:
        form = form + Form.const(c.ev(d["eta"]))
    return ("dist", (name, d["of"])), form


def r_round_result(c: Ctx, step) -> Tuple[Fact, Form]:
    """One rounding measured on its result: ``|fl(x) - x| <= u |fl(x)| (+ eta)`` (to nearest: fl(x) =
    x / (1 + d), |d| <= u, Higham eq. 2.5; toward zero: the error is below one ulp of fl(x)). The
    model names the scale of ``|fl(x)|`` (``value_scale``)."""
    _uses(step, 0, c.where)
    name = step["args"]["def"]
    d = c.model.get(name, c.where, ("round",))
    form = Form.scale(d["value_scale"], _round_unit(c, d))
    if d.get("eta") is not None:
        form = form + Form.const(c.ev(d["eta"]))
    return ("dist", (name, d["of"])), form


def r_triangle(c: Ctx, step) -> Tuple[Fact, Form]:
    """``|a - c| <= |a - b| + |b - c|``."""
    r1, r2 = _uses(step, 2, c.where)
    n1, f1 = c.fact(r1, "dist")
    n2, f2 = c.fact(r2, "dist")
    a, b = step["args"]["a"], step["args"]["via"]
    z = step["args"]["c"]
    if not (_dist_pair(n1, a, b) and _dist_pair(n2, b, z)):
        raise CertError(BAD_PROOF, c.where, f"needs |{a} - {b}| and |{b} - {z}|, has {n1} and {n2}")
    return ("dist", (a, z)), f1 + f2


def r_abs_from(c: Ctx, step) -> Tuple[Fact, Form]:
    """``|a| <= |b| + |a - b|``."""
    r1, r2 = _uses(step, 2, c.where)
    (b,), m = c.fact(r1, "abs")
    n2, e = c.fact(r2, "dist")
    a = step["args"]["a"]
    if not _dist_pair(n2, a, b):
        raise CertError(BAD_PROOF, c.where, f"needs |{a} - {b}|, {r2!r} is {n2}")
    return ("abs", (a,)), m + e


def r_identity(c: Ctx, step) -> Tuple[Fact, Form]:
    """``a = b`` when the model's exact definitions (add, sub, mul of named values) expand to the same
    polynomial in the atoms: ``|a - b| <= 0``."""
    _uses(step, 0, c.where)
    a, b = step["args"]["a"], step["args"]["b"]
    na, nb = c.model.normal(a), c.model.normal(b)
    if na != nb:
        raise CertError(BAD_PROOF, c.where, f"{a} and {b} are not equal as polynomials in the model's atoms")
    return ("dist", (a, b)), Form()


def r_add_dist(c: Ctx, step) -> Tuple[Fact, Form]:
    """``a = x + y``, ``b = x2 + y2`` (or both differences): ``|a - b| <= |x - x2| + |y - y2|``."""
    r1, r2 = _uses(step, 2, c.where)
    a, b = step["args"]["a"], step["args"]["b"]
    da = c.model.get(a, c.where, ("add", "sub"))
    db = c.model.get(b, c.where, ("add", "sub"))
    if da["op"] != db["op"]:
        raise CertError(BAD_PROOF, c.where, f"{a} is a {da['op']}, {b} a {db['op']}")
    n1, f1 = c.fact(r1, "dist")
    n2, f2 = c.fact(r2, "dist")
    if not (_dist_pair(n1, da["args"][0], db["args"][0]) and _dist_pair(n2, da["args"][1], db["args"][1])):
        raise CertError(BAD_PROOF, c.where, f"needs the operands' distances, has {n1} and {n2}")
    return ("dist", (a, b)), f1 + f2


def r_mul_dist(c: Ctx, step) -> Tuple[Fact, Form]:
    """``a = x y``, ``b = x2 y2``: ``|a - b| <= |x2| |y - y2| + |y2| |x - x2| + |x - x2| |y - y2|``."""
    rx, ry, rax, ray = _uses(step, 4, c.where)
    a, b = step["args"]["a"], step["args"]["b"]
    da = c.model.get(a, c.where, ("mul",))
    db = c.model.get(b, c.where, ("mul",))
    (x, y), (x2, y2) = da["args"], db["args"]
    nx, ex = c.fact(rx, "dist")
    ny, ey = c.fact(ry, "dist")
    (ax,), mx = c.fact(rax, "abs")
    (ay,), my = c.fact(ray, "abs")
    if not (_dist_pair(nx, x, x2) and _dist_pair(ny, y, y2) and ax == x2 and ay == y2):
        raise CertError(BAD_PROOF, c.where, f"needs |{x} - {x2}|, |{y} - {y2}|, |{x2}|, |{y2}|")
    return ("dist", (a, b)), mx * ey + my * ex + ex * ey


def r_abs_mul(c: Ctx, step) -> Tuple[Fact, Form]:
    """``a = x y``: ``|a| <= |x| |y|``."""
    r1, r2 = _uses(step, 2, c.where)
    a = step["args"]["a"]
    d = c.model.get(a, c.where, ("mul",))
    (x,), mx = c.fact(r1, "abs")
    (y,), my = c.fact(r2, "abs")
    if (x, y) != tuple(d["args"]):
        raise CertError(BAD_PROOF, c.where, f"needs |{d['args'][0]}| and |{d['args'][1]}|, has |{x}| and |{y}|")
    return ("abs", (a,)), mx * my


def r_abs_add(c: Ctx, step) -> Tuple[Fact, Form]:
    """``a = x + y`` or ``x - y``: ``|a| <= |x| + |y|``."""
    r1, r2 = _uses(step, 2, c.where)
    a = step["args"]["a"]
    d = c.model.get(a, c.where, ("add", "sub"))
    (x,), mx = c.fact(r1, "abs")
    (y,), my = c.fact(r2, "abs")
    if (x, y) != tuple(d["args"]):
        raise CertError(BAD_PROOF, c.where, f"needs |{d['args'][0]}| and |{d['args'][1]}|, has |{x}| and |{y}|")
    return ("abs", (a,)), mx + my


def r_abs_diff(c: Ctx, step) -> Tuple[Fact, Form]:
    """``a = x - y``: ``|a| = |x - y|``, so a distance bound of x and y bounds ``|a|``."""
    (r1,) = _uses(step, 1, c.where)
    a = step["args"]["a"]
    d = c.model.get(a, c.where, ("sub",))
    n, e = c.fact(r1, "dist")
    if not _dist_pair(n, *d["args"]):
        raise CertError(BAD_PROOF, c.where, f"needs |{d['args'][0]} - {d['args'][1]}|, {r1!r} is {n}")
    return ("abs", (a,)), e


def r_const(c: Ctx, step) -> Tuple[Fact, Form]:
    """Constants with exact enclosures (a code constant is a float: its exact value; ``ln2`` and
    ``log2e`` from ``forms.ln2_enclosure``): ``|a - b| <= max |a - b|`` over the enclosures, or with one
    name ``|a| <= max |a|``."""
    _uses(step, 0, c.where)
    a, b = step["args"]["a"], step["args"].get("b")

    def enc(n):
        d = c.model.get(n, c.where, ("const", "add"))
        if d["op"] == "add":
            parts = [enc(x) for x in d["args"]]
            return sum(p[0] for p in parts), sum(p[1] for p in parts)
        return c.consts[d["value"]]
    lo, hi = enc(a)
    if b is None:
        return ("abs", (a,)), Form.const(max(abs(lo), abs(hi)))
    lo2, hi2 = enc(b)
    return ("dist", (a, b)), Form.const(max(abs(hi - lo2), abs(hi2 - lo)))


def r_substitute(c: Ctx, step) -> Tuple[Fact, Form]:
    """A fact whose bound holds the scale ``X``, and ``X <= G``: one factor of ``X`` in each monomial
    replaced by ``G`` (every coefficient is nonnegative, so the bound only grows)."""
    r1, r2 = _uses(step, 2, c.where)
    if r1 not in c.facts:
        raise CertError(BAD_PROOF, c.where, f"uses {r1!r}, which is not an earlier step or hypothesis")
    (kind, names), f = c.facts[r1]
    (x,), g = c.fact(r2, "le")
    if x in g.scales():
        raise CertError(BAD_PROOF, c.where, f"{x} <= a bound that holds {x} itself")
    return (kind, names), f.substitute(x, g)


def r_exp2_rel(c: Ctx, step) -> Tuple[Fact, Form]:
    """``a = 2^x``, ``b = 2^y``, ``|x - y| <= D``: with ``t = ln 2 |x - y| <= 1``, ``|2^(x - y) - 1| <=
    e^t - 1 <= t + t^2``, so ``|a / b - 1| <= ln2 D (1 + ln2 Dmax)``; ``Dmax`` is D with each scale at the
    constant bound of an ``le`` fact the step names, the side condition ``ln2 Dmax <= 1``."""
    refs = step.get("uses", [])
    if not refs:
        raise CertError(BAD_PROOF, c.where, "exp2_rel uses the distance of the exponents first")
    a, b = step["args"]["a"], step["args"]["b"]
    da = c.model.get(a, c.where, ("exp2",))
    db = c.model.get(b, c.where, ("exp2",))
    n, dform = c.fact(refs[0], "dist")
    if not _dist_pair(n, da["of"], db["of"]):
        raise CertError(BAD_PROOF, c.where, f"needs |{da['of']} - {db['of']}|, {refs[0]!r} is {n}")
    top: Dict[str, Fraction] = {}
    for r in refs[1:]:
        (x,), g = c.fact(r, "le")
        if g.scales():
            raise CertError(BAD_PROOF, c.where, f"{r!r} bounds {x} by a form, exp2_rel needs a number")
        top[x] = g.value({})
    try:
        dmax = dform.value(top)
    except KeyError as e:
        raise CertError(BAD_PROOF, c.where, f"no constant bound for the scale {e.args[0]}") from None
    hi = LN2[1]
    c.need(hi * dmax <= 1, f"ln2 Dmax <= 1 (Dmax = {float(dmax):.3g})")
    return ("rel", (a, b)), dform * (hi * (1 + hi * dmax))


def r_rel_compose(c: Ctx, step) -> Tuple[Fact, Form]:
    """``|a / c - 1| <= r1 + r2 + r1 r2`` from ``|a / b - 1| <= r1`` and ``|b / c - 1| <= r2``."""
    r1, r2 = _uses(step, 2, c.where)
    n1, f1 = c.fact(r1, "rel")
    n2, f2 = c.fact(r2, "rel")
    if n1[1] != n2[0]:
        raise CertError(BAD_PROOF, c.where, f"{n1} and {n2} do not chain")
    return ("rel", (n1[0], n2[1])), f1 + f2 + f1 * f2


def r_rel_invert(c: Ctx, step) -> Tuple[Fact, Form]:
    """``|b / a - 1| <= r / (1 - r)`` from ``|a / b - 1| <= r``, r a number below 1: with ``q = a / b``,
    ``|1 / q - 1| = |1 - q| / |q|`` and ``|q| >= 1 - r``."""
    (r1,) = _uses(step, 1, c.where)
    (a, b), f = c.fact(r1, "rel")
    if f.scales():
        raise CertError(BAD_PROOF, c.where, f"{r1!r} bounds the ratio by a form, rel_invert needs a number")
    r = f.value({})
    c.need(r < 1, f"r < 1 (r = {float(r):.3g})")
    return ("rel", (b, a)), Form.const(r / (1 - r))


def r_rel_dist(c: Ctx, step) -> Tuple[Fact, Form]:
    """``|a - b| <= r G`` from ``|a / b - 1| <= r`` and ``|b| <= G``: ``|a - b| = |a / b - 1| |b|``."""
    r1, r2 = _uses(step, 2, c.where)
    (a, b), fr = c.fact(r1, "rel")
    (b2,), g = c.fact(r2, "abs")
    if b2 != b:
        raise CertError(BAD_PROOF, c.where, f"needs |{b}|, {r2!r} bounds |{b2}|")
    return ("dist", (a, b)), fr * g


def r_weaken(c: Ctx, step) -> Tuple[Fact, Form]:
    """The same fact with a larger bound (the claim check does the comparison)."""
    (r1,) = _uses(step, 1, c.where)
    if r1 not in c.facts:
        raise CertError(BAD_PROOF, c.where, f"uses {r1!r}, which is not an earlier step or hypothesis")
    return c.facts[r1]


RULES: Dict[str, Callable[[Ctx, Dict], Tuple[Fact, Form]]] = {
    "sum_any_order": r_sum_any_order, "nonneg_lower": r_nonneg_lower, "round": r_round,
    "round_result": r_round_result, "triangle": r_triangle, "abs_from": r_abs_from, "identity": r_identity,
    "add_dist": r_add_dist, "mul_dist": r_mul_dist, "const": r_const, "substitute": r_substitute,
    "exp2_rel": r_exp2_rel, "rel_compose": r_rel_compose, "weaken": r_weaken, "abs_mul": r_abs_mul,
    "abs_add": r_abs_add, "abs_diff": r_abs_diff, "rel_invert": r_rel_invert, "rel_dist": r_rel_dist,
}


# ------------------------------------------------------------------------------------------ grid

def grid_points(grid: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every combination of the grid's parameter values. A parameter is a list of values, or
    {"range": [a, b]} (every integer), {"pow2": [a, b]} (2^a .. 2^b) or {"geom": [a, b, s]} (s points per
    octave from a to b, rounded down, deduplicated, both ends kept)."""
    names, values = [], []
    for k, spec in grid.items():
        if isinstance(spec, dict) and "union" in spec:
            vals = sorted({v for part in spec["union"] for p in grid_points({k: part}) for v in [p[k]]})
        elif isinstance(spec, list):
            vals = list(spec)
        elif isinstance(spec, dict) and "range" in spec:
            lo, hi = spec["range"]
            vals = list(range(int(lo), int(hi) + 1))
        elif isinstance(spec, dict) and "pow2" in spec:
            lo, hi = spec["pow2"]
            vals = [2 ** e for e in range(int(lo), int(hi) + 1)]
        elif isinstance(spec, dict) and "geom" in spec:
            lo, hi, s = spec["geom"]
            vals, i = {int(lo), int(hi)}, 0
            while True:
                x = int(lo * 2 ** (i / s))
                if x > hi:
                    break
                vals.add(x)
                i += 1
            vals = sorted(vals)
        else:
            raise CertError(MALFORMED, "grid", f"parameter {k!r}: a list, range, pow2 or geom")
        names.append(k)
        values.append(vals)
    return [dict(zip(names, combo)) for combo in itertools.product(*values)]


# ------------------------------------------------------------------------------------------ check

@dataclass
class Result:
    """The outcome of one certificate: ok, the grid points checked, the first failure, and the
    largest ratio of a proven coefficient to the code's (below 1 means the code has room)."""
    id: str
    path: str
    ok: bool
    points: int = 0
    failure: Optional[Dict[str, Any]] = None
    worst_ratio: float = 0.0
    worst_at: Dict[str, Any] = field(default_factory=dict)
    link: str = ""
    title: str = ""

    def as_dict(self) -> Dict[str, Any]:
        """The result as a plain dict (for the JSON report)."""
        return dict(self.__dict__)


def load(path: str) -> Dict[str, Any]:
    """Read one certificate file; TS223 when it is not valid JSON or misses a field."""
    with open(path, encoding="utf-8") as f:
        try:
            doc = json.load(f)
        except json.JSONDecodeError as e:
            raise CertError(MALFORMED, os.path.basename(path), f"not JSON: {e}") from None
    if doc.get("schema") != SCHEMA or doc.get("version") != SCHEMA_VERSION:
        raise CertError(MALFORMED, os.path.basename(path), f"schema must be {SCHEMA} version {SCHEMA_VERSION}")
    for key in ("id", "title", "claim", "grid", "model", "scales", "steps", "conclusion"):
        if key not in doc:
            raise CertError(MALFORMED, os.path.basename(path), f"missing {key!r}")
    return doc


def _fact_of(spec, where) -> Fact:
    if not isinstance(spec, list) or not spec or spec[0] not in KINDS or len(spec) != 1 + KINDS[spec[0]]:
        raise CertError(MALFORMED, where, f"a fact is [kind, names...] with kind in {sorted(KINDS)}: {spec!r}")
    return spec[0], tuple(spec[1:])


def _same_fact(a: Fact, b: Fact) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "dist":
        return _dist_pair(a[1], *b[1])
    return a[1] == b[1]


def prove_at(doc: Dict[str, Any], point: Dict[str, Any], links=None,
             vacuous_ok: bool = False) -> Tuple[Fact, Form, Dict[str, Fraction]]:
    """Run the proof of ``doc`` at one grid point: (the conclusion's fact, its bound, the environment).
    With ``vacuous_ok``, a point where the certificate's ``vacuous_when`` holds (the code claims an
    infinite bound there) gives (None, None, env) without running the proof."""
    from . import links as L
    links = links or L
    env: Dict[str, Fraction] = {}
    case = None
    for k, v in point.items():
        if k == "case":
            case = v
        else:
            env[k] = evaluate(v, env) if isinstance(v, str) else Fraction(v)
    for name, ref in (doc.get("code") or {}).items():
        env[name] = links.const(ref)
    lets = list(doc.get("let", []))
    if case is not None:
        cases = doc.get("cases") or {}
        if case not in cases:
            raise CertError(MALFORMED, "cases", f"grid case {case!r} has no entry")
        lets = list(cases[case].items()) + lets
    failed = None
    for name, expr in lets:
        try:
            env[name] = evaluate(expr, env)
        except (ValueError, ZeroDivisionError) as e:
            failed = failed or CertError(MALFORMED, f"let {name}", str(e))
    if vacuous_ok and doc.get("vacuous_when") is not None:
        try:
            if evaluate(doc["vacuous_when"], env) != 0:
                return None, None, env
        except (ValueError, ZeroDivisionError) as e:
            raise CertError(MALFORMED, "vacuous_when", str(e)) from None
    if failed is not None:
        raise failed
    defs: Dict[str, Dict[str, Any]] = {}
    for d in doc["model"]:
        if "name" not in d or "op" not in d:
            raise CertError(MALFORMED, "model", f"a definition needs name and op: {d!r}")
        if d["name"] in defs:
            raise CertError(MALFORMED, "model", f"{d['name']!r} is defined twice")
        defs[d["name"]] = d
    consts: Dict[str, Tuple[Fraction, Fraction]] = {}
    for d in defs.values():
        if d["op"] == "const":
            consts[d["value"]] = links.enclosure(d["value"], env)
    ctx = Ctx(Model(defs), env, {}, consts)
    for h in doc.get("hypotheses", []):
        ctx.where = f"hypothesis {h.get('id')}"
        if h.get("id") in ctx.facts:
            raise CertError(MALFORMED, ctx.where, "id used twice")
        if not str(h.get("why", "")).strip():
            raise CertError(MALFORMED, ctx.where, "a hypothesis is trusted, so it states why it holds (why)")
        try:
            hf = _fact_of(h["fact"], ctx.where)
            ctx.facts[h["id"]] = (hf, Form.parse(h["bound"], env))
        except ValueError as e:
            raise CertError(MALFORMED, ctx.where, str(e)) from None
        concl = doc.get("conclusion", {}).get("fact")
        if concl and _same_fact(hf, _fact_of(concl, "conclusion")):
            raise CertError(BAD_PROOF, ctx.where, "a hypothesis states the conclusion itself")
    last = None
    for s in doc["steps"]:
        ctx.where = f"step {s.get('id')} ({s.get('rule')})"
        if s.get("id") in ctx.facts or not s.get("id"):
            raise CertError(MALFORMED, ctx.where, "a step needs an id of its own")
        rule = RULES.get(s.get("rule"))
        if rule is None:
            raise CertError(MALFORMED, ctx.where, f"unknown rule; rules: {', '.join(sorted(RULES))}")
        fact, derived = rule(ctx, s)
        claimed_fact = _fact_of(s["fact"], ctx.where)
        if not _same_fact(fact, claimed_fact):
            raise CertError(BAD_PROOF, ctx.where, f"the rule gives {fact}, the step claims {claimed_fact}")
        try:
            claimed = Form.parse(s["bound"], env)
        except ValueError as e:
            raise CertError(MALFORMED, ctx.where, str(e)) from None
        over = derived.excess(claimed)
        if over is not None:
            m, v, w = over
            raise CertError(BAD_PROOF, ctx.where, f"claims {mono_text(m)} coefficient {float(w):.6g}, the rule "
                                                  f"gives {float(v):.6g}: the claimed bound is too small")
        ctx.facts[s["id"]] = (claimed_fact, claimed)
        last = s["id"]
    concl = doc["conclusion"].get("step", last)
    if concl not in ctx.facts:
        raise CertError(MALFORMED, "conclusion", f"step {concl!r} not found")
    fact, form = ctx.facts[concl]
    return fact, form, env


def _cover(proven: Form, forms: List[Form], slack: Fraction, mode: str, where: str):
    """(ok, ratio, detail): is ``proven`` at most the code's bound ``max(forms) * (1 - slack)``?"""
    k = 1 - slack
    if mode == "dominate":
        if len(forms) != 1:
            raise CertError(MALFORMED, where, "dominate compares with one code form")
        code = forms[0] * k
        ratio = max([float(v / code.c[m]) if code.c.get(m) else (float("inf") if v else 0.0)
                     for m, v in proven.c.items()] or [0.0])
        return proven.le(code), ratio, None
    if mode == "max2":
        # max(F1, F2) >= lam F1 + (1 - lam) F2 for lam in [0, 1]: find such lam for every monomial
        if len(forms) != 2:
            raise CertError(MALFORMED, where, "max2 compares with two code forms")
        f1, f2 = forms[0] * k, forms[1] * k
        lo, hi = Fraction(0), Fraction(1)
        for m, p in proven.c.items():
            a, b = f1.c.get(m, Fraction(0)), f2.c.get(m, Fraction(0))
            # p <= b + lam (a - b)
            if a == b:
                if p > b:
                    return False, float("inf"), None
            elif a > b:
                lo = max(lo, (p - b) / (a - b))
            else:
                hi = min(hi, (b - p) / (b - a))
        if lo > hi:
            return False, float(lo / hi) if hi > 0 else float("inf"), None
        best = float("inf")
        for lam in (lo, hi, (lo + hi) / 2):
            mix = f1 * lam + f2 * (1 - lam)
            best = min(best, max([float(v / mix.c[m]) for m, v in proven.c.items() if mix.c.get(m)] or [0.0]))
        return True, best, {"lambda": [float(lo), float(hi)]}
    raise CertError(MALFORMED, where, f"cover {mode!r}: dominate or max2")


def check(doc: Dict[str, Any], path: str = "", links=None, max_points: Optional[int] = None) -> Result:
    """Check one certificate at every grid point (``max_points`` caps the count for a quick look)."""
    from . import links as L
    links = links or L
    res = Result(doc.get("id", "?"), path, False, title=doc.get("title", ""))
    concl = doc.get("conclusion", {})
    link_name = concl.get("link")
    res.link = link_name or ""
    pts = grid_points(doc["grid"])
    if max_points is not None:
        pts = pts[:max_points]
    for pt in pts:
        try:
            fact, form, env = prove_at(doc, pt, links, vacuous_ok=True)
            if fact is None:
                if not links.link(link_name, env, pt).get("vacuous"):
                    raise CertError(DRIFT, "conclusion", "the certificate leaves this point to the code's "
                                                         "infinite bound, and the code gives a finite one")
                res.points += 1
                continue
            want = _fact_of(concl.get("fact", []), "conclusion")
            if not _same_fact(fact, want):
                raise CertError(BAD_PROOF, "conclusion", f"the proof ends with {fact}, the conclusion states {want}")
            code = links.link(link_name, env, pt)
            if code.get("vacuous"):          # the code's bound is infinite here: nothing to exceed
                res.points += 1
                continue
            if not _same_fact(want, code["fact"]):
                raise CertError(MALFORMED, "conclusion", f"link {link_name!r} bounds {code['fact']}, not {want}")
            ok, ratio, detail = _cover(form, code["forms"], code.get("slack", Fraction(0)),
                                       concl.get("cover", "dominate"), "conclusion")
            if not ok:
                raise CertError(DRIFT, "conclusion", f"the code's bound ({link_name}) is below the proven one: "
                                                     f"proven {form.as_dict()}, code "
                                                     f"{[f.as_dict() for f in code['forms']]}")
            if ratio > res.worst_ratio:
                res.worst_ratio, res.worst_at = ratio, dict(pt)
        except CertError as e:
            res.failure = {"code": e.code, "where": e.where, "message": e.message, "at": dict(pt)}
            res.points += 1
            return res
        res.points += 1
    res.ok = True
    return res


def default_dir() -> Optional[str]:
    """proofs/certs of the source checkout this package runs from, else the copy shipped in the package."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.normpath(os.path.join(here, "..", "..", "..", "proofs", "certs"))
    if os.path.isdir(repo):
        return repo
    shipped = os.path.join(here, "data")   # package data, the same files (tests/test_certs.py)
    return shipped if os.path.isdir(shipped) else None


def check_dir(path: Optional[str] = None, only: Sequence[str] = (), links=None) -> List[Result]:
    """Check every ``*.json`` certificate in ``path`` (default ``default_dir()``)."""
    path = path or default_dir()
    if path is None or not os.path.isdir(path):
        raise CertError(MALFORMED, "certs", f"no certificate directory: {path!r}")
    out = []
    for fn in sorted(os.listdir(path)):
        if not fn.endswith(".json"):
            continue
        full = os.path.join(path, fn)
        try:
            doc = load(full)
        except CertError as e:
            out.append(Result(fn[:-5], full, False, failure={"code": e.code, "where": e.where, "message": e.message}))
            continue
        if only and doc["id"] not in only:
            continue
        out.append(check(doc, full, links))
    return out
