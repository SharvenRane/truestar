"""Exact arithmetic for error certificates: rational expressions and bound forms.

A bound form is a polynomial with nonnegative rational coefficients over named nonnegative scales
(``S`` the absolute sum of a sum's terms, ``R`` the size of a reference value, ``X`` the size of an
argument, ``1`` the constant). Every scale is at least zero, so a form whose every coefficient is at
least another form's is at least that form wherever the scales are evaluated: comparisons are made
coefficient by coefficient and never need the scales' values.

Expressions (the coefficients a certificate writes, the side conditions) are a small subset of
Python evaluated over ``fractions.Fraction``: numbers, names bound by the certificate, ``+ - * /``,
``**`` with an integer exponent, and the functions in ``FUNCTIONS``. No float is ever formed.
"""

from __future__ import annotations

import ast
from fractions import Fraction
from typing import Dict, Iterable, Mapping, Tuple

Mono = Tuple[str, ...]          # sorted scale names, repeated for powers; () is the constant


class CertError(Exception):
    """A certificate that does not check; ``code`` is the TS code, ``where`` the step or section."""

    def __init__(self, code: str, where: str, message: str):
        super().__init__(f"[{code}] {where}: {message}")
        self.code, self.where, self.message = code, where, message


def gamma(n, u) -> Fraction:
    """``n u / (1 - n u)``; the caller checks ``n u < 1`` first (a side condition of every rule that uses it)."""
    n, u = Fraction(n), Fraction(u)
    if n * u >= 1:
        raise ValueError("gamma needs n u < 1")
    return n * u / (1 - n * u)


def pow2(k) -> Fraction:
    """2 to the integer k, exactly."""
    k = Fraction(k)
    if k.denominator != 1:
        raise ValueError("pow2 takes an integer")
    return Fraction(2) ** int(k)


def _min(*a):
    return min(Fraction(x) for x in a)


def _max(*a):
    return max(Fraction(x) for x in a)


FUNCTIONS = {"gamma": gamma, "pow2": pow2, "min": _min, "max": _max, "abs": lambda x: abs(Fraction(x))}


def number(v) -> Fraction:
    """An exact rational from an int, a decimal string ("2e-3") or a float (its exact binary value)."""
    if isinstance(v, bool):
        raise ValueError("a boolean is not a number")
    if isinstance(v, (int, Fraction)):
        return Fraction(v)
    if isinstance(v, float):
        return Fraction(v)
    if isinstance(v, str):
        return Fraction(v.strip())
    raise ValueError(f"not a number: {v!r}")


def evaluate(expr, env: Mapping[str, Fraction]) -> Fraction:
    """The exact value of ``expr`` (a number or an expression string) with the names of ``env``."""
    if not isinstance(expr, str):
        return number(expr)
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"bad expression {expr!r}: {e.msg}") from None
    return _ev(tree.body, env, expr)


def _ev(n, env, src) -> Fraction:
    if isinstance(n, ast.Constant):
        if isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            # a decimal literal means its decimal value, not the nearest binary float
            seg = ast.get_source_segment(src, n)
            return Fraction(seg) if seg is not None and isinstance(n.value, float) else Fraction(n.value)
        raise ValueError(f"{src!r}: constant {n.value!r} is not a number")
    if isinstance(n, ast.Name):
        if n.id not in env:
            raise ValueError(f"{src!r}: unknown name {n.id!r}")
        return Fraction(env[n.id])
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = _ev(n.operand, env, src)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.BinOp):
        a, b = _ev(n.left, env, src), _ev(n.right, env, src)
        if isinstance(n.op, ast.Add):
            return a + b
        if isinstance(n.op, ast.Sub):
            return a - b
        if isinstance(n.op, ast.Mult):
            return a * b
        if isinstance(n.op, ast.Div):
            if b == 0:
                raise ValueError(f"{src!r}: division by zero")
            return a / b
        if isinstance(n.op, ast.Pow):
            if b.denominator != 1 or abs(b) > 4096:
                raise ValueError(f"{src!r}: an exponent must be an integer of at most 4096")
            return a ** int(b)
    if isinstance(n, ast.Compare) and len(n.ops) == 1:
        a, b = _ev(n.left, env, src), _ev(n.comparators[0], env, src)
        ops = {ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b, ast.Eq: a == b, ast.NotEq: a != b}
        if type(n.ops[0]) in ops:
            return Fraction(int(ops[type(n.ops[0])]))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCTIONS and not n.keywords:
        return FUNCTIONS[n.func.id](*[_ev(x, env, src) for x in n.args])
    raise ValueError(f"{src!r}: {ast.dump(n)[:40]} is not allowed in a certificate expression")


def _mono(key: str) -> Mono:
    key = key.strip()
    if key in ("1", ""):
        return ()
    parts = [p.strip() for p in key.split("*")]
    if not all(p.isidentifier() for p in parts):
        raise ValueError(f"bad monomial {key!r}: scale names joined by *")
    return tuple(sorted(parts))


def mono_text(m: Mono) -> str:
    """A monomial as text: its scale names joined by *, or 1."""
    return "*".join(m) if m else "1"


class Form:
    """A polynomial with nonnegative rational coefficients over scales (see the module docstring)."""

    __slots__ = ("c",)

    def __init__(self, coeffs: Mapping[Mono, Fraction] = None):
        self.c: Dict[Mono, Fraction] = {}
        for m, v in (coeffs or {}).items():
            v = Fraction(v)
            if v < 0:
                raise ValueError(f"negative coefficient {v} of {mono_text(m)}")
            if v:
                self.c[tuple(sorted(m))] = self.c.get(tuple(sorted(m)), Fraction(0)) + v

    @classmethod
    def parse(cls, spec: Mapping[str, object], env: Mapping[str, Fraction]) -> "Form":
        """From a certificate dict {"S": "gamma(K - 1, u)", "R*S": "u", "1": 0}."""
        if not isinstance(spec, Mapping):
            raise ValueError(f"a bound is a dict of monomial: coefficient, not {spec!r}")
        out: Dict[Mono, Fraction] = {}
        for k, v in spec.items():
            m = _mono(k)
            out[m] = out.get(m, Fraction(0)) + evaluate(v, env)
        return cls(out)

    @classmethod
    def const(cls, v) -> "Form":
        """The constant form v."""
        return cls({(): Fraction(v)})

    @classmethod
    def scale(cls, name: str, v=1) -> "Form":
        """The form v times the scale `name`."""
        return cls({(name,): Fraction(v)})

    def __add__(self, o: "Form") -> "Form":
        d = dict(self.c)
        for m, v in o.c.items():
            d[m] = d.get(m, Fraction(0)) + v
        return Form(d)

    def __mul__(self, o) -> "Form":
        if not isinstance(o, Form):
            return Form({m: v * Fraction(o) for m, v in self.c.items()})
        d: Dict[Mono, Fraction] = {}
        for m1, v1 in self.c.items():
            for m2, v2 in o.c.items():
                m = tuple(sorted(m1 + m2))
                d[m] = d.get(m, Fraction(0)) + v1 * v2
        return Form(d)

    __rmul__ = __mul__

    def le(self, o: "Form") -> bool:
        """Coefficient by coefficient at most ``o`` (so at most ``o`` for every value of the scales)."""
        return all(v <= o.c.get(m, Fraction(0)) for m, v in self.c.items())

    def excess(self, o: "Form"):
        """The first monomial where this form is above ``o``: (monomial, this, o) or None."""
        for m, v in sorted(self.c.items()):
            if v > o.c.get(m, Fraction(0)):
                return m, v, o.c.get(m, Fraction(0))
        return None

    def scales(self) -> Iterable[str]:
        """The scale names this form uses, sorted."""
        return sorted({s for m in self.c for s in m})

    def substitute(self, name: str, by: "Form") -> "Form":
        """Each monomial holding ``name`` loses one factor of it, times ``by`` (monotone: ``name <= by``
        and every coefficient nonnegative make the result at least the form)."""
        d = Form()
        for m, v in self.c.items():
            if name in m:
                i = m.index(name)
                rest = Form({m[:i] + m[i + 1:]: v})
                d = d + rest * by
            else:
                d = d + Form({m: v})
        return d

    def value(self, at: Mapping[str, Fraction]) -> Fraction:
        """The value with every scale given (the largest value when ``at`` holds upper bounds)."""
        tot = Fraction(0)
        for m, v in self.c.items():
            t = v
            for s in m:
                if s not in at:
                    raise KeyError(s)
                t *= Fraction(at[s])
            tot += t
        return tot

    def as_dict(self) -> Dict[str, str]:
        """Coefficients as text, keyed by monomial."""
        return {mono_text(m): str(v) for m, v in sorted(self.c.items())}

    def __repr__(self) -> str:
        return "Form(" + ", ".join(f"{mono_text(m)}: {float(v):.6g}" for m, v in sorted(self.c.items())) + ")"


def ln2_enclosure(terms: int = 80) -> Tuple[Fraction, Fraction]:
    """Rational ``lo <= ln 2 <= hi`` from ``ln 2 = sum_{k >= 1} 1 / (k 2^k)``: the partial sum of ``terms``
    terms is below it, and the remainder is below ``sum_{k > n} 1 / ((n + 1) 2^k) = 1 / ((n + 1) 2^n)``."""
    lo = sum(Fraction(1, k * 2 ** k) for k in range(1, terms + 1))
    return lo, lo + Fraction(1, (terms + 1) * 2 ** terms)
