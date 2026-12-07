"""Fit the two polynomials of kernel/cpu_math.py that are not plain series: the log kernel's and the
cos kernel's. Run it to regenerate them; ``--check`` compares the fit with the module's literals.

    python tools/fit_cpu_math.py            # print the coefficients (hex) and the fit's error
    python tools/fit_cpu_math.py --check    # exit 1 unless cpu_math.LOG_FIT and COS_FIT match

Both targets are even functions written as a series in a squared variable, so the fit is a plain
polynomial in that variable (needs mpmath, a test dependency; not needed at import of cpu_math).

log
    For m in [sqrt(1/2), sqrt(2)] put v = (m - 1) / (m + 1), so m = (1 + v) / (1 - v) and
    log m = log(1 + v) - log(1 - v) = 2 v + 2 v^3 / 3 + 2 v^5 / 5 + ...  (|v| <= 3 - 2 sqrt 2).
    The kernel takes 2 v exactly and needs the rest as v^3 A(w), w = v^2, where
    A(w) = sum_{n >= 0} 2 w^n / (2 n + 3), on w in [0, LOG_W] (LOG_W just above (3 - 2 sqrt 2)^2).
cos
    cos r = 1 - r^2 / 2 + r^4 B(w), w = r^2, where B(w) = sum_{n >= 0} (-1)^n w^n / (2 n + 4)!, on
    w in [0, COS_W] (COS_W just above (pi/4)^2 plus the slack of the reduction).

Method: a Remez exchange for the minimax RELATIVE error of the polynomial against the target (the
target is evaluated from its series at 60 digits: no cancellation near w = 0). The reference starts
at the Chebyshev extrema of the interval; each round solves for the equioscillating polynomial,
finds the extrema of the error on a dense Chebyshev grid and keeps an alternating set containing the
largest one; it stops when the extrema agree to 1e-6. The coefficients are then rounded once to
the nearest double, and the error of the rounded polynomial is measured again on the grid. The
degree is the smallest one whose rounded polynomial is within 2^-62 of the target, relative: far
below what the kernels need (the polynomial part is under 1/100 of the result, so its error is
under 2^-68 of the result).
"""

from __future__ import annotations

import argparse
import sys
from fractions import Fraction

import mpmath
from mpmath import mpf

DPS = 60
TARGET = mpf(2) ** -64   # bound on the exact fit's share of the result's error, relative
LOG_W = mpf("0.0295")       # (3 - 2 sqrt 2)^2 = 0.029437...
COS_W = mpf("0.6170")       # (pi/4)^2 = 0.616850..., plus the reduction's slack


def log_target(w):
    """A(w) = sum 2 w^n / (2n + 3)."""
    s, term, n = mpf(0), mpf(1), 0
    while True:
        add = 2 * term / (2 * n + 3)
        s += add
        if abs(add) < mpf(10) ** -(DPS + 5):
            return s
        n += 1
        term *= w


def cos_target(w):
    """B(w) = sum (-1)^n w^n / (2n + 4)!."""
    s, term, n = mpf(0), mpf(1) / 24, 0
    while True:
        s += term
        if abs(term) < mpf(10) ** -(DPS + 5):
            return s
        n += 1
        term *= -w / ((2 * n + 3) * (2 * n + 4))


def _grid(a, b, n):
    return [a + (b - a) * (1 - mpmath.cos(mpmath.pi * i / (n - 1))) / 2 for i in range(n)]


def _poly(c, w):
    acc = mpf(0)
    for v in reversed(c):
        acc = acc * w + v
    return acc


def remez(f, b, deg, grid, fg, rounds=40):
    """Coefficients (mpf, lowest first) of the degree `deg` polynomial of least maximal relative
    error to f on [0, b]. The work is done in u = w / b on [0, 1] (a well conditioned system), and
    the coefficients are scaled back at the end. grid: points u, fg: f(b u) on them."""
    m = deg + 2
    grid_n = len(grid)
    ref = _grid(mpf(0), mpf(1), m)
    for _ in range(rounds):
        A = mpmath.matrix(m, m)
        rhs = mpmath.matrix(m, 1)
        for i, t in enumerate(ref):
            ft = f(b * t)
            for j in range(deg + 1):
                A[i, j] = t ** j
            A[i, deg + 1] = (-1) ** i * ft          # p(t_i) + (-1)^i E f(t_i) = f(t_i)
            rhs[i] = ft
        sol = mpmath.lu_solve(A, rhs)
        c = [sol[j] for j in range(deg + 1)]
        err = [(fv - _poly(c, t)) / fv for t, fv in zip(grid, fg)]
        # local extrema of the error on the grid (endpoints included)
        ext = []
        for i in range(grid_n):
            left = err[i - 1] if i > 0 else None
            right = err[i + 1] if i < grid_n - 1 else None
            e = err[i]
            if (left is None or abs(e) >= abs(left)) and (right is None or abs(e) >= abs(right)):
                ext.append(i)
        # one point per run of equal sign: the largest
        alt = []
        for i in ext:
            if alt and (err[i] > 0) == (err[alt[-1]] > 0):
                if abs(err[i]) > abs(err[alt[-1]]):
                    alt[-1] = i
            else:
                alt.append(i)
        while len(alt) > m:                          # drop the smaller end
            if abs(err[alt[0]]) < abs(err[alt[-1]]):
                alt.pop(0)
            else:
                alt.pop()
        if len(alt) < m:
            break
        mags = [abs(err[i]) for i in alt]
        ref = [grid[i] for i in alt]
        if max(mags) / min(mags) < 1 + mpf(10) ** -6:
            break
    return [v / b ** j for j, v in enumerate(c)]


def effect(c, b, grid, fg, scale):
    """Largest error the polynomial with coefficients c brings into the kernel's result, relative to
    that result: |poly - f| times scale(w) (log: w / 2, cos: w^2 / cos sqrt(w))."""
    cm = [mpf(v) for v in c]
    return max(abs(fv - _poly(cm, b * t)) * scale(b * t) for t, fv in zip(grid, fg))


def _to_double(x) -> float:
    """x rounded once to the nearest double (exact rational conversion)."""
    sign, man, exp, _ = x._mpf_              # x = (-1)^sign man 2^exp
    q = Fraction(int(man)) * (Fraction(2) ** int(exp) if exp >= 0 else Fraction(1, 2 ** -int(exp)))
    return float(-q if sign else q)


def fit(f, b, scale, start_deg, grid_n=3000):
    """(coefficients as doubles, effect of the exact minimax polynomial, effect of the rounded one)
    for the smallest degree whose exact minimax polynomial brings at most TARGET into the result."""
    grid = _grid(mpf(0), mpf(1), grid_n)
    fg = [f(b * t) for t in grid]
    deg = start_deg
    while True:
        c = remez(f, b, deg, grid, fg)
        e_exact = effect(c, b, grid, fg, scale)
        if e_exact <= TARGET:
            cd = tuple(_to_double(v) for v in c)
            return cd, e_exact, effect(cd, b, grid, fg, scale)
        deg += 1


def fits():
    mpmath.mp.dps = DPS
    return {"LOG_FIT": fit(log_target, LOG_W, lambda w: w / 2, 5),
            "COS_FIT": fit(cos_target, COS_W, lambda w: w * w / mpmath.cos(mpmath.sqrt(w)), 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with kernel/cpu_math.py")
    a = ap.parse_args(argv)
    out = fits()
    for name, (c, e_exact, e_round) in out.items():
        print(f"{name} = ({', '.join(f'float.fromhex({v.hex()!r})' for v in c)})")
        print(f"#   degree {len(c) - 1}; share of the result's relative error: fit 2^{float(mpmath.log(e_exact, 2)):.2f}, "
              f"after rounding to doubles 2^{float(mpmath.log(e_round, 2)):.2f}")
    if a.check:
        sys.path.insert(0, "src")
        from truestar.kernel import cpu_math
        bad = [n for n, (c, _, _) in out.items() if tuple(getattr(cpu_math, n)) != c]
        if bad:
            print("differs from kernel/cpu_math.py: " + ", ".join(bad))
            return 1
        print("kernel/cpu_math.py matches the fit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
