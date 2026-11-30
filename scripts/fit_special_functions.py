"""Coefficients of truestar/ir/importer_special.py (erfc, lgamma, digamma), computed here.

Each is the Chebyshev interpolant of a smooth function on [-1, 1] at 4n nodes in 60 digit arithmetic
(mpmath), cut to n terms and written in powers of the variable:

* ERFC: (1 + 2x) exp(x^2) erfc(x) as a function of s = 2 (1/2 + 3) / (x + 3) - 1, x in [1/2, inf)
* LGAMMA: lgamma(2 + u) / (u (u + 1)), u in [-1, 1]
* DIGAMMA: digamma(2 + u) / (2 + u - r), r the positive root of digamma

    python scripts/fit_special_functions.py      # prints the tables
"""

import mpmath as mp

mp.mp.dps = 60


def fit(f, n):
    N = 4 * n
    nodes = [mp.cos(mp.pi * (j + mp.mpf(1) / 2) / N) for j in range(N)]
    vals = [f(x) for x in nodes]
    c = [2 * sum(vals[j] * mp.cos(mp.pi * k * (j + mp.mpf(1) / 2) / N) for j in range(N)) / N for k in range(n)]
    c[0] /= 2
    polys = [[mp.mpf(1)], [mp.mpf(0), mp.mpf(1)]]
    for _ in range(2, n):
        t = [mp.mpf(0)] + [2 * v for v in polys[-1]]
        for i, v in enumerate(polys[-2]):
            t[i] -= v
        polys.append(t)
    out = [mp.mpf(0)] * n
    for k in range(n):
        for i, v in enumerate(polys[k]):
            out[i] += c[k] * v
    return [float(v) for v in out]


def tables():
    qmax = 1 / (mp.mpf(1) / 2 + 3)

    def erfc_part(s):
        x = 2 / (qmax * (1 + s)) - 3
        return (1 + 2 * x) * mp.exp(x * x) * mp.erfc(x)
    root = mp.findroot(mp.digamma, 1.46)
    return {"ERFC": fit(erfc_part, 26),
            "LGAMMA": fit(lambda u: mp.loggamma(2 + u) / (u * (u + 1)), 32),
            "DIGAMMA": fit(lambda u: mp.digamma(2 + u) / (2 + u - root), 34),
            "STIRLING": [float(mp.bernoulli(2 * k) / (2 * k * (2 * k - 1))) for k in range(1, 12)],
            "PSI_TAIL": [float(mp.bernoulli(2 * k) / (2 * k)) for k in range(1, 12)]}, root


if __name__ == "__main__":
    tabs, root = tables()
    for name, co in tabs.items():
        print(f"{name} = (")
        for i in range(0, len(co), 3):
            print("    " + " ".join(f"{v!r}," for v in co[i:i + 3]))
        print(")")
    print("DIGAMMA_ROOT =", mp.nstr(root, 40))
