"""Slope tests of bounded tier claims (docs/VERIFIER_BOUNDS.md, Slope tests).

A bound claimed to grow like K^p (K the length of a sum or dot product, or the scale of an
argument) can pass every single run and still be wrong: if the observed error grows faster than
K^p, it crosses the bound at some K beyond the tested ones. Code verification practice checks the
order by sweeping the parameter and fitting the slope of log error against log K. ``slope_test``
does that for one claim: per input kind (random, adversarial) it measures the largest normalized
error over a few trials at each K, fits the least squares slope of log2(error) on log2(K) and
compares it with the claimed exponent (plus a fit slack, default 0.1). It also checks the observed
error against the claimed bound at every K when the claim states one.

``CLAIMS`` lists the bounded tiers Truestar states: the float64 index order sum of the CPU
contractions (SEM-SUM-3, SEM-MATMUL-4), the order free sum's grid error (SEM-OSUM-1), the worst
case and probable bounds of ``truestar.opbounds``, the derived sum tolerance of
``truestar.tolerance`` (``_running_sigma``) and the round once float64 sequences (ROUND_ONCE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ..frontend.types import Tensor  # noqa: F401  (the annotation of _compiled_dot, read by the front end)

U32 = 2.0 ** -24
U64 = 2.0 ** -53
SLACK = 0.15


@dataclass
class Claim:
    """One bounded tier: how its error is measured and how fast its bound may grow.

    Args:
        name: a short id.
        source: where the claim is stated (doc and rule or function).
        exponent: the claimed growth exponent p of the normalized bound in K.
        measure: ``measure(K, kind, rng)`` returns the normalized error of one trial.
        bound: ``bound(K)``: the claimed normalized bound, or None when only the growth is claimed.
        Ks: the swept values of K.
        kinds: the input kinds swept.
        premise: the assumption the claim states it needs, when it has one (a violated premise is
            reported with the verdict).
        unit: what the normalized error is measured in.
    """

    name: str
    source: str
    exponent: float
    measure: Callable[[int, str, np.random.Generator], float]
    bound: Optional[Callable[[int], float]] = None
    Ks: Sequence[int] = tuple(2 ** e for e in range(4, 17, 2))
    kinds: Sequence[str] = ("random", "adversarial")
    premise: str = ""
    unit: str = ""


@dataclass
class SlopeResult:
    """The sweep of one claim and input kind.

    Args:
        claim: the claim name.
        kind: the input kind.
        Ks: the K values.
        errors: the largest normalized error per K.
        slope: the fitted log log slope.
        exponent: the claimed exponent.
        within: True when the slope is at most exponent + slack and no error is over the bound.
        over_bound: the K values whose error exceeds the stated bound.
    """

    claim: str
    kind: str
    Ks: List[int]
    errors: List[float]
    slope: float
    exponent: float
    within: bool
    over_bound: List[int] = field(default_factory=list)
    premise: str = ""

    def as_dict(self) -> Dict[str, Any]:
        """JSON ready form."""
        return {"claim": self.claim, "kind": self.kind, "Ks": self.Ks, "errors": self.errors,
                "slope": self.slope, "exponent": self.exponent, "within": self.within,
                "over_bound": self.over_bound, **({"premise": self.premise} if self.premise else {})}


def fit_slope(Ks: Sequence[float], errors: Sequence[float]) -> float:
    """Least squares slope of log2(error) on log2(K), over the points with a positive error.

    Args:
        Ks: the parameter values (positive).
        errors: the observed errors.

    Returns:
        The slope; nan when fewer than three points have a positive error.
    """
    pts = [(math.log2(k), math.log2(e)) for k, e in zip(Ks, errors) if e > 0 and math.isfinite(e)]
    if len(pts) < 3:
        return math.nan
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    xm = x - x.mean()
    return float((xm * (y - y.mean())).sum() / (xm * xm).sum())


def slope_test(claim: Claim, trials: int = 6, seed: int = 0, slack: float = SLACK,
               Ks: Optional[Sequence[int]] = None, kinds: Optional[Sequence[str]] = None) -> List[SlopeResult]:
    """Sweep K for a claim and test the fitted slope against its exponent.

    Args:
        claim: the Claim.
        trials: trials per K (the largest normalized error is kept).
        seed: the generator seed.
        slack: allowed excess of the fitted slope over the exponent (fit noise).
        Ks: override of the claim's K values.
        kinds: override of the claim's input kinds.

    Returns:
        One SlopeResult per input kind.
    """
    out = []
    for kind in (kinds or claim.kinds):
        rng = np.random.default_rng(seed)
        ks = [k if isinstance(k, float) and k != int(k) or k < 1 else int(k) for k in (Ks or claim.Ks)]
        errs = []
        for K in ks:
            errs.append(max(claim.measure(K, kind, rng) for _ in range(trials)))
        s = fit_slope(ks, errs)
        over = [k for k, e in zip(ks, errs) if claim.bound is not None and e > claim.bound(k)]
        within = (not math.isnan(s)) and s <= claim.exponent + slack and not over
        if math.isnan(s) and all(e == 0 for e in errs):
            within = True       # exact at every K: no growth at all
            s = 0.0
        out.append(SlopeResult(claim.name, kind, ks, [float(e) for e in errs], float(s), claim.exponent,
                               bool(within), over, claim.premise))
    return out


# --------------------------------------------------------------------------- input families


def _random_terms(K: int, rng) -> np.ndarray:
    return rng.random(K).astype(np.float32)


def biased_float32_terms(K: int, rng, frac: float = 0.4) -> np.ndarray:
    """float32 terms in [1, 2), all distinct in general, chosen so that every add of a float32
    running sum (in index order) discards ``frac`` of an ulp: each step rounds down, so the errors
    add up instead of cancelling. The spread of the terms passes the independence test of
    ``truestar.tolerance`` (``_independent``) for K up to a few thousand.

    Args:
        K: the term count.
        rng: a NumPy generator.
        frac: the discarded fraction of the running sum's ulp, below 0.5.

    Returns:
        float32 array [K].
    """
    t = np.empty(K, np.float32)
    s = np.float32(0)
    g = 2.0 ** -23
    for k in range(K):
        base = 1.0 + float(rng.random())
        ul = float(np.spacing(s)) if s != 0 else 0.0
        if ul > g:
            base = base - math.fmod(base, ul) + frac * ul
        t[k] = np.float32(round(base / g) * g)
        s = np.float32(s + t[k])
    return t


def biased_float64_terms(K: int, rng, frac: float = 0.4) -> np.ndarray:
    """float64 terms of at most 48 significant bits (each is the exact product of two float32
    values' widths) whose float64 running sum discards ``frac`` of an ulp at every add.

    Args:
        K: the term count.
        rng: a NumPy generator.
        frac: the discarded fraction.

    Returns:
        float64 array [K].
    """
    t = np.empty(K)
    s = 0.0
    g = 2.0 ** -47
    for k in range(K):
        base = 1.0 + math.floor(float(rng.random()) * 2 ** 20) * 2.0 ** -20
        ul = math.ulp(s) if s else 0.0
        if ul > g:
            base = base + round(frac * ul / g) * g
        t[k] = base
        s = s + base
    return t


def _seq32(t: np.ndarray) -> float:
    return float(np.cumsum(t.astype(np.float32), dtype=np.float32)[-1]) if t.size else 0.0


def _seq64(t: np.ndarray) -> float:
    return float(np.cumsum(np.asarray(t, dtype=np.float64))[-1]) if t.size else 0.0


def _exact(t) -> float:
    return math.fsum(np.asarray(t, dtype=np.float64).tolist())


# --------------------------------------------------------------------------- measures


def _m_sum64(K, kind, rng):
    t = (_random_terms(K, rng).astype(np.float64) * _random_terms(K, rng).astype(np.float64)
         if kind == "random" else biased_float64_terms(K, rng))
    return abs(_seq64(t) - _exact(t)) / (U64 * float(np.abs(t).sum()))


def _m_sum32(K, kind, rng):
    t = _random_terms(K, rng) if kind == "random" else biased_float32_terms(K, rng)
    return abs(_seq32(t) - _exact(t)) / (U32 * float(np.abs(t.astype(np.float64)).sum()))


def _m_osum(K, kind, rng):
    from ..kernel.ordersum import PRECISION_BITS, order_free_sum_numpy
    big = np.float32(2.0 ** 20)
    if kind == "random":
        t = _random_terms(K, rng) + np.float32(1.0)
    else:
        step = 2.0 ** (20 - PRECISION_BITS + 1)       # the grid of a row whose top term is 2^20
        base = 1.0 + np.floor(rng.random(K) * 2 ** 10) * 2.0 ** -10
        t = (base + 0.4 * step).astype(np.float32)
    t = np.concatenate([[big], t[:K - 1]]).astype(np.float32)
    L = int(math.frexp(float(big))[1]) - 1 - PRECISION_BITS + 1      # emax - 126 - PRECISION_BITS
    q = np.rint(np.ldexp(t.astype(np.float64), -L)).astype(np.int64)  # each term onto the grid, ties to even
    total = int(q.sum())
    got = float(np.asarray(order_free_sum_numpy(t[None, :])).reshape(-1)[0])
    if got != float(np.float32(math.ldexp(total, L))):
        raise AssertionError("order_free_sum_numpy is not the grid total rounded once (SEM-OSUM-1)")
    # the grid error alone: the final float32 rounding of a row topped by 2^20 is 2^15 grid steps,
    # so it would hide the growth of the grid error below K = 2^15
    return abs(math.ldexp(total, L) - _exact(t)) / 2.0 ** L


def _m_sigma(K, kind, rng):
    import torch

    from .. import tolerance as T
    t = _random_terms(K, rng) if kind == "random" else biased_float32_terms(K, rng)
    sig = float(T._running_sigma(torch.from_numpy(t.astype(np.float64))[None], U32)[0])
    return abs(_seq32(t) - _exact(t)) / sig


_DOT: Dict[str, Any] = {}


def _compiled_dot():
    """One compiled CPU dot product over a symbolic length (compiled once per process; called under
    the float64 contraction contract, rounding.float64_contract)."""
    if "f" not in _DOT:
        import truestar
        from ..compiler import CompiledExecutor

        @truestar.native(executor=CompiledExecutor("cpu", "float32"))
        def dot(x: Tensor[1, "K"], y: Tensor["K", 1]) -> Tensor[1, 1]:
            return x @ y

        _DOT["f"] = dot
    return _DOT["f"]


def _m_cpu_dot(K, kind, rng):
    import torch
    if kind == "random":
        x, y = _random_terms(K, rng) * np.float32(2) - np.float32(0.5), _random_terms(K, rng)
    else:      # the terms that make a float32 accumulator round the same way at every add
        x, y = biased_float32_terms(K, rng), np.ones(K, np.float32)
    from .rounding import float64_contract
    with float64_contract():   # the claim is the float64 contract's (TRUESTAR_CPU_ACC=float64)
        got = float(_compiled_dot()(torch.from_numpy(x[None, :].copy()), torch.from_numpy(y[:, None].copy()))[0, 0])
    z = _exact(x.astype(np.float64) * y.astype(np.float64))
    return abs(got - z) / float(np.spacing(np.float32(abs(z))))


def _round_once_measure(name: str):
    def m(K, kind, rng):
        import mpmath
        import torch

        from ..kernel import roundonce
        lo = float(K)
        x = lo * (1.0 + rng.random(48))
        if kind == "adversarial":      # the binade's ends and the float32 values next to them
            x = np.concatenate([x[:40], [lo, np.nextafter(np.float32(2 * lo), np.float32(0))]])
        if name in ("exp", "tanh", "erf", "sigmoid"):
            x = np.concatenate([x, -x])
        x = x.astype(np.float32)
        if name == "exp":
            x = x[np.abs(x) < 88.0]
        v = roundonce.value64(name, torch.from_numpy(x), patched=False).numpy()
        mpmath.mp.prec = 120
        f = {"exp": mpmath.exp, "log": mpmath.log, "tanh": mpmath.tanh, "erf": mpmath.erf,
             "sigmoid": lambda z: 1 / (1 + mpmath.exp(-z)), "rsqrt": lambda z: 1 / mpmath.sqrt(z)}[name]
        worst = 0.0
        for xi, vi in zip(x.tolist(), v.tolist()):
            ref = f(mpmath.mpf(xi))
            if ref == 0:
                continue
            worst = max(worst, float(abs((mpmath.mpf(vi) - ref) / ref)) / U64)
        return worst
    return m


_RO_KS = {"exp": tuple(2.0 ** e for e in range(-20, 7, 2)), "log": tuple(2.0 ** e for e in range(-96, 97, 16)),
          "tanh": tuple(2.0 ** e for e in range(-20, 4, 2)), "erf": tuple(2.0 ** e for e in range(-20, 2, 2)),
          "sigmoid": tuple(2.0 ** e for e in range(-20, 7, 2)), "rsqrt": tuple(2.0 ** e for e in range(-96, 97, 16))}


def claims(include_round_once: bool = True, include_compiled: bool = True) -> List[Claim]:
    """The bounded tier claims Truestar states, ready for ``slope_test``.

    Args:
        include_round_once: True (default) adds the six round once float64 sequences (needs mpmath).
        include_compiled: True (default) adds the compiled CPU dot product (needs numba).

    Returns:
        A list of Claim.
    """
    from .. import opbounds as OB
    out = [
        Claim("sum_float64_index_order", "docs/SEMANTICS.md SEM-SUM-3, SEM-MATMUL-4: float64 index order "
              "accumulator, |S - z| <= gamma_(K-1)(2^-53) sum|t|", 1.0, _m_sum64,
              bound=lambda K: OB.gamma(max(K - 1, 1), U64) / U64, unit="u64 * sum|t|"),
        Claim("osum_grid", "docs/SEMANTICS.md SEM-OSUM-1: error <= n 2^(L-1) plus half an ulp of the result",
              1.0, _m_osum, bound=lambda K: K / 2.0, unit="2^L (the row's grid step)"),
        Claim("opbounds_worst_case", "docs/TOLERANCE.md, truestar.opbounds worst case gamma_n u sum|x| "
              "(any order, float32 accumulation)", 1.0, _m_sum32,
              bound=lambda K: OB.gamma(K, U32) / U32, unit="u32 * sum|t|"),
        Claim("opbounds_probable", "docs/TOLERANCE.md, truestar.opbounds probable bound "
              "exp(lam sqrt(n) u + n u^2 / (1 - u)) - 1 (probabilistic rounding error analysis)", 0.5, _m_sum32,
              bound=lambda K: OB.gamma_probable(K, U32, 0.999) / U32,
              premise="independent, mean zero rounding errors", unit="u32 * sum|t|"),
        Claim("tolerance_running_sum", "docs/TOLERANCE.md sums: truestar.tolerance._running_sigma, the "
              "two tier sigma of a running sum (judged at lambda >= 8 sigma)", 0.0, _m_sigma,
              bound=lambda K: 8.0, Ks=tuple(2 ** e for e in range(4, 13, 2)),
              premise="the probabilistic tier is taken only where _independent and the repeat share say "
                      "the step errors are independent", unit="sigma"),
    ]
    if include_compiled:
        out.insert(1, Claim("cpu_dot_output", "docs/SEMANTICS.md SEM-MATMUL-4, float64 contract "
                            "(TRUESTAR_CPU_ACC=float64): the compiled CPU dot is rnd32 of "
                            "the float64 index order sum, within half an ulp plus gamma_K(2^-53) sum|xy|", 0.0,
                            _m_cpu_dot, bound=lambda K: 0.5 + OB.gamma(K, U64) * 2 ** 24 * K,
                            unit="float32 ulps of the exact value"))
    if include_round_once:
        for fn in ("exp", "log", "tanh", "erf", "sigmoid", "rsqrt"):
            out.append(Claim(f"round_once_{fn}", "docs/ROUND_ONCE.md: the float64 sequence's relative error is "
                             "at most 9.6 x 2^-53 (sampled), at every argument scale", 0.0,
                             _round_once_measure(fn), bound=lambda K: 9.6, Ks=_RO_KS[fn],
                             unit="2^-53 relative"))
    return out


def run_all(trials: int = 6, seed: int = 0, include_round_once: bool = True,
            names: Optional[Sequence[str]] = None, include_compiled: bool = True) -> List[SlopeResult]:
    """``slope_test`` of every claim (or the named ones).

    Args:
        trials: trials per K.
        seed: the seed.
        include_round_once: include the round once claims.
        names: claim names to run, default all.
        include_compiled: include the compiled CPU dot product.

    Returns:
        Every SlopeResult.
    """
    res = []
    for c in claims(include_round_once, include_compiled):
        if names and c.name not in names:
            continue
        res += slope_test(c, trials=trials, seed=seed)
    return res
