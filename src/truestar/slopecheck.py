"""Slope tests for Truestar's stated error bounds (docs/ROUNDING_MODEL.md, "Slope tests").

Author: Sharven Rane, 2026-12-05. Plan 0.4 item 16 (from code verification practice in nuclear
engineering: a claimed order of growth is checked by sweeping the size and fitting the slope).

A bound that is checked one run at a time can be wrong and still pass every run: if it claims
growth like sqrt(K) where the error really grows like K, each run at the sizes tested sits under
it, and the first larger size breaks it. A slope test sweeps K, and at each K records the worst
ratio of the observed error (against an exact or float64 reference) to the stated bound over many
elements and draws. It fails when

* any ratio exceeds 1 (the bound is exceeded at some K), or
* the least squares slope of log2(top ratio) against log2(K) is above ``tol``: the observed
  error grows faster than the bound claims, so the bound fails at some larger K even if it holds
  on the whole sweep (TS1962). The top ratio is the mean of the largest tenth of the ratios at a
  K: the single largest one is a noisy extreme (a sweep with two draws per K fitted a slope of
  +0.21 for a bound that, with sixteen draws, fits -0.02 to -0.09 over three seeds). A tier may
  fit over its asymptotic range only (``Tier.fit_from``): below it a constant floor of the bound
  (one ulp, the rounded run) dominates and the ratio rises with K until the sum's own term takes
  over (the derived tolerance below K = 256). Every K still gets the ratio <= 1 check.

The slope of the observed worst error and of the bound are reported too (``observed_slope``,
``bound_slope``); the verdict uses their difference, measured on the same elements.

Tiers (``TIERS``), each one stated bound in the code and the implementation it bounds:

| tier | stated bound | implementation measured | reference |
|---|---|---|---|
| order_free_sum | ``ordersum.error_bound`` (n 2**(L-1), before the final rounding) | the exact grid total (``ordersum.anchor``, ``quantize``) | the exact sum (integers) |
| order_free_sum_result | ``error_bound`` plus half an ulp of the float32 result | ``ordersum.order_free_sum`` | the exact sum |
| opbounds_sum_worst, opbounds_sum_probable | ``opbounds.bound_sum`` worst and probable | a sequential float32 sum and ``torch.sum`` | float64 sum (math.fsum) |
| opbounds_matmul_worst, opbounds_matmul_probable | ``opbounds.bound_matmul`` worst and probable | a sequential float32 dot and ``torch.matmul`` | float64 matmul |
| derived_tolerance | ``tolerance.derive(...).bound()`` (the bound ``truestar check``'s TS017 uses) | a sequential float32 dot and ``torch.matmul`` | ``derive``'s float64 run |
| cpu_linear | the CPU executor's float32 contract (the default): gamma_K(2**-24) sum|x w| + (1 + gamma_K) K 2**-150 | one float32 accumulator, one fma per product in k order (``fma32_array``) | exact products, math.fsum |
| cpu_linear_float64 | ``roundmodel`` sequential bound of TRUESTAR_CPU_ACC=float64: gamma_K(2**-53) sum|x w| (1 + u) + u |y| + 2**-150 | the CPU executor's float64 accumulation, one float32 rounding | exact products, math.fsum |
| per_call_enclosure | ``gemmbound.enclose_matmul`` (one float32 GEMM of absolute values per call) | a sequential float32 dot, ``torch.matmul``, the CPU executor's accumulation under either contract | exact products, math.fsum, its rounding added to the error |

The sliced float64 reference (kernel/f64emu.py) needs CUDA; its slope test is a GPU test
(OWED_GPU.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE = "TS1962"
DEFAULT_TOL = 0.1
FAST_KS = tuple(2 ** k for k in range(4, 14))       # 16 .. 8192
SLOW_KS = tuple(2 ** k for k in range(4, 19))       # 16 .. 262144


def fit_slope(ks: Sequence[int], ys: Sequence[float]) -> float:
    """Least squares slope of log2(y) against log2(k), over the points with y > 0."""
    pts = [(math.log2(k), math.log2(y)) for k, y in zip(ks, ys) if y > 0 and math.isfinite(y)]
    if len(pts) < 2:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx else 0.0


@dataclass
class SlopeResult:
    """The verdict of one slope test: per K ratios and errors, fitted slopes and failures."""
    tier: str
    family: str
    implementation: str
    ks: List[int]
    worst_ratio: List[float]            # per K: max observed error / bound
    top_ratio: List[float]              # per K: mean of the largest tenth of the ratios (fitted)
    worst_error: List[float]            # per K: max observed error
    bound_at_worst: List[float]         # per K: the bound at the element of the worst ratio
    ratio_slope: float
    observed_slope: float
    bound_slope: float
    tol: float
    failures: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when no K exceeded the bound and the ratio slope is within tol."""
        return not self.failures

    @property
    def code(self) -> Optional[str]:
        """TS1962 when the test failed, else None."""
        return None if self.ok else CODE

    def as_dict(self) -> Dict:
        """The result as a JSON ready dict (with ok and code)."""
        d = dict(self.__dict__)
        d.update(ok=self.ok, code=self.code)
        return d

    def text(self) -> str:
        """One line summary, with the failures when there are any."""
        head = (f"{self.tier} [{self.family}, {self.implementation}]: ratio slope {self.ratio_slope:+.3f} "
                f"(observed {self.observed_slope:+.3f}, bound {self.bound_slope:+.3f}), worst ratio "
                f"{max(self.worst_ratio):.3g}")
        return head + ("" if self.ok else f"  {CODE}: " + "; ".join(self.failures))


# --------------------------------------------------------------------------- data


def _draw(family: str, shape: Tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    if family == "gaussian":
        return rng.standard_normal(shape).astype(np.float32)
    if family == "positive":
        return rng.random(shape).astype(np.float32)
    if family == "wide":      # random signs, magnitudes log uniform over 2**-40 .. 2**0
        mag = np.exp2(rng.uniform(-40.0, 0.0, size=shape))
        return (np.where(rng.random(shape) < 0.5, -1.0, 1.0) * mag).astype(np.float32)
    raise ValueError(f"TS023: input family {family!r}: gaussian, positive or wide")


def _exact_row_sums(x: np.ndarray) -> List[int]:
    """Exact sums of float32 rows as integers in units of 2**-149."""
    bits = x.view(np.int32).astype(np.int64)
    e = (bits >> 23) & 0xFF
    m = np.where(e > 0, (bits & 0x7FFFFF) | 0x800000, bits & 0x7FFFFF)
    sh = np.maximum(e, 1) - 1
    sign = np.where(bits < 0, -1, 1)
    out = []
    for r in range(x.shape[0]):
        out.append(sum(int(s) * (int(mm) << int(k)) for s, mm, k in zip(sign[r], m[r], sh[r])))
    return out


# --------------------------------------------------------------------------- tiers


def _osum_adversarial(K: int, trials: int, rng: np.random.Generator) -> np.ndarray:
    """Rows whose grid rounding errors all have one sign: one term 1.0 fixes the anchor (grid
    2**-38), every other term is (8 j + 3) 2**-41, 3/8 of a grid step above a grid point."""
    j = rng.integers(0, 2 ** 20, size=(trials, K)).astype(np.int64)
    x = ((8 * j + 3).astype(np.float64) * 2.0 ** -41).astype(np.float32)
    x[:, 0] = 1.0
    return x


def _order_free(K, trials, rng, family, final: bool):
    import torch
    from .kernel import ordersum as O
    x = _osum_adversarial(K, trials, rng) if family == "adversarial" else _draw(family, (trials, K), rng)
    t = torch.from_numpy(x)
    exact = _exact_row_sums(x)
    bound = O.error_bound(t, -1).numpy().astype(np.float64)
    errs = []
    if final:
        y = O.order_free_sum(t, -1).numpy()
        for r in range(trials):
            v = float(y[r])
            ev = exact[r] * 2.0 ** -149        # float64 rounding of the exact value: error <= 2**-53 |v|
            errs.append(abs(v - ev))
            _, ex = math.frexp(abs(v)) if v else (0, -148)
            bound[r] += 2.0 ** (max(ex, -125) - 25) + 2.0 ** -53 * abs(ev)
    else:
        emax = O.anchor(t, -1, keepdim=True)
        q, _, _, _ = O.quantize(t, emax)
        tot = q.sum(dim=-1).tolist()
        L = (emax.squeeze(-1).to(torch.int64) - 126 - O.PRECISION_BITS).tolist()
        for r in range(trials):
            # |tot 2**L - exact| exactly, in units of 2**-149, then as a float
            d = tot[r] * (2 ** (L[r] + 149)) - exact[r] if L[r] + 149 >= 0 else None
            errs.append(abs(d) * 2.0 ** -149 if d is not None else abs(tot[r] * 2.0 ** L[r] - exact[r] * 2.0 ** -149))
    return np.array(errs), bound


def _seq_f32_sum(x: np.ndarray) -> np.ndarray:
    """Sequential float32 sum along the last axis (each add rounded to float32)."""
    return np.cumsum(x, axis=-1, dtype=np.float32)[..., -1]


def _opbounds_sum(K, trials, rng, family, which: str, impl: str):
    import torch
    from . import opbounds
    x = _draw(family, (trials, K), rng)
    ref = np.array([math.fsum(row.astype(np.float64)) for row in x])
    if impl == "sequential":
        y = _seq_f32_sum(x).astype(np.float64)
    else:
        y = torch.from_numpy(x).sum(-1).numpy().astype(np.float64)
    b = opbounds.bound_sum(torch.from_numpy(x), -1, acc="float32")
    bound = getattr(b, which).numpy() + 2.0 ** -53 * np.abs(ref)      # reference rounding
    return np.abs(y - ref), bound


def _opbounds_matmul(K, trials, rng, family, which: str, impl: str):
    import torch
    from . import opbounds
    M = N = 4
    errs, bounds = [], []
    for _ in range(max(1, trials // 4)):
        a = _draw(family, (M, K), rng)
        b = _draw(family, (K, N), rng)
        ref = a.astype(np.float64) @ b.astype(np.float64)
        S = np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64))
        if impl == "sequential":
            p = (a[:, :, None] * b[None, :, :]).astype(np.float32)          # float32 products
            y = np.cumsum(p, axis=1, dtype=np.float32)[:, -1, :].astype(np.float64)
        else:
            y = (torch.from_numpy(a) @ torch.from_numpy(b)).numpy().astype(np.float64)
        bd = getattr(opbounds.bound_matmul(torch.from_numpy(a), torch.from_numpy(b), acc="float32"), which).numpy()
        errs.append(np.abs(y - ref).ravel())
        bounds.append((bd + K * 2.0 ** -53 * S / (1 - K * 2.0 ** -53)).ravel())   # float64 reference error
    return np.concatenate(errs), np.concatenate(bounds)


def _derived(K, trials, rng, family, impl: str = "torch"):
    import torch
    from . import tolerance
    errs, bounds = [], []
    for _ in range(max(1, trials // 8)):
        a = torch.from_numpy(_draw(family, (4, K), rng))
        b = torch.from_numpy(_draw(family, (K, 4), rng))
        if impl == "sequential":
            p = (a.numpy()[:, :, None] * b.numpy()[None, :, :]).astype(np.float32)
            out = torch.from_numpy(np.cumsum(p, axis=1, dtype=np.float32)[:, -1, :].copy())
        else:
            out = a @ b
        T = tolerance.derive(lambda x, y: x @ y, (a, b), like=out, cache=False)
        errs.append((out.double() - T.reference[0]).abs().reshape(-1).numpy())
        bounds.append(T.bound(0).reshape(-1).numpy())
    return np.concatenate(errs), np.concatenate(bounds)


def cpu_linear_bound(S: np.ndarray, ref: np.ndarray, K: int) -> np.ndarray:
    """Stated bound of the CPU executor's contraction under TRUESTAR_CPU_ACC=float64 (roundmodel,
    sequential float64 accumulation of exact products, then one rounding to float32):
    gamma_K(2**-53) S (1 + 2**-24) + 2**-24 |ref| + 2**-150, S = sum |x_k w_k|."""
    u64, u32 = 2.0 ** -53, 2.0 ** -24
    g = K * u64 / (1 - K * u64)
    return g * S * (1 + u32) + u32 * np.abs(ref) + 2.0 ** -150


def cpu_linear_bound32(S: np.ndarray, K: int) -> np.ndarray:
    """Stated bound of the CPU executor's contraction under its float32 contract (the default):
    one float32 accumulator from +0, one fma per product in k order, K roundings of unit 2**-24, an
    fma result in the subnormal range off by at most 2**-150 more: gamma_K(2**-24) S +
    (1 + gamma_K) K 2**-150, S = sum |x_k w_k| (the any order float32 model, gemmbound)."""
    u32 = 2.0 ** -24
    g = K * u32 / (1 - K * u32)
    return g * S + (1 + g) * K * 2.0 ** -150


def fma32_array(a, b, c) -> np.ndarray:
    """fusedMultiplyAdd(a, b, c) rounded once to float32, elementwise over float32 arrays.

    The product of two float32 values is exact in float64; TwoSum gives the exact error e of the
    float64 sum s = p + c; s moved to its odd neighbour towards e when e != 0 is the exact value
    rounded to odd at 53 bits, which then rounds to float32 as the exact value would (53 >= 24 + 2;
    Boldo and Melquiond, IEEE TC 2008). tests/cpu_acc_ref.py holds the same function, checked there
    against fma32 in rational arithmetic."""
    a64 = np.asarray(a, np.float32).astype(np.float64)
    b64 = np.asarray(b, np.float32).astype(np.float64)
    c64 = np.asarray(c, np.float32).astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        p = a64 * b64
        s = p + c64
        bb = s - p
        e = (p - (s - bb)) + (c64 - bb)
        move = np.isfinite(s) & np.isfinite(e) & (e != 0) & ((s.view(np.int64) & 1) == 0)
        s = np.where(move, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
        return s.astype(np.float32)


def cpu_dot32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a [..., M, K] @ b [..., K, N] under the CPU executor's float32 contract: one float32
    accumulator per output from +0, one fma32 per product, k = 0, 1, ..."""
    acc = np.zeros(np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (a.shape[-2], b.shape[-1]), np.float32)
    for k in range(a.shape[-1]):
        acc = fma32_array(a[..., :, k:k + 1], b[..., k:k + 1, :], acc)
    return acc


def _cpu_linear(K, trials, rng, family, impl: str = "cpu_executor"):
    """impl "cpu_executor": the float32 contract against cpu_linear_bound32; "cpu_executor_float64":
    TRUESTAR_CPU_ACC=float64 against cpu_linear_bound."""
    M = N = 4
    draws = [(_draw(family, (M, K), rng), _draw(family, (N, K), rng)) for _ in range(max(1, trials // 4))]
    if impl == "cpu_executor":
        A = np.stack([a for a, _ in draws])
        W = np.stack([w for _, w in draws])
        Y = cpu_dot32(A, np.swapaxes(W, -1, -2)).astype(np.float64)
    errs, bounds = [], []
    for d, (a, w) in enumerate(draws):
        p = a.astype(np.float64)[:, None, :] * w.astype(np.float64)[None, :, :]   # exact products
        ref = np.array([[math.fsum(p[i, j]) for j in range(N)] for i in range(M)])
        S = np.abs(p).sum(-1)
        if impl == "cpu_executor":
            y, bound = Y[d], cpu_linear_bound32(S, K)
        else:
            y = np.cumsum(p, axis=-1)[..., -1].astype(np.float32).astype(np.float64)  # sequential float64, one R32
            bound = cpu_linear_bound(S, ref, K)
        errs.append(np.abs(y - ref).ravel())
        bounds.append((bound + 2.0 ** -53 * np.abs(ref)).ravel())   # fsum's rounding
    return np.concatenate(errs), np.concatenate(bounds)


def _adversarial_dot(K: int, rng: np.random.Generator, N: int = 4):
    """b columns (K, N) whose sequential float32 sum with a = 1 rounds up at every add: 1.0, then
    terms just above half an ulp of the partial sum (2**-24 (1 + j 2**-12), the sum staying in
    [1, 2)), so every rounding error has one sign and the worst case gamma_K growth is met."""
    j = rng.integers(1, 2 ** 11, size=(K, N)).astype(np.float64)
    b = (2.0 ** -24 * (1 + j * 2.0 ** -12)).astype(np.float32)
    b[0] = 1.0
    return b


def _per_call(K, trials, rng, family, impl: str):
    """gemmbound.enclose_matmul's radius against the exact error (math.fsum of the exact float64
    products, its own rounding added to the error, so a ratio <= 1 is a rigorous check)."""
    import torch
    from . import gemmbound
    M = N = 4
    draws = []
    for _ in range(max(1, trials // 4)):
        if family == "adversarial":
            draws.append((np.ones((M, K), dtype=np.float32), _adversarial_dot(K, rng, N)))
        else:
            draws.append((_draw(family, (M, K), rng), _draw(family, (K, N), rng)))
    if impl == "cpu_executor":           # every draw's fma chain at once
        Y = cpu_dot32(np.stack([a for a, _ in draws]), np.stack([b for _, b in draws]))
    errs, bounds = [], []
    for d, (a, b) in enumerate(draws):
        p64 = a.astype(np.float64)[:, :, None] * b.astype(np.float64)[None, :, :]      # exact products
        if impl == "sequential":
            p = (a[:, :, None] * b[None, :, :]).astype(np.float32)
            y = np.cumsum(p, axis=1, dtype=np.float32)[:, -1, :]
        elif impl == "cpu_executor":
            y = Y[d]
        elif impl == "cpu_executor_float64":
            y = np.cumsum(p64, axis=1)[:, -1, :].astype(np.float32)
        else:
            y = (torch.from_numpy(a) @ torch.from_numpy(b)).numpy()
        ref = np.array([[math.fsum(p64[i, :, j]) for j in range(N)] for i in range(M)])
        model = {"cpu_executor": "cpu_executor_float32",
                 "cpu_executor_float64": "cpu_executor_float64"}.get(impl, "any_order_float32")
        enc = gemmbound.enclose_matmul(torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(y), model=model)
        errs.append((np.abs(y.astype(np.float64) - ref) + 2.0 ** -52 * np.abs(ref)).ravel())
        bounds.append(enc.radius.numpy().ravel())
    return np.concatenate(errs), np.concatenate(bounds)


@dataclass
class Tier:
    """One stated bound: its claim, the runner that measures it, its input families and implementations."""
    name: str
    claim: str
    run: Callable                      # (K, trials, rng, family, impl) -> (errors, bounds)
    families: Tuple[str, ...]
    implementations: Tuple[str, ...]
    fit_from: int = 1          # the slope is fitted over K >= fit_from (the asymptotic range)


TIERS: Dict[str, Tier] = {
    "order_free_sum": Tier("order_free_sum", "n 2**(L-1): grows like K at a fixed row maximum",
                           lambda K, t, r, f, i: _order_free(K, t, r, f, final=False),
                           ("wide", "adversarial"), ("definition",)),
    "order_free_sum_result": Tier("order_free_sum_result", "n 2**(L-1) + half an ulp of the result",
                                  lambda K, t, r, f, i: _order_free(K, t, r, f, final=True),
                                  ("gaussian", "positive", "adversarial"), ("definition",)),
    "opbounds_sum_worst": Tier("opbounds_sum_worst", "gamma_n u sum|x|: grows like K sum|x|",
                               lambda K, t, r, f, i: _opbounds_sum(K, t, r, f, "worst", i),
                               ("gaussian", "positive"), ("sequential", "torch")),
    "opbounds_sum_probable": Tier("opbounds_sum_probable", "lam sqrt(n) u sum|x| (independent rounding errors)",
                                  lambda K, t, r, f, i: _opbounds_sum(K, t, r, f, "probable", i),
                                  ("gaussian", "positive"), ("sequential", "torch")),
    "opbounds_matmul_worst": Tier("opbounds_matmul_worst", "gamma_K u |A||B|",
                                  lambda K, t, r, f, i: _opbounds_matmul(K, t, r, f, "worst", i),
                                  ("gaussian", "positive"), ("sequential", "torch")),
    "opbounds_matmul_probable": Tier("opbounds_matmul_probable", "lam sqrt(K) u |A||B| (independent rounding errors)",
                                     lambda K, t, r, f, i: _opbounds_matmul(K, t, r, f, "probable", i),
                                     ("gaussian", "positive"), ("sequential", "torch")),
    "derived_tolerance": Tier("derived_tolerance", "lambda sigma + |rounded - ref| + ulp (error model runs)",
                              lambda K, t, r, f, i: _derived(K, t, r, f, i),
                              ("gaussian", "positive"), ("sequential", "torch"), fit_from=256),
    "cpu_linear": Tier("cpu_linear", "gamma_K(2**-24) sum|x w| + (1 + gamma_K) K 2**-150: K float32 roundings",
                       lambda K, t, r, f, i: _cpu_linear(K, t, r, f, i),
                       ("gaussian", "positive"), ("cpu_executor",)),
    "cpu_linear_float64": Tier("cpu_linear_float64",
                               "gamma_K(2**-53) sum|x w| + u |y|: the float32 rounding, constant in K",
                               lambda K, t, r, f, i: _cpu_linear(K, t, r, f, i),
                               ("gaussian", "positive"), ("cpu_executor_float64",)),
    "per_call_enclosure": Tier("per_call_enclosure",
                               "gemmbound.enclose_matmul: gamma_n (fl(|A||B|) + K eta/2) / (1 - n u) + ...",
                               lambda K, t, r, f, i: _per_call(K, t, r, f, i),
                               ("gaussian", "wide", "adversarial"),
                               ("sequential", "torch", "cpu_executor", "cpu_executor_float64")),
}


def slope_check(tier: str, family: str, ks: Sequence[int] = FAST_KS, trials: int = 64, seed: int = 0,
                implementation: Optional[str] = None, tol: float = DEFAULT_TOL) -> SlopeResult:
    """Sweep K for one tier and input family; see the module docstring for the verdict."""
    t = TIERS[tier]
    if family not in t.families:
        raise ValueError(f"TS023: tier {tier} takes families {t.families}, not {family!r}")
    impl = implementation or t.implementations[0]
    rng = np.random.default_rng(seed)
    ratios, tops, worst, bnd = [], [], [], []
    failures = []
    for K in ks:
        err, bound = t.run(int(K), trials, rng, family, impl)
        err = np.asarray(err, dtype=np.float64)
        bound = np.asarray(bound, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(bound > 0, err / bound, np.where(err > 0, np.inf, 0.0))
        i = int(np.argmax(ratio))
        ratios.append(float(ratio[i]))
        srt = np.sort(ratio)[::-1]
        tops.append(float(srt[:max(1, srt.size // 10)].mean()))
        worst.append(float(err.max()))
        bnd.append(float(bound[i]))
        if ratio[i] > 1:
            failures.append(f"bound exceeded at K={K}: error {err[i]:.3g} > bound {bound[i]:.3g}")
    fit = [i for i, k in enumerate(ks) if k >= t.fit_from]
    if len(fit) < 3:
        raise ValueError(f"TS023: tier {tier} fits its slope over K >= {t.fit_from}: give at least three such K")
    pick = lambda v: [v[i] for i in fit]  # noqa: E731
    fk = pick(list(ks))
    rs = fit_slope(fk, pick(tops))
    res = SlopeResult(tier, family, impl, [int(k) for k in ks], ratios, tops, worst, bnd, rs,
                      fit_slope(fk, pick(worst)), fit_slope(fk, pick(bnd)), tol, failures)
    if rs > tol:
        res.failures.append(f"the error grows faster than the bound: slope of the top ratio "
                            f"{rs:+.3f} > {tol} over K = {fk[0]} .. {fk[-1]}")
    return res
