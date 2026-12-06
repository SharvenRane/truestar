"""Slope tests of Truestar's stated error bounds (truestar.slopecheck, docs/ROUNDING_MODEL.md).

Fail before: truestar.slopecheck did not exist, so a bound was only ever checked one run at a time.
After: every stated bound tier passes a K sweep (no K over its bound, the error not growing faster
than the bound), and a seeded wrong bound that grows too slowly is caught by the slope even though
every single run of the sweep stays under it; extending the sweep shows it really breaks.
"""

import math

import numpy as np
import pytest
import torch

from truestar import slopecheck as S

CASES = [(t.name, f, i) for t in S.TIERS.values() for f in t.families for i in t.implementations]


def test_fit_slope():
    ks = [16, 32, 64, 128]
    assert S.fit_slope(ks, [3 * k ** 0.5 for k in ks]) == pytest.approx(0.5)
    assert S.fit_slope(ks, [7.0] * 4) == pytest.approx(0.0)
    assert S.fit_slope(ks, [0.0, 0.0, 0.0, 1.0]) == 0.0          # one usable point: no slope


@pytest.mark.parametrize("tier,family,impl", CASES)
def test_every_stated_bound_passes_its_fast_sweep(tier, family, impl):
    trials = 128 if tier == "derived_tolerance" else 64
    r = S.slope_check(tier, family, implementation=impl, trials=trials)
    print("\n" + r.text())
    assert r.ok, r.text()
    assert max(r.worst_ratio) <= 1.0


def _wrong_order_free_bound(kmax):
    """ordersum.error_bound times sqrt(kmax / n): grows like sqrt(n) (as if grid errors were random)
    and equals the true bound at n = kmax, so it is at least the true bound on the whole sweep."""
    from truestar.kernel import ordersum as O
    true = O.error_bound

    def wrong(x, dim=-1):
        return true(x, dim) * math.sqrt(kmax / x.shape[dim])
    return wrong


def test_a_wrong_order_free_bound_passes_every_run_and_fails_the_slope(monkeypatch):
    from truestar.kernel import ordersum as O
    ks = S.FAST_KS
    honest = S.slope_check("order_free_sum", "adversarial", ks=ks)
    assert honest.ok and honest.observed_slope == pytest.approx(1.0, abs=0.05)
    monkeypatch.setattr(O, "error_bound", _wrong_order_free_bound(ks[-1]))
    r = S.slope_check("order_free_sum", "adversarial", ks=ks)
    print("\n" + r.text())
    assert max(r.worst_ratio) <= 1.0, "every single run must pass for the demonstration"
    assert not r.ok and r.code == "TS1962"
    assert r.ratio_slope == pytest.approx(0.5, abs=0.05)
    assert all("faster than the bound" in f for f in r.failures)
    longer = S.slope_check("order_free_sum", "adversarial", ks=ks + (ks[-1] * 4, ks[-1] * 16))
    assert any("bound exceeded at K=" in f for f in longer.failures)   # and it really breaks


def test_a_wrong_probable_bound_passes_every_run_and_fails_the_slope(monkeypatch):
    """opbounds.gamma_probable with its sqrt(n) growth removed (equal to the true value at the largest
    K): every sequential float32 sum of the sweep still sits under it, the slope does not."""
    from truestar import opbounds
    ks = S.FAST_KS
    true = opbounds.gamma_probable
    kmax = ks[-1]
    monkeypatch.setattr(opbounds, "gamma_probable", lambda n, u, c: true(n, u, c) * math.sqrt(kmax / max(n, 1)))
    r = S.slope_check("opbounds_sum_probable", "positive", implementation="sequential", ks=ks)
    print("\n" + r.text())
    assert max(r.worst_ratio) <= 1.0
    assert not r.ok and r.ratio_slope > 0.3


def test_the_exceeded_check_fires_on_its_own(monkeypatch):
    from truestar.kernel import ordersum as O
    monkeypatch.setattr(O, "error_bound", lambda x, dim=-1: torch.zeros(x.shape[0], dtype=torch.float64))
    r = S.slope_check("order_free_sum", "adversarial", ks=(16, 32, 64))
    assert any("bound exceeded at K=16" in f for f in r.failures)


@pytest.mark.slow
@pytest.mark.parametrize("tier,family,impl", CASES)
def test_every_stated_bound_passes_its_long_sweep(tier, family, impl):
    ks = S.SLOW_KS if tier != "derived_tolerance" else tuple(k for k in S.SLOW_KS if k <= 2 ** 16)
    trials = 128 if tier == "derived_tolerance" else 64
    r = S.slope_check(tier, family, implementation=impl, ks=ks, trials=trials, seed=1)
    print("\n" + r.text())
    assert r.ok, r.text()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (sliced float64 is CUDA only)")
@pytest.mark.parametrize("family", ["gaussian", "wide"])
def test_sliced_float64_bound_slope_gpu(family):
    """kernel/f64emu.sliced_matmul claims every returned entry within native float64's guarantee
    gamma_K(2**-53) |A||B|. Sweep K, error against exact rational dot products of sampled entries."""
    from fractions import Fraction
    from truestar.kernel import f64emu
    rng = np.random.default_rng(0)
    ks = tuple(2 ** k for k in range(8, 15))
    ratios = []
    for K in ks:
        a = torch.from_numpy(S._draw(family, (32, K), rng).astype(np.float64) * rng.standard_normal((32, K))).cuda()
        b = torch.from_numpy(S._draw(family, (K, 32), rng).astype(np.float64)).cuda()
        C, info = f64emu.sliced_matmul(a, b)
        A, B = a.cpu().numpy(), b.cpu().numpy()
        worst = 0.0
        for i, j in [(0, 0), (5, 7), (31, 31), (12, 3)]:
            exact = sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(A[i], B[:, j]))
            P = float(np.abs(A[i]) @ np.abs(B[:, j]))
            bound = f64emu.gamma(K) * P
            worst = max(worst, abs(float(Fraction(float(C[i, j])) - exact)) / bound)
        ratios.append(worst)
    assert max(ratios) <= 1.0, ratios
    assert S.fit_slope(ks, ratios) <= S.DEFAULT_TOL, ratios
