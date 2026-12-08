"""Slope tests of the bounded tier claims (truestar.bounds.slope, docs/VERIFIER_BOUNDS.md).

Every test here fails on c2971d7e: truestar.bounds does not exist there.
"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from truestar.bounds.slope import (Claim, biased_float32_terms, biased_float64_terms, claims, fit_slope,
                                   slope_test)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KS = tuple(2 ** e for e in range(4, 17, 2))


def _by_name(name, **kw):
    return next(c for c in claims(**kw) if c.name == name)


def test_fit_slope_recovers_a_power_law():
    Ks = [2.0 ** e for e in range(4, 17)]
    assert math.isclose(fit_slope(Ks, [3 * k ** 0.5 for k in Ks]), 0.5, abs_tol=1e-12)
    assert math.isclose(fit_slope(Ks, [k for k in Ks]), 1.0, abs_tol=1e-12)
    assert math.isnan(fit_slope(Ks[:2], [1.0, 2.0]))


def test_a_claim_that_grows_too_slowly_is_caught():
    # a measure growing like K, claimed to grow like sqrt(K)
    c = Claim("planted", "test", 0.5, lambda K, kind, rng: K * (1 + 0.01 * rng.random()))
    r = slope_test(c, trials=2, kinds=("random",))[0]
    assert not r.within and r.slope > 0.9


def test_biased_terms_round_the_same_way_at_every_add():
    rng = np.random.default_rng(0)
    t = biased_float32_terms(4096, rng)
    s, errs = np.float32(0), []
    for v in t:
        e = float(s) + float(v)
        s = np.float32(s + v)
        errs.append(float(s) - e)
    nz = [e for e in errs if e]
    down = sum(e < 0 for e in nz)
    assert len(nz) > 4000 and down >= 0.99 * len(nz)     # nearly every rounding goes down: no cancellation
    t64 = biased_float64_terms(4096, np.random.default_rng(0))
    assert abs(float(np.cumsum(t64)[-1]) - math.fsum(t64.tolist())) > 1000 * 2.0 ** -53 * t64.sum()


@pytest.mark.parametrize("name,exp", [("sum_float64_index_order", 1.0), ("osum_grid", 1.0),
                                      ("opbounds_worst_case", 1.0)])
def test_worst_case_tiers_hold_with_linear_growth(name, exp):
    rs = slope_test(_by_name(name, include_round_once=False, include_compiled=False), trials=3)
    for r in rs:
        assert r.within, r.as_dict()
        assert not r.over_bound
    rand, adv = rs
    assert rand.slope < 0.75 < adv.slope <= exp + 0.15     # random about 0.5, adversarial about 1


def test_the_compiled_cpu_dot_stays_within_half_an_ulp():
    # the error is a uniform fraction of half an ulp at every K: enough trials make its maximum flat
    rs = slope_test(_by_name("cpu_dot_output", include_round_once=False), trials=8,
                    Ks=tuple(2 ** e for e in range(4, 15, 2)))
    for r in rs:
        assert r.within, r.as_dict()
        assert max(r.errors) <= 0.5 + 1e-9


def test_probable_bound_holds_on_random_inputs_and_fails_its_premise_on_adversarial_ones():
    rand, adv = slope_test(_by_name("opbounds_probable", include_round_once=False, include_compiled=False),
                           trials=3)
    assert rand.within and abs(rand.slope - 0.5) < 0.15
    assert not adv.within and adv.slope > 0.9 and adv.over_bound
    assert "independent" in adv.premise


def test_round_once_sequences_do_not_grow_with_the_argument_scale():
    pytest.importorskip("mpmath")
    for fn in ("exp", "log", "rsqrt"):
        for r in slope_test(_by_name(f"round_once_{fn}", include_compiled=False), trials=1):
            assert r.within, r.as_dict()
            assert max(r.errors) <= 9.6


@pytest.mark.xfail(strict=True, reason="open problem (docs/VERIFIER_BOUNDS.md, Findings): the probabilistic tier of "
                                       "truestar.tolerance accepts biased rounding inputs that pass _independent "
                                       "and the repeat share, so its 8 sigma bound fails for a correct float32 sum")
def test_running_sum_tolerance_holds_on_biased_inputs():
    (r,) = slope_test(_by_name("tolerance_running_sum", include_round_once=False, include_compiled=False),
                      trials=3, kinds=("adversarial",))
    assert r.within, r.as_dict()


def test_close_report_refuses_a_correct_sequential_float32_sum():
    # the consequence of the open problem above, at the API a user calls: the sum is computed exactly
    # as a float32 index order sum, its terms pass the independence test, and it is reported as not close
    import truestar
    from truestar import tolerance as T
    t = biased_float32_terms(4096, np.random.default_rng(1))
    x = torch.from_numpy(t)
    tt = x.double()
    u = 2.0 ** -24
    assert bool(T._independent((tt != 0).sum()[None].double(), tt.sum()[None], (tt * tt).sum()[None],
                               torch.cumsum(tt, 0).abs().max()[None], u)[0])
    out = torch.tensor(np.cumsum(t, dtype=np.float32)[-1])
    rep = truestar.close_report(lambda v: v.sum(), (x,), out)
    assert not rep.ok


def test_cli_slopes(tmp_path):
    p = subprocess.run([sys.executable, "-m", "truestar", "bounds", "slopes", "--claims",
                        "sum_float64_index_order,opbounds_probable", "--trials", "2", "--no-round-once",
                        "--format", "agent"], capture_output=True, text=True, cwd=tmp_path,
                       env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src")), timeout=300)
    assert p.returncode == 1, p.stdout + p.stderr
    d = json.loads(p.stdout)
    assert d["codes"] == ["TS2147"]
    bad = [r for r in d["results"] if not r["within"]]
    assert [(r["claim"], r["kind"]) for r in bad] == [("opbounds_probable", "adversarial")]
