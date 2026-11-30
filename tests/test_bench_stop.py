"""The adaptive stopping rule of scripts/truestar_bench_stop.py (CPU only, no GPU, no torch)."""

import math
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "scripts"))
import truestar_bench_stop as ST  # noqa: E402


@pytest.mark.parametrize("q,df,want", [(0.975, 5, 2.570582), (0.995, 10, 3.169273), (0.975, 1, 12.706205),
                                       (0.95, 30, 1.697261), (0.9995, 7, 5.407883), (0.5, 4, 0.0)])
def test_t_quantiles_match_tables(q, df, want):
    assert ST.t_ppf(q, df) == pytest.approx(want, abs=2e-5)
    if q != 0.5:
        assert ST.t_ppf(1 - q, df) == pytest.approx(-want, abs=2e-5)


def test_look_schedule_is_fixed_by_the_counts():
    assert ST.look_schedule(6, 20) == [6, 8, 10, 13, 17, 20]
    assert ST.look_schedule(6, 6) == [6]
    assert ST.look_schedule(6, 4) == [4]
    assert ST.look_schedule(2, 5)[-1] == 5


def _rounds(rng, med, n, k=5, cv=0.01, drift=0.0):
    out = []
    for i in range(n):
        level = med * (1 + drift * math.sin(i))
        out.append([level * math.exp(rng.gauss(0, cv)) for _ in range(k)])
    return out


def _paired(rng, t_med, b_med, n, k=5, cv=0.01, drift=0.05):
    """Rounds where both sides share each round's drift (what interleaving gives)."""
    t, b = [], []
    for i in range(n):
        f = 1 + drift * rng.uniform(-1, 1)
        t.append([t_med * f * math.exp(rng.gauss(0, cv)) for _ in range(k)])
        b.append([b_med * f * math.exp(rng.gauss(0, cv)) for _ in range(k)])
    return t, b


def test_a_clear_win_stops_at_the_first_look():
    rng = random.Random(1)
    t, b = _paired(rng, 1.0, 2.0, 20)
    r = ST.simulate(t, b)
    assert r["rounds_used"] == 6 and r["stopped_early"] and r["decisive"]
    assert r["pairs"]["t|b"]["verdict"] == "WIN"
    assert ST.claimable(r)


def test_a_row_on_a_threshold_runs_to_the_maximum_and_says_so():
    rng = random.Random(2)
    t, b = _paired(rng, 1.0, 1.0, 20, cv=0.02)
    r = ST.simulate(t, b)
    assert r["rounds_used"] == 20 and not r["stopped_early"]
    assert r["ambiguous_at_max"] and not r["decisive"]
    assert ST.claimable(r)      # the fixed rule's own measurement: it stands, flagged


def test_fixed_mode_always_runs_the_maximum():
    rng = random.Random(3)
    t, b = _paired(rng, 1.0, 3.0, 12)
    row = ST.Row(["t", "b"], truestar=["t"], max_rounds=12, adaptive=False)
    for i in range(12):
        row.add_round({"t": t[i], "b": b[i]})
    res = row.result()
    assert res["rounds_used"] == 12 and res["rule"] == "fixed" and res["decisive"] and not res["stopped_early"]


def test_env_switch_turns_the_rule_off(monkeypatch):
    monkeypatch.setenv("TRUESTAR_BENCH_ADAPTIVE", "0")
    assert not ST.Row(["a", "b"], truestar=["a"]).adaptive
    monkeypatch.setenv("TRUESTAR_BENCH_ADAPTIVE", "1")
    assert ST.Row(["a", "b"], truestar=["a"]).adaptive


def test_rounds_driver_shuffles_and_stops():
    rng = random.Random(4)
    row = ST.Row(["ts", "x", "y"], truestar=["ts"], max_rounds=20)
    orders = []
    for order in row.rounds(seed=9):
        orders.append(tuple(order))
        row.add_round({"ts": [1.0 * math.exp(rng.gauss(0, .01)) for _ in range(3)],
                       "x": [2.0 * math.exp(rng.gauss(0, .01)) for _ in range(3)],
                       "y": [0.5 * math.exp(rng.gauss(0, .01)) for _ in range(3)]})
    res = row.result()
    assert res["rounds_used"] == 6 and res["decisive"]
    assert res["pairs"]["ts|x"]["verdict"] == "WIN" and res["pairs"]["ts|y"]["verdict"] == "LOSS"
    assert len(set(orders)) > 1
    assert len(row.samples()["ts"]) == 18
    with pytest.raises(RuntimeError):
        row.add_round({"ts": [1], "x": [1], "y": [1]})


def test_every_pair_must_be_decisive():
    rng = random.Random(5)
    t, b1 = _paired(rng, 1.0, 3.0, 20)
    _, b2 = _paired(rng, 1.0, 1.0, 20, cv=0.02)
    row = ST.Row(["t", "fast", "close"], truestar=["t"], max_rounds=20)
    for i in range(20):
        row.add_round({"t": t[i], "fast": b1[i], "close": b2[i]})
        if row.done:
            break
    res = row.result()
    assert res["rounds_used"] == 20 and not res["decisive"]
    assert res["pairs"]["t|fast"]["decisive"] and not res["pairs"]["t|close"]["decisive"]


def test_missing_side_or_empty_round_is_refused():
    row = ST.Row(["a", "b"], truestar=["a"])
    with pytest.raises(ValueError):
        row.add_round({"a": [1.0]})
    with pytest.raises(ValueError):
        row.add_round({"a": [1.0], "b": []})


@pytest.mark.parametrize("true_ratio", [1.15, 0.95, 1.0])
def test_wrong_early_decisions_stay_rare_on_a_threshold(true_ratio):
    """A row whose true ratio sits ON a threshold must almost never stop early with a decisive
    verdict: any such stop picks a side of that threshold the data cannot support."""
    rng = random.Random(11)
    wrong = 0
    trials = 150
    for _ in range(trials):
        t, b = _paired(rng, 1.0, true_ratio, 20, cv=0.03, drift=0.08)
        r = ST.simulate(t, b, n_boot=1000)
        wrong += r["stopped_early"]
    assert wrong / trials <= 0.02


def test_a_decision_far_from_every_threshold_matches_the_full_run():
    rng = random.Random(12)
    for ratio in (0.6, 0.8, 0.975, 1.07, 1.4, 2.5):
        for _ in range(10):
            t, b = _paired(rng, 1.0, ratio, 20, cv=0.01, drift=0.05)
            full = ST.pair_stats(t, b, 0.99)
            r = ST.simulate(t, b, n_boot=1000)
            if r["stopped_early"]:
                assert r["pairs"]["t|b"]["verdict"] == full["verdict"]
                assert ST.zone(r["pairs"]["t|b"]["ratio"]) == ST.zone(full["ratio"])


def test_rel_precision_keeps_a_clear_but_noisy_row_running():
    rng = random.Random(21)
    t, b = _paired(rng, 1.0, 2.0, 20, cv=0.08, drift=0.0)
    loose = ST.simulate(t, b)
    tight = ST.simulate(t, b, rel_precision=0.01)
    assert loose["stopped_early"] and loose["rounds_used"] == 6
    assert tight["rounds_used"] > loose["rounds_used"]
    assert tight["pairs"]["t|b"]["verdict"] == "WIN"


def test_a_pass_sets_rel_precision_through_the_environment(monkeypatch):
    """TRUESTAR_BENCH_REL_PRECISION gives every Row without its own value a precision target (a bench
    pass quotes numbers, so 0.03); a value passed in the code wins; unset keeps verdict only stopping."""
    monkeypatch.delenv("TRUESTAR_BENCH_REL_PRECISION", raising=False)
    assert ST.Row(["t", "b"], ["t"]).rel_precision is None
    monkeypatch.setenv("TRUESTAR_BENCH_REL_PRECISION", "0.03")
    assert ST.Row(["t", "b"], ["t"]).rel_precision == 0.03
    assert ST.Row(["t", "b"], ["t"], rel_precision=0.05).rel_precision == 0.05
