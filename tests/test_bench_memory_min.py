"""Part recompute of bench_memory carries the lowest peak (memory_budget="min") in every row it fits:
the train row always, a budget row only when the side's worst sample is under that budget, a refused
budget never; benchspec rates the row on its best Truestar side and still scores LOSS when any Truestar
side is over the budget."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import bench_memory as BM  # noqa: E402
import benchspec as B  # noqa: E402

N = 5


def _budget(frac, cap, refused=False):
    row = {"part": "recompute", "case": "LM", "batch": 16, "row_kind": "recompute",
           "budget": f"{frac}% of the peak", "budget_peak_mib": cap}
    if refused:
        row["refused"] = {"code": "TS420", "message": "[TS420] needs more"}
    return row, (None if refused else f"truestar_recompute_{frac}")


def _rows(low_mib, equal=True):
    raw = {"truestar_reuse": [176.0] * N, "truestar_hold": [500.0] * N, "truestar_recompute_min": [low_mib] * N,
           "truestar_recompute_75": [130.0] * N, "truestar_recompute_35": [58.7] * N,
           "eager": [180.0] * N, "eager_checkpoint": [63.6] * N}
    ms = {k: [10.0] * N for k in raw}
    planned = {k: v[0] for k, v in raw.items() if k.startswith("truestar")}
    budgets = [_budget(75, 134.1), _budget(50, 89.4, refused=True), _budget(35, 62.6)]
    info = {"compile_seconds": 5.0, "recomputed": 210, "gradients_bitwise_equal_to_no_recompute": equal}
    return BM.recompute_rows("LM", 16, raw, ms, planned, budgets, info)


def test_the_lowest_peak_joins_every_row_it_fits_and_never_a_refused_one():
    rows = _rows(46.6)
    assert "truestar_recompute_min" in rows[0]["raw"] and rows[0]["row_kind"] == "train"
    by = {r["budget"]: r for r in rows}
    assert set(by["75% of the peak"]["raw"]) == {"truestar_recompute_75", "truestar_recompute_min", "eager",
                                                "eager_checkpoint"}
    assert not any(k.startswith("truestar") for k in by["50% of the peak"]["raw"])
    assert by["35% of the peak"]["bitwise_equal"] == {"truestar_recompute_min": True}
    rated = {r["budget"]: r for r in B.memory_ratings({"rows": rows})}
    assert rated["none"]["truestar_side"] == "truestar_recompute_min" and rated["none"]["verdict"] == "WIN"
    assert rated["75% of the peak"]["verdict"] == "WIN"
    assert rated["50% of the peak"]["verdict"] == "LOSS"


def test_a_lowest_peak_over_a_budget_stays_out_of_that_row():
    rows = _rows(70.0)
    by = {r["budget"]: r for r in rows}
    assert "truestar_recompute_min" in by["75% of the peak"]["raw"]
    assert "truestar_recompute_min" not in by["35% of the peak"]["raw"]


def test_lowest_peak_gradients_not_bitwise_make_the_rows_provisional():
    rows = _rows(46.6, equal=False)
    assert all(r.get("bitwise_equal") == {"truestar_recompute_min": False} for r in rows if "recompute_min" in r)
