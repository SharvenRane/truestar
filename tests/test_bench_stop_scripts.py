"""The timing loops of the gate benchmarks run through truestar_bench_stop (CPU only: the CUDA
event and sync calls are replaced by a fake clock; nothing touches a GPU)."""

import importlib
import os
import sys

import pytest

torch = pytest.importorskip("torch")
HERE = os.path.join(os.path.dirname(__file__), os.pardir, "scripts")
sys.path.insert(0, HERE)


class FakeClock:
    """Each call of a side advances a fake clock by that side's cost; events read it."""
    now = 0.0

    class Event:
        def __init__(self, enable_timing=False):
            self.t = None

        def record(self):
            self.t = FakeClock.now

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.t - self.t

    @staticmethod
    def side(cost):
        def f(*a, **k):
            FakeClock.now += cost
        return f


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", FakeClock.Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    FakeClock.now = 0.0
    return FakeClock


def _load(name):
    return importlib.import_module(name)


def test_train_amp_loop_runs_every_round_below_the_minimum(fake_cuda):
    m = _load("bench_train_amp")
    sides = {"graph": fake_cuda.side(1.0), "autotune": fake_cuda.side(2.0), "eager": fake_cuda.side(3.0)}
    stop = {}
    t = m.time_sides(sides, None, None, rounds=4, reps=5, stop=stop)
    assert {k: len(v) for k, v in t.items()} == {"graph": 20, "autotune": 20, "eager": 20}
    assert stop["rounds_used"] == 4 and not stop["stopped_early"]
    assert stop["pairs"]["graph|autotune"]["ratio"] == pytest.approx(2.0)


def test_train_amp_loop_stops_early_on_a_clear_row(fake_cuda):
    m = _load("bench_train_amp")
    sides = {"graph": fake_cuda.side(1.0), "autotune": fake_cuda.side(2.0)}
    stop = {}
    t = m.time_sides(sides, None, None, rounds=20, reps=5, stop=stop)
    # constant costs: zero spread, decisive at the first look
    assert stop["rounds_used"] == 6 and stop["stopped_early"] and len(t["graph"]) == 30


def test_attention_loop_keeps_its_sides_and_records_the_stop(fake_cuda):
    m = _load("bench_attention_fwdbwd")

    class S:
        def __init__(self, name, cost):
            self.name, self.fwdbwd = name, fake_cuda.side(cost)
    stops = {}
    t = m.time_sides([S("truestar", 1.0), S("sdpa_cudnn", 0.9), S("truestar_before", 1.1)], "fwdbwd",
                     warm_s=0.0, stops=stops)
    assert sorted(t) == ["sdpa_cudnn", "truestar", "truestar_before"]
    assert all(len(v) == 25 for v in t.values())
    assert list(stops["fwdbwd"]["pairs"]) == ["truestar|sdpa_cudnn"]


def test_gapinfer_and_decode_loops(fake_cuda, monkeypatch):
    gi = _load("bench_gapinfer")
    out = gi.interleaved({"truestar": lambda: None, "eager": lambda: None}, rounds=8, warm_s=0.0)
    assert out["truestar"]["samples"] >= 6 and "async" in gi.LAST_STOP
    dg = _load("bench_decode_gap")
    monkeypatch.setattr(dg, "warm", lambda c, s: None)
    res = dg.run_rounds({"truestar": lambda: None, "sdpa_cudnn": lambda: None}, rounds=8, samples=2, warm_s=0.0, seed=1)
    assert res["truestar"]["n"] in (12, 16) and dg.LAST_STOP["max_rounds"] == 8


def test_lumen_measure(fake_cuda, monkeypatch):
    lg = pytest.importorskip("bench_lumen_gemm")
    monkeypatch.setattr(lg, "_warm", lambda fn, s: None)
    monkeypatch.setattr(lg, "_reps", lambda fn: 3)
    res = lg.measure({"lumen": fake_cuda.side(1.0), "cublas": fake_cuda.side(1.5)}, rounds=20)
    assert res["lumen"]["rounds"] == 6 and lg.LAST_STOP["stopped_early"]
    assert lg.LAST_STOP["pairs"]["lumen|cublas"]["verdict"] == "WIN"
