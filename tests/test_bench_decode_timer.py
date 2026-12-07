"""scripts/bench_decode_gap.py timer_g: the calls per sample come from warm calls, so a tool whose
first calls do one time work (a CUDA graph recording its output slots) gets the G of its steady
state, as every baseline does (2026-12-06: every Truestar side of the S4 file had G 1 to 10)."""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bench_decode_gap as G  # noqa: E402


def _spin(seconds):
    t = time.perf_counter()
    while time.perf_counter() - t < seconds:
        pass


def test_g_ignores_slow_first_calls(monkeypatch):
    monkeypatch.setattr(G, "sync", lambda: None)
    n = [0]

    def call():
        n[0] += 1
        _spin(0.004 if n[0] <= 12 else 0.0001)     # 12 recording calls of 4 ms, then 100 us calls

    g = G.timer_g(call)
    assert 25 <= g <= 60, g       # about 5 ms of 100 us calls


def test_g_of_a_steady_tool_is_unchanged(monkeypatch):
    monkeypatch.setattr(G, "sync", lambda: None)
    g = G.timer_g(lambda: _spin(0.0005))
    assert 6 <= g <= 11, g
