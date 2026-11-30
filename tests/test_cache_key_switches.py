"""Every switch that can change compiled bits is part of the compile cache key.

A program record written under one route (another kernel, another order of a sum) must not serve a
process on another route: switches.py marks such switches with bits ``other`` or ``unproven``, and
for each one setting a non default value must change the environment part of the key
(compile_cache._flags). The check runs the key function, so a switch read indirectly (TRUESTAR_LUMEN
through kernel.library._lumen_requested) counts. TRUESTAR_LUMEN_DECODE was the miss that made this
test (decattn_lumen, 2026-11-29).

KNOWN_GAPS lists the bit changing switches the key did not carry when this test was written. Each
needs an owner's decision: a key field, a proof that the bits stay the same (bits ``same``), or the
reason the program fingerprint already differs. A new switch cannot join the list silently.
"""
from __future__ import annotations

import pytest

from truestar import compile_cache, switches

BIT_CHANGING = ("other", "unproven")

KNOWN_GAPS: dict = {}


def _other_value(sw) -> str:
    """A value of the switch other than its default ('7' for a number or size switch)."""
    vals = [v.strip() for v in sw.values.replace(";", ",").split(",") if v.strip()]
    default = sw.default.split(" ")[0].strip()
    for v in vals:
        if v != default and " " not in v and v.lower() not in ("n", "mb", "unset"):
            return v
    return "7"


def _bit_changing():
    return sorted(k for k, sw in switches.SWITCHES.items() if sw.bits in BIT_CHANGING)


@pytest.mark.parametrize("name", _bit_changing())
def test_a_bit_changing_switch_is_in_the_cache_key(name, monkeypatch):
    if name in KNOWN_GAPS:
        pytest.skip(f"known gap: {KNOWN_GAPS[name]}")
    monkeypatch.delenv(name, raising=False)
    base = compile_cache._flags()
    monkeypatch.setenv(name, _other_value(switches.SWITCHES[name]))
    assert compile_cache._flags() != base, (
        f"{name} can change compiled bits (switches.py bits={switches.SWITCHES[name].bits}) but setting it "
        f"leaves the compile cache key unchanged: add it to compile_cache._flags")


def test_known_gaps_are_real_switches_and_still_gaps(monkeypatch):
    """A gap that was fixed (now in the key) or a switch that went away must leave the list."""
    for name in KNOWN_GAPS:
        assert name in switches.SWITCHES, f"{name} is no longer a switch: drop it from KNOWN_GAPS"
        assert switches.SWITCHES[name].bits in BIT_CHANGING, f"{name} no longer changes bits: drop it"
        monkeypatch.delenv(name, raising=False)
        base = compile_cache._flags()
        monkeypatch.setenv(name, _other_value(switches.SWITCHES[name]))
        assert compile_cache._flags() == base, f"{name} is in the key now: drop it from KNOWN_GAPS"
        monkeypatch.delenv(name)


def test_the_guard_sees_a_missing_switch(monkeypatch):
    """Planted: a bit changing switch the key never reads is reported."""
    monkeypatch.setitem(switches.SWITCHES, "TRUESTAR_PLANTED_ROUTE",
                        switches.Switch("0", "0, 1", "other", "user", "nowhere.py", "planted"))
    monkeypatch.delenv("TRUESTAR_PLANTED_ROUTE", raising=False)
    base = compile_cache._flags()
    monkeypatch.setenv("TRUESTAR_PLANTED_ROUTE", "1")
    assert compile_cache._flags() == base          # the key does not see it, so the guard test would fail
