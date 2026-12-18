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


# Switches folded into module flags in 0.7 (tests/test_switches.py CUT_07) that the key held: the
# flag still splits the key (a program compiled with the old path is never served to the default),
# and at its default the key field holds what it held with the switch unset, so a record written by
# 0.6 under the defaults keeps its key. field -> (module under truestar, flag, a non default value,
# the field's value at the default).
FOLDED_KEYED = {
    "cpu_tile": ("kernel.cpu_backend", "TILE", False, None),
    "cpu_pool": ("kernel.cpu_backend", "POOL", False, None),
    "cpu_pad_feed": ("compiler.lower", "CPU_PAD_FEED", False, None),
    "cpu_ds_blocks": ("compiler.conv_rules", "CPU_DS_BLOCKS", False, None),
    "row_joins": ("compiler.lower", "ROW_JOINS", "on", None),
    "fused_attention_grad": ("ir.attention_grad", "ENABLED", False, "on"),
    "pw_grad16": ("ir.autodiff", "PW_GRAD16", True, "off"),
    "linear_ce": ("ir.fused_ce", "LINEAR", False, "on"),
    "frozen_walk": ("kernel.triton_backend", "FROZEN_WALK", False, "on"),
    "wgrad_fuse_max_k": ("compiler.lower", "WGRAD_FUSE_MAX_K", 64, None),
    "pdl": ("kernel.compiler", "PDL", True, None),
    # user switches with the same bits either way
    "multi_output": ("compiler.lower", "MULTI_OUTPUT", "0", None),
    "view_fusion": ("compiler.lower", "VIEW_FUSION", "0", None),
    "row_outputs": ("compiler.lower", "ROW_OUTPUTS", "0", None),
    "wgrad_update": ("compiler.lower", "WGRAD_UPDATE", "0", None),
    "conv_tail": ("compiler.lower", "CONV_TAIL", "0", None),
    "view_store": ("compiler.lower", "VIEW_STORE", False, "1"),
    "pool_winners": ("compiler.conv_rules", "POOL_WINNERS", False, "1"),
    "layout_compose": ("compiler.layout_chain", "COMPOSE", False, "1"),
    "source_order": ("compiler.layout_chain", "SOURCE_ORDER", False, "1"),
    "cast_order": ("compiler.layout_chain", "CAST_ORDER", False, "1"),
    "zero_cat_view": ("compiler.layout_chain", "ZERO_CAT_VIEW", False, "1"),
    "ce_grad_cast": ("compiler.layout_chain", "CE_GRAD_CAST", False, "1"),
}


@pytest.mark.parametrize("field", sorted(FOLDED_KEYED))
def test_a_folded_flag_splits_the_key_and_keeps_the_default_key(field, monkeypatch):
    import importlib
    module, flag, other, default_key = FOLDED_KEYED[field]
    try:
        mod = importlib.import_module("truestar." + module)
    except ImportError as e:            # a module that needs a GPU stack (Triton) to import
        pytest.skip(f"truestar.{module}: {e}")
    base = compile_cache._flags()
    assert base[field] == default_key, (field, base[field])
    monkeypatch.setattr(mod, flag, other)
    assert compile_cache._flags() != base, f"{module}.{flag} no longer splits the compile cache key"


def test_the_metal_measure_flags_split_the_key(monkeypatch):
    import importlib
    try:
        mb = importlib.import_module("truestar.kernel.metal_backend")
    except ImportError as e:
        pytest.skip(f"truestar.kernel.metal_backend: {e}")
    for k in ("TRUESTAR_METAL_SIMDGROUP", "TRUESTAR_METAL_ATTENTION"):
        monkeypatch.delenv(k, raising=False)
    base = compile_cache._flags()
    assert base["metal"] == [None, None, None, None]
    monkeypatch.setattr(mb, "ATT_GROUP_PICK", 32)
    assert compile_cache._flags()["metal"] == [None, None, "32", None]
    monkeypatch.setattr(mb, "ATT_GROUP_PICK", None)
    monkeypatch.setattr(mb, "ATT_TILE_PICK", 16)
    assert compile_cache._flags()["metal"] == [None, None, None, "16"]
