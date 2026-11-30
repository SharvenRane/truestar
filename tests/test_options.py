"""truestar.options: the settings of docs/SWITCHES.md from Python (a keyword for each user switch), checked
before anything changes, restored on exit, and read by the code that owns the switch."""

import os

import pytest

import truestar
from truestar import switches
from truestar.kernel import verify as kverify


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("TRUESTAR_"):
            monkeypatch.delenv(k)


def test_a_setting_applies_and_a_with_block_restores_it():
    assert kverify.verify_mode() == "first"
    with truestar.options(verify="all", sentinels="nan"):
        assert kverify.verify_mode() == "all"
        assert truestar.options.current() == {"verify": "all", "sentinels": "nan"}
        with truestar.options(verify="off"):
            assert kverify.verify_mode() == "off"
        assert kverify.verify_mode() == "all"
    assert kverify.verify_mode() == "first"
    assert truestar.options.current() == {}


def test_without_a_with_block_the_setting_stays_and_none_removes_it():
    truestar.options(verify=0)
    assert os.environ["TRUESTAR_VERIFY"] == "0" and kverify.verify_mode() == "off"
    truestar.options(verify=None)
    assert "TRUESTAR_VERIFY" not in os.environ


def test_a_bool_is_one_or_zero_and_the_full_name_works():
    with truestar.options(lumen=True, TRUESTAR_VERIFY_BIAS="warn"):
        assert os.environ["TRUESTAR_LUMEN"] == "1" and os.environ["TRUESTAR_VERIFY_BIAS"] == "warn"
    assert not [k for k in os.environ if k.startswith("TRUESTAR_")]


def test_a_bad_name_is_refused_with_a_suggestion_and_changes_nothing():
    with pytest.raises(ValueError) as e:
        truestar.options(verify="all", verfy="all")
    text = str(e.value)
    assert "TS021" in text and "'verfy'" in text and "'verify'" in text
    assert "fix (TS021)" in text
    assert "TRUESTAR_VERIFY" not in os.environ                  # the good one was not applied either


def test_a_switch_that_is_not_a_setting_is_refused():
    measure = [n for n, s in switches.SWITCHES.items() if s.kind == "measure"]
    assert measure
    with pytest.raises(ValueError, match="is a measure switch"):
        truestar.options(**{measure[0][9:].lower(): 1})
    with pytest.raises(ValueError, match="is not a setting"):
        truestar.options(not_a_switch=1)


def test_a_value_outside_the_listed_choices_is_refused_but_sizes_and_paths_pass():
    with pytest.raises(ValueError, match="not one of first, all, 0, off"):
        truestar.options(verify="sometimes")
    assert os.environ.get("TRUESTAR_VERIFY") is None
    with truestar.options(cache_max_mb=512, cache_dir="/some/where", tune_budget=5):
        assert os.environ["TRUESTAR_CACHE_MAX_MB"] == "512"
    assert switches.choices("TRUESTAR_CACHE_MAX_MB") is None
    assert switches.choices("TRUESTAR_VERIFY_DEVICE") == ("auto", "gpu", "cpu")


def test_every_user_setting_with_choices_accepts_each_listed_choice():
    for name, sw in switches.SWITCHES.items():
        ch = switches.choices(name) if sw.kind == "user" else None
        for c in ch or ():
            if c == "unset":
                continue
            with truestar.options(**{name[9:].lower(): c}):
                assert os.environ[name] == c


def test_the_setting_is_a_documented_top_level_name():
    assert "options" in truestar.__all__ and "options" in dir(truestar)
    assert truestar.options.__doc__ and "Example:" in truestar.options.__doc__
