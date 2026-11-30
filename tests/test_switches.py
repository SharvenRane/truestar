"""Every TRUESTAR_* switch in src/truestar has a row in truestar/switches.py and docs/SWITCHES.md, and
`truestar switches` reports what is set (docs/SWITCHES.md)."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

from truestar import switches as sw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def _gen():
    spec = importlib.util.spec_from_file_location("gen_switches", os.path.join(ROOT, "scripts", "gen_switches.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_switch_is_listed_and_the_doc_is_current():
    assert _gen().problems() == []


def _tree(tmp_path, extra=""):
    """A copy of src/truestar and docs/SWITCHES.md, with ``extra`` appended to one module."""
    src = tmp_path / "truestar"
    shutil.copytree(os.path.join(SRC, "truestar"), src, ignore=shutil.ignore_patterns("__pycache__"))
    doc = tmp_path / "SWITCHES.md"
    shutil.copy(os.path.join(ROOT, "docs", "SWITCHES.md"), doc)
    if extra:
        with open(src / "compile_cache.py", "a", encoding="utf-8") as f:
            f.write(extra)
    return str(src), str(doc)


def test_a_new_switch_read_in_src_without_a_row_is_caught(tmp_path):
    src, doc = _tree(tmp_path, '\n\ndef _planted():\n    return os.environ.get("TRUESTAR_PLANTED_SWITCH", "1")\n')
    bad = _gen().problems(src, doc)
    assert any(b.startswith("TRUESTAR_PLANTED_SWITCH is in the source (compile_cache.py:") for b in bad), bad


def test_a_switch_named_only_in_a_message_is_caught(tmp_path):
    src, doc = _tree(tmp_path, '\n\n_HELP = "set TRUESTAR_PLANTED_TYPO=0 to skip it"\n')
    bad = _gen().problems(src, doc)
    assert any(b.startswith("TRUESTAR_PLANTED_TYPO is in the source") for b in bad), bad


def test_a_row_for_a_removed_switch_is_caught(tmp_path, monkeypatch):
    src, doc = _tree(tmp_path)
    gen = _gen()
    entry = sw.SWITCHES["TRUESTAR_TUNE"]
    monkeypatch.setitem(sw.SWITCHES, "TRUESTAR_GONE_SWITCH", entry)
    bad = gen.problems(src, doc)
    assert "TRUESTAR_GONE_SWITCH is in truestar/switches.py but no longer in the source: remove its entry" in bad
    assert any("docs/SWITCHES.md is out of date" in b for b in bad)


def test_a_stale_doc_is_caught(tmp_path):
    src, doc = _tree(tmp_path)
    with open(doc, "a", encoding="utf-8") as f:
        f.write("\nhand edit\n")
    assert _gen().problems(src, doc) == ["docs/SWITCHES.md is out of date: run PYTHONPATH=src python "
                                         "scripts/gen_switches.py"]


def test_every_row_is_well_formed():
    for name, s in sw.SWITCHES.items():
        assert sw.NAME.fullmatch(name), name
        assert s.bits in sw.BITS and s.kind in sw.KINDS, name
        assert s.default and s.values and s.effect.endswith("."), name
        assert sw.group(name, s) in sw.GROUPS, name
        for ch in ("–", "—"):
            assert ch not in s.effect, name


def test_active_names_known_and_unknown_switches():
    got = sw.active({"TRUESTAR_TUNE": "off", "TRUESTAR_TUEN": "off", "PATH": "x"})
    assert set(got) == {"TRUESTAR_TUNE", "TRUESTAR_TUEN"}
    assert got["TRUESTAR_TUNE"] == ("off", sw.SWITCHES["TRUESTAR_TUNE"])
    assert got["TRUESTAR_TUEN"] == ("off", None)


@pytest.mark.parametrize("extra", [[], ["--all"]])
def test_cli_switches_reports_what_is_set(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRUESTAR_")}
    env.update(PYTHONPATH=SRC, PYTHONIOENCODING="utf-8", TRUESTAR_TUNE="off", TRUESTAR_TUEN="off")
    p = subprocess.run([sys.executable, "-m", "truestar", "switches", *extra], env=env, capture_output=True,
                       text=True, encoding="utf-8", timeout=120)
    assert p.returncode == 0, p.stderr
    doc = json.loads(p.stdout)
    rows = {r["name"]: r for r in doc["set"]}
    assert rows["TRUESTAR_TUNE"]["value"] == "off" and rows["TRUESTAR_TUNE"]["bits"] == "other"
    assert rows["TRUESTAR_TUEN"] == {"name": "TRUESTAR_TUEN", "value": "off", "known": False}
    assert doc["unknown"] == ["TRUESTAR_TUEN"]
    if extra:
        assert {r["name"] for r in doc["switches"]} == set(sw.SWITCHES)
    else:
        assert "switches" not in doc
