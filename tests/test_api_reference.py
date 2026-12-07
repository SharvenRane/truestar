"""docs/api/ is the API reference generated from docstrings: every public name of the modules in
scripts/gen_api_reference.py MODULES has a docstring, and the committed pages are current."""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _gen():
    spec = importlib.util.spec_from_file_location("gen_api_reference",
                                                  os.path.join(ROOT, "scripts", "gen_api_reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_public_name_has_a_docstring():
    assert _gen().undocumented() == []


def test_the_reference_pages_are_current():
    assert _gen().problems() == [], "run: PYTHONPATH=src python scripts/gen_api_reference.py"


def test_a_name_without_a_docstring_is_reported(monkeypatch):
    g = _gen()
    import types

    mod = types.ModuleType("truestar_fake_api")
    exec("def documented():\n    '''Has one.'''\n\ndef bare():\n    pass\n__all__ = ['documented', 'bare']\n",
         mod.__dict__)
    monkeypatch.setitem(__import__("sys").modules, "truestar_fake_api", mod)
    monkeypatch.setattr(g, "MODULES", [("truestar_fake_api", "fake", "a test module")])
    assert g.undocumented() == [("truestar_fake_api", "bare")]
    page = g.render_module("truestar_fake_api", "fake", "a test module")
    assert "UNDOCUMENTED" in page and "Has one." in page


def test_pages_hold_no_machine_paths_or_addresses():
    pages, _ = _gen().build()
    for name, text in pages.items():
        assert " at 0x" not in text, name
        for marker in ("site-packages", "\\Users\\", "/home/", "/srv/"):
            assert marker not in text, (name, marker)


def test_every_name_in_all_resolves():
    """A name in a module's __all__ that the module cannot give back (truestar.onpolicy listed a
    segment_linear that tp.py never defined) is a broken import for every reader."""
    g = _gen()
    missing = [(m, e["name"]) for m, _, _ in g.MODULES for e in g.describe(m)[1] if e["kind"] == "missing"]
    assert missing == []


def test_a_module_that_needs_jax_is_read_from_its_source():
    """truestar.tpu needs JAX to import; its pages come from the source, the same with or without it."""
    import sys
    g = _gen()
    assert {"truestar.tpu.ieeeint", "truestar.tpu.same_bits"} <= g.SOURCE_ONLY
    had_jax = "jax" in sys.modules
    doc, entries = g.describe("truestar.tpu.same_bits")
    assert doc and entries and all(e["doc"] for e in entries) and all(e["sig"].startswith("(") for e in entries)
    assert ("jax" in sys.modules) == had_jax                 # nothing was imported
    rows = g.source_describe("truestar.tpu.ieeeint")[2]
    assert any(name.endswith(".F64Ops.sqrt") for name, _, _ in rows)
