"""docs/HARDWARE_LIMITS.md stays true to the code: every TS code it names is registered, every
function it names exists, and every row carries a vendor or upstream link. The detections themselves
(sm_75 tiles, sm_80 PTX forms, float8 below sm_89, first call meetings) have their own tests."""

import importlib
import os
import re

import pytest

DOC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "HARDWARE_LIMITS.md")


def _text():
    with open(DOC, encoding="utf-8") as f:
        return f.read()


def _rows():
    return [ln for ln in _text().splitlines() if ln.startswith("| ") and not ln.startswith("| limit")
            and not ln.startswith("|---")]


def test_every_code_named_is_registered():
    from truestar import codes

    named = set(re.findall(r"\bTS\d{3,4}\b", _text()))
    assert named, "the doc names no codes"
    missing = sorted(c for c in named if c not in codes.CODES)
    assert not missing, missing


@pytest.mark.parametrize("path", sorted(set(re.findall(r"`(truestar(?:\.\w+)+)`", open(DOC, encoding="utf-8").read()))))
def test_every_function_named_exists(path):
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            assert hasattr(obj, name), f"{path}: {'.'.join(parts[:cut])} has no {name}"
            obj = getattr(obj, name)
        return
    pytest.fail(f"{path}: no importable module")


def test_every_row_links_its_primary_source():
    rows = _rows()
    assert len(rows) >= 6
    for ln in rows:
        cells = ln.split("|")
        assert re.search(r"\]\(https://(docs\.nvidia\.com|docs\.pytorch\.org)/", cells[2]), ln


def test_the_sm80_forms_cover_the_ptx_notes_the_doc_cites():
    from truestar.lumen.errors import SM80_FORMS

    for form in ("cp.async", ".bf16", ".tf32", ".NaN"):
        assert form in SM80_FORMS
    from truestar.quant.kernels import FP8_MIN_CC
    assert FP8_MIN_CC == (8, 9)
