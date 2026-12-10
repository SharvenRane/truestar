"""Every TS code names a fix (src/truestar/code_fixes.py), docs/ERRORS.md lists them all, `truestar explain`
prints one, and a raised Truestar error that names a code ends with its fix line (docs/ERRORS.md)."""

import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

from truestar import codes
from truestar.code_fixes import FIXES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def _gen():
    spec = importlib.util.spec_from_file_location("gen_errors_doc", os.path.join(ROOT, "scripts", "gen_errors_doc.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_code_has_a_fix_and_the_page_is_current():
    assert _gen().problems() == [], "run: PYTHONPATH=src python scripts/gen_errors_doc.py"


def test_fixes_are_short_prose_without_dashes():
    for c, text in FIXES.items():
        assert 20 <= len(text) <= 420, (c, len(text))
        prose = re.sub(r"`[^`]*`", "", text)
        assert not re.search(r"[–—]", prose), c
        assert not re.search(r"[A-Za-z]-[A-Za-z]", re.sub(r"\S*[/.]\S*", "", prose)), (c, prose)


def test_a_missing_fix_is_reported(monkeypatch):
    g = _gen()
    monkeypatch.setitem(g.CODES, "TS9998", ("error", "made_up", "A code added without a fix."))
    assert "TS9998 has no fix in src/truestar/code_fixes.py" in g.problems()


def test_explain_and_code_table_carry_the_fix():
    from truestar.agent import code_table

    e = codes.explain(" ts861 ")
    assert e["code"] == "TS861" and e["fix"] == FIXES["TS861"] and e["meaning"] == codes.CODES["TS861"][2]
    assert all(row["fix"] == FIXES[row["code"]] for row in code_table())
    with pytest.raises(KeyError):
        codes.explain("TS9999")


def test_a_raised_error_ends_with_its_fix():
    from truestar.fitting import FitError
    from truestar.ir.core import IRError, ShapeError
    from truestar.serve.engine import ServeError

    msg = str(IRError("[TS861] aten.foo: a comparison of data dependent sizes"))
    assert msg.splitlines()[0] == "[TS861] aten.foo: a comparison of data dependent sizes"
    assert f"fix (TS861): {codes.with_doc_urls(FIXES['TS861'])}" in msg and "truestar explain TS861" in msg
    assert msg.endswith("https://sharvenrane.github.io/truestar/ERRORS/#ts861")      # full docs URL
    assert "https://sharvenrane.github.io/truestar/MODEL_COVERAGE/" in msg and "docs/MODEL_COVERAGE.md" not in msg
    assert "fix (TS1404)" in str(ServeError("TS1404", "the prompt is empty"))      # code apart from the text
    assert "fix (TS762)" in str(FitError("a step problem"))                         # FitError's default code
    assert "fix (TS2172)" in str(ShapeError("matmul", "inner dims differ"))      # ShapeError's own code
    assert "fix (" not in str(IRError("aten.foo: inner dims differ"))             # no code, no line
    wrapped = IRError(f"while exporting: {IRError('[TS861] inner')}")
    assert str(wrapped).count("\n  fix (") == 1                                   # never twice


def _cli(*args):
    env = dict(os.environ, PYTHONPATH=SRC, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-m", "truestar", *args], capture_output=True, text=True, env=env,
                          timeout=120)


def test_explain_cli_text_and_agent():
    r = _cli("explain", "TS010", "TS861")
    assert r.returncode == 0, r.stderr
    assert "TS010 error divergence" in r.stdout and "fix: " + codes.with_doc_urls(FIXES["TS861"]) in r.stdout
    assert "  docs: https://sharvenrane.github.io/truestar/ERRORS/#ts010" in r.stdout
    r = _cli("explain", "TS861", "TS0000", "--format", "agent")
    assert r.returncode == 2
    doc = json.loads(r.stdout)
    assert doc["unknown"] == ["TS0000"] and doc["codes"][0]["fix"] == FIXES["TS861"]


def test_every_docs_path_in_a_fix_or_meaning_is_a_page_of_the_site():
    """Fix lines print docs/NAME.md as https://sharvenrane.github.io/truestar/NAME/: each must be a page."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pat = re.compile(r"(?<![\w/.])docs/[A-Za-z0-9_./-]+?\.md\b")
    paths = {p for t in list(FIXES.values()) + [row[2] for row in codes.CODES.values()] for p in pat.findall(t)}
    assert len(paths) > 50
    for p in sorted(paths):
        assert os.path.isfile(os.path.join(root, p)), p
        assert not p.startswith("docs/upstream/"), p                  # not on the site (mkdocs exclude_docs)
        url = codes.doc_page_url(p)
        assert url.startswith(codes.DOCS_URL) and url.endswith("/"), (p, url)
    assert codes.docs_url("TS861") == codes.DOCS_URL + "ERRORS/#ts861"
    with pytest.raises(KeyError):
        codes.docs_url("TS99999")
    with open(os.path.join(root, "docs", "ERRORS.md"), encoding="utf-8") as f:
        errors = f.read()
    assert all(f'<a id="{c.lower()}"></a>{c} |' in errors for c in codes.CODES)    # every anchor exists
