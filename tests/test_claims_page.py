"""docs/CLAIMS.md is generated from measured files only (0.5 row 05-28): the page matches what
scripts/gen_claims_page.py computes from results/, every GPU row without a file says PENDING, and every
correctness row carries its cost or PENDING."""

import importlib.util
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("gen_claims_page", os.path.join(ROOT, "scripts", "gen_claims_page.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def _page():
    with open(os.path.join(ROOT, "docs", "CLAIMS.md"), encoding="utf-8") as f:
        return f.read()


def test_page_matches_the_measured_files():
    assert gen.main(["--check"]) == 0, "run python scripts/gen_claims_page.py"


def test_every_row_has_a_cost_and_a_file_or_says_pending():
    rows = [l for l in _page().splitlines() if l.startswith("| ") and not l.startswith("| correctness")]
    assert len(rows) >= 9
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 4, row
        result, cost, coverage, source = cells
        assert cost, row
        if source == "PENDING":
            assert cost.startswith("PENDING"), row
        else:
            link = re.search(r"\]\(\.\./([^)]+)\)", source).group(1)
            assert os.path.exists(os.path.join(ROOT, link)), link
            assert re.search(r"\d", result), row


def test_gpu_rows_are_pending_until_measured():
    page = _page()
    for dev in ("cuda (cuBLAS, cuDNN, flash attention)", "ROCm (hipBLASLt, MIOpen, AOTriton)", "xla (JAX)",
                "CUDA or ROCm device"):
        line = next(l for l in page.splitlines() if dev in l)
        assert "PENDING" in line, line


def test_a_changed_measured_file_breaks_the_check(tmp_path, monkeypatch):
    """Fail before: hand edited numbers would pass; a page out of step with its files must fail --check."""
    import json
    import shutil

    demo = tmp_path / "agreement_demo"
    shutil.copytree(gen.DEMO, demo)
    real_rel = gen._rel
    monkeypatch.setattr(gen, "DEMO", demo)
    monkeypatch.setattr(gen, "_rel", lambda p: f"results/agreement_demo/{p.name}" if p.parent == demo else real_rel(p))
    assert gen.render() == _page()          # the copy renders the same page
    f = sorted(demo.glob("*.json"))[0]
    d = json.loads(f.read_text(encoding="utf-8"))
    d["check_s"] *= 2
    f.write_text(json.dumps(d), encoding="utf-8")
    assert gen.render() != _page()          # one measured number changed: the page is out of date
