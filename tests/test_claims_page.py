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
    """ROCm and XLA have no measured file yet: PENDING. CUDA has the L40S files (2026-12-16, OWEDREC 05-28): its
    rows are numbers from those files and no CUDA row says PENDING."""
    page = _page()
    for dev in ("ROCm (hipBLASLt, MIOpen, AOTriton)", "xla (JAX)"):
        line = next(l for l in page.splitlines() if dev in l)
        assert "PENDING" in line, line
    pending = [l for l in page.splitlines() if "PENDING" in l]
    assert not any("cuda (cuBLAS" in l or "CUDA or ROCm device" in l for l in pending), pending
    for name in ("cuda_l40s_2026-12-16.json", "planted_cuda_l40s_2026-12-16.json"):
        assert any(name in l for l in page.splitlines()), name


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


def test_a_measured_gpu_file_replaces_its_pending_row(tmp_path, monkeypatch):
    """Fail before: the generator printed the cuda sentinel row and the GPU demo row as PENDING even with
    a measured cuda file present (OWEDREC 05-28). After: a family's PENDING row goes once a file of that
    family exists, and the other families stay PENDING."""
    import json
    import shutil

    sent, demo = tmp_path / "sentinel", tmp_path / "agreement_demo"
    shutil.copytree(gen.SENT, sent)
    shutil.copytree(gen.DEMO, demo)
    monkeypatch.setattr(gen, "SENT", sent)
    monkeypatch.setattr(gen, "DEMO", demo)
    monkeypatch.setattr(gen, "_rel", lambda p: f"results/{p.parent.name}/{p.name}")
    src = sorted(p for p in sent.glob("*.json") if "planted" not in p.name)[0]
    d = json.loads(src.read_text(encoding="utf-8"))
    d["device"], d.setdefault("libraries", {})["hip"] = "cuda", None
    (sent / "cuda_box.json").write_text(json.dumps(d), encoding="utf-8")
    dd = json.loads(sorted(demo.glob("*.json"))[0].read_text(encoding="utf-8"))
    dd["runs"][0]["device"] = "cuda"
    (demo / "cuda_box.json").write_text(json.dumps(dd), encoding="utf-8")
    page = gen.render()
    pending = [l for l in page.splitlines() if "PENDING" in l]
    assert not any("cuda (cuBLAS" in l or "CUDA or ROCm device" in l for l in pending), pending
    assert any("ROCm (hipBLASLt" in l for l in pending) and any("xla (JAX)" in l for l in pending)
