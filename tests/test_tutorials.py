"""The tutorial pages run: every Python block of docs/PORTING.md, docs/MIGRATING.md and of each docs/tutorials/ page, in
order, as one script on a CPU, exits 0 (scripts/check_docs_snippets.py, PAGE_SCRIPTS)."""

import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _runner():
    spec = importlib.util.spec_from_file_location("check_docs_snippets",
                                                  os.path.join(ROOT, "scripts", "check_docs_snippets.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _runner()
PAGES = [it for it in R.collect() if it["kind"] == "page"]
EXPECTED = {"docs/PORTING.md", "docs/MIGRATING.md", "docs/tutorials/train.md", "docs/tutorials/finetune.md", "docs/tutorials/huggingface.md", "docs/tutorials/quantized.md",
            "docs/tutorials/data.md", "docs/tutorials/first_steps.md", "docs/tutorials/train_options.md", "docs/tutorials/debug_step.md", "docs/tutorials/serve.md",
            "docs/tutorials/distributed.md", "docs/tutorials/export.md", "docs/tutorials/debug_mismatch.md",
            "docs/tutorials/profile.md", "docs/tutorials/any_shape.md"}


def test_every_tutorial_page_is_a_page_script():
    assert {it["id"] for it in PAGES} == EXPECTED
    tut = os.path.join(ROOT, "docs", "tutorials")
    pages = {f"docs/tutorials/{n}" for n in os.listdir(tut) if n.endswith(".md") and n != "index.md"}
    assert pages <= EXPECTED, pages - EXPECTED
    with open(os.path.join(tut, "index.md"), encoding="utf-8") as f:
        index = f.read()
    for p in pages:
        assert f"]({os.path.basename(p)})" in index, f"{p} is not linked from docs/tutorials/index.md"


@pytest.mark.parametrize("page", [pytest.param(it, id=it["id"]) for it in PAGES])
def test_tutorial_page_runs_top_to_bottom(page):
    pytest.importorskip("numba")                     # the compiled CPU executor
    r = R.run_item(page, timeout=900.0)
    if r["status"] == "skip" and r.get("category") == "extra":
        pytest.skip(r["reason"])
    assert r["status"] == "pass", (r.get("reason"), r.get("tail", "")[-2500:])
