"""No dead internal link in the docs: every relative link names a file that exists and every #anchor
a heading of its page (scripts/check_docs_links.py)."""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _links():
    spec = importlib.util.spec_from_file_location("check_docs_links", os.path.join(ROOT, "scripts", "check_docs_links.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_dead_internal_links():
    bad = _links().dead_links()
    assert bad == [], "\n".join(f"{b['page']}:{b['line']}: {b['target']} ({b['reason']})" for b in bad)


def test_the_checker_finds_a_dead_file_a_dead_anchor_and_skips_code(tmp_path):
    m = _links()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text(
        "# Title\n\n## Second part\n\n[ok](b.md) [ok2](#second-part) [web](https://example.com/x)\n"
        "[gone](missing.md) [bad anchor](b.md#nowhere)\n\n```\n[in code](nothing.md)\n```\n"
        "`[span](nothing.md)`\n", encoding="utf-8")
    (tmp_path / "docs" / "b.md").write_text("# B\n\n[back](a.md#title)\n", encoding="utf-8")
    bad = m.dead_links(str(tmp_path))
    assert [(b["target"], b["reason"]) for b in bad] == [("missing.md", "no such file"),
                                                        ("b.md#nowhere", "no such heading")]


def test_heading_slugs_follow_the_rendered_form():
    m = _links()
    assert m.slug("1. Check a model on every backend") == "1-check-a-model-on-every-backend"
    assert m.slug("`truestar serve`: an LLM server") == "truestar-serve-an-llm-server"
    assert m.slug("Mixed precision, compiled (2026-11-25, TS1480 to TS1482)") == \
        "mixed-precision-compiled-2026-11-25-ts1480-to-ts1482"
