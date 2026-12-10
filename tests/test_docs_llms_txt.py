"""llms.txt and llms-full.txt are generated from the mkdocs nav at build time (scripts/docs_llms_txt.py)."""

import importlib.util
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = "https://sharvenrane.github.io/truestar/"


def _hook():
    spec = importlib.util.spec_from_file_location("docs_llms_txt", os.path.join(ROOT, "scripts", "docs_llms_txt.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H = _hook()


def _config():
    yaml = pytest.importorskip("yaml")
    with open(os.path.join(ROOT, "mkdocs.yml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_hook_is_wired_in_mkdocs_yml():
    cfg = _config()
    assert "scripts/docs_llms_txt.py" in cfg["hooks"]
    assert cfg["site_url"] == SITE


def test_page_url_follows_directory_urls():
    assert H.page_url(SITE, "index.md") == SITE
    assert H.page_url(SITE, "ERRORS.md") == SITE + "ERRORS/"
    assert H.page_url(SITE, "tutorials/index.md") == SITE + "tutorials/"
    assert H.page_url(SITE, "tutorials/train.md") == SITE + "tutorials/train/"


def test_llms_txt_layout_and_every_nav_page():
    cfg = _config()
    text = H.render_llms_txt(cfg["site_name"], cfg["site_description"], cfg["site_url"], cfg["nav"])
    lines = text.splitlines()
    assert lines[0] == "# Truestar" and lines[2].startswith("> ")
    # H1 once, sections are H2, every list line a [title](absolute url)
    assert sum(1 for ln in lines if ln.startswith("# ")) == 1
    links = re.findall(r"^- \[([^\]]+)\]\((\S+)\)$", text, re.M)
    pages = [p for _, ps in H.nav_sections(cfg["nav"]) for p in ps]
    assert len(links) == len(pages) > 100
    for (title, url), (t, src) in zip(links, pages):
        assert title == t and url == H.page_url(SITE, src)
        assert os.path.isfile(os.path.join(ROOT, "docs", src)), src
    assert "## Tutorials" in text and "## API reference" in text and "## Cookbook" in text
    assert SITE + "MIGRATING/" in text


def test_llms_full_has_every_page_once_with_absolute_links():
    cfg = _config()
    text = H.render_llms_full(cfg["site_name"], cfg["site_description"], cfg["site_url"], cfg["nav"],
                              os.path.join(ROOT, "docs"))
    sources = re.findall(r"^Source: (\S+)$", text, re.M)
    pages = {H.page_url(SITE, src) for _, ps in H.nav_sections(cfg["nav"]) for _, src in ps}
    assert len(sources) == len(set(sources)) == len(pages)
    # PORTING.md links [ERRORS.md](ERRORS.md): absolute in the full text
    assert "](" + SITE + "ERRORS/)" in text


def test_absolute_links_leave_code_and_external_links():
    md = "[a](ERRORS.md#ts010) [b](https://x.org) [c](#here)\n```\n[d](ERRORS.md)\n```\n[e](missing.md)"
    out = H.absolute_links(md, "tutorials/train.md", SITE, lambda p: p == "ERRORS.md")
    assert "](../ERRORS.md" not in out
    out = H.absolute_links(md.replace("ERRORS.md#", "../ERRORS.md#", 1), "tutorials/train.md", SITE,
                           lambda p: p == "ERRORS.md")
    assert "[a](" + SITE + "ERRORS/#ts010)" in out
    assert "[b](https://x.org)" in out and "[c](#here)" in out
    assert "[d](ERRORS.md)" in out and "[e](missing.md)" in out


def test_mkdocs_build_writes_both_files(tmp_path):
    pytest.importorskip("mkdocs")
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-m", "mkdocs", "build", "--strict", "-d", str(tmp_path / "site")],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert (tmp_path / "site" / "llms.txt").read_text(encoding="utf-8").startswith("# Truestar")
    assert (tmp_path / "site" / "llms-full.txt").stat().st_size > 100000
