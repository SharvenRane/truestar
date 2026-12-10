"""mkdocs hook: write llms.txt and llms-full.txt at the root of the built site.

``llms.txt`` follows the llmstxt.org layout: an H1 with the site name, a blockquote with the site
description, a short paragraph, then one H2 section per top level group of the nav in mkdocs.yml, each a
list of ``[title](absolute URL)`` lines. ``llms-full.txt`` is every page of the nav, in nav order, as its
Markdown source, each under a ``Source:`` line with its URL; relative links between pages are turned into
absolute site URLs so the file reads on its own.

Both files come from the nav, so a page added to the nav is in them at the next build, and a page left
out of the nav is left out of them. Wired in mkdocs.yml under ``hooks:``; the pure functions
(``nav_sections``, ``render_llms_txt``, ``render_llms_full``) are tested without mkdocs in
tests/test_docs_llms_txt.py.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path
from typing import Dict, List, Tuple

INTRO = ("Truestar is an ML framework whose compiled programs are checked against a float64 reference: "
         "a result is returned within a derived error bound or refused with a named TS error code. "
         "Every error code has a fix and an anchor on the Error codes page (ERRORS/#tsNNN). "
         "The full text of every page below, in this order, is in llms-full.txt next to this file.")

LINK = re.compile(r"(\]\()([^)\s]+)(\))")
FENCE = re.compile(r"^\s*(```|~~~)")


def page_url(site_url: str, src: str) -> str:
    """The URL mkdocs gives the page ``src`` (a path under docs/) with directory URLs on."""
    base = site_url.rstrip("/") + "/"
    if src == "index.md":
        return base
    stem = src[:-3] if src.endswith(".md") else src
    if stem.endswith("/index"):
        stem = stem[: -len("/index")]
    elif stem.endswith("README"):
        stem = stem[: -len("README")].rstrip("/")
    return base + stem + "/"


def _walk(entries, out: List[Tuple[str, str]]) -> None:
    for e in entries:
        if isinstance(e, str):
            out.append((e, e))
            continue
        for title, val in e.items():
            if isinstance(val, str):
                out.append((title, val))
            else:
                _walk(val, out)


def nav_sections(nav: list) -> List[Tuple[str, List[Tuple[str, str]]]]:
    """Split the raw mkdocs nav into sections: top level pages go to "Start here" (in their order),
    each top level group becomes a section of its own. Each page is (title, path under docs/)."""
    sections: List[Tuple[str, List[Tuple[str, str]]]] = []
    start: List[Tuple[str, str]] = []
    for e in nav:
        if isinstance(e, dict) and len(e) == 1 and not isinstance(next(iter(e.values())), str):
            title, val = next(iter(e.items()))
            pages: List[Tuple[str, str]] = []
            _walk(val, pages)
            sections.append((title, pages))
        else:
            _walk([e], start)
    return ([("Start here", start)] if start else []) + sections


def render_llms_txt(site_name: str, description: str, site_url: str, nav: list) -> str:
    """The text of llms.txt."""
    lines = [f"# {site_name}", "", f"> {description}", "", INTRO, ""]
    for title, pages in nav_sections(nav):
        lines.append(f"## {title}")
        lines.append("")
        for t, src in pages:
            if re.match(r"^[a-z]+://", src):
                lines.append(f"- [{t}]({src})")
            else:
                lines.append(f"- [{t}]({page_url(site_url, src)})")
        lines.append("")
    return "\n".join(lines)


def absolute_links(markdown: str, src: str, site_url: str, exists) -> str:
    """Relative links from page ``src`` to other pages of the site become absolute URLs (code blocks
    are left alone). ``exists(path)`` says whether a path under docs/ is a page."""
    out, fenced = [], False
    for line in markdown.split("\n"):
        if FENCE.match(line):
            fenced = not fenced
        if not fenced and "](" in line:
            def sub(m):
                link = m.group(2)
                if re.match(r"^[a-z][a-z0-9+.-]*:", link, re.I) or link.startswith(("#", "/")):
                    return m.group(0)
                path, sep, frag = link.partition("#")
                rel = posixpath.normpath(posixpath.join(posixpath.dirname(src), path))
                if path.endswith("/"):
                    rel = rel + "/index.md"
                if not rel.endswith(".md") or not exists(rel):
                    return m.group(0)
                return m.group(1) + page_url(site_url, rel) + (sep + frag if sep else "") + m.group(3)
            line = LINK.sub(sub, line)
        out.append(line)
    return "\n".join(out)


def render_llms_full(site_name: str, description: str, site_url: str, nav: list, docs_dir: str) -> str:
    """The text of llms-full.txt: every nav page's Markdown, in nav order."""
    docs = Path(docs_dir)
    parts = [f"# {site_name}", "", f"> {description}", ""]
    seen = set()
    for _, pages in nav_sections(nav):
        for title, src in pages:
            if src in seen or re.match(r"^[a-z]+://", src):
                continue
            seen.add(src)
            text = (docs / src).read_text(encoding="utf-8")
            text = absolute_links(text, src, site_url, lambda p: (docs / p).is_file())
            parts += ["", "---", "", f"Source: {page_url(site_url, src)}", "", text.rstrip(), ""]
    return "\n".join(parts) + "\n"


def write_files(config: Dict) -> None:
    site_url = config.get("site_url") or "/"
    name, desc, nav = config["site_name"], config.get("site_description") or "", config["nav"]
    site = Path(config["site_dir"])
    site.joinpath("llms.txt").write_text(render_llms_txt(name, desc, site_url, nav), encoding="utf-8", newline="\n")
    site.joinpath("llms-full.txt").write_text(render_llms_full(name, desc, site_url, nav, config["docs_dir"]),
                                              encoding="utf-8", newline="\n")


def on_post_build(config, **kwargs) -> None:
    write_files(config)
