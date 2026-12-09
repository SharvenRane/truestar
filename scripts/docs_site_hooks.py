"""mkdocs hook for the docs site: links that leave the site point at the repository on GitHub.

The docs link to files outside docs/ (examples, results, src, AGENTS.md, OWED_GPU.md) and to folders
inside it (data/cross_chip/, upstream/) that mkdocs does not render. On GitHub those links work; on the
built site they would 404. This hook rewrites each such relative Markdown link to its GitHub URL
(``blob`` for a file, ``tree`` for a folder) before mkdocs renders the page, so every link on the site
resolves, and a relative link to a path that exists nowhere in the repository still fails the build
under ``mkdocs build --strict`` (validation.links.not_found is ``warn``).

Wired in mkdocs.yml under ``hooks:``. Code blocks are left as they are.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

REPO_URL = "https://github.com/SharvenRane/truestar"
BRANCH = "main"
ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXCLUDED = ("upstream/",)

LINK = re.compile(r"(\]\()([^)\s]+)(\))")
FENCE = re.compile(r"^\s*(```|~~~)")


def _target(page_src: str, link: str) -> str | None:
    """The GitHub URL for a relative link that leaves the site, else None (mkdocs handles it)."""
    if re.match(r"^[a-z][a-z0-9+.-]*:", link, re.I) or link.startswith(("#", "/")):
        return None
    path, sep, frag = link.partition("#")
    if not path:
        return None
    rel = posixpath.normpath(posixpath.join(posixpath.dirname(page_src), path))
    in_docs = not rel.startswith("../")
    repo_rel = ("docs/" + rel) if in_docs else posixpath.normpath("docs/" + rel)
    if repo_rel.startswith("../"):
        return None
    full = ROOT / repo_rel
    if in_docs and full.is_file() and not any((rel + "/").startswith(e) or rel.startswith(e) for e in EXCLUDED):
        return None          # a page or asset of the site: mkdocs validates it
    if not full.exists():
        return None          # nothing to point at: leave it for mkdocs to report
    kind = "tree" if full.is_dir() else "blob"
    return f"{REPO_URL}/{kind}/{BRANCH}/{repo_rel.rstrip('/')}" + (sep + frag if sep else "")


def on_page_markdown(markdown: str, page, config, files) -> str:
    src = page.file.src_uri
    out, fenced = [], False
    for line in markdown.split("\n"):
        if FENCE.match(line):
            fenced = not fenced
        if not fenced and "](" in line:
            line = LINK.sub(lambda m: m.group(1) + (_target(src, m.group(2)) or m.group(2)) + m.group(3), line)
        out.append(line)
    return "\n".join(out)
