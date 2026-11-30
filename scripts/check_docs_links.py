"""Every relative link in the docs points at a file that exists, and every #anchor at a heading.

    python scripts/check_docs_links.py            # list dead links; exit 1 when there is one
    python scripts/check_docs_links.py --json     # the same as JSON

Pages: README.md, README_DRAFT.md, AGENTS.md, CHANGELOG.md and every .md under docs/. A link is
``[text](target)`` outside code blocks and code spans. Web links (http, https, mailto) are not
fetched. A target is resolved against the page's folder; ``#anchor`` (alone or after a page) must be
a heading of that page, in the form GitHub and mkdocs give headings (lower case, punctuation dropped,
spaces as hyphens). tests/test_docs_links.py runs this.
"""

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP = ("README.md", "README_DRAFT.md", "AGENTS.md", "CHANGELOG.md")
LINK = re.compile(r"(?<!!)\[(?P<text>[^\]\n]*)\]\((?P<target>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def pages(root=ROOT):
    out = [os.path.join(root, n) for n in TOP if os.path.isfile(os.path.join(root, n))]
    for d, _, files in os.walk(os.path.join(root, "docs")):
        out += [os.path.join(d, f) for f in sorted(files) if f.endswith(".md")]
    return sorted(out)


def prose_lines(text):
    """(line number, line) outside fenced code, with code spans blanked."""
    fence = None
    for n, line in enumerate(text.splitlines(), 1):
        m = FENCE.match(line)
        if m:
            mark = m.group(1)
            if fence is None:
                fence = mark[0] * len(mark)
                continue
            if mark.startswith(fence):
                fence = None
                continue
        if fence is None:
            yield n, re.sub(r"`+[^`]*`+", "", line)


def slug(heading):
    h = re.sub(r"<[^>]+>", "", heading.strip()).lower()
    h = re.sub(r"[`*_]", lambda m: "_" if m.group(0) == "_" else "", h)
    h = re.sub(r"[^\w\- ]", "", h)
    return h.replace(" ", "-")


def anchors(path, cache):
    if path not in cache:
        found = set()
        with open(path, encoding="utf-8") as f:
            text = f.read()
        seen = {}
        for _, line in prose_lines(text):
            m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
            if m:
                s = slug(m.group(1))
                k = seen.get(s, 0)
                seen[s] = k + 1
                found.add(s if k == 0 else f"{s}-{k}")
        for m in re.finditer(r"<a\s+(?:name|id)=\"([^\"]+)\"", text):
            found.add(m.group(1))
        cache[path] = found
    return cache[path]


def dead_links(root=ROOT):
    """[{page, line, target, reason}] for every link that does not resolve."""
    bad, cache = [], {}
    for page in pages(root):
        with open(page, encoding="utf-8") as f:
            text = f.read()
        rel = os.path.relpath(page, root).replace(os.sep, "/")
        for n, line in prose_lines(text):
            for m in LINK.finditer(line):
                target = m.group("target").strip("<>")
                if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):
                    continue                                  # http, https, mailto
                path, _, anchor = target.partition("#")
                dest = page if not path else os.path.normpath(os.path.join(os.path.dirname(page), path))
                if path and not os.path.exists(dest):
                    bad.append({"page": rel, "line": n, "target": target, "reason": "no such file"})
                    continue
                if anchor and dest.endswith(".md") and os.path.isfile(dest):
                    if anchor.lower() not in anchors(dest, cache):
                        bad.append({"page": rel, "line": n, "target": target, "reason": "no such heading"})
    return bad


def count_links(root=ROOT):
    n = 0
    for page in pages(root):
        with open(page, encoding="utf-8") as f:
            for _, line in prose_lines(f.read()):
                n += sum(1 for m in LINK.finditer(line)
                         if not re.match(r"^[a-z][a-z0-9+.-]*:", m.group("target"), re.I))
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    bad = dead_links()
    if args.json:
        print(json.dumps({"pages": len(pages()), "links": count_links(), "dead": bad}, indent=1))
    else:
        for b in bad:
            print(f"{b['page']}:{b['line']}: {b['target']} ({b['reason']})")
        print(f"{len(pages())} pages, {count_links()} internal links, {len(bad)} dead")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
