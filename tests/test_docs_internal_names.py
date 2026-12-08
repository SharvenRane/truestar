"""The public docs carry no internal machine names, branch names, review ids, tool paths of the
development setup or local user paths: plain claims only, with the hardware named by its model.

Before: 89 such lines in 34 pages (the development laptop and Linux server by their nicknames, CPU
test boxes by letter, worktree branch names, review ids, the GPU lock tool of the development
machine). Pages that never ship (the publication review notes, the launch checklist, the idea log
and the strategy notes) are left out.
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOT_PUBLIC = {"docs/PUBLICATION_REVIEW.md", "docs/LAUNCH_CHECKLIST.md", "docs/IDEA_LOG.md", "docs/STRATEGY.md"}

PATTERNS = {
    "development machine nickname": r"\bG14\b|\bOVH\b",
    "CPU test box letter": r"\bbox [A-Z]\b",
    "development GPU lock tool": r"gpulock|\btsrun\b",
    "worktree branch name": r"(?<![\w/.-])wt/[a-z0-9]",
    "integration tree name": r"\binteg(-next|0[0-9]{2})\b",
    "review id": r"\bR[0-9]{1,2}-[HML][0-9]+\b",
    "research folder": r"truestar-research",
    "local user path": r"\b[A-Za-z]:[\\/]+(Users|wt|dev)[\\/]|/home/[a-z0-9_.-]+/",
    "assistant name": r"\bcl[a]ude\b",
}


def _public_docs():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "docs", "README.md", "AGENTS.md", "CHANGELOG.md"],
                             capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [f for f in out if f.endswith(".md") and f not in NOT_PUBLIC]


def test_public_docs_name_no_internal_machines_branches_or_people():
    hits = []
    for rel in _public_docs():
        text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            for what, pat in PATTERNS.items():
                if re.search(pat, line, flags=re.IGNORECASE if what == "assistant name" else 0):
                    hits.append(f"{rel}:{i}: {what}: {line.strip()[:120]}")
    assert not hits, "\n".join(hits[:40]) + f"\n({len(hits)} lines)"


# every tracked file (code, tests, scripts, docs): no local user, worktree or research path, and no
# pointer into the private research folder; a test fixture that needs such a path builds it from parts
TREE_PATTERNS = {
    "local path": r"\b[A-Za-z]:[\/]+(Users|wt|dev|cache)[\/]|/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/",
    "research folder": r"<research>|truestar-research|reports-fixall/",
}


def test_no_tracked_file_points_at_a_local_or_research_path():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True,
                             check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    me = "tests/" + Path(__file__).name
    hits = []
    for rel in out:
        if rel in (me, ".gitignore") or not (ROOT / rel).is_file():
            continue
        try:
            text = (ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for what, pat in TREE_PATTERNS.items():
                if re.search(pat, line):
                    hits.append(f"{rel}:{i}: {what}: {line.strip()[:120]}")
    assert not hits, "\n".join(hits[:40]) + f"\n({len(hits)} lines)"
