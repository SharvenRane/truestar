"""The bits marker (roadmap 04-18, scripts/bits_line.py): every commit subject ends with ` [bits same]` or
` [bits changed <kernel set digest>]`, which is not a git trailer, and the CI check compares the
declarations with the kernel_diff digests of the base and the head (or of every commit with --each).

Fail before (e7d67f20): scripts/bits_line.py and .github/workflows/bits-line.yml do not exist."""

import importlib.util
import json
import os
import re
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "bits_line.py")
D0, D1, D2 = "0" * 24, "1" * 24, "2" * 24


def _mod():
    spec = importlib.util.spec_from_file_location("bits_line_under_test", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_parse():
    m = _mod()
    assert m.parse("Fix a launch [bits same]\n\nBody text.\n") == ("same", None)
    assert m.parse(f"Retile [bits changed {D1}]") == ("changed", D1)
    assert m.parse("Subject [bits same]\r\n\r\nBody: with a colon\r\n") == ("same", None)
    assert m.marker("same") == "[bits same]" and m.marker("changed", D1) == f"[bits changed {D1}]"
    for bad, why in [("Subject\n\nBody", "no bits marker"),
                     ("Subject\n\nBody [bits same]", "not at the end of the subject"),
                     ("Subject [bits same] more", "not at the end of the subject"),
                     ("Subject[bits same]", "not at the end of the subject"),
                     ("Subject [bits same]\n\n[bits same]", "2 bits markers"),
                     ("Subject [bits maybe]", "neither"),
                     ("Subject [Bits same]", "not at the end of the subject"),
                     (f"Subject [bits changed {D1[:-1]}]", "neither"),
                     (f"Subject [bits changed {D1.upper()}A]", "neither")]:
        with pytest.raises(m.LineError) as e:
            m.parse(bad)
        assert why in str(e.value), (bad, str(e.value))


def _trailers(path):
    return subprocess.run(["git", "interpret-trailers", "--parse", str(path)], capture_output=True, text=True,
                          check=True).stdout.strip()


def test_marker_is_not_a_git_trailer(tmp_path):
    """git interpret-trailers --parse finds nothing in a message carrying the marker (the old
    `Bits: same` last line was a trailer)."""
    m = _mod()
    f = tmp_path / "m.txt"
    for msg in ("Fix a launch [bits same]\n\nBody text.\n",
                f"Retile [bits changed {D1}]\n",
                "Kernel set ID (row 04-18) [bits same]\n\nFirst paragraph.\n\nLast paragraph, plain text.\n"):
        f.write_text(msg, encoding="utf-8")
        assert _trailers(f) == "", msg
        assert m.parse(msg)[0] in ("same", "changed")
    f.write_text("Subject\n\nBits: same\n", encoding="utf-8")
    assert _trailers(f) == "Bits: same"


def test_range_rule():
    m = _mod()
    same, ch = "s [bits same]", lambda d: f"c [bits changed {d}]"
    assert m.check_commits([("a" * 40, same), ("b" * 40, same)], D0, D0) == []
    p = m.check_commits([("a" * 40, same)], D0, D1)                  # kernels changed, nothing declared
    assert len(p) == 1 and f"[bits changed {D1}]" in p[0]
    assert m.check_commits([("a" * 40, ch(D1)), ("b" * 40, same)], D0, D1) == []
    p = m.check_commits([("a" * 40, ch(D2))], D0, D1)                # wrong digest declared
    assert len(p) == 1 and "aaaaaaaaaa" in p[0] and D1 in p[0]
    # changed and changed back: the last declaration is the head's digest
    assert m.check_commits([("a" * 40, ch(D1)), ("b" * 40, ch(D0))], D0, D0) == []
    assert m.check_commits([("a" * 40, "no marker")], None, None)[0].startswith("aaaaaaaaaa: no bits marker")


def test_each_rule_names_the_commit():
    m = _mod()
    dig = {"base": D0, "a": D1, "b": D1, "c": D2}
    parents = {"a": "base", "b": "a", "c": "b"}
    msgs = [("a", f"x [bits changed {D1}]"), ("b", "x [bits same]"), ("c", f"x [bits changed {D2}]")]
    assert m.check_commits(msgs, D0, D2, dig.__getitem__, parents) == []
    # b changed the kernels while saying same: the range rule passes, --each does not
    dig2 = dict(dig, b=D2)
    assert m.check_commits(msgs, D0, D2) == []
    p = m.check_commits(msgs, D0, D2, dig2.__getitem__, parents)
    assert any(s.startswith("b: says `[bits same]`") for s in p)
    assert any(s.startswith("c: says `[bits changed") for s in p)


def _git(repo, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com")
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                          env=env).stdout.strip()


def test_check_command_on_a_repository(tmp_path):
    m = _mod()
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / "f.txt").write_text("0")
    _git(repo, "add", "f.txt")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "f.txt").write_text("1")
    _git(repo, "commit", "-q", "-am", f"change [bits changed {D1}]\n\nWhy it changes.")
    a = _git(repo, "rev-parse", "HEAD")
    (repo / "f.txt").write_text("2")
    _git(repo, "commit", "-q", "-am", "docs [bits same]")
    b = _git(repo, "rev-parse", "HEAD")
    table = tmp_path / "d.json"
    table.write_text(json.dumps({base: D0, a: D1, b: D1}))
    args = ["check", base, b, "--repo", str(repo), "--digests", str(table)]
    assert m.main(args) == 0
    assert m.main(args + ["--each"]) == 0
    table.write_text(json.dumps({base: D0, a: D1, b: D2}))           # b changed the kernels after all
    assert m.main(args) == 1
    assert m.main(args + ["--form-only"]) == 0
    (repo / "f.txt").write_text("3")
    _git(repo, "commit", "-q", "-am", "no marker")
    c = _git(repo, "rev-parse", "HEAD")
    assert m.main(["check", base, c, "--repo", str(repo), "--form-only"]) == 1
    msg = tmp_path / "msg.txt"
    msg.write_text(f"subject [bits changed {D2}]\n# Please enter the commit message\n")
    assert m.main(["parse", "--file", str(msg)]) == 0
    msg.write_text("subject\n")
    assert m.main(["parse", "--file", str(msg)]) == 1


def test_workflow_runs_the_check():
    text = open(os.path.join(ROOT, ".github", "workflows", "bits-line.yml"), encoding="utf-8").read()
    assert "scripts/bits_line.py check" in text and "--form-only" in text
    assert "fetch-depth: 0" in text
    # the digest is built in the canonical environment: the job installs the pinned versions
    assert "pip install -r scripts/kernel_set_env.txt" in text and _mod().REFERENCE["env"] == "scripts/kernel_set_env.txt"


def test_history_before_the_start_commit_is_exempt(tmp_path):
    """Commits reachable from the configured start commit (the bitsline merge into integ04b) predate the
    checker and are not checked; every commit after it still is, so a new commit without a marker fails.
    A start commit the repository does not have exempts nothing."""
    m = _mod()
    assert re.fullmatch(r"[0-9a-f]{40}", m.REFERENCE["start"])
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / "f.txt").write_text("0")
    _git(repo, "add", "f.txt")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "f.txt").write_text("1")
    _git(repo, "commit", "-q", "-am", "old commit without a marker")
    start = _git(repo, "rev-parse", "HEAD")
    (repo / "f.txt").write_text("2")
    _git(repo, "commit", "-q", "-am", "new commit [bits same]")
    good = _git(repo, "rev-parse", "HEAD")
    form = ["--repo", str(repo), "--form-only"]
    assert m.main(["check", base, good, "--start", start] + form) == 0
    assert m.main(["check", base, good] + form) == 1                   # the default start is not in this repo
    assert m.main(["check", base, good, "--start", base] + form) == 1  # an earlier start exempts less
    (repo / "f.txt").write_text("3")
    _git(repo, "commit", "-q", "-am", "newer commit without a marker")
    bad = _git(repo, "rev-parse", "HEAD")
    assert m.main(["check", base, bad, "--start", start] + form) == 1
    assert m.main(["check", start, bad, "--start", start] + form) == 1
    # the digest rule still compares the range's base and head
    table = tmp_path / "d.json"
    table.write_text(json.dumps({base: D0, good: D1}))
    assert m.main(["check", base, good, "--start", start, "--repo", str(repo), "--digests", str(table)]) == 1


def test_an_exempt_branch_tip_merged_later_is_not_checked_but_its_merge_and_later_commits_are(tmp_path):
    """A branch written before the marker and merged after the start commit: its own commits are exempt
    only when its tip is listed, and the commits after the merge are still checked."""
    m = _mod()
    assert all(re.fullmatch(r"[0-9a-f]{40}", c) for c in m.REFERENCE["exempt"])
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / "f.txt").write_text("0")
    _git(repo, "add", "f.txt")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "old")
    (repo / "g.txt").write_text("1")
    _git(repo, "add", "g.txt")
    _git(repo, "commit", "-q", "-m", "old branch work without a marker")
    tip = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    (repo / "f.txt").write_text("1")
    _git(repo, "commit", "-q", "-am", "start [bits same]")
    start = _git(repo, "rev-parse", "HEAD")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge old [bits same]", "old")
    good = _git(repo, "rev-parse", "HEAD")
    form = ["--repo", str(repo), "--form-only", "--start", start]
    assert m.main(["check", base, good] + form) == 1                       # the old commit is in range
    assert m.main(["check", base, good, "--exempt", tip] + form) == 0
    (repo / "f.txt").write_text("2")
    _git(repo, "commit", "-q", "-am", "after the merge without a marker")
    bad = _git(repo, "rev-parse", "HEAD")
    assert m.main(["check", base, bad, "--exempt", tip] + form) == 1


def _bot_commit(repo, path, text, msg="ci: bump actions/checkout from 4.4.0 to 7.0.1"):
    p = repo / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "--author=dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
         "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def test_a_dependabot_commit_touching_only_github_reads_as_same_and_nothing_else_does(tmp_path):
    """Dependabot sets only a message prefix, so its action bumps carry no marker. Such a commit passes
    only when its author is Dependabot AND every path is under .github/; a Dependabot commit touching
    src/, the same .github change by anyone else, and a rename out of src/ all still fail, and the digest
    rule still applies to the range."""
    m = _mod()
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    (repo / "src").mkdir()
    (repo / "src" / "k.py").write_text("0")
    _git(repo, "add", "src/k.py")
    _git(repo, "commit", "-q", "-m", "base [bits same]")
    base = _git(repo, "rev-parse", "HEAD")
    form = ["--repo", str(repo), "--form-only"]

    ok = _bot_commit(repo, ".github/workflows/ci.yml", "uses: actions/checkout@v7")
    assert m.bot_same(repo, ok)
    assert m.main(["check", base, ok] + form) == 0
    table = tmp_path / "d.json"
    table.write_text(json.dumps({base: D0, ok: D0}))
    assert m.main(["check", base, ok, "--repo", str(repo), "--digests", str(table)]) == 0
    table.write_text(json.dumps({base: D0, ok: D1}))                  # the digest rule still holds
    assert m.main(["check", base, ok, "--repo", str(repo), "--digests", str(table)]) == 1

    # Dependabot touching src/ (with or without .github/) fails
    _git(repo, "checkout", "-q", "-b", "botsrc", base)
    (repo / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
    (repo / ".github" / "workflows" / "ci.yml").write_text("x")
    bad = _bot_commit(repo, "src/k.py", "1")
    assert not m.bot_same(repo, bad)
    assert m.main(["check", base, bad] + form) == 1

    # a rename out of src/ into .github/ shows its deleted source and fails
    _git(repo, "checkout", "-q", "-b", "botmv", base)
    _git(repo, "mv", "src/k.py", ".github/k.py")
    _git(repo, "commit", "-q", "--author=dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
         "-m", "ci: move")
    mv = _git(repo, "rev-parse", "HEAD")
    assert not m.bot_same(repo, mv)
    assert m.main(["check", base, mv] + form) == 1

    # the same .github change by anyone else, or with Dependabot's name but another email, fails
    _git(repo, "checkout", "-q", "-b", "human", base)
    (repo / ".github").mkdir(exist_ok=True)
    (repo / ".github" / "a.yml").write_text("y")
    _git(repo, "add", ".github/a.yml")
    _git(repo, "commit", "-q", "-m", "ci: bump by hand")
    human = _git(repo, "rev-parse", "HEAD")
    assert not m.bot_same(repo, human)
    assert m.main(["check", base, human] + form) == 1
    _git(repo, "checkout", "-q", "-b", "fake", base)
    (repo / ".github").mkdir(exist_ok=True)
    (repo / ".github" / "b.yml").write_text("z")
    _git(repo, "add", ".github/b.yml")
    _git(repo, "commit", "-q", "--author=dependabot[bot] <someone@example.com>",
         "-m", "ci: bump")
    fake = _git(repo, "rev-parse", "HEAD")
    assert not m.bot_same(repo, fake)
    assert m.main(["check", base, fake] + form) == 1

    # a Dependabot .github commit with a malformed marker still fails on the marker
    _git(repo, "checkout", "-q", "-b", "botbad", base)
    badmark = _bot_commit(repo, ".github/c.yml", "w", msg="ci: bump [bits maybe]")
    assert m.main(["check", base, badmark] + form) == 1
