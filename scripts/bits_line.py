"""The bits marker: every commit subject says whether the commit changes the kernels Truestar emits, and
CI checks it.

The subject line (the first line) of every commit message, merge commits aside, ends with one of

    Retile the decode GEMM [bits same]
    Retile the decode GEMM [bits changed 0123456789abcdef01234567]

The marker sits in the subject, not in a ``Token: value`` line at the end of the message, so it is not a
git trailer (``git interpret-trailers --parse`` finds nothing in such a message) and the body stays free
text. ``same`` declares that the commit leaves every kernel of the default program set as it was;
``changed D`` declares that it does not, and that the kernel set digest after it is D: the digest of
``scripts/kernel_diff.py build --set core`` (``kernel_diff.digest``: every program's plan with each
kernel replaced by its fingerprint, and every static kernel), the same 24 hex digits the release
notes quote. A commit that changes the default program bits must therefore declare it, with the
digest an outsider can rebuild.

    # what to declare for the working tree (or a commit), built like CI builds it
    python scripts/bits_line.py digest [REF] [--jobs 4] [--cache DIR]

    # CI: check the commits BASE..HEAD that come after the start commit (REFERENCE["start"])
    python scripts/bits_line.py check BASE HEAD [--each] [--jobs 4] [--cache DIR] [--start SHA]

    # one message, for a commit hook
    python scripts/bits_line.py parse --file .git/COMMIT_EDITMSG

What ``check`` proves

* every non merge commit of BASE..HEAD carries a well formed marker at the end of its subject (no
  build needed); the one exception is a Dependabot commit (author name and email both Dependabot's)
  whose every path is under ``.github/``, which may carry no marker and is read as ``same`` (Dependabot
  sets only a message prefix; see BOT_AUTHOR);
* the kernel set digests of BASE and HEAD are built (two kernel_diff builds), and: with no commit
  declaring a change, the two must be equal; with some, the last declared digest must be HEAD's (every
  commit after it declares ``same``, so HEAD has the digest the last change declared);
* ``--each`` builds every commit and checks each one against its parent: ``same`` exactly when its
  digest is its parent's, ``changed D`` exactly when it differs and D is its digest. Slower, exact per
  commit; the range rule above cannot tell which commit of a range changed the kernels.

The digest is canonical: the same tree gives the same digest on any machine, or no digest at all.

* It covers the whole core set, the 190 programs named in ``scripts/kernel_set_programs.txt``. A build
  that cannot produce one of them (transformers or torchvision missing, a family that fails to list, a
  program failing with ImportError) stops with exit 2 and names what is missing; it never declares a
  digest over a smaller set.
* It is built in the canonical environment, the exact versions of ``scripts/kernel_set_env.txt``
  (torch, torchvision, transformers, sympy; torch's local tag such as ``+cpu`` aside). ``digest`` and
  ``check`` refuse anywhere else (exit 2) and print the install command. The torch version decides
  what torch.export produces and transformers decides the zoo models, so these are inputs; nothing
  else is: not the platform (Linux and Windows builds agree), not the Python version (static kernels
  are hashed by a version independent syntax tree walk), not the CPU or GPU (the GPU is hidden and
  planning uses kernel_diff's fixed targets), not paths or the hash seed. No input is hardware specific.

A digest built before this rule (kernel_diff manifest format 1) is not comparable: it was blind to the
programs its machine could not build. ``--digests FILE`` (JSON {commit: digest}) replaces the builds,
for tests and for a cache of digests built in the canonical environment.

Exit codes: 0 the markers hold, 1 a marker is missing, malformed or wrong, 2 a usage or build error
(including an environment that is not canonical or a program set that is not complete).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve()
# start: the last merge into the 0.4 line (wt/integ04b 12024bda, v04-live2) of branches written before this
# checker existed (it came in with the v04-bitsline merge 9b89c681). Commits reachable from
# it predate the marker and are not checked; every commit after it is. A repository without this commit
# exempts nothing. "exempt" lists branch tips written before the marker and merged later (their own commits,
# not the merge): e947ca53, wt/s5s8, merged by 269bfb6e.
# The public repository holds one squashed commit per release, and it lacks the start commit above. Its
# 0.4.0 commit 7f90f949 ("Truestar 0.4.0", tag v0.4.0) was pushed without a marker; as a squash of the whole
# release its status is the tag's: bits changed, kernel set digest 40ea77e68755103a2c2e80df (CHANGELOG
# 0.4.0). It and the release squashes before it are exempt here; every later public commit is checked,
# and a release squash ends its subject with the marker for the whole release ("Truestar 0.5.0 [bits same]"
# or "[bits changed D]" with D the tag's digest), checked against the built digests like any commit.
REFERENCE = {"env": "scripts/kernel_set_env.txt", "programs": "scripts/kernel_set_programs.txt", "set": "core",
             "start": "12024bdab0b69d0b7ffa9b792aea5165713d4979",
             "exempt": ("e947ca53beb0e7179dac0d0bd4c0a8838eb74e7d",
                        "7f90f949d6bc0c9b13420cb05f6e28c8b6a95f6d")}
# Dependabot can set a commit message prefix but no suffix, so its subjects cannot end with the marker. A
# commit is read as `[bits same]` without one ONLY when its author is Dependabot (this exact name and
# email) AND every path it touches (renames as delete plus add) is under BOT_PATHS: workflow and action
# bumps, which cannot change a kernel. A Dependabot commit touching anything else, or anyone else's commit
# without a marker, still fails. The range's digest check still runs over such commits like any `same`.
BOT_AUTHOR = ("dependabot[bot]", "49699333+dependabot[bot]@users.noreply.github.com")
BOT_PATHS = (".github/",)
MARK = re.compile(r"\[bits\b[^\]]*\]", re.IGNORECASE)
END = re.compile(r" \[bits ([^\]]*)\]$")
SAME = "same"
CHANGED = re.compile(r"^changed ([0-9a-f]{24})$")


def marker(kind: str, digest: Optional[str] = None) -> str:
    """The marker text, ``[bits same]`` or ``[bits changed D]``.

    Args:
        kind: ``same`` or ``changed``.
        digest: the digest for ``changed``.

    Returns:
        The marker.
    """
    return f"[bits {kind}" + (f" {digest}" if digest else "") + "]"


class LineError(ValueError):
    """A commit message whose bits marker is missing or malformed."""


def parse(message: str) -> Tuple[str, Optional[str]]:
    """The declaration of a commit message: ("same", None) or ("changed", digest).

    The subject (the first line) must end with `` [bits same]`` or `` [bits changed <24 lowercase hex
    digits>]``, and no other ``[bits ...]`` may appear anywhere in the message.

    Args:
        message: the full commit message.

    Returns:
        The declaration.

    Raises:
        LineError: no marker, more than one, not at the end of the subject, or a malformed one.
    """
    text = message.replace("\r\n", "\n").lstrip("\n")
    subject = text.split("\n", 1)[0].rstrip()
    found = MARK.findall(text)
    if not found:
        raise LineError("no bits marker (end the subject with ` [bits same]` or ` [bits changed <digest>]`)")
    if len(found) > 1:
        raise LineError(f"{len(found)} bits markers; give exactly one, at the end of the subject")
    m = END.search(subject)
    if not m:
        raise LineError("the bits marker is not at the end of the subject line")
    value = m.group(1)
    if value == SAME:
        return SAME, None
    c = CHANGED.match(value)
    if c:
        return "changed", c.group(1)
    raise LineError(f"`[bits {value}]` is neither `[bits same]` nor `[bits changed <24 lowercase hex digits>]`")


def check_commits(commits: Sequence[Tuple[str, str]], base_digest: Optional[str], head_digest: Optional[str],
                  digest_of: Optional[Callable[[str], str]] = None,
                  parents: Optional[Dict[str, str]] = None, implicit_same: Sequence[str] = ()) -> List[str]:
    """The problems of a range of commits (empty when every line holds).

    Args:
        commits: (sha, message) of the non merge commits, oldest first.
        implicit_same: shas whose message may carry no marker and then reads as ``[bits same]`` (the
            Dependabot commits of :func:`bot_same`); a malformed or misplaced marker still fails.
        base_digest: the kernel set digest of the base (None: check the markers' form only).
        head_digest: the digest of the head (None: form only).
        digest_of: with ``parents``: the digest of a commit, to check every commit against its parent.
        parents: {sha: parent sha} for the per commit check.

    Returns:
        One message per problem.
    """
    problems: List[str] = []
    decls: List[Tuple[str, str, Optional[str]]] = []
    for sha, msg in commits:
        try:
            kind, d = parse(msg)
        except LineError as e:
            if sha in implicit_same and not MARK.search(msg):
                kind, d = SAME, None
            else:
                problems.append(f"{sha[:10]}: {e}")
                continue
        decls.append((sha, kind, d))
    if problems or base_digest is None or head_digest is None:
        return problems
    changed = [(sha, d) for sha, kind, d in decls if kind == "changed"]
    if not changed and base_digest != head_digest:
        problems.append(f"the kernels changed (kernel set digest {base_digest} -> {head_digest}) and no commit "
                        f"declares it: end the subject of the commit that changes them with ` [bits changed {head_digest}]`")
    if changed and changed[-1][1] != head_digest:
        sha, d = changed[-1]
        problems.append(f"{sha[:10]}: declares `[bits changed {d}]`, the last change of the range, but the head's "
                        f"kernel set digest is {head_digest} (every later commit says `same`); declare "
                        f"`[bits changed {head_digest}]` if this commit is the last one that changes the kernels")
    if digest_of is not None and parents is not None:
        for sha, kind, d in decls:
            before, after = digest_of(parents[sha]), digest_of(sha)
            if kind == SAME and before != after:
                problems.append(f"{sha[:10]}: says `[bits same]` but its kernel set digest is {after}, its parent's "
                                f"{before}: declare `[bits changed {after}]`")
            elif kind == "changed" and before == after:
                problems.append(f"{sha[:10]}: says `[bits changed {d}]` but its kernels are its parent's "
                                f"(digest {after}): declare `[bits same]`")
            elif kind == "changed" and d != after:
                problems.append(f"{sha[:10]}: declares digest {d}, its kernel set digest is {after}")
    return problems


# ----------------------------------------------------------------------------------------------- git

def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def _has_commit(repo: Path, ref: str) -> bool:
    r = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{ref}^{{commit}}"], capture_output=True)
    return r.returncode == 0


def range_commits(repo: Path, base: str, head: str, start: Optional[str] = None,
                  exempt: Sequence[str] = ()) -> List[Tuple[str, str, str]]:
    """(sha, first parent, message) of the non merge commits of base..head, oldest first.

    With ``start`` (a commit this repository has), commits reachable from it are left out: history
    from before the marker existed. A ``start`` the repository lacks leaves nothing out. Each commit of
    ``exempt`` (pre-marker branch tips merged later) is left out with its ancestors the same way.
    """
    excl = [f"^{c}" for c in (start, *exempt) if c and _has_commit(repo, c)]
    out = _git(repo, "rev-list", "--reverse", "--no-merges", "--parents", f"{base}..{head}", *excl)
    rows = []
    for line in out.split("\n"):
        if not line.strip():
            continue
        shas = line.split()
        msg = _git(repo, "log", "-1", "--format=%B", shas[0])
        rows.append((shas[0], shas[1] if len(shas) > 1 else "", msg))
    return rows


def bot_same(repo: Path, sha: str) -> bool:
    """True when ``sha`` is a Dependabot commit that touches only BOT_PATHS (so it may omit the marker).

    The author name and email must both be Dependabot's, and every path of the commit against its first
    parent, with rename detection off (a rename out of src/ shows its deleted source), must start with one
    of BOT_PATHS. Any other commit, or a commit with no paths, is False.
    """
    name, email = _git(repo, "log", "-1", "--format=%an%x00%ae", sha).strip().split("\x00")
    if (name, email) != BOT_AUTHOR:
        return False
    paths = [p for p in _git(repo, "diff-tree", "--root", "--no-commit-id", "--no-renames", "--name-only", "-r",
                             sha).split("\n") if p.strip()]
    return bool(paths) and all(p.startswith(BOT_PATHS) for p in paths)


def _kernel_diff():
    spec = importlib.util.spec_from_file_location("_bits_line_kernel_diff", HERE.parent / "kernel_diff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BuildRefused(Exception):
    """The canonical digest cannot be built here (environment or program set)."""


class Digests:
    """Kernel set digests per commit: from a JSON file, else built by kernel_diff in the canonical
    environment (cached per commit). A build that is not canonical or not complete raises BuildRefused."""

    def __init__(self, repo: Path, table: Optional[Dict[str, str]], jobs: int, cache: Optional[str]):
        self.repo, self.table, self.jobs = repo, table, jobs
        self.cache = Path(cache) if cache else Path(tempfile.mkdtemp(prefix="bits_line_"))
        self.seen: Dict[str, str] = {}
        self.meta: Dict[str, dict] = {}

    def __call__(self, ref: Optional[str]) -> str:
        sha = _git(self.repo, "rev-parse", "--verify", f"{ref}^{{commit}}").strip() if ref else "worktree"
        if sha in self.seen:
            return self.seen[sha]
        if self.table is not None:
            for k, v in self.table.items():
                if sha.startswith(k) or k.startswith(sha):
                    self.seen[sha] = v
                    return v
            raise SystemExit(f"--digests has no digest for {sha}")
        kd = _kernel_diff()
        problems = kd.canonical_problems()
        if problems:
            raise BuildRefused("not the canonical environment of the kernel set digest: " + "; ".join(problems)
                               + f". Install it: pip install -r {REFERENCE['env']} (torch and torchvision from "
                               "https://download.pytorch.org/whl/cpu)")
        self.cache.mkdir(parents=True, exist_ok=True)
        try:
            man, _ = kd._manifest_for(self.repo, ref, REFERENCE["set"], None, self.jobs, self.cache, False,
                                      lambda s: print(f"[bits_line] {s}", file=sys.stderr, flush=True),
                                      canonical=True)
        except SystemExit as e:     # kernel_diff names the cause on stderr (missing programs, environment)
            raise BuildRefused(f"the kernel set digest of {sha[:10]} could not be built ({e})") from e
        if man.get("format", 1) < 2:
            raise BuildRefused(f"the manifest of {sha[:10]} is not a complete canonical build")
        self.seen[sha], self.meta[sha] = man["digest"], man.get("meta", {})
        return man["digest"]


def _environment_note(meta: Dict[str, dict]) -> str:
    envs = sorted({json.dumps(m.get("env", {}), sort_keys=True) for m in meta.values()})
    if not envs:
        return ""
    return "built in the canonical environment " + "; ".join(envs) + f" ({REFERENCE['env']})"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The bits marker of a commit subject (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse", help="check one message")
    p.add_argument("--file", help="read the message from this file (default stdin)")
    c = sub.add_parser("check", help="check every commit of BASE..HEAD")
    c.add_argument("base")
    c.add_argument("head", nargs="?", default="HEAD")
    c.add_argument("--each", action="store_true", help="build every commit and check it against its parent")
    c.add_argument("--form-only", action="store_true", help="check the markers' form only (no build)")
    c.add_argument("--start", default=REFERENCE["start"],
                   help="commits reachable from this one predate the marker and are not checked "
                        "(default: the configured start commit)")
    c.add_argument("--exempt", action="append", default=None,
                   help="a pre-marker branch tip merged later, not checked with its ancestors (repeatable; "
                        "default: the configured list)")
    d = sub.add_parser("digest", help="the kernel set digest to declare for a commit (default the working tree)")
    d.add_argument("ref", nargs="?", default=None)
    for q in (c, d):
        q.add_argument("--repo", default=str(HERE.parents[1]))
        q.add_argument("--jobs", type=int, default=1)
        q.add_argument("--cache", default=None, help="kernel_diff manifest cache directory")
        q.add_argument("--digests", default=None, help="JSON {commit: digest} used instead of builds")
    a = ap.parse_args(argv)

    if a.cmd == "parse":
        text = Path(a.file).read_text(encoding="utf-8") if a.file else sys.stdin.read()
        text = "\n".join(ln for ln in text.split("\n") if not ln.startswith("#"))   # git's comment lines
        try:
            kind, dg = parse(text)
        except LineError as e:
            print(f"bits_line: {e}", file=sys.stderr)
            return 1
        print(marker(kind, dg))
        return 0

    repo = Path(a.repo).resolve()
    table = json.loads(Path(a.digests).read_text(encoding="utf-8")) if a.digests else None
    dig = Digests(repo, table, a.jobs, a.cache)
    try:
        return _run(a, repo, dig)
    except BuildRefused as e:
        print(f"bits_line: REFUSED: {e}", file=sys.stderr, flush=True)
        return 2


def _run(a, repo: Path, dig: "Digests") -> int:
    if a.cmd == "digest":
        value = dig(a.ref)
        note = _environment_note(dig.meta)
        print(value)
        if note:
            print(f"[bits_line] {note}", file=sys.stderr)
        return 0

    exempt = REFERENCE["exempt"] if a.exempt is None else tuple(a.exempt)
    rows = range_commits(repo, a.base, a.head, a.start, exempt)
    if not _has_commit(repo, a.start):
        print(f"[bits_line] start commit {a.start[:10]} is not in this repository: every commit is checked")
    commits = [(sha, msg) for sha, _, msg in rows]
    bots = [sha for sha, msg in commits if not MARK.search(msg) and bot_same(repo, sha)]
    for sha in bots:
        print(f"[bits_line] {sha[:10]}: Dependabot commit touching only {', '.join(BOT_PATHS)}: read as [bits same]")
    problems = check_commits(commits, None, None, implicit_same=bots)
    if not problems and not a.form_only and rows:
        base_d, head_d = dig(a.base), dig(a.head)
        print(f"[bits_line] kernel set digest {base_d} at {a.base}, {head_d} at {a.head}", flush=True)
        parents = {sha: par for sha, par, _ in rows} if a.each else None
        problems = check_commits(commits, base_d, head_d, dig if a.each else None, parents, implicit_same=bots)
    note = _environment_note(dig.meta)
    for pr in problems:
        print(f"bits_line: {pr}")
    if note:
        print(f"[bits_line] {note}")
    print(f"[bits_line] {len(rows)} commits checked: " + ("OK" if not problems else f"{len(problems)} problems"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
