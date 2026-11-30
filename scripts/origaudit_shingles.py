"""Originality check: does any Truestar function repeat code from an installed package?

Every function (and method, and nested function) of at least --min-lines lines in the Truestar
trees given with --ours is cut into overlapping k token shingles, and every Python file under the
--corpus directories is streamed past that index. Two normalizations run side by side:

* ``raw``: identifiers, keywords, numbers and operators kept as written; comments dropped; short
  string literals become one STR token; the text of triple quoted strings (docstrings, code
  templates such as kernel source) is tokenized like code, so copied prose or templates count.
* ``abstract``: the same, with every non keyword identifier replaced by ``I`` and every number by
  ``N``, so a block copied with renamed variables still matches. Uses a longer shingle.

For each Truestar function T and each corpus function P the overlap is the share of T's shingles
that also occur in P (containment of T in P). Pairs at or over --threshold are reported with both
paths and line ranges. A second, file free measure counts the share of T's shingles found anywhere
in the corpus (pieced together copying); it is reported for the same threshold.

Writes JSON (all findings) and prints a summary. Runs on one core at below normal priority and
never imports the corpus (files are read as text). Usage:

    python -I scripts/origaudit_shingles.py --ours src --corpus SITE/torch SITE/triton ... \
        --out report.json
"""
from __future__ import annotations

import argparse
import ast
import bisect
import json
import keyword
import os
import re
import sys
import time
from collections import Counter, defaultdict

_TRIPLE = r"[rRbBuUfF]{0,3}(?:'''[\s\S]*?'''|\"\"\"[\s\S]*?\"\"\")"
_SINGLE = r"[rRbBuUfF]{0,3}(?:'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\")"
_TOKEN = re.compile(
    r"(?P<c>#[^\n]*)"
    rf"|(?P<t>{_TRIPLE})"
    rf"|(?P<s>{_SINGLE})"
    r"|(?P<n>0[xXoObB][0-9a-fA-F_]+|\d[\d_]*\.?[\d_]*(?:[eE][+-]?\d+)?j?|\.\d[\d_]*(?:[eE][+-]?\d+)?)"
    r"|(?P<i>[A-Za-z_]\w*)"
    r"|(?P<o>\*\*=?|//=?|>>=?|<<=?|->|:=|[-+*/%&|^@<>!=]=|[-+*/%&|^~@<>=.,:;()\[\]{}])"
)
_KW = set(keyword.kwlist) | {"self", "cls"}


def _tokens(text: str, base: int = 0):
    """Yield (offset, token) pairs; triple quoted string bodies are tokenized recursively."""
    for m in _TOKEN.finditer(text):
        kind = m.lastgroup
        if kind == "c":
            continue
        if kind == "t":
            body = m.group(0)
            q = body.find("'''") if "'''" in body[:6] else body.find('"""')
            inner = body[q + 3:-3]
            yield from _tokens(inner, base + m.start() + q + 3)
            continue
        if kind == "s":
            yield base + m.start(), "STR"
            continue
        yield base + m.start(), m.group(0)


class Tokenized:
    def __init__(self, text: str, k_raw: int, k_abs: int):
        nl = [i for i, ch in enumerate(text) if ch == "\n"]
        offs, toks = [], []
        for off, t in _tokens(text):
            offs.append(off)
            toks.append(t)
        self.lines = [bisect.bisect_right(nl, o) + 1 for o in offs]
        absd = [t if (t in _KW or not (t[0].isalpha() or t[0] == "_")) else "I" for t in toks]
        absd = ["N" if (t[0].isdigit() or (t[0] == "." and len(t) > 1)) else t for t in absd]
        self.raw = self._shingles(toks, k_raw)
        self.abs = self._shingles(absd, k_abs)
        self.k_raw, self.k_abs = k_raw, k_abs

    @staticmethod
    def _shingles(toks, k):
        return [hash(tuple(toks[i:i + k])) for i in range(len(toks) - k + 1)]

    def span(self, l0: int, l1: int, mode: str):
        """Shingles that start and end inside lines l0..l1."""
        k = self.k_raw if mode == "raw" else self.k_abs
        sh = self.raw if mode == "raw" else self.abs
        a = bisect.bisect_left(self.lines, l0)
        b = bisect.bisect_right(self.lines, l1)
        return sh[a:max(a, b - k + 1)]


def _units(tree, min_lines):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end = getattr(node, "end_lineno", None) or node.lineno
            if end - start + 1 >= min_lines:
                yield node.name, start, end


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _py_files(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in files:
            if f.endswith((".py", ".pyi")):
                yield os.path.join(d, f)


def _low_priority():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except (AttributeError, OSError) as e:
            print(f"note: priority unchanged ({e})", file=sys.stderr)
    else:
        try:
            os.nice(10)
        except OSError:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ours", nargs="+", required=True)
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--min-lines", type=int, default=8)
    ap.add_argument("--k-raw", type=int, default=10)
    ap.add_argument("--k-abs", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--min-shingles", type=int, default=20,
                    help="ignore Truestar functions with fewer distinct shingles than this")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    _low_priority()
    t0 = time.time()

    ours = []            # (path, name, l0, l1, {mode: set})
    index = {"raw": defaultdict(list), "abs": defaultdict(list)}
    n_files = 0
    for root in a.ours:
        for path in _py_files(root):
            text = _read(path)
            if text is None:
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                print(f"skip (syntax): {path}", file=sys.stderr)
                continue
            n_files += 1
            tk = Tokenized(text, a.k_raw, a.k_abs)
            for name, l0, l1 in _units(tree, a.min_lines):
                sets = {m: set(tk.span(l0, l1, m)) for m in ("raw", "abs")}
                if len(sets["raw"]) < a.min_shingles:
                    continue
                uid = len(ours)
                ours.append((path.replace("\\", "/"), name, l0, l1, sets))
                for m in ("raw", "abs"):
                    for h in sets[m]:
                        index[m][h].append(uid)
    print(f"ours: {n_files} files, {len(ours)} functions of >= {a.min_lines} lines "
          f"({time.time() - t0:.0f}s)", flush=True)

    best = {m: {} for m in ("raw", "abs")}      # uid -> (score, corpus path, name, l0, l1, shared)
    pairs = {m: [] for m in ("raw", "abs")}
    seen = {m: {} for m in ("raw", "abs")}       # shingle -> first corpus path seen
    c_files = c_units = 0
    for root in a.corpus:
        for path in _py_files(root):
            text = _read(path)
            if text is None:
                continue
            c_files += 1
            if c_files % 500 == 0:
                print(f"  corpus files {c_files} ({time.time() - t0:.0f}s)", flush=True)
            tk = Tokenized(text, a.k_raw, a.k_abs)
            cpath = path.replace("\\", "/")
            hit_any = False
            for m in ("raw", "abs"):
                idx = index[m]
                for h in (tk.raw if m == "raw" else tk.abs):
                    if h in idx:
                        hit_any = True
                        seen[m].setdefault(h, cpath)
            if not hit_any:
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                tree = None
            units = list(_units(tree, 1)) if tree is not None else []
            units.append(("<module>", 1, max(tk.lines or [1])))
            for name, l0, l1 in units:
                c_units += 1
                for m in ("raw", "abs"):
                    idx = index[m]
                    cnt = Counter()
                    for h in set(tk.span(l0, l1, m)):
                        for uid in idx.get(h, ()):
                            cnt[uid] += 1
                    for uid, shared in cnt.items():
                        score = shared / len(ours[uid][4][m])
                        if name != "<module>" and score >= a.threshold:
                            pairs[m].append((uid, score, shared, cpath, name, l0, l1))
                        if score > best[m].get(uid, (0,))[0]:
                            best[m][uid] = (score, cpath, name, l0, l1, shared)

    def desc(uid):
        p, n, l0, l1, sets = ours[uid]
        return {"path": p, "function": n, "lines": [l0, l1],
                "shingles_raw": len(sets["raw"]), "shingles_abs": len(sets["abs"])}

    out = {"settings": vars(a), "ours_functions": len(ours), "ours_files": n_files,
           "corpus_files": c_files, "corpus_units_with_hits": c_units, "modes": {}}
    for m in ("raw", "abs"):
        union = []
        for uid, (p, n, l0, l1, sets) in enumerate(ours):
            found = [h for h in sets[m] if h in seen[m]]
            frac = len(found) / len(sets[m])
            if frac >= a.threshold:
                srcs = Counter(seen[m][h] for h in found).most_common(3)
                # first sighting per shingle, so this is a lower bound on one file's share
                union.append({**desc(uid), "share_in_corpus": round(frac, 3),
                              "top_file_share": round(srcs[0][1] / len(sets[m]), 3),
                              "top_corpus_files": srcs})
        ps = sorted(pairs[m], key=lambda r: -r[1])
        top = sorted(best[m].items(), key=lambda kv: -kv[1][0])[:40]
        out["modes"][m] = {
            "pairs_over_threshold": [{"ours": desc(uid), "score": round(s, 3), "shared": sh,
                                      "corpus": {"path": cp, "function": cn, "lines": [c0, c1]}}
                                     for uid, s, sh, cp, cn, c0, c1 in ps],
            "union_over_threshold": sorted(union, key=lambda r: -r["share_in_corpus"]),
            "top40_best_match": [{"ours": desc(uid), "score": round(v[0], 3), "shared": v[5],
                                  "corpus": {"path": v[1], "function": v[2], "lines": [v[3], v[4]]}}
                                 for uid, v in top],
        }
        print(f"[{m}] function pairs >= {a.threshold:.0%}: {len(ps)}; "
              f"functions >= {a.threshold:.0%} found across the corpus: {len(union)}")
    print(f"corpus: {c_files} files, {c_units} units with shared shingles; {time.time() - t0:.0f}s")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
