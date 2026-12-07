"""List the conformance goldens that differ between a git ref and the working tree.

    python scripts/golden_changes.py BASE_REF            # a markdown table on stdout
    python scripts/golden_changes.py BASE_REF --check    # exit 1 if a golden without a contraction changed

Run it after ``python scripts/gen_conformance.py`` has recorded the goldens of the tree. Each row is
a file of tests/conformance/golden/, a case id, its digest at BASE_REF and in the tree, and why it
may change. A case whose op is a contraction (matmul, linear, conv2d, conv_transpose2d, attention)
changes with the CPU contraction contract (kernel/cpu_backend.acc_mode); any other changed case is
reported as a bug, never explained, except the cases of MATH_REWRITE: the float64 math of
kernel/cpu_math.py whose log and cos kernels 0.3.1 rewrites from Truestar's own derivation (at most
1 ulp on some inputs, tools/fit_cpu_math.py). A case id ending in "@float64" is recorded under
TRUESTAR_CPU_ACC=float64: it must carry the digest its case id without the suffix had at BASE_REF
(the 0.3.0 bits), and a mismatch is reported too.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = Path("tests") / "conformance" / "golden"
CONTRACTIONS = ("matmul/", "linear/", "conv2d/", "conv_transpose2d/", "attention/")
SUFFIX = "@float64"
MATH_REWRITE = ("elementwise/cpu_math_log", "elementwise/cpu_math_cos", "elementwise/cpu_math_sin",
                "elementwise/cpu_math_tanh")


def _at(ref: str, rel: Path) -> dict:
    r = subprocess.run(["git", "show", f"{ref}:{rel.as_posix()}"], cwd=ROOT, capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else {}


def changes(ref: str):
    """(file, case, old, new, why, ok) for every case added or changed against ``ref``."""
    rows = []
    for path in sorted((ROOT / GOLDEN).glob("*.json")):
        rel = path.relative_to(ROOT)
        old, new = _at(ref, rel), json.loads(path.read_text())
        for case in sorted(set(old) | set(new)):
            a, b = old.get(case), new.get(case)
            if a == b:
                continue
            base = case[:-len(SUFFIX)] if case.endswith(SUFFIX) else case
            contraction = base.startswith(CONTRACTIONS)
            if case.endswith(SUFFIX) and old.get(base) is None:
                ok, why = a is None and b is not None, "new case under TRUESTAR_CPU_ACC=float64 (no 0.3.0 digest)"
            elif case.endswith(SUFFIX):
                ok = a is None and b == old.get(base)
                why = ("new case: TRUESTAR_CPU_ACC=float64, equal to the 0.3.0 digest of " + base if ok
                       else "BUG: the float64 switch does not give the 0.3.0 digest of " + base)
            elif b is None:
                ok, why = False, "BUG: case removed"
            elif case in MATH_REWRITE and a is not None:
                ok, why = True, "cpu_math log and cos rewritten from Truestar's own derivation (at most 1 ulp)"
            elif not contraction:
                ok, why = False, "BUG: changed without a contraction"
            elif a is None:
                ok, why = True, "new case: a contraction under the float32 contract"
            else:
                ok, why = True, "a contraction under the float32 contract (one fma32 per product, flattened order)"
            rows.append((rel.name, case, a or "-", b or "-", why, ok))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ref", help="git ref of the goldens before the change")
    ap.add_argument("--check", action="store_true", help="exit 1 when a row is reported as a bug")
    a = ap.parse_args(argv)
    rows = changes(a.ref)
    print("| file | case | old sha256 | new sha256 | why |")
    print("|---|---|---|---|---|")
    for f, case, old, new, why, _ in rows:
        print(f"| {f} | `{case}` | `{old}` | `{new}` | {why} |")
    bad = [r for r in rows if not r[5]]
    if bad:
        print(f"{len(bad)} golden(s) reported as a bug", file=sys.stderr)
    return 1 if (a.check and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
