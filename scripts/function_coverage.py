"""The 217 common torch functions of truestar.testing_functions: which import and match PyTorch float64.

    PYTHONPATH=src python scripts/function_coverage.py [--only cummax,histc] [--json out.json]

Prints "N of 217 pass" and one line per function that does not, with the stage (refused, mismatch,
shape) and the ATen ops or the message. tests/test_function_coverage.py holds the same list as a
test, with the functions refused on purpose and their reasons.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default="")
    o = ap.parse_args()
    warnings.filterwarnings("ignore")
    from truestar.testing_functions import FUNCTIONS, check

    names = [n for n in FUNCTIONS if not o.only or n in o.only.split(",")]
    out = {n: check(n) for n in names}
    if o.json:
        with open(o.json, "w") as f:
            json.dump(out, f, indent=1)
    print(f"{sum(v['stage'] == 'pass' for v in out.values())} of {len(out)} pass")
    for k, v in out.items():
        if v["stage"] != "pass":
            what = " ".join(v.get("ops") or []) or v.get("msg", "")[:140]
            print(f"  {k:24s} {v['stage']:9s} {what} {v.get('err', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
