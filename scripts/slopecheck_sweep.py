"""Run the slope test of every stated bound tier (truestar.slopecheck) and print a markdown table.

    PYTHONPATH=src python scripts/slopecheck_sweep.py [--long] [--seed 0] [--json out.json]

--long sweeps K = 16 .. 262144 (65536 for the derived tolerance), the default 16 .. 8192.
Exit code 1 when any tier fails (TS1962).
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from truestar import slopecheck as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = []
    print("| tier | family | implementation | K | worst ratio | top ratio slope | observed slope | bound slope | verdict |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t in S.TIERS.values():
        for f in t.families:
            for impl in t.implementations:
                ks = S.SLOW_KS if a.long else S.FAST_KS
                if t.name == "derived_tolerance" and a.long:
                    ks = tuple(k for k in ks if k <= 2 ** 16)
                t0 = time.perf_counter()
                r = S.slope_check(t.name, f, ks=ks, implementation=impl, seed=a.seed,
                                  trials=128 if t.name == "derived_tolerance" else 64)
                d = r.as_dict()
                d["seconds"] = time.perf_counter() - t0
                rows.append(d)
                print(f"| {t.name} | {f} | {impl} | {ks[0]} .. {ks[-1]} | {max(r.worst_ratio):.3g} | "
                      f"{r.ratio_slope:+.3f} | {r.observed_slope:+.3f} | {r.bound_slope:+.3f} | "
                      f"{'pass' if r.ok else 'TS1962'} |")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"rows": rows, "note": "CPU dev box only"}, fh, indent=1)
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
