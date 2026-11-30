"""Count false refusals and false passes in refuse_sweep.py JSON lines.

    python scripts/refuse_sweep_summary.py before.jsonl after.jsonl

A correct step (fault "none") that is refused is a false refusal; a faulted step that passes is a
false pass. One table row per file, then one line per case.
"""

import json
import sys


def main():
    for path in sys.argv[1:]:
        rows = [json.loads(line) for line in open(path) if line.strip()]
        clean = [r for r in rows if r["fault"] == "none"]
        faulty = [r for r in rows if r["fault"] != "none"]
        fr = [r for r in clean if r["verdict"] != "passed"]
        fp = [r for r in faulty if r["verdict"] == "passed"]
        ratios = [r["noise_ratio_max"] for r in clean if r.get("noise_ratio_max")]
        print(f"{path}: correct {len(clean)}, false refusals {len(fr)}; faulted {len(faulty)}, false passes "
              f"{len(fp)}" + (f"; compiled over float32 evaluation error, largest {max(ratios):.3g}" if ratios else ""))
        for r in rows:
            err = r.get("error")
            print(f"  batch {r['batch']:>3} seed {r['seed']} {r['opt']:<5} {r['fault']:<8} {r['verdict']:<8} "
                  f"{r.get('stage', ''):<10} {r.get('value', '')[:40]:<40} "
                  f"{'' if err is None else f'{err:.3g}'} max_error {r.get('max_error') or 0:.3g} "
                  f"ties {r.get('near_ties_adjudicated', '')} first {r.get('first_call_s')}s")


if __name__ == "__main__":
    main()
