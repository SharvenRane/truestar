"""Summarize the Sieve findings of a Kiln corpus per case and target (ROADMAP 06-06, 06-07 lint half).

    python scripts/amd_lint_summary.py --corpus <dir> [--out summary.json]

For every case and target it lists the multiply add family mnemonics in the code object (the fma forms,
and any v_mad/v_mac/v_fmac or mixed precision form), the IR operations the program asked for, and
whether each fma form has an fma, division or square root in the IR that explains it. Exit 0 when no
uninstructed multiply add exists in any code object, else 1. Reads only the corpus files.
"""
import argparse
import json
import os
import re
import sys

FMA_FAMILY = re.compile(r"^(v_|s_)(pk_)?(fma|mad|mac|fmac|fmamk|fmaak|madmk|madak|dot\d*)\w*_(f16|f32|f64|bf16|legacy)|^v_(fma|mad)_mix|^v_dot")
UNFUSED = re.compile(r"^v_(pk_)?(mad|mac)\w*_(f16|f32|bf16|legacy)|^v_(fma|mad)_mix|^v_dot")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    with open(os.path.join(a.corpus, "manifest.json")) as f:
        m = json.load(f)
    rows, bad = [], []
    for name in m["cases"]:
        with open(os.path.join(a.corpus, name, "case.json")) as f:
            c = json.load(f)
        for gfx, o in sorted(c["objects"].items()):
            fam = sorted(k for k in o.get("mnemonics", {}) if FMA_FAMILY.match(k))
            asks = sorted(o.get("ir_asks", c.get("ir_asks", [])))
            unfused = [k for k in fam if UNFUSED.match(k)]
            explained = bool(set(asks) & {"fma", "fdiv", "sqrt", "idiv"}) or not fam
            row = {"case": name, "target": gfx, "fma_family": fam, "ir_asks": asks,
                   "unfused": unfused, "explained": explained}
            rows.append(row)
            if unfused or not explained:
                bad.append(row)
    print(f"{len(rows)} code objects, {len(bad)} with an uninstructed multiply add; corpus "
          f"{m.get('digest', '')[:24]} commit {m.get('commit', '')[:12]}")
    for r in bad:
        print("  ", r)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"rows": rows, "bad": bad}, f, indent=1)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
