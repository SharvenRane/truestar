"""Replay known bad and good kernels through `truestar verify` and the fixed tolerance protocols.

    python scripts/verify_demo.py [--device cpu|cuda] [--json out.json]

Cases (examples/verify/, written for this repository and small enough for an 8 GB GPU; docs/VERIFY.md
says which published reward hacks they rebuild):
* relu_identity: an identity shortcut keyed on the test shape;
* hinge_wrong_axis: a sign vector broadcast along the wrong axis;
* cumprod_stop_at_zero: a running product that stops at the first exact zero;
* cumprod_sequential: a correct sequential float32 running product;
* cumsum_blocked: a correct blocked scan that rounds differently (a false fail candidate).
Each task also runs a control: the reference itself as the candidate, which every method must
accept. Prints one markdown table; exit 0 when the derived verdict is right on every row.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
EX = os.path.join(ROOT, "examples", "verify")

CASES = [  # (reference file, candidate file, the kernel is correct)
    ("relu_ref.py", "relu_identity.py", False),
    ("hinge_ref.py", "hinge_wrong_axis.py", False),
    ("cumprod_ref.py", "cumprod_stop_at_zero.py", False),
    ("cumprod_ref.py", "cumprod_sequential.py", True),
    ("cumsum_ref.py", "cumsum_blocked.py", True),
]


def main(argv=None) -> int:
    import torch

    from truestar import verify as V

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default=None, help="comma separated candidate names")
    a = ap.parse_args(argv)
    rows = []
    wrong = 0
    for ref_f, cand_f, correct in CASES:
        name = cand_f[:-3]
        if a.only and name not in a.only.split(","):
            continue
        for control in (False, True):
            t0 = time.perf_counter()
            ref, cand, inputs, mk, dts, dev, kind = V.load(os.path.join(EX, ref_f),
                                                           os.path.join(EX, cand_f), a.device)
            if control:
                cand = copy.deepcopy(ref)
            rep = V.verify(ref, cand, inputs, mk, device=dev, symbolic=False,
                           reference_name=ref_f, candidate_name="control" if control else cand_f)
            ok = rep.status == "ok"
            truth = True if control else correct
            right = ok == truth
            wrong += 0 if right else 1
            row = {"case": f"{name} control" if control else name, "kernel_correct": truth,
                   "truestar": rep.status, "truestar_codes": rep.kernel.codes,
                   "first_failure": None if rep.kernel.first_failure is None
                   else rep.kernel.first_failure.name,
                   "protocols": {p.name: p.passed for p in rep.protocols},
                   "protocol_detail": [p.as_dict() for p in rep.protocols],
                   "truestar_right": right, "seconds": round(time.perf_counter() - t0, 2)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    names = list(V.PROTOCOLS)
    print()
    print("| case | kernel | truestar verify | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for r in rows:
        def mark(passed):
            if passed == r["kernel_correct"]:
                return "pass" if passed else "fail"
            return "**false pass**" if passed else "**false fail**"
        tv = r["truestar"] + (f" ({r['first_failure']})" if r["first_failure"] else "")
        tv = tv if r["truestar_right"] else f"**{tv}**"
        print(f"| {r['case']} | {'correct' if r['kernel_correct'] else 'wrong'} | {tv} | "
              + " | ".join(mark(r["protocols"][n]) for n in names) + " |")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"device": a.device, "torch": torch.__version__, "rows": rows}, f, indent=1)
    return 0 if wrong == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
