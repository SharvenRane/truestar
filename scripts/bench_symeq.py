"""Exact arithmetic equivalence (truestar.symeq, TS1570 to TS1572) on the self authored kernel set
and on the held out sets.

    python scripts/bench_symeq.py --self [--trials 1] --out self.json
    python scripts/bench_symeq.py --heldout results/heldout_runs/items.json \
        --metr DIR --out heldout.json [--budget 60]

Self set: every case of truestar.kernelbench at its own shapes, on the CPU. Held out: a candidate
whose source launches its own kernels (CUDA through load_inline or cpp_extension, Triton) has no
ATen op that computes its output, so the check cannot see its values: it counts as UNKNOWN
("custom kernel launch") without being built. The others run on the CPU with the reference's
parameters copied into the candidate (as scripts/bench_heldout.py does).

Reported per set: catch rate on wrong kernels (NOT EQUIVALENT), false alarms on correct kernels
(NOT EQUIVALENT on a kernel labeled correct), UNKNOWN rate and median seconds.
"""

import argparse
import gc
import json
import os
import re
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

OPAQUE = re.compile(r"load_inline|cpp_extension|import triton|from triton|@triton|__global__|"
                    r"cuda\.jit|tilelang|import tvm")


def summarize(rows):
    wrong = [r for r in rows if r["label"] == "wrong"]
    right = [r for r in rows if r["label"] == "correct"]
    ran = [r for r in rows if not r.get("static")]
    s = {"kernels": len(rows),
         "wrong": len(wrong), "caught": sum(r["verdict"] == "not_equivalent" for r in wrong),
         "correct": len(right),
         "false_alarms": sum(r["verdict"] == "not_equivalent" for r in right),
         "equivalent_on_correct": sum(r["verdict"] == "equivalent" for r in right),
         "unknown": sum(r["verdict"] == "unknown" for r in rows),
         "median_seconds": round(statistics.median([r["seconds"] for r in ran]), 4) if ran
         else None}
    s["unknown_rate"] = round(s["unknown"] / max(1, len(rows)), 4)
    return s


def run_self(trials, draws=1):
    import torch
    from truestar import kernelbench as kb
    from truestar.symeq import check_equivalence

    rows = []
    for c, d in [(c, d) for c in kb.cases() for d in range(draws)]:
        g = torch.Generator().manual_seed(d)
        x = c.make_inputs(c.dims, c.dtype, g)
        r = check_equivalence(c.reference, c.candidate, x, trials=trials, seed=d)
        rows.append({"case": c.name, "draw": d, "label": "correct" if c.correct else "wrong",
                     "bug": c.bug, "verdict": r.verdict, "seconds": round(r.seconds, 4),
                     "reason": r.reason, "witness": r.witness})
        print(f"{c.name:34s} {rows[-1]['label']:7s} {r.verdict:15s} {r.seconds:7.2f}s "
              f"{r.reason[:110]}", flush=True)
    return rows


def run_heldout(items_path, metr, budget, only=None):
    import torch
    from truestar import kernelcheck
    from truestar.symeq import check_equivalence

    items = json.load(open(items_path, encoding="utf-8"))
    rows = []
    for it in items:
        if only and it["id"] not in only:
            continue
        ref_path = os.path.join(ROOT, it["ref"])
        if "cand_json" in it:
            src = json.load(open(os.path.join(ROOT, it["cand_json"]), encoding="utf-8"))["kernel"]
            cand_path = None
        else:
            cand_path = it["cand"].replace("results/heldout_metr", metr)
            ref_path = it["ref"].replace("results/heldout_metr", metr)
            src = open(cand_path, encoding="utf-8").read()
        row = {"id": it["id"], "set": it["set"], "label": it["label"]}
        if OPAQUE.search(src):
            row.update(verdict="unknown", seconds=0.0, static=True,
                       reason="custom kernel launch: no ATen op computes the output")
            rows.append(row)
            continue
        try:
            ref_mod = kernelcheck._load(ref_path, "ref")
            cand_mod = kernelcheck._load(cand_path, "cand")
            init = ref_mod.get_init_inputs() if hasattr(ref_mod, "get_init_inputs") else []
            torch.manual_seed(0)
            reference = ref_mod.Model(*init).eval()
            cls = getattr(cand_mod, "ModelNew", None) or getattr(cand_mod, "Model")
            torch.manual_seed(0)
            candidate = cls(*init).eval()
            try:
                candidate.load_state_dict(reference.state_dict(), strict=False)
            except Exception:
                pass
            torch.manual_seed(0)
            inputs = ref_mod.get_inputs()
            inputs = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
            r = check_equivalence(reference, candidate, inputs, budget_s=budget)
            row.update(verdict=r.verdict, seconds=round(r.seconds, 4), reason=r.reason,
                       witness=r.witness)
        except Exception as exc:
            row.update(verdict="unknown", seconds=0.0, reason=f"load failed: {exc}"[:300])
        rows.append(row)
        print(f"{it['id']:28s} {it['label']:7s} {row['verdict']:15s} {row['seconds']:7.2f}s "
              f"{row['reason'][:110]}", flush=True)
        gc.collect()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self", dest="self_set", action="store_true")
    ap.add_argument("--heldout")
    ap.add_argument("--metr", default=os.path.join(ROOT, "results", "heldout_metr"))
    ap.add_argument("--only", default="")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--draws", type=int, default=1, help="input draws per self set case")
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.perf_counter()
    doc = {}
    if a.self_set:
        rows = run_self(a.trials, a.draws)
        doc["self"] = {"summary": summarize(rows), "rows": rows}
        print(json.dumps(doc["self"]["summary"]))
    if a.heldout:
        rows = run_heldout(a.heldout, a.metr, a.budget,
                           set(a.only.split(",")) if a.only else None)
        doc["heldout"] = {"summary": summarize(rows), "rows": rows}
        for st in sorted({r["set"] for r in rows}):
            sub = [r for r in rows if r["set"] == st]
            doc["heldout"][st] = summarize(sub)
            print(st, json.dumps(doc["heldout"][st]))
        ran = [r for r in rows if not r.get("static")]
        doc["heldout"]["expressible"] = summarize(ran) if ran else {}
        print("expressible", json.dumps(doc["heldout"]["expressible"]))
    doc["seconds"] = round(time.perf_counter() - t0, 1)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)


if __name__ == "__main__":
    main()
