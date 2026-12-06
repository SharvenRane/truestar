"""Error budget study on a real causal LM: profile every Linear in bf16, fp8 and fp4, then allocate
per layer formats under several budgets and report cost proxy, measured error and greedy token
agreement with float64 on held out text.

    python scripts/errbudget_study.py MODEL_DIR out.json [--len 64] [--budgets 0.05,0.1,0.2,0.5]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import torch

from truestar import errbudget
from truestar.errbudget.profile import _run64


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--len", type=int, default=64)
    ap.add_argument("--budgets", default="0.05,0.1,0.2,0.5")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="eager").eval()
    text = "\n\n".join(open(p, encoding="utf-8", errors="ignore").read() for p in sorted(glob.glob("docs/*.md")))
    ids = tok(text, return_tensors="pt").input_ids[0]
    L = a.len
    seq = [ids[i * 3000:i * 3000 + L][None] for i in range(12)]
    cal, ho, te = [(s,) for s in seq[:2]], [(s,) for s in seq[2:8]], [(s,) for s in seq[8:]]
    units = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    t0 = time.perf_counter()
    prof = errbudget.profile(model, cal, formats=("bf16", "fp8", "fp4"), units=units)
    t_prof = time.perf_counter() - t0
    print(prof.text(top=15), flush=True)
    ref_ho = [_run64(model, b)[0].argmax(-1) for b in te]
    res = {"model": a.model, "units": len(units), "profile_seconds": t_prof, "profile": prof.to_dict(), "plans": {}}
    for f in ("bf16", "fp8", "fp4"):
        assign = {u: f for u in units}
        e = errbudget.measure(prof, assign, te)
        with errbudget.emulate(model, assign):
            agree = sum(int((_run64(model, b)[0].argmax(-1) == r).sum()) for b, r in zip(te, ref_ho))
        res["plans"][f"uniform_{f}"] = {"measured_holdout": e, "top1_agree": agree / (len(te) * L),
                                       "cost_proxy_speedup": errbudget.cost_of(prof, {u: "bf16" for u in units}) / errbudget.cost_of(prof, assign)}
        print(f"uniform {f}: held out error {e:.3e} top1 agree {agree / (len(te) * L):.4f}", flush=True)
    for b in [float(x) for x in a.budgets.split(",")]:
        try:
            plan = errbudget.allocate(prof, b, holdout=ho, test=te)
        except errbudget.BudgetError as e:
            res["plans"][f"budget_{b}"] = {"error": str(e)}
            print(e, flush=True)
            continue
        with errbudget.emulate(model, plan.assign):
            agree = sum(int((_run64(model, x)[0].argmax(-1) == r).sum()) for x, r in zip(te, ref_ho))
        d = plan.to_dict()
        d["top1_agree"] = agree / (len(te) * L)
        d["counts"] = plan.counts()
        res["plans"][f"budget_{b}"] = d
        print(f"budget {b}: {plan.counts()} speedup proxy {plan.speedup_proxy:.2f} measured {plan.measured:.3e} "
              f"validation {plan.measured_holdout:.3e} test {plan.measured_test:.3e} top1 agree {d['top1_agree']:.4f}", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
