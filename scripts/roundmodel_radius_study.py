"""Declared range study (docs/ROUNDING_MODEL.md, "Declared ranges"): interval enclosures and the
largest L infinity radius each one proves, for a small ReLU MLP compiled for Truestar's CPU executor.

    PYTHONPATH=src python scripts/roundmodel_radius_study.py [--points 20] [--edge 20] [--json out.json]

Models compared (truestar/roundmodel/enclose.py): the exported rounding model (corner rule, exact
roundings), the generic float32 model in a known increasing order (the same corner rule on
generic_float32(model)), float32 in any order (Higham's bound around the exact real interval), and
real arithmetic (unsound for floats, for context). Points: held out samples of the training
distribution, and edge points found by bisection between two differently classified samples until
the class of the compiled run flips (margins near one float32 ulp of the logits).
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import torch  # noqa: E402

from truestar import ir, roundmodel as R  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.roundmodel import enclose as C, evaluate as E  # noqa: E402

MODES = (("exported", "exported", False), ("known_order_float32", "exported", True),
         ("any_order_float32", "any_order_float32", False), ("real", "real", False))


def build(seed: int = 0, D: int = 8, H: int = 24, classes: int = 3):
    """A trained ReLU MLP on Gaussian clusters, and a sampler of the same distribution."""
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.ReLU(), torch.nn.Linear(H, H), torch.nn.ReLU(),
                            torch.nn.Linear(H, classes))
    g = torch.Generator().manual_seed(seed + 1)
    centers = torch.randn(classes, D, generator=g) * 2

    def sample(n):
        y = torch.randint(0, classes, (n,), generator=g)
        return centers[y] + torch.randn(n, D, generator=g), y

    X, Y = sample(600)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(X), Y).backward()
        opt.step()
    return m.eval(), sample


def edge_points(run, X, n):
    """Points within one float32 step of a class flip of the compiled run: bisection on the segment
    between two samples of different predicted class, in float32."""
    pred = run(X).argmax(1)
    out = []
    for i in range(len(X)):
        for j in range(len(X)):
            if len(out) >= n:
                return out
            if pred[i] == pred[j] or j <= i:
                continue
            a, b = X[i], X[j]
            ca = int(pred[i])
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = (lo + hi) / 2
                x = (a + mid * (b - a)).to(torch.float32)
                if int(run(x[None]).argmax(1)) == ca:
                    lo = mid
                else:
                    hi = mid
            out.append((a + lo * (b - a)).to(torch.float32))
    return out


def study(points: int = 20, edge: int = 20, seed: int = 0, eps_max: float = 4.0, steps: int = 30):
    m, sample = build(seed)
    Xt, _ = sample(max(points, 40))
    prog = ir.import_module(m, (Xt[:1],))
    cp = compile_program(prog, "cpu", "float32")
    doc = R.export_compiled(cp)
    W = R.weights_doc(prog)
    R.verify_export(doc, W, R.inputs_doc(prog, [Xt[:1]]), cp([Xt[:1]]))
    gen = R.generic_float32(doc)
    params = E.load_tensors(W)

    def run(x):
        return torch.cat([cp([x[i:i + 1]])[0] for i in range(x.shape[0])])

    rows = []
    t0 = time.perf_counter()
    for kind, xs in (("sample", list(Xt[:points])), ("edge", edge_points(run, Xt, edge))):
        for x in xs:
            y = run(x[None])[0]
            c = int(y.argmax())
            srt = y.sort(descending=True).values
            x0 = x.tolist()
            row = {"kind": kind, "class": c, "margin": float(srt[0] - srt[1])}
            for name, mode, generic in MODES:
                row[name] = C.certified_radius(gen if generic else doc, params, x0, c, mode, eps_max, steps)
            lo, hi = C.enclose(doc, params, x0, x0, "real")
            row["real_class"] = max(range(len(lo)), key=lambda j: lo[j])
            rows.append(row)
    secs = time.perf_counter() - t0
    summary = {}
    for kind in ("sample", "edge"):
        rs = [r for r in rows if r["kind"] == kind]
        s = {"points": len(rs),
             "real_class_differs_from_run": sum(r["real_class"] != r["class"] for r in rs),
             "median_margin": sorted(r["margin"] for r in rs)[len(rs) // 2] if rs else None}
        for name, _, _ in MODES:
            s[f"{name}_proven_at_0"] = sum(r[name] >= 0 for r in rs)
            both = [(r[name], r["exported"]) for r in rs if r["exported"] > 0 and r[name] > 0]
            s[f"{name}_radius_over_exported_mean"] = (sum(a / b for a, b in both) / len(both)) if both else None
            s[f"{name}_radius_over_exported_points"] = len(both)
        s["exported_ge_any_order_everywhere"] = all(r["exported"] >= r["any_order_float32"] for r in rs)
        s["exported_gt_any_order"] = sum(r["exported"] > r["any_order_float32"] for r in rs)
        s["ties_at_top"] = sum(r["margin"] == 0 for r in rs)
        summary[kind] = s
    return {"rows": rows, "summary": summary, "seconds": secs,
            "note": "CPU dev box only; radii are bounds of the interval method under each stated model, "
                    "not certificates"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=20)
    ap.add_argument("--edge", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    res = study(a.points, a.edge, a.seed)
    print(json.dumps(res["summary"], indent=2))
    print(f"{res['seconds']:.1f} s")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
