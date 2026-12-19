"""CPU timing of the binned order free sum against the anchored two pass one (docs/ORDER_FREE_SUM.md,
binned variant). CPU dev box only, not a ranking number: the ranking machine is the L40S, and this
measures the numba kernels of a shared development box.

Run: PYTHONPATH=src python scripts/bench_binned_sum.py [--threads 4] [--out results/order_free_sum/binned_cpu.json]
GPU (the Triton kernels, a dev record, roadmap 04-07): add --device cuda.

For a softmax (row sums of exp, the denominator), a weight gradient column sum (db[j] = sum_i g[i, j])
and a plain row sum, each compiled for 'cpu' three ways: plain float32 sums, order_free=True (the
anchored osum: an anchor pass, then the int64 pass, so the body is evaluated twice) and
order_free="binned" (bsum: one pass). Median of the timed calls, in ms, after a warm up; the first
call (compile and float64 verification) is not timed. Also: whether the binned result has the same
bits for the rows in another order (the column sum) and how many rows the two variants differ in.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ordersum as O  # noqa: E402


def kernels():
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N), "float32")
    i, j = K.axis("i", M), K.axis("j", N)
    sm = K.kernel("sm", [K.output("y", (i, j), K.softmax_weight(x[i, j], over=j))])
    cs = K.kernel("colsum", [K.output("y", (j,), K.reduce_sum(i, x[i, j]))])
    rs = K.kernel("rowsum", [K.output("y", (i,), K.reduce_sum(j, x[i, j]))])
    return {"softmax": sm, "wgrad column sum": cs, "row sum": rs}


def timed(fn, reps, sync=lambda: None):
    for _ in range(3):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"),
                    help="cuda: the Triton kernels on the GPU, timed with a device sync (a dev record)")
    ap.add_argument("--shapes", default="4096x1024,1024x4096,64x65536")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = a.device
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    if dev == "cpu":
        try:
            import numba
            numba.set_num_threads(a.threads)
        except ImportError:
            sys.exit("needs numba")
    shapes = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    rows = []
    for name, k in kernels().items():
        for shape in shapes:
            g = torch.Generator().manual_seed(0)
            x = (torch.randn(shape, generator=g) * 4).to(dev)
            fns = {"plain": K.compile(k, dev), "anchored": K.compile(k, dev, order_free=True),
                   "binned": K.compile(k, dev, order_free="binned")}
            ms = {v: timed(lambda f=f: f(x=x), a.reps, sync) for v, f in fns.items()}
            yb, ya = fns["binned"](x=x), fns["anchored"](x=x)
            row = {"kernel": name, "shape": list(shape), "ms": {v: round(t, 3) for v, t in ms.items()},
                   "binned_over_anchored": round(ms["binned"] / ms["anchored"], 3),
                   "binned_over_plain": round(ms["binned"] / ms["plain"], 3),
                   "elements_differing_binned_vs_anchored": int((yb.view(torch.int32) != ya.view(torch.int32)).sum())}
            if name == "wgrad column sum":
                perm = torch.randperm(shape[0], generator=g).to(dev)
                row["binned_same_bits_rows_permuted"] = bool(torch.equal(
                    fns["binned"](x=x[perm].contiguous()).view(torch.int32), yb.view(torch.int32)))
                row["binned_equals_definition"] = bool(torch.equal(
                    yb.cpu().view(torch.int32), O.binned_sum(x.cpu(), 0).view(torch.int32)))
            rows.append(row)
            print(f"{name:18s} {str(shape):14s} plain {ms['plain']:8.3f}  anchored {ms['anchored']:8.3f}  "
                  f"binned {ms['binned']:8.3f} ms  binned/anchored {row['binned_over_anchored']:.2f}x")
    machine = torch.cuda.get_device_name(0) if dev == "cuda" else (platform.processor() or platform.machine())
    label = "dev record, not a ranking number" if dev == "cuda" else "CPU dev box only, not a ranking number"
    out = {"label": label, "device": dev, "threads": a.threads, "reps": a.reps,
           "machine": machine, "torch": torch.__version__, "rows": rows}
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
