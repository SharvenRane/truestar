"""Fallback rate and CPU time of the certified order free sum (kernel/certsum.py) against the exact
paths it reproduces, plus a bit equality sweep. CPU dev box only, not a ranking number.

Run: NUMBA_NUM_THREADS=2 PYTHONPATH=src python scripts/bench_certsum.py [--out results/certsum/bench.json]
     [--sweep-rows N]

Arms per shape (float32 rows, median of `reps` calls after warm up, milliseconds):
* torch.sum: a plain float32 row sum (not order free; for scale only);
* exact numba: the exact integer path of the same kernel (`_force_exact=True`);
* kernel IR osum: `K.compile(order_free_sum kernel, "cpu")`, the numba backend's exact path;
* certified: the fast float64 pass, the bound, and the exact path for the rows it cannot decide;
* torch definition: `ordersum.order_free_sum` (integer tensor ops; a reference, not a fast path).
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
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import certsum as C, ordersum as O  # noqa: E402

LABEL = "CPU dev box only, not a ranking number"


def timed(fn, reps):
    fn()
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def bits(t):
    return t.contiguous().view(torch.int32)


def osum_kernel():
    M, N = K.sym("M"), K.sym("N")
    xb = K.buffer("x", (M, N), "float32")
    i, r = K.axis("i", M), K.axis("r", N)
    return K.compile(K.kernel("osum_rows_bench", [K.output("y", (i,), K.order_free_sum(r, xb[i, r]))]), "cpu")


def data(kind, shape, g):
    if kind == "gaussian":
        return torch.randn(*shape, generator=g)
    if kind == "wide exponents":
        return torch.randn(*shape, generator=g) * torch.exp2(torch.randint(-60, 60, shape, generator=g).float())
    if kind == "cancelling halves":
        a = torch.randn(shape[0], shape[1] // 2, generator=g) * 1e4
        return torch.cat([a, -a + torch.randn(a.shape, generator=g) * 1e-3], 1)
    if kind == "softmax terms":
        return torch.softmax(torch.randn(*shape, generator=g) * 3, 1)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--sweep-rows", type=int, default=200_000)
    args = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    ir = osum_kernel()
    rows = []
    for shape in [(4096, 1024), (1024, 4096), (64, 65536), (16384, 128)]:
        for kind in ("gaussian", "wide exponents", "cancelling halves", "softmax terms"):
            x = data(kind, shape, g)
            got, cnt = C.certified_order_free_sum(x, 1, return_counts=True)
            same = bool(torch.equal(bits(got), bits(O.order_free_sum(x, 1))))
            row = {"shape": list(shape), "data": kind, "bits_equal_definition": same,
                   "fallback_rate": cnt.fallback_rate, "counts": cnt.as_dict()}
            row["ms"] = {
                "exact numba": timed(lambda: C.certified_order_free_sum(x, 1, _force_exact=True), args.reps),
                "certified": timed(lambda: C.certified_order_free_sum(x, 1), args.reps),
            }
            if kind == "gaussian":
                row["ms"].update({
                    "torch.sum": timed(lambda: x.sum(1), args.reps),
                    "kernel IR osum": timed(lambda: ir(x=x), args.reps),
                    "torch definition": timed(lambda: O.order_free_sum(x, 1), max(3, args.reps // 5)),
                })
            rows.append(row)
            print(json.dumps(row))
    # bit equality sweep: the randomized and built to straddle generators of the tests, more rows
    from test_certsum import midpoint_rows, random_rows
    mism, total, fallback = 0, 0, 0
    for seed in range(64):
        n = [1, 2, 3, 7, 64, 1000, 4097, 333][seed % 8]
        x = random_rows(seed, max(64, args.sweep_rows // n), n)
        got, cnt = C.certified_order_free_sum(x, 1, return_counts=True)
        mism += int((bits(got) != bits(O.order_free_sum(x, 1))).sum())
        total += cnt.rows
        fallback += cnt.fallback
    for seed in range(8):
        x = midpoint_rows(100, 513, seed=100 + seed)
        got, cnt = C.certified_order_free_sum(x, 1, return_counts=True)
        mism += int((bits(got) != bits(O.order_free_sum(x, 1))).sum())
        total += cnt.rows
        fallback += cnt.fallback
    sweep = {"rows": total, "fallback_rows": fallback, "mismatches": mism}
    print(json.dumps(sweep))
    out = {"label": LABEL, "machine": platform.processor() or platform.machine(),
           "cpu_count": os.cpu_count(), "numba_threads": os.environ.get("NUMBA_NUM_THREADS"),
           "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
           "date": time.strftime("%Y-%m-%d"), "rows": rows, "sweep": sweep}
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
