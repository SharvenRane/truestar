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


def gemm_terms(kind, rows, k, g):
    """The terms of `rows` dot products of length k of a bfloat16 GEMM: a_i * b_i, each product of two
    bfloat16 values exact in float32 (8 + 8 significand bits). "gaussian": both operands N(0, 1);
    "relu x weights": activations max(N(0, 1), 0) times weights N(0, 1/k) (a trained layer's scale,
    half the terms exactly zero); "layer outputs": activations N(0, 1) plus a per row offset of 4
    times weights N(0, 1/k) (correlated rows, a nonzero mean)."""
    bf = torch.bfloat16
    if kind == "gaussian":
        a, b = torch.randn(rows, k, generator=g), torch.randn(k, generator=g)
    elif kind == "relu x weights":
        a = torch.randn(rows, k, generator=g).clamp_min(0)
        b = torch.randn(k, generator=g) / k ** 0.5
    elif kind == "layer outputs":
        a = torch.randn(rows, k, generator=g) + 4 * torch.randn(rows, 1, generator=g)
        b = torch.randn(k, generator=g) / k ** 0.5
    else:
        raise ValueError(kind)
    return a.to(bf).float() * b.to(bf).float()[None, :]


def long_k(args):
    """04-05: the fallback rate of the certified sum on the dot products of long k bfloat16 GEMMs
    (about 4 million terms per shape), bits checked against the definition."""
    g = torch.Generator().manual_seed(5)
    rows = []
    for k in (1024, 4096, 16384, 65536, 262144):
        n = max(16, (1 << 22) // k)
        for kind in ("gaussian", "relu x weights", "layer outputs"):
            x = gemm_terms(kind, n, k, g)
            got, cnt = C.certified_order_free_sum(x, 1, return_counts=True)
            same = bool(torch.equal(bits(got), bits(O.order_free_sum(x, 1))))
            row = {"k": k, "rows": n, "data": kind, "bits_equal_definition": same,
                   "fallback_rate": cnt.fallback_rate, "counts": cnt.as_dict(),
                   "ms": {"exact numba": timed(lambda: C.certified_order_free_sum(x, 1, _force_exact=True), args.reps),
                          "certified": timed(lambda: C.certified_order_free_sum(x, 1), args.reps)}}
            rows.append(row)
            print(json.dumps(row))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--sweep-rows", type=int, default=200_000)
    ap.add_argument("--long-k", action="store_true", help="only the 04-05 long k bfloat16 GEMM rows")
    args = ap.parse_args()
    if args.long_k:
        out = {"label": LABEL, "machine": platform.processor() or platform.machine(),
               "numba_threads": os.environ.get("NUMBA_NUM_THREADS"), "torch": torch.__version__,
               "date": time.strftime("%Y-%m-%d"), "long_k_bf16_gemm": long_k(args)}
        if args.out:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(out, f, indent=1)
        return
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
