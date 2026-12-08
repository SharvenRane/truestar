"""A/B of round once kernels with and without 16 bit input tables (kernel/halftable.py).

    PYTHONPATH=src python scripts/halftable_speed.py [--backend cpu|cuda] [--n 4194304] [--reps 15]

Each case is one elementwise kernel over a float16 (or bfloat16) tensor of n normal random values,
compiled with math="round_once", once without tables and once with half_tables="expressions".
Prints one JSON line per case: median milliseconds of each arm (interleaved runs) and the output
SHA256 of each arm, which must be equal. Numbers from a CPU box are labelled as such in the docs
("CPU dev box only, not a ranking number"); the ranking machine is the L40S.
"""

import argparse
import hashlib
import json
import math
import statistics
import time

import torch

from truestar import kernel as K
from truestar.kernel import ir


def cases(fmt):
    N = K.sym("N")
    i = K.axis("i", N)
    x = K.buffer("x", (N,), fmt)
    v = x[i]
    return {
        "erf": ir.erf(v),
        "sigmoid": K.sigmoid(v),
        "gelu": 0.5 * v * (1.0 + ir.erf(v * (1.0 / math.sqrt(2.0)))),
        "gelu_tanh": 0.5 * v * (1.0 + K.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v * v * v))),
        "silu": v * K.sigmoid(v),
    }, i


def sha(t):
    return hashlib.sha256(t.cpu().contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--n", type=int, default=1 << 22)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--fmt", default="float16")
    a = ap.parse_args()
    dev = "cuda" if a.backend in ("cuda", "rocm") else "cpu"
    g = torch.Generator().manual_seed(0)
    xs = torch.randn(a.n, generator=g).to(getattr(torch, a.fmt)).to(dev)
    exprs, i = cases(a.fmt)
    for name, e in exprs.items():
        k = K.kernel(f"htspeed_{name}", [K.output("y", (i,), e, a.fmt)])
        arms = {"inline": K.compile(k, a.backend, math="round_once", tune=False),
                "tables": K.compile(k, a.backend, math="round_once", tune=False, half_tables="expressions")}
        outs = {nm: fn(x=xs) for nm, fn in arms.items()}     # first calls: compile and verify
        times = {nm: [] for nm in arms}
        for _ in range(a.reps):
            for nm, fn in arms.items():
                if dev == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter()
                fn(x=xs)
                if dev == "cuda":
                    torch.cuda.synchronize()
                times[nm].append((time.perf_counter() - t) * 1e3)
        row = {"case": name, "fmt": a.fmt, "n": a.n, "backend": a.backend,
               **{f"{nm}_ms": round(statistics.median(v), 3) for nm, v in times.items()},
               **{f"{nm}_sha256": sha(o)[:16] for nm, o in outs.items()}}
        row["speedup"] = round(row["inline_ms"] / row["tables_ms"], 2)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
