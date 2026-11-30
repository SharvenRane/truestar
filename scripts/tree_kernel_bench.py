"""One nn.Linear forward and backward through the canonical tree (parallel/tree.py, exact leaf) on CUDA:
the fused whole tree kernel against the chunk kernel with torch upper levels, the torch leaf, and
F.linear (the unordered baseline, cuBLAS).

    python tools/gpulock.py -- python scripts/tree_kernel_bench.py --out results/tree_kernel/fused.json

Arms: plain (F.linear forward and torch.autograd.grad), fused (TRUESTAR_TREE_KERNEL=1, the default),
chunk (=chunk: the 2026-11-25 chunk kernel, upper levels in torch ops), torch (=0, only on shapes
with M * K * N <= 2^28, it is 30x to 200x slower). Every fused tile in --tiles is its own arm.
Before timing, every arm's output and three gradients are compared bit for bit with the torch leaf
(chunk on the large shapes, which test_tree_kernel.py ties to the torch leaf) and with each other;
a mismatch stops the script. Rounds interleave the arms in a random order per round, each round
times one call of each arm, and the table gives the median over --rounds rounds (>= 20) with the
10th and 90th percentiles. Timing runs inside truestar_bench_lock.timed_region.

Shapes: the two of docs/history/PARALLEL_LOG.md (256 x 512 x 512, 1024 cubed) plus held out ones that no tile
choice looked at (GPT 124M MLP and attention widths, an odd group count, a tall batch).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import truestar_bench_lock as BL  # noqa: E402

from truestar.parallel import tree_kernel  # noqa: E402
from truestar.parallel.tree import TreeSpec, canon_tile, group_count, tree_linear  # noqa: E402

SHAPES = [(256, 512, 512), (1024, 1024, 1024)]
HELD_OUT = [(512, 768, 3072), (512, 3072, 768), (2048, 768, 768), (384, 1536, 1536)]


def make(m, k, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, k, generator=g).cuda().requires_grad_(True)
    w = torch.randn(n, k, generator=g).div(k ** 0.5).cuda().requires_grad_(True)
    b = torch.zeros(n, device="cuda", requires_grad=True)
    gy = torch.randn(m, n, generator=g).cuda()
    return x, w, b, gy


def arm_fn(kind, tile, x, w, b, gy, spec):
    def run():
        if kind == "plain":
            y = F.linear(x, w, b)
        else:
            os.environ["TRUESTAR_TREE_KERNEL"] = {"fused": "1", "chunk": "chunk", "torch": "0"}[kind]
            if tile is not None:
                tree_kernel.FUSED_TILE = tile
            y = tree_linear(x, w, b, spec)
        return (y.detach(),) + tuple(torch.autograd.grad(y, (x, w, b), gy))
    return run


def bits(t):
    return t.contiguous().view(torch.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--tiles", default="32,32,4;64,32,4;64,64,8")
    ap.add_argument("--shapes", default="all", help="all, base or held")
    ap.add_argument("--out", default="results/tree_kernel/fused.json")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    tiles = [tuple(int(v) for v in t.split(",")) for t in a.tiles.split(";") if t]
    shapes = {"all": SHAPES + HELD_OUT, "base": SHAPES, "held": HELD_OUT}[a.shapes]
    rows = []
    for (m, k, n) in shapes:
        x, w, b, gy = make(m, k, n)
        spec = TreeSpec("full", 1, group_count(k, 8), group_count(n, 8), 8, leaf="exact", tk=canon_tile(k, 8),
                        tn=canon_tile(n, 8))
        arms = {"plain": arm_fn("plain", None, x, w, b, gy, spec),
                "chunk": arm_fn("chunk", None, x, w, b, gy, spec)}
        if m * k * n <= 1 << 28:
            arms["torch"] = arm_fn("torch", None, x, w, b, gy, spec)
        for t in tiles:
            arms["fused_%d_%d_%d" % t] = arm_fn("fused", t, x, w, b, gy, spec)
        with BL.cpu_phase(f"build and bit check {m}x{k}x{n}"):
            ref_name = "torch" if "torch" in arms else "chunk"
            ref = arms[ref_name]()
            for name, fn in arms.items():
                if name == "plain":
                    continue
                got = fn()
                for i, (g, r) in enumerate(zip(got, ref)):
                    if not torch.equal(bits(g), bits(r)):
                        raise SystemExit(f"BIT MISMATCH {m}x{k}x{n} {name} vs {ref_name}, output {i}")
        times = {name: [] for name in arms}
        names = list(arms)
        with BL.timed_region(f"tree linear {m}x{k}x{n}", warm=arms["plain"]):
            for fn in arms.values():
                fn()
            torch.cuda.synchronize()
            rng = random.Random(m * 7 + k * 3 + n)
            for _ in range(a.rounds):
                rng.shuffle(names)
                for name in names:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    arms[name]()
                    torch.cuda.synchronize()
                    times[name].append(1e3 * (time.perf_counter() - t0))
        row = {"M": m, "K": k, "N": n, "held_out": (m, k, n) in HELD_OUT, "ref": ref_name}
        for name, ts in times.items():
            q = statistics.quantiles(ts, n=10)
            row[name] = {"ms": statistics.median(ts), "p10": q[0], "p90": q[-1], "n": len(ts)}
        base = row["plain"]["ms"]
        for name in times:
            row[name]["x_plain"] = row[name]["ms"] / base
        print(json.dumps(row), flush=True)
        rows.append(row)
    os.environ.pop("TRUESTAR_TREE_KERNEL", None)
    dev = torch.cuda.get_device_name()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"device": dev, "torch": torch.__version__, "rounds": a.rounds, "lock": BL.summary(),
                   "rows": rows}, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
