"""Time tile candidates per row bucket for the weights of a decode step and write a table file
for TRUESTAR_BUCKET_TILES (docs/KERNEL_IR.md 6b, row buckets).

Every candidate keeps the frozen K walk (BK, KTAIL), and is kept only if its whole output is
bitwise equal to the default tile's and its row 0 is bitwise equal to the same row computed alone:
the float64 checked reference decides what may be timed, the clock only picks among equals.

    python D:/dev/truestar-research/tools/gpulock.py -- env PYTHONPATH=src python \
        scripts/sweep_bucket_tiles.py --shapes 512x512,128x512,1408x512,512x1408,8192x512 \
        --dtype float32 --buckets 32,64 --out tiles_l4.json

Shapes are weights N x K (the defaults are the `bench` preset of truestar serve). Timing: every
tile is warmed for --warm seconds right before its samples, a sample is G launches and one sync,
the median of --samples samples is reported, tiles are visited in a shuffled order each round.
A launch from Python costs tens of microseconds on the host for every tile alike, so differences
between tiles are real but ratios are compressed; the end to end check is scripts/bench_serve.py.
"""

import argparse
import itertools
import json
import os
import random
import statistics
import sys
import tempfile
import time

import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_sweep_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402


def linear(N, Kd, dtype):
    g = Graph()
    x = g.input("x", (K.sym("M"), 1, Kd), dtype)
    w = g.input("w", (N, Kd), dtype)
    (_, kern), = g.fuse({"y": x @ g.transpose(w, 0, 1)})
    return kern


def timed(fn, warm, samples, G):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warm:
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(samples):
        t = time.perf_counter()
        for _ in range(G):
            fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t) / G * 1e6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="512x512,128x512,1408x512,512x1408,8192x512")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--buckets", default="32,64")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--warm", type=float, default=0.3)
    ap.add_argument("--G", type=int, default=50)
    ap.add_argument("--out")
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    shapes = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    buckets = [int(b) for b in a.buckets.split(",")]
    print(f"GPU {torch.cuda.get_device_name(0)}, SMs {tb.device_limits()[0]}, dtype {a.dtype}", flush=True)
    score = {b: {} for b in buckets}      # bucket -> tile -> [time / best time per shape]
    cls = None
    for N, Kd in shapes:
        kern = linear(N, Kd, a.dtype)
        gen = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(64, 1, Kd, device="cuda", generator=gen).to(dt)
        w = (torch.randn(N, Kd, device="cuda", generator=gen) / Kd ** 0.5).to(dt)
        base = K.compile(kern, "cuda", deterministic=True, tune=False)
        alone = base(x=x[:1].contiguous(), w=w)
        p = base.art.plan
        cls = tb._contraction_class(p)
        for b in buckets:
            xs = x[:b].contiguous()
            env = {"s0": b}
            d = tb.default_config(p, env)
            ref = base(x=xs, w=w)
            assert torch.equal(ref[0], alone[0]), "the default tile is not batch invariant"
            fns, seen = {}, set()
            grid = itertools.product([m for m in (16, 32, 64) if m <= max(16, b)], (16, 32, 64, 128),
                                     (1, 2, 4), (2, 3))
            for bm, bn, warps, stages in grid:
                c = tb._fit_walk(p, dict(d, BM=bm, BN=bn, num_warps=warps, num_stages=stages, SPLIT_K=1))
                key = (c["BM"], c["BN"], c["num_warps"], c["num_stages"])
                if key in seen or tb.check_config(p, env, c) is not None:
                    continue
                seen.add(key)
                try:
                    f = K.compile(kern, "cuda", deterministic=True, _config=c)
                    out = f(x=xs, w=w)
                except Exception as e:  # noqa: BLE001 (a tile the device cannot run is skipped by name)
                    print(f"  {N}x{Kd} M {b} tile {key}: skipped ({str(e)[:80]})", flush=True)
                    continue
                if not torch.equal(out, ref):
                    print(f"  {N}x{Kd} M {b} tile {key}: NOT bitwise equal to the default, dropped", flush=True)
                    continue
                fns[key] = (lambda f=f: f(x=xs, w=w))
            dkey = (d["BM"], d["BN"], d["num_warps"], d["num_stages"])
            times = {k: [] for k in fns}
            for _ in range(a.rounds):
                order = list(fns)
                random.shuffle(order)
                for k in order:
                    times[k] += timed(fns[k], a.warm, a.samples, a.G)
            med = {k: statistics.median(v) for k, v in times.items()}
            best = min(med, key=med.get)
            print(f"{N}x{Kd} M {b}: default {dkey} {med.get(dkey, float('nan')):.1f} us; best {best} "
                  f"{med[best]:.1f} us; {len(med)} bitwise equal tiles", flush=True)
            for k, v in med.items():
                score[b].setdefault(k, []).append(v / med[best])
    table = {cls: {}}
    for b in buckets:
        full = {k: v for k, v in score[b].items() if len(v) == len(shapes)}
        if not full:
            continue
        win = min(full, key=lambda k: statistics.geometric_mean(full[k]))
        print(f"bucket {b}: one tile for all shapes {win}, geometric mean {statistics.geometric_mean(full[win]):.3f}x "
              f"of the per shape best", flush=True)
        table[cls][str(b)] = [win[0], win[1], win[1], win[2], win[3]]
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(table, f, indent=1)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
