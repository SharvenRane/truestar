"""Decode shaped linear layers (M = 1 or 8 rows, the fair bench block's weights): Truestar's
default contraction config against a sweep of tiles and split K, and cuBLAS (F.linear), on one GPU.

    PYTHONPATH=src python scripts/probe_gapdecode_gemv.py [--quick]

Times are CUDA graph replays of calls cycling over enough weight copies (256 MiB in all) that L2
holds none of them, as in a decode step whose weights exceed L2; median of 15 rounds, in
microseconds.
Every config's output is compared bitwise with the default config's (contractions without split
K should give the same bits for every tile) and with float64.
"""
import argparse
import itertools
import os
import statistics
import tempfile

import torch
import torch.nn.functional as F

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_gemv_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

SHAPES = [(2048, 2048), (512, 2048), (5632, 2048), (2048, 5632)]   # (N, K): wq/wo, wk/wv, w1/w3, w2


def kern(M, N, Kd, dtype):
    g = Graph()
    x = g.input("x", (M, Kd), dtype)
    w = g.input("w", (N, Kd), dtype)
    (_, k), = g.fuse({"o": x @ w.T})
    return k


def gtime(fn, ws, rounds=15):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for w in ws[:3]:
            fn(w)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    reps = len(ws) * max(1, 48 // len(ws))
    with torch.cuda.graph(g):
        for r in range(reps):
            fn(ws[r % len(ws)])
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3 / reps)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ms", default="1,8")
    a = ap.parse_args()
    dt = "bfloat16"
    tdt = torch.bfloat16
    print("gpu", torch.cuda.get_device_name(), "sms", torch.cuda.get_device_properties(0).multi_processor_count)
    for M in map(int, a.ms.split(",")):
        for N, Kd in SHAPES:
            g = torch.Generator(device="cuda").manual_seed(N + Kd + M)
            x = torch.randn(M, Kd, device="cuda", generator=g).to(tdt)
            w = (torch.randn(N, Kd, device="cuda", generator=g) / Kd ** 0.5).to(tdt)
            ws = [w] + [w.clone() for _ in range(max(1, (256 << 20) // w.nbytes) - 1)]
            ref = x.double() @ w.double().T
            mb = (N * Kd * 2) / 2 ** 20
            k = kern(M, N, Kd, dt)
            dflt = K.compile(k, "cuda", tune=False)
            o0 = dflt(x=x, w=w)
            c0 = dflt.launch_configs()[0][1]
            t0 = gtime(lambda w: dflt(x=x, w=w), ws)
            tc = gtime(lambda w: F.linear(x, w), ws)
            print(f"\nM{M} N{N} K{Kd} ({mb:.0f} MiB)  cuBLAS {tc:.1f} us ({mb * 2**20 / tc / 1e3:.0f} GB/s)  "
                  f"default {t0:.1f} us ({mb * 2**20 / t0 / 1e3:.0f} GB/s) {c0}", flush=True)
            res = []
            bns = (16, 32, 64) if not a.quick else (16, 32)
            bks = (64, 128, 256, 512) if not a.quick else (128, 256)
            for bn, bk, warps, stages, split in itertools.product(bns, bks, (2, 4), (3, 4), (1, 2, 4)):
                cfg = dict(c0, BM=16, BN=bn, BK=bk, num_warps=warps, num_stages=stages, SPLIT_K=split, KTAIL=True)
                p = tb.generate(ir.canonicalize(k)[0], {})[1]
                if tb.check_config(p, {}, cfg) is not None:
                    continue
                try:
                    fn = K.compile(k, "cuda", tune=False, _config=cfg)
                    o = fn(x=x, w=w)
                    t = gtime(lambda w: fn(x=x, w=w), ws)
                except Exception as e:      # a config Triton cannot build (shared memory) is skipped
                    continue
                err = ((o.double() - ref).abs().max() / ref.abs().max()).item()
                res.append((t, bn, bk, warps, stages, split, torch.equal(o, o0), err))
            res.sort()
            for t, bn, bk, warps, stages, split, same, err in res[:8]:
                print(f"  {t:7.1f} us {mb * 2**20 / t / 1e3:5.0f} GB/s  BN{bn} BK{bk} w{warps} s{stages} split{split} "
                      f"same_bits={same} err {err:.1e}", flush=True)


if __name__ == "__main__":
    main()
