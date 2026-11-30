"""Where a grouped query decode attention spends its time: plan, launch configs, host and GPU time.

    PYTHONPATH=src python scripts/probe_gapdecode.py --b 1 --n 8192 --dtype bfloat16

KV_CHUNK=<keys> forces the split KV chunk instead of decode_kv_chunk(N) (exploration only: a forced
chunk changes the bits, and a request's bits then depend on the override).
"""
import argparse
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecodeAttn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=1)
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--det", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("TRUESTAR_VERIFY_DEVICE", "cpu")
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.kernel import triton_backend as tb
    if os.environ.get("KV_CHUNK"):     # exploration only: force the split KV chunk (0 = no split)
        ch = int(os.environ["KV_CHUNK"])
        tb.decode_kv_chunk = lambda nj, ch=ch: ch if 0 < ch < nj else 0
    dt = getattr(torch, a.dtype)
    g = torch.Generator().manual_seed(0)
    B, N = a.b, a.n
    ex = (torch.randn(B, 16, 1, 128, generator=g), torch.randn(B, 4, N, 128, generator=g),
          torch.randn(B, 4, N, 128, generator=g))
    prog = ir.import_module(DecodeAttn(), ex, name="kvattn")
    cp = compile_program(prog, "cuda", a.dtype, deterministic=a.det or None)
    xs = [t.to("cuda", dt) for t in ex]
    t0 = time.perf_counter()
    out = cp(xs)[0]
    torch.cuda.synchronize()
    print("first call s", round(time.perf_counter() - t0, 2))
    print(cp.report)
    for e in cp.report.entries if hasattr(cp.report, "entries") else []:
        print({k: e.get(k) for k in ("kind", "name", "config", "plan", "launches") if k in e})
    ref = F.scaled_dot_product_attention(*[t.double() for t in ex], enable_gqa=True)
    print("max err", (out.double().cpu() - ref).abs().max().item())

    def timeit(fn, G=200):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            for _ in range(G):
                fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3 / G)
        ts.sort()
        return ts[len(ts) // 2]
    gp = cp.graphed()
    from torch.nn.attention import sdpa_kernel, SDPBackend
    def sd():
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(*xs, enable_gqa=True)
    print("truestar ungraphed ms", round(timeit(lambda: cp(xs)), 4))
    print("truestar graphed ms", round(timeit(lambda: gp(xs)), 4))
    print("sdpa cudnn ms", round(timeit(sd), 4))
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as pr:
        for _ in range(20):
            cp(xs)
        torch.cuda.synchronize()
    print(pr.key_averages().table(sort_by="cuda_time_total", row_limit=12))


if __name__ == "__main__":
    main()
