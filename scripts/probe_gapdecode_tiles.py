"""Launch configs of the grouped query split KV decode (q [B, 4, 4, 1, 128], k, v [B, 4, 1, N, 128]):
time each config's GPU work from CUDA graph replays that cycle over enough KV copies (256 MiB) that
L2 holds none of them (each layer of a model reads its own cache), against cuDNN / flash SDPA
replayed the same way. Bits of every config are compared with the default one.

    PYTHONPATH=src python scripts/probe_gapdecode_tiles.py --cases 8x8192,1x16384
"""
import argparse
import itertools
import os
import statistics
import tempfile

import torch
import torch.nn.functional as F

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_tiles_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402


def gqa_kernel(B, N, dtype):
    g = Graph()
    q = g.input("q", (B, 4, 4, 1, 128), dtype)
    k = g.input("k", (B, 4, 1, N, 128), dtype)
    v = g.input("v", (B, 4, 1, N, 128), dtype)
    (_, kern), = g.fuse({"o": g.softmax((q @ k.T) * (128 ** -0.5)) @ v})
    return kern


def gtime(fn, kvs, rounds=15):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for kv in kvs[:2]:
            fn(*kv)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    reps = len(kvs) * max(1, 32 // len(kvs))
    with torch.cuda.graph(g):
        for r in range(reps):
            fn(*kvs[r % len(kvs)])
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
    ap.add_argument("--cases", default="8x8192,8x16384,1x16384,8x2048,1x4096")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    print("gpu", torch.cuda.get_device_name(), "sms", torch.cuda.get_device_properties(0).multi_processor_count)
    for case in a.cases.split(","):
        B, N = map(int, case.split("x"))
        g = torch.Generator(device="cuda").manual_seed(B + N)
        q = torch.randn(B, 4, 4, 1, 128, device="cuda", generator=g).to(dt)
        k = torch.randn(B, 4, 1, N, 128, device="cuda", generator=g).to(dt)
        v = torch.randn(B, 4, 1, N, 128, device="cuda", generator=g).to(dt)
        ncopy = max(1, (256 << 20) // (2 * k.nbytes))
        kvs = [(k, v)] + [(k.clone(), v.clone()) for _ in range(ncopy - 1)]
        mb = 2 * k.nbytes / 2 ** 20
        q4 = q.reshape(B, 16, 1, 128)
        base = {}
        for name, be in (("cudnn", SDPBackend.CUDNN_ATTENTION), ("flash", SDPBackend.FLASH_ATTENTION)):
            def f(kk, vv, be=be):
                with sdpa_kernel([be]):
                    return F.scaled_dot_product_attention(q4, kk.reshape(B, 4, N, 128), vv.reshape(B, 4, N, 128),
                                                          enable_gqa=True)
            try:
                base[name] = gtime(f, kvs)
            except RuntimeError as e:
                base[name] = float("nan")
        kern = gqa_kernel(B, N, a.dtype)
        p = tb.generate(ir.canonicalize(kern)[0], {})[1]
        dflt = K.compile(kern, "cuda", tune=False)
        o0 = dflt(q=q, k=k, v=v)
        c0 = dflt.launch_configs()[0][1]
        t0 = gtime(lambda kk, vv: dflt(q=q, k=kk, v=vv), kvs)
        best_b = min(base.values())
        print(f"\nB{B} N{N} ({mb:.0f} MiB, {len(kvs)} copies)  cudnn {base['cudnn']:.1f} us flash {base['flash']:.1f} us  "
              f"truestar default {t0:.1f} us ({mb * 2**20 / t0 / 1e3:.0f} GB/s, x{best_b / t0:.2f}) {c0}", flush=True)
        res = []
        chunks = [c for c in (0, 128, 256, 512, 1024, 2048, 4096) if c < N]
        for bn, warps, stages, ch in itertools.product((32, 64, 128), (2, 4, 8), (2, 3, 4), chunks):
            cfg = dict(BM=16, BN=bn, num_warps=warps, num_stages=stages, LPT=True, SPLIT=True, KV_CHUNK=ch)
            if tb.check_config(p, {}, cfg) is not None:
                continue
            try:
                fn = K.compile(kern, "cuda", tune=False, _config=cfg)
                o = fn(q=q, k=k, v=v)
                t = gtime(lambda kk, vv: fn(q=q, k=kk, v=vv), kvs)
            except Exception:
                continue
            res.append((t, bn, warps, stages, ch, torch.equal(o, o0)))
        res.sort()
        for t, bn, warps, stages, ch, same in res[:a.top]:
            print(f"  {t:8.1f} us {mb * 2**20 / t / 1e3:5.0f} GB/s x{best_b / t:.2f}  BN{bn} w{warps} s{stages} chunk{ch} "
                  f"same_bits={same}", flush=True)
        rule = tb.decode_kv_chunk(N)      # the chunk every mode uses at this context length
        dets = [r for r in res if r[4] == rule]
        if dets:
            t, bn, warps, stages, ch, same = dets[0]
            print(f"  best at the rule chunk {rule}: {t:.1f} us BN{bn} w{warps} s{stages} chunk{ch}")


if __name__ == "__main__":
    main()
