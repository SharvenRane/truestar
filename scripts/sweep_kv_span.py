"""Leaves per program of a split KV decode (KV_CHUNK = leaf x span, same bits for every span) and of the
decode GEMV split along the half precision K chunks: GPU time per call of each choice, the default's
choice, and graphed SDPA, on the fair bench decode attention shapes.

    PYTHONPATH=src python scripts/sweep_kv_span.py [--batches 1,8] [--contexts 1024,...] [--json out.json]

GPU time: 50 calls recorded into one CUDA graph and replayed, so no host cost is counted (the gate row
counts it; this sweep only picks the launch choice). Every span's output is compared bitwise with the
default's. q [B, 16, 1, 128] and K, V [B, 4, N, 128], bfloat16, deterministic.
"""
import argparse
import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def graph_time(fn, reps=50, rounds=9):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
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
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--contexts", default="1024,2048,4096,8192,16384")
    ap.add_argument("--json")
    ap.add_argument("--parts", type=int, help="try another leaf rule: KV_SPLIT_PARTS (changes bits; measurement only)")
    ap.add_argument("--min-leaf", type=int, help="try another leaf rule: KV_SPLIT_MIN (changes bits; measurement only)")
    a = ap.parse_args()
    from truestar import kernel as K
    from truestar.kernel import triton_backend as tb
    if a.parts:
        tb.KV_SPLIT_PARTS = a.parts
    if a.min_leaf:
        tb.KV_SPLIT_MIN = a.min_leaf
    print(f"leaf rule: clamp(pow2(N / {tb.KV_SPLIT_PARTS}), {tb.KV_SPLIT_MIN}, {tb.KV_SPLIT_MAX})", flush=True)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
    from test_decode_split_rule import gqa_kernel
    rows = []
    print(f"gpu {torch.cuda.get_device_name()} sms {torch.cuda.get_device_properties(0).multi_processor_count}", flush=True)
    for B in map(int, a.batches.split(",")):
        for N in map(int, a.contexts.split(",")):
            g = torch.Generator(device="cuda").manual_seed(B * 7 + N)
            q = torch.randn(B, 4, 4, 1, 128, device="cuda", generator=g).to(torch.bfloat16)
            k = torch.randn(B, 4, 1, N, 128, device="cuda", generator=g).to(torch.bfloat16)
            v = torch.randn(B, 4, 1, N, 128, device="cuda", generator=g).to(torch.bfloat16)
            kern = gqa_kernel(B, 4, 4, 1, 128, "bfloat16")
            d = K.compile(kern, "cuda", tune=False, deterministic=True)
            od = d(q=q, k=k, v=v).clone()
            L, = d._fast.values()
            p = d.art.plan
            env = {p.j.size.name: N}
            leaf = tb.decode_kv_chunk(N)
            qs = q.reshape(B, 16, 1, 128)
            ks, vs = k.reshape(B, 4, N, 128), v.reshape(B, 4, N, 128)
            t_sdpa = graph_time(lambda: F.scaled_dot_product_attention(qs, ks, vs, enable_gqa=True))
            row = dict(B=B, N=N, leaf=leaf, default_chunk=L.config["KV_CHUNK"], sdpa_graph_us=t_sdpa, spans={})
            if leaf:
                nleaf = -(-N // leaf)
                span = 1
                while True:
                    c = dict(L.config, KV_CHUNK=leaf * span)
                    f = K.compile(kern, "cuda", tune=False, deterministic=True, _config=c)
                    o = f(q=q, k=k, v=v)
                    same = torch.equal(o, od)
                    t = graph_time(lambda: f(q=q, k=k, v=v))
                    row["spans"][span] = dict(us=t, same_bits=same)
                    if span >= nleaf:
                        break
                    span *= 2
            else:
                row["spans"][0] = dict(us=graph_time(lambda: d(q=q, k=k, v=v)), same_bits=True)
            best = min(row["spans"], key=lambda s: row["spans"][s]["us"])
            print(f"B{B} N{N} leaf {leaf} default chunk {row['default_chunk']} sdpa_graph {t_sdpa:.1f} us | " +
                  " ".join(f"x{s}:{r['us']:.1f}{'' if r['same_bits'] else '!BITS'}" for s, r in row["spans"].items()) +
                  f" | best x{best}", flush=True)
            rows.append(row)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
