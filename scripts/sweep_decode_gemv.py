"""Half precision decode GEMV: GPU time of the fair bench block's weights at 1 and 8 rows for one K chain
(HALF_K_CHUNK 0, the code before codegen 17) and for K chunks of 512 and 1024 with every split along them
(a launch choice with the same bits), against cuBLAS (F.linear).

    PYTHONPATH=src python scripts/sweep_decode_gemv.py [--rows 1,8] [--json out.json]

The rows are folded decode rows ([M, 1, K] @ W.T, as a decode step imports them). Each time is a CUDA
graph replay of calls cycling over enough weight copies (192 MiB) that L2 holds none of them, median of
9 replays, microseconds per call; GB/s counts the weight bytes. Every split's output is compared
bitwise with split 1 of the same chunk; the chunk itself changes bits (measurement only).
"""
import argparse
import json
import os
import statistics
import sys
import tempfile

import torch
import torch.nn.functional as F

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_gemv_sweep_"))

SHAPES = ((2048, 2048), (1024, 2048), (5632, 2048), (2048, 5632))   # (N, K): wq/wo, wk/wv, w1/w3, w2


def kern(N, Kd, dtype):
    from truestar import kernel as K
    from truestar.kernel import Graph
    g = Graph()
    x = g.input("x", (K.sym("M"), 1, Kd), dtype)
    w = g.input("w", (N, Kd), dtype)
    (_, k), = g.fuse({"o": x @ g.transpose(w, 0, 1)})
    return k


def gtime(fn, ws, rounds=9):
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
    ap.add_argument("--rows", default="1,8")
    ap.add_argument("--json")
    a = ap.parse_args()
    from truestar import kernel as K
    from truestar.kernel import triton_backend as tb
    print(f"gpu {torch.cuda.get_device_name()} sms {torch.cuda.get_device_properties(0).multi_processor_count}", flush=True)
    out = []
    for M in map(int, a.rows.split(",")):
        for N, Kd in SHAPES:
            g = torch.Generator(device="cuda").manual_seed(N + Kd + M)
            x = torch.randn(M, 1, Kd, device="cuda", generator=g).to(torch.bfloat16)
            w = (torch.randn(N, Kd, device="cuda", generator=g) / Kd ** 0.5).to(torch.bfloat16)
            ws = [w] + [w.clone() for _ in range(max(1, (192 << 20) // w.nbytes) - 1)]
            gb = N * Kd * 2 / 1e3
            row = dict(M=M, N=N, K=Kd, cublas_us=gtime(lambda w: F.linear(x, w), ws), chunks={})
            text = f"M{M} {N}x{Kd}: cuBLAS {row['cublas_us']:.1f} us ({gb / row['cublas_us']:.0f} GB/s)"
            for ch in (0, 512, 1024):
                tb.HALF_K_CHUNK = ch
                K.clear_memory_cache()
                kk = kern(N, Kd, "bfloat16")
                d = K.compile(kk, "cuda", tune=False, deterministic=True)
                want = ch if ch and Kd > tb.DET_K_MIN else 0
                assert d.art.plan.kchunk == want, (ch, d.art.plan.kchunk)    # no cached kernel of another chunk
                od = d(x=x, w=w).clone()
                cfg = d.launch_configs()[0][1]
                nch = -(-Kd // ch) if ch and Kd > tb.DET_K_MIN else 1
                res = {}
                split = 1
                ref = None
                while split <= nch:
                    c = dict(cfg, SPLIT_K=split)
                    f = K.compile(kk, "cuda", tune=False, deterministic=True, _config=c)
                    o = f(x=x, w=w).clone()
                    ref = o if ref is None else ref
                    res[split] = dict(us=gtime(lambda w: f(x=x, w=w), ws), same_bits=torch.equal(o, ref))
                    split *= 2
                best = min(res, key=lambda s: res[s]["us"])
                row["chunks"][ch] = dict(default_split=cfg["SPLIT_K"], default_same=torch.equal(od, ref), splits=res)
                text += (f" | c{ch} default x{cfg['SPLIT_K']} " +
                         " ".join(f"x{s}:{r['us']:.1f}{'' if r['same_bits'] else '!BITS'}" for s, r in res.items()) +
                         f" best {gb / res[best]['us']:.0f} GB/s")
            print(text, flush=True)
            out.append(row)
    tb.HALF_K_CHUNK = 1024
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
