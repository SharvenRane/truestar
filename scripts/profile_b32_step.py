"""Where the time of one truestar serve decode step goes, at 1, 8 and 32 rows.

    python D:/dev/truestar-research/tools/gpulock.py -- env PYTHONPATH=src python \
        scripts/profile_b32_step.py --preset bench --json out.json

One process, one GPU, interleaved shuffled rounds (every tool warmed for --warm seconds right
before its samples; a sample is G calls and one sync; median and p10 to p90 over all samples):

* the replayed CUDA graph of the compiled step with the inputs already on the GPU, for the four
  combinations of the decode step fusions (TRUESTAR_DECODE_FUSION) and the row bucket tiles
  (TRUESTAR_FROZEN_WALK), each compiled in this process under its own setting;
* the same step as the runner calls it (four small host tensors moved to the GPU per call);
* the eager PyTorch step of the same module, and torch.compile(mode="max-autotune") of it with
  --compile.

Then, for the default build at each row count: the kernels of one ungraphed step with their GPU
time (torch profiler, CUDA activity), so launch count, matrix products, attention and the rest
can be read apart, and the bytes of weights the step reads against the GPU's peak bandwidth.
A decode row attends over --context earlier positions of its own sequence.
"""

import argparse
import json
import os
import random
import statistics
import sys
import time

import torch

# name, TRUESTAR_DECODE_FUSION, TRUESTAR_FROZEN_WALK, TRUESTAR_NATIVE_INDEX_COPY, tile table (all
# read while a variant is built and its graphs are recorded). A tile table is a JSON string for
# TRUESTAR_BUCKET_TILES (written to a temp file) or "" for the built in table.
NARROW = '{"ieee": {"1": [16, 64, 16, null, 3], "4": [16, 64, 16, null, 3], "8": [16, 64, 16, null, 3], ' \
         '"16": [16, 64, 16, null, 3]}}'
NARROW2 = NARROW.replace("null", "2")
WIDE = '{"ieee": {"1": [16, 64, 64, 2, 3], "4": [16, 64, 64, 2, 3], "8": [16, 64, 64, 2, 3], ' \
       '"16": [16, 64, 64, 2, 3]}}'
VARIANTS = (("twin + norm, buckets", "1", "1", "1", ""), ("twin, buckets", "twin", "1", "1", ""),
            ("norm, buckets", "norm", "1", "1", ""), ("unfused, buckets", "0", "1", "1", ""),
            ("before: unfused, old tiles, torch index_copy", "0", "0", "0", ""),
            ("unfused, buckets, torch index_copy", "0", "1", "0", ""),
            ("twin, buckets, narrow tiles up to 16 rows", "twin", "1", "1", NARROW),
            ("twin, buckets, narrow tiles up to 16 rows, 2 warps", "twin", "1", "1", NARROW2),
            ("twin, buckets, 16 x 64 tiles up to 16 rows", "twin", "1", "1", WIDE))


def stats(xs):
    xs = sorted(xs)
    return dict(median=statistics.median(xs), p10=xs[len(xs) // 10], p90=xs[(len(xs) * 9) // 10], n=len(xs))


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


def step_inputs(c, rows, context):
    """A decode step of `rows` sequences, each at position `context` with its own blocks."""
    need = context // c.block + 1
    assert rows * need <= c.n_blocks, "preset has too few KV blocks for this many rows"
    pos = torch.full((rows, 1), context, dtype=torch.int64)
    ids = (torch.arange(rows).reshape(rows, 1) * 7 + 3) % 256
    table = torch.zeros(rows, c.width, dtype=torch.int64)
    for r in range(rows):
        table[r, :need] = torch.arange(r * need, (r + 1) * need)
        table[r, need:] = r * need
    slots = table[:, context // c.block].reshape(rows, 1) * c.block + context % c.block
    return ids, pos, slots, table


def kernel_table(fn, n=30):
    from torch.profiler import ProfilerActivity, profile
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as pr:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    rows = [(e.key, e.device_time_total / n, e.count / n) for e in pr.key_averages() if e.device_time_total > 0]
    rows.sort(key=lambda r: -r[1])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="bench")
    ap.add_argument("--rows", default="1,8,32")
    ap.add_argument("--context", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--warm", type=float, default=0.3)
    ap.add_argument("--G", type=int, default=20)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps", type=int, default=0, help="print the top N compiled steps by GPU time")
    ap.add_argument("--variants", default="0,1,2,3,4")
    ap.add_argument("--peak-gbs", type=float, default=896.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    from truestar import kernel as K
    from truestar.serve.engine import StepRunner
    from truestar.serve.model import TinyLM, config

    if a.preset == "smollm360":   # the shape of SmolLM2-360M with seeded random weights (same step cost)
        c = config("bench", vocab=49152, dim=960, heads=15, kv_heads=5, head_dim=64, layers=32, ffn=2560)
    else:
        c = config(a.preset)
    m = TinyLM(c)
    rows_list = [int(r) for r in a.rows.split(",")]
    n_slots = c.n_blocks * c.block
    gen = torch.Generator().manual_seed(0)
    kfill = torch.randn(n_slots, c.layers, c.kv_heads, c.head_dim, generator=gen)
    vfill = torch.randn(n_slots, c.layers, c.kv_heads, c.head_dim, generator=gen)
    print(f"GPU {torch.cuda.get_device_name(0)}; preset {a.preset}: width {c.dim}, {c.layers} layers, "
          f"vocab {c.vocab}; context {a.context}", flush=True)
    nbytes = sum(p.numel() for p in m.parameters()) * 4
    tools, out = {}, {"preset": a.preset, "weights_mb": nbytes / 1e6, "rows": {}}
    runners = {}
    for i in [int(v) for v in a.variants.split(",")]:
        name, fus, walk, icopy, tiles = VARIANTS[i]
        if tiles:
            import tempfile
            tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
            tf.write(tiles)
            tf.close()
            os.environ["TRUESTAR_BUCKET_TILES"] = tf.name
        else:
            os.environ.pop("TRUESTAR_BUCKET_TILES", None)
        os.environ["TRUESTAR_DECODE_FUSION"], os.environ["TRUESTAR_FROZEN_WALK"] = fus, walk
        os.environ["TRUESTAR_NATIVE_INDEX_COPY"] = icopy
        K.clear_memory_cache()
        t0 = time.perf_counter()
        r = StepRunner(m, "cuda")
        kp, vp = r.pools(n_slots)
        kp.copy_(kfill)
        vp.copy_(vfill)
        for rows in rows_list:      # the first call of each row count fixes its tiles and its graph
            ins = [t.cuda() for t in step_inputs(c, rows, a.context)]
            for _ in range(3):
                r.call(ins + [kp, vp])
        nk = sum(1 for e in r.compiled.report.entries if e["kind"] == "kernel")
        nl = sum(1 for e in r.compiled.report.entries if e["kind"] == "library")
        print(f"built {name}: {time.perf_counter() - t0:.1f} s, {nk} kernels + {nl} library steps", flush=True)
        runners[name] = (r, kp, vp, nk, nl)
    os.environ.pop("TRUESTAR_DECODE_FUSION", None)
    os.environ.pop("TRUESTAR_FROZEN_WALK", None)
    os.environ.pop("TRUESTAR_NATIVE_INDEX_COPY", None)
    os.environ.pop("TRUESTAR_BUCKET_TILES", None)
    eag = StepRunner(m, "eager-cuda")
    ekp, evp = kfill.cuda().clone(), vfill.cuda().clone()
    comp = None
    if a.compile:
        comp = torch.compile(eag.module.token_step, mode="max-autotune")
    for rows in rows_list:
        host = step_inputs(c, rows, a.context)
        dev = [t.cuda() for t in host]
        tools = {}
        for name, (r, kp, vp, _, _) in runners.items():
            tools[f"graph: {name}"] = (lambda r=r, kp=kp, vp=vp: r.call(dev + [kp, vp]))
        r0, kp0, vp0 = next(iter(runners.values()))[:3]
        tools["runner call (host inputs), first variant"] = (lambda: r0(*host, kp0, vp0))

        def eager():
            with torch.no_grad():
                return eag.module.token_step(*dev, ekp, evp)
        tools["eager PyTorch step"] = eager
        if comp is not None:
            def compiled():
                with torch.no_grad():
                    return comp(*dev, ekp, evp)
            for _ in range(3):
                compiled()
            tools["torch.compile max-autotune step"] = compiled
        ts = {k: [] for k in tools}
        for _ in range(a.rounds):
            order = list(tools)
            random.shuffle(order)
            for k in order:
                ts[k] += timed(tools[k], a.warm, a.samples, a.G)
        res = {k: stats(v) for k, v in ts.items()}
        print(f"\nrows {rows}: us per step, median (p10 to p90), {a.rounds * a.samples} samples")
        for k, s in sorted(res.items(), key=lambda kv: kv[1]["median"]):
            print(f"  {s['median']:8.1f} ({s['p10']:.1f} to {s['p90']:.1f})  {k}")
        best = min(v["median"] for k, v in res.items() if k.startswith("graph"))
        print(f"  roofline: {nbytes / 1e6:.0f} MB of weights in {best:.0f} us = {nbytes / best / 1e3:.0f} GB/s "
              f"of {a.peak_gbs:.0f} GB/s peak", flush=True)
        # kernels of one ungraphed step of the first variant
        kt = kernel_table(lambda: r0.compiled(dev + [kp0, vp0], update={4: 1, 5: 2}))
        tot = sum(t for _, t, _ in kt)
        launches = sum(n for _, _, n in kt)
        print(f"  ungraphed step, first variant: {launches:.0f} GPU launches, {tot:.0f} us of GPU time")
        for key, t, n in kt[:14]:
            print(f"    {t:7.1f} us  x{n:4.1f}  {key[:90]}")
        if a.steps:   # every compiled step of the first variant with its own GPU time (CUDA events)
            from truestar.compiler.profile import profile_program, to_text
            print(to_text(profile_program(r0.compiled, dev + [kp0, vp0]), top=a.steps), flush=True)
        et = kernel_table(eager)
        print(f"  eager step: {sum(n for _, _, n in et):.0f} GPU launches, {sum(t for _, t, _ in et):.0f} us of GPU time")
        out["rows"][rows] = dict(tools=res, kernels=[[k, t, n] for k, t, n in kt], launches=launches, gpu_us=tot,
                                 eager_launches=sum(n for _, _, n in et), eager_gpu_us=sum(t for _, t, _ in et))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
