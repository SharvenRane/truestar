"""Speed of an FP8 training step of one linear layer (quant/fp8train.py) against the bfloat16 step
of nn.Linear in eager PyTorch (cuBLAS): forward plus backward (input and weight gradients),
including every FP8 quantization, after the verified first call. Rows interleave the two sides
per round and stop by the adaptive rule (scripts/truestar_bench_stop.py).

    PYTHONPATH=src python scripts/bench_fp8train.py --out fp8train.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import truestar_bench_stop as ST  # noqa: E402

from truestar.quant import fp8train as T  # noqa: E402

SHAPES = [("qkvo 4096x4096", 4096, 4096), ("gate/up 11008x4096", 11008, 4096), ("down 4096x11008", 4096, 11008)]


def step_fn(mod, x, gy):
    def run():
        mod.weight.grad = None
        xx = x.detach().requires_grad_(True)
        y = mod(xx)
        y.backward(gy)
    return run


def time_ms(fn, reps: int = 10) -> float:
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    torch.cuda.synchronize()
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="2048,4096")
    ap.add_argument("--max-rounds", type=int, default=12)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = []
    for label, N, K in SHAPES:
        torch.manual_seed(0)
        base = nn.Linear(K, N, bias=False).cuda().bfloat16()
        fp8 = T.FP8TrainLinear(nn.Linear(K, N, bias=False).cuda().bfloat16())
        for M in [int(v) for v in args.ms.split(",")]:
            t0 = time.perf_counter()
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            gy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
            sides = {"truestar fp8": step_fn(fp8, x, gy), "eager bf16 (cuBLAS)": step_fn(base, x, gy)}
            sides["truestar fp8"]()            # the verified first call (float64 checks of all 3 GEMMs)
            torch.cuda.synchronize()
            verify_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            row = ST.Row(list(sides), truestar=["truestar fp8"], max_rounds=args.max_rounds,
                         rel_precision=0.03, label=f"{label} M={M}")
            for order in row.rounds(seed=1):
                row.add_round({n: time_ms(sides[n]) for n in order})
            t = {k: statistics.median(v) for k, v in row.samples().items()}
            r = {"shape": label, "M": M, "N": N, "K": K, "fp8 ms": t["truestar fp8"],
                 "bf16 ms": t["eager bf16 (cuBLAS)"], "speedup": t["eager bf16 (cuBLAS)"] / t["truestar fp8"],
                 "stop": row.result(), "verify_s": verify_s, "timed_s": time.perf_counter() - t1}
            rows.append(r)
            print(f"{label:20s} M={M:5d} verify {verify_s:.1f}s timed {r['timed_s']:.1f}s fp8 {r['fp8 ms']:.3f} ms "
                  f"bf16 {r['bf16 ms']:.3f} ms speedup {r['speedup']:.2f}x", flush=True)
        del base, fp8
        torch.cuda.empty_cache()
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rows": rows}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
