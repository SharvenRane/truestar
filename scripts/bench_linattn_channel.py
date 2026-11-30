"""Per key channel decay (gated linear attention, Kimi Delta Attention): the Triton kernels against
the chunked PyTorch form on one CUDA GPU, forward, float32 inputs, deterministic config.

    PYTHONPATH=src python scripts/bench_linattn_channel.py --json results/linattn_channel/bench.json

Every row is checked against float64 (the op's first call check) before it is timed; times are
medians of interleaved rounds of triton.testing.do_bench (the desktop GPU is shared: rounds
interleave the two forms so a busy period hits both).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from truestar import linattn as LA  # noqa: E402

# name, B, T, H, dk, dv, rule
SHAPES = [
    ("GLA 1.3B like (dv capped 256)", 1, 4096, 4, 256, 256, "add"),
    ("GLA small batch 4", 4, 2048, 16, 64, 64, "add"),
    ("KDA layer (Kimi Linear)", 1, 4096, 32, 128, 128, "delta"),
    ("KDA small batch 4", 4, 2048, 16, 64, 64, "delta"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()
    import triton.testing
    rows = []
    for name, B, T, H, dk, dv, rule in SHAPES:
        g0 = torch.Generator(device="cuda").manual_seed(0)
        q = torch.randn(B, T, H, dk, device="cuda", generator=g0) * dk ** -0.5
        k = torch.nn.functional.normalize(torch.randn(B, T, H, dk, device="cuda", generator=g0), dim=-1)
        v = torch.randn(B, T, H, dv, device="cuda", generator=g0)
        g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, dk, device="cuda", generator=g0)) / 16
        beta = torch.sigmoid(torch.randn(B, T, H, device="cuda", generator=g0)) if rule == "delta" else None
        fns = {impl: (lambda impl=impl: LA.linear_attention(q, k, v, g, beta, rule=rule, impl=impl, deterministic=True))
               for impl in ("chunked", "triton")}
        errs = {}
        for impl, fn in fns.items():
            fn()
            errs[impl] = max(LA.last_call()["errors"].values()) if LA.last_call()["errors"] else None
        times = {impl: [] for impl in fns}
        for _ in range(a.rounds):
            for impl, fn in fns.items():
                times[impl].append(triton.testing.do_bench(fn, warmup=3, rep=30, return_mode="median"))
        med = {impl: statistics.median(t) for impl, t in times.items()}
        row = dict(name=name, B=B, T=T, H=H, dk=dk, dv=dv, rule=rule, ms=med, speedup=med["chunked"] / med["triton"],
                   first_call_errors=errs)
        rows.append(row)
        print(f"{name:26s} chunked {med['chunked']:.2f} ms  triton {med['triton']:.2f} ms  "
              f"({row['speedup']:.1f}x)  errors {errs}", flush=True)
    if a.json:
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
