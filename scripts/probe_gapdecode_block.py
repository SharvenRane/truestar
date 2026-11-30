"""GPU time per kernel of the fair bench decode block, Truestar (ungraphed steps, so each kernel is
seen) against torch.compile max-autotune.

    PYTHONPATH=src python scripts/probe_gapdecode_block.py --b 1 --n 8192 [--compile]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import bench_decode_gap as B  # noqa: E402


def table(fn, n=20):
    from torch.profiler import profile, ProfilerActivity
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as pr:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    rows = [(e.key, e.device_time_total / n, e.count // n) for e in pr.key_averages() if e.device_time_total > 0]
    rows.sort(key=lambda r: -r[1])
    tot = sum(r[1] for r in rows)
    print(f"  total GPU {tot:.1f} us per call")
    for k, t, c in rows[:25]:
        print(f"  {t:8.1f} us  x{c}  {k[:110]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=1)
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    from truestar import ir
    from truestar.compiler import compile_program
    dt = torch.bfloat16
    torch.manual_seed(0)
    m = B.DecodeBlock().eval()
    N, Bn = a.n, a.b
    cos, sin = B.rope(N - 1)
    g = torch.Generator().manual_seed(0)
    ex = [torch.randn(Bn, 1, B.DIM, generator=g), cos.float(), sin.float(), torch.tensor([N - 1]),
          torch.randn(Bn, B.KV, N, B.HD, generator=g), torch.randn(Bn, B.KV, N, B.HD, generator=g)]
    prog = ir.import_module(m, tuple(ex), name="blk")
    cp = compile_program(prog, "cuda", "bfloat16", graphs="off")
    xs = [t.to("cuda", dt) if t.is_floating_point() else t.cuda() for t in ex]
    cp(xs, update={4: 1, 5: 2})
    for e in cp.report.entries:
        if e["kind"] in ("kernel", "library", "fallback", "host"):
            print(" ", e["kind"], e["name"])
    print("truestar steps (ungraphed)")
    table(lambda: cp(xs, update={4: 1, 5: 2}))
    if a.compile:
        mi = B.DecodeBlockInplace()
        mi.load_state_dict(m.state_dict())
        mi = mi.to("cuda", dt).eval()
        xc = [t.to("cuda", dt) if t.is_floating_point() else t.cuda() for t in ex]
        cf = torch.compile(mi, mode="max-autotune-no-cudagraphs")
        print("compile max-autotune (no cudagraphs, to see kernels)")
        with torch.no_grad():
            table(lambda: cf(*xc))


if __name__ == "__main__":
    main()
