"""Compiled fft (matmul stages on Truestar kernels) against the float64 fallback it replaces and
against torch.fft (cuFFT on a GPU, the vendor baseline), same process, interleaved random order.

    python scripts/bench_fft.py --device cuda
    python scripts/bench_fft.py --device cuda --real     # rfft then irfft of real frames (stft, istft):
                                                         # the real ops against the complex form before them

Timing starts only after the float32 result passed its float64 check and two runs were bitwise equal.
"""

import argparse
import contextlib
import random
import statistics
import time

import torch

from truestar import ir
from truestar.compiler import compile_program, coverage_rules

try:
    from truestar_bench_lock import cpu_phase, timed_region
except ImportError:   # the lock helper is on wt/benchtools
    cpu_phase = timed_region = contextlib.nullcontext


def compiled(batch, n, device, stages):
    b = ir.Builder("fft")
    prog = b.build([b.op("fft", b.input("x", torch.float32, (batch, n, 2)), inverse=False)])
    old = coverage_rules.COMPOSITE_OPS
    if not stages:
        coverage_rules.COMPOSITE_OPS = tuple(o for o in old if o != "fft")
    try:
        return prog, compile_program(prog, device=device, dtype="float32")
    finally:
        coverage_rules.COMPOSITE_OPS = old


def real_program(batch, n, real_ops):
    """irfft(rfft(x)) of [batch, n] frames: with the real ops, or as the complex transform of
    (x, 0) sliced to the one sided bins and the complex inverse of the Hermitian spectrum."""
    b = ir.Builder("rfft")
    x = b.input("x", torch.float32, (batch, n))
    if real_ops:
        z = b.op("rfft", x)
        return b.build([z, b.op("irfft", z, n=n)])
    col = b.op("reshape", x, shape=[batch, n, 1])
    full = b.op("fft", b.op("cat", col, b.op("full_like", col, value=0.0), dim=-1), inverse=False)
    z = b.op("slice", full, dim=1, start=0, end=n // 2 + 1, step=1)
    tail = b.op("flip", b.op("slice", z, dim=1, start=1, end=n - n // 2, step=1), dims=[1])
    re, im = b.op("select", tail, dim=-1, index=0), b.op("select", tail, dim=-1, index=1)
    shape = list(re.type.shape) + [1]
    conj = b.op("cat", b.op("reshape", re, shape=shape), b.op("reshape", b.op("neg", im), shape=shape), dim=-1)
    y = b.op("fft", b.op("cat", z, conj, dim=1), inverse=True)
    return b.build([z, b.op("select", y, dim=-1, index=0)])


def main_real(a, sync):
    for batch, n in ((6000, 20), (1000, 64), (256, 400), (256, 512), (256, 1024), (64, 2048)):
        with cpu_phase():
            x = torch.randn(batch, n, generator=torch.Generator().manual_seed(n))
            progs = {"real ops": real_program(batch, n, True), "complex form": real_program(batch, n, False)}
            cps = {k: compile_program(p, device=a.device, dtype="float32") for k, p in progs.items()}
            ref = ir.run(progs["real ops"], x.double())
            xd = x.to(a.device)
            errs = {}
            for k, cp in cps.items():
                out = cp([xd])
                errs[k] = max(((o.cpu().double() - r).abs().max() / r.abs().max()).item() for o, r in zip(out, ref))
                assert errs[k] < 2e-6 and all(torch.equal(p, q) for p, q in zip(out, cp([xd]))), (k, n, errs[k])
                assert not cp.report.fallbacks
        sides = {k: (lambda cp=cp: cp([xd])) for k, cp in cps.items()}
        sides["torch.fft"] = lambda: torch.fft.irfft(torch.fft.rfft(xd), n=n, norm="forward")
        times = {k: [] for k in sides}
        with timed_region():
            for rep in range(a.reps + 3):
                for k in random.sample(sorted(sides), len(sides)):
                    sync()
                    t = time.perf_counter()
                    sides[k]()
                    sync()
                    if rep >= 3:
                        times[k].append((time.perf_counter() - t) * 1e3)
        print(f"frames {batch} n {n} err {errs['real ops']:.1e}  " + "  ".join(
            f"{k} {statistics.median(v):.3f} ms (min {min(v):.3f} max {max(v):.3f})" for k, v in times.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    sync = torch.cuda.synchronize if a.device == "cuda" else (lambda: None)
    if a.real:
        return main_real(a, sync)
    for batch, n in ((256, 20), (256, 512), (64, 1024), (64, 2048), (64, 1200), (16, 1009)):
        with cpu_phase():
            x = torch.randn(batch, n, 2, generator=torch.Generator().manual_seed(n))
            prog, new = compiled(batch, n, a.device, True)
            _, old = compiled(batch, n, a.device, False)
            ref = ir.run(prog, x.double())[0]
            xd = x.to(a.device)
            zd = torch.view_as_complex(xd)
            out = new([xd])[0]
            err = ((out.cpu().double() - ref).abs().max() / ref.abs().max()).item()
            assert err < 1e-6 and torch.equal(out, new([xd])[0]), (n, err)
            assert not new.report.fallbacks and old.report.fallbacks
        sides = {"stages": lambda: new([xd]), "fallback": lambda: old([xd]), "torch.fft": lambda: torch.fft.fft(zd)}
        times = {k: [] for k in sides}
        with timed_region():
            for rep in range(a.reps + 3):
                for k in random.sample(sorted(sides), len(sides)):
                    sync()
                    t = time.perf_counter()
                    sides[k]()
                    sync()
                    if rep >= 3:
                        times[k].append((time.perf_counter() - t) * 1e3)
        print(f"batch {batch} n {n} err {err:.1e}  " + "  ".join(
            f"{k} {statistics.median(v):.3f} ms (min {min(v):.3f} max {max(v):.3f})" for k, v in times.items()))


if __name__ == "__main__":
    main()
