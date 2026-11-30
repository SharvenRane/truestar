"""linear_cross_entropy (compiler/fused_ce.py) against torch's head plus loss, time and memory.

    PYTHONPATH=src python scripts/bench_linear_ce.py --shapes 4096x768x50304,4096x1024x8192 \\
        --dtypes float32,bfloat16 --work 22,23,24,25

One call computes the loss and its gradients for x [N, D] and w [C, D] (no bias: a tied or untied
language model head). Sides, same process and GPU, shuffled order per round, about 0.3 s of warm up
before each side's timed calls, CUDA events, median over rounds x reps:

* ``truestar_w<k>``: ``linear_cross_entropy(..., grads=True)`` with a workspace of 2^k logits per
  block of rows (``WORK_ELEMENTS``); the default is marked. float32 results from 16 bit operands
  (``out_dtype=float32``), as in a mixed precision step.
* ``truestar_cublas`` (float32): the default workspace with the three products as cuBLAS calls, what
  a float32 program that is not deterministic runs (compiler/fused_ce.py, the TEMPORARY note).
* ``torch``: ``F.cross_entropy(F.linear(x, w).float(), t)`` and ``autograd.grad`` for x and w (the 16
  bit linear under its dtype, the loss in float32, as autocast runs them).

Peak memory is one call's peak above what was allocated before it. Error: against float64 on the
first 64 rows' dx and on dw (computed in float64 in blocks, outside every timer); bitwise repeat.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("TRUESTAR_SRC") or os.path.join(os.path.dirname(__file__), "..", "src"))

from truestar.compiler import fused_ce as CE  # noqa: E402
from truestar.ir import fused_ce as IRCE  # noqa: E402

MIB = 2 ** 20


def timed(fn, reps):
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return out


def warm(fn, seconds=0.3):
    import time
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn()
    torch.cuda.synchronize()


def peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    r = fn()
    torch.cuda.synchronize()
    p = (torch.cuda.max_memory_allocated() - base) / MIB
    del r
    return p


def run(n, d, c, dt, works, rounds, reps):
    g = torch.Generator(device="cuda").manual_seed(n + c)
    x = (torch.randn((n, d), generator=g, device="cuda") * 0.5).to(dt)
    w = (torch.randn((c, d), generator=g, device="cuda") * 0.05).to(dt)
    t = torch.randint(0, c, (n,), generator=g, device="cuda")
    t[::7] = -100
    low = dt != torch.float32
    kw = dict(out_dtype=torch.float32, logits_dtype=dt) if low else {}
    sides = {}
    for k in works:
        def ts(k=k):
            CE.WORK_ELEMENTS = 1 << k
            return CE.linear_cross_entropy(x, w, None, t, "mean", -100, grads=True, **kw)
        sides[f"truestar_w{k}" + ("*" if (1 << k) == DEFAULT else "")] = ts
    if not low:
        # the default workspace with the float32 products through cuBLAS (a program that may use it)
        def tc():
            CE.WORK_ELEMENTS = DEFAULT
            return CE.linear_cross_entropy(x, w, None, t, "mean", -100, grads=True, cublas=True)
        sides["truestar_cublas"] = tc
    xl, wl = x.detach().requires_grad_(), w.detach().requires_grad_()

    def th():
        loss = F.cross_entropy(F.linear(xl, wl).float(), t)
        gx, gw = torch.autograd.grad(loss, (xl, wl))
        return loss, gx, gw
    sides["torch"] = th
    # float64 on the rounded operands (blocks of rows), the first 64 rows of dx and all of dw
    ref = IRCE.linear_reference(x.double(), w.double(), None, t, "mean", -100, True, block_elements=1 << 22)
    row = {"N": n, "D": d, "C": c, "dtype": str(dt).split(".")[-1], "sides": {}}
    times = {name: [] for name in sides}
    info = {}
    for name, fn in sides.items():
        a = fn()
        b = fn()
        torch.cuda.synchronize()
        info[name] = {"bitwise_repeat": all(torch.equal(p, q) for p, q in zip(a, b)),
                      "err_dx": float((a[1][:64].double() - ref[1][:64]).norm() / ref[1][:64].norm()),
                      "err_dw": float((a[2].double() - ref[2]).norm() / ref[2].norm()),
                      "err_loss": abs(float(a[0]) - float(ref[0])) / abs(float(ref[0]))}
        del a, b
    del ref
    order = list(sides)
    for _ in range(rounds):
        random.shuffle(order)
        for name in order:
            warm(sides[name])
            times[name] += timed(sides[name], reps)
    for name, fn in sides.items():
        ts_ = sorted(times[name])
        row["sides"][name] = {"median_ms": round(ts_[len(ts_) // 2], 4), "p10_ms": round(ts_[len(ts_) // 10], 4),
                              "p90_ms": round(ts_[(9 * len(ts_)) // 10], 4), "n": len(ts_),
                              "peak_extra_mib": round(peak(fn), 1), **info[name]}
    tm = row["sides"]["torch"]["median_ms"]
    for name, s in row["sides"].items():
        s["speed_vs_torch"] = round(tm / s["median_ms"], 3)
    CE.WORK_ELEMENTS = DEFAULT
    return row


DEFAULT = CE.WORK_ELEMENTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="4096x768x50304,4096x1024x8192")
    ap.add_argument("--dtypes", default="float32,bfloat16")
    ap.add_argument("--work", default="22,23,24,25", help="log2 of the logits per block of rows to try")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    works = [int(k) for k in a.work.split(",")]
    rows = []
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                      "default_work_elements": DEFAULT, "tf32": False}), flush=True)
    for shape in a.shapes.split(","):
        n, d, c = (int(v) for v in shape.split("x"))
        for dtn in a.dtypes.split(","):
            row = run(n, d, c, getattr(torch, dtn), works, a.rounds, a.reps)
            rows.append(row)
            print(f"case N{n} D{d} C{c} {dtn}", flush=True)
            for name, s in row["sides"].items():
                print(f"  {name}: {s['median_ms']:.3f} ms ({s['p10_ms']:.3f}..{s['p90_ms']:.3f}) n{s['n']} | "
                      f"{s['speed_vs_torch']:.3f}x torch | peak {s['peak_extra_mib']:.1f} MiB | err loss "
                      f"{s['err_loss']:.1e} dx {s['err_dx']:.1e} dw {s['err_dw']:.1e} | "
                      f"{'bitwise' if s['bitwise_repeat'] else 'NOT_bitwise'}", flush=True)
            torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rows, fh)


if __name__ == "__main__":
    main()
