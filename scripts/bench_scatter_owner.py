"""Speed of the CPU row scatter by owner computes gather (compiler/scatter_owner.py) against the
column walker it replaces (compiler/gather_native.py with SCATTER_OWNER = False, or the torch
step where the walker declines a long index) and against torch's own scatter_add_.

usage: PYTHONPATH=src python scripts/bench_scatter_owner.py [--json out.json] [--reps 15] [--device cuda]
(--device cuda: the 32K vocabulary embedding backward on the GPU, a dev record, roadmap 04-22)

Per shape (vocabulary V, width H, tokens M; an embedding gradient: dim 0, the ids expanded along
the columns): median of ``--reps`` calls after warm up, perf_counter, every form checked bitwise
against the others first (an index over 64 times its columns keeps the torch step in a compiled
program; the owner form is timed there anyway). Then the sort alone and a program of L embedding gradients sharing one
id vector, with and without the sort cache. Dev numbers: they depend on the CPU and on
NUMBA_NUM_THREADS / OMP_NUM_THREADS, printed with the results.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from truestar.compiler import gather_native as GN
from truestar.compiler import scatter_owner as SO

SHAPES = [(32768, 768, 2048), (32768, 768, 8192), (32768, 512, 32768), (32768, 64, 32768), (32768, 768, 256),
          (64, 768, 16384), (1000, 16, 300)]


def _time(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        a = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - a)
    return statistics.median(ts) * 1e3


def _walker(x, i, src):
    GN.SCATTER_OWNER = False
    try:
        got = GN.scatter_add({"dim": 0}, [x, i, src], "numba")
    finally:
        GN.SCATTER_OWNER = True
    if got is None:      # the walker declines a long index: the torch step (deterministic) runs it
        return x.clone().scatter_add_(0, i, src), "torch step"
    return got[0], "column walker"


CUDA_SHAPES = [(32768, 768, 2048), (32768, 768, 8192), (32768, 1024, 16384), (32768, 512, 32768),
               (32768, 64, 32768)]


def _time_cuda(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - a)
    return statistics.median(ts) * 1e3


def main_cuda(a):
    """The 32K vocabulary embedding backward on the GPU (roadmap 04-22): Truestar's row scatter
    (counting sort, one program per output row, ``gather_native._scatter_rows``) against torch's
    scatter_add_ with atomics (run to run bits not promised) and with deterministic algorithms on.
    A dev record: one GPU, eager calls, not a ranking number. CUDA graph replay is not timed here."""
    g = torch.Generator().manual_seed(0)
    rows = []
    for V, H, M in CUDA_SHAPES:
        x = torch.zeros(V, H, device="cuda")
        ids = torch.randint(0, V, (M,), generator=g).cuda()
        src = torch.randn(M, H, generator=g).cuda()
        i = ids[:, None].expand(M, H)
        info = {}
        got = GN.scatter_add({"dim": 0}, [x, i, src], "triton", info=info)
        if got is None:
            print(f"V={V} H={H} M={M}: Truestar declines this scatter (torch step)", flush=True)
            continue
        ref = torch.zeros(V, H, dtype=torch.float64, device="cuda").index_add_(0, ids, src.double())
        err = float((got[0].double() - ref).abs().max())
        again = GN.scatter_add({"dim": 0}, [x, i, src], "triton")[0]
        repeat_same = torch.equal(again.view(torch.int32), got[0].view(torch.int32))
        t_ts = _time_cuda(lambda: GN.scatter_add({"dim": 0}, [x, i, src], "triton"), a.reps)
        t_atomic = _time_cuda(lambda: x.clone().scatter_add_(0, i, src), a.reps)
        torch.use_deterministic_algorithms(True)
        try:
            t_det = _time_cuda(lambda: x.clone().scatter_add_(0, i, src), a.reps)
        finally:
            torch.use_deterministic_algorithms(False)
        row = dict(V=V, H=H, M=M, form=info.get("form", "rows"), truestar_ms=t_ts, torch_atomic_ms=t_atomic,
                   torch_deterministic_ms=t_det, over_atomic=t_atomic / t_ts, over_deterministic=t_det / t_ts,
                   repeat_same_bits=repeat_same, max_abs_err_vs_float64=err)
        rows.append(row)
        print(f"V={V} H={H} M={M}: truestar {t_ts:.3f} ms, torch atomics {t_atomic:.3f} ms "
              f"({t_atomic / t_ts:.2f}x), torch deterministic {t_det:.3f} ms ({t_det / t_ts:.2f}x), "
              f"repeat same bits {repeat_same}, max err vs float64 {err:.3g}", flush=True)
    out = {"label": "dev record, not a ranking number", "gpu": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "reps": a.reps, "rows": rows}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0 if rows and all(r["repeat_same_bits"] for r in rows) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    a = ap.parse_args()
    if a.device == "cuda":
        raise SystemExit(main_cuda(a))
    g = torch.Generator().manual_seed(0)
    rows = []
    for V, H, M in SHAPES:
        x = torch.zeros(V, H)
        ids = torch.randint(0, V, (M,), generator=g)
        src = torch.randn(M, H, generator=g)
        i = ids[:, None].expand(M, H)
        old, form = _walker(x, i, src)
        new = SO.scatter_rows(x, i, src)[0]
        ref = x.clone().scatter_add_(0, i, src)
        same = torch.equal(old.view(torch.int32), new.view(torch.int32)) and torch.equal(
            ref.view(torch.int32), new.view(torch.int32))
        t_old = _time(lambda: _walker(x, i, src), a.reps)
        t_new = _time(lambda: SO.scatter_rows(x, i, src), a.reps)
        compiled = "owner rows" if GN.scatter_add({"dim": 0}, [x, i, src], "numba") is not None else "torch step"
        t_torch = _time(lambda: x.clone().scatter_add_(0, i, src), a.reps)
        t_sort = _time(lambda: SO.row_order(ids, V), a.reps)
        row = dict(V=V, H=H, M=M, current=form, bitwise_equal=same, current_ms=t_old, owner_ms=t_new,
                   torch_ms=t_torch, sort_ms=t_sort, speedup=t_old / t_new, compiled_step=compiled)
        rows.append(row)
        print(f"V={V} H={H} M={M}: current ({form}) {t_old:.3f} ms, owner {t_new:.3f} ms "
              f"({t_old / t_new:.2f}x), torch scatter_add_ {t_torch:.3f} ms, sort alone {t_sort:.3f} ms, "
              f"bitwise equal {same}; the compiled step runs {compiled}", flush=True)
    # L scatters sharing one id vector: the sort once (cache) against the sort per scatter
    V, H, M, L = 32768, 64, 8192, 12
    ids = torch.randint(0, V, (M,), generator=g)
    xs = torch.zeros(V, H)
    srcs = [torch.randn(M, H, generator=g) for _ in range(L)]
    i = ids[:, None].expand(M, H)

    def shared(cache):
        c = SO.SortCache() if cache else None
        for s in srcs:
            SO.scatter_rows(xs, i, s, sorts=c)
    t_c, t_n = _time(lambda: shared(True), a.reps), _time(lambda: shared(False), a.reps)
    reuse = dict(V=V, H=H, M=M, L=L, cached_ms=t_c, uncached_ms=t_n)
    print(f"{L} scatters sharing ids (V={V} H={H} M={M}): one sort {t_c:.3f} ms, a sort each {t_n:.3f} ms")
    env = {k: os.environ.get(k) for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS")}
    print("threads:", env, "torch", torch.__version__)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"shapes": rows, "reuse": reuse, "env": env, "torch": torch.__version__}, f, indent=1)


if __name__ == "__main__":
    main()
