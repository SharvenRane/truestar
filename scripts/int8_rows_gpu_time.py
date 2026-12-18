"""GPU timing of the MXFP4 int8 row path (ROADMAP 04-14: NVIDIA and AMD timing of gemm_int8_rows).

    python scripts/int8_rows_gpu_time.py --out int8_rows_<gpu>.json [--shapes 512x512x4096,2048x2048x4096]

For each data kind and shape M x N x K: x [M, K] (1 x 32 blocks, nearest) and W [N, K] (32 x 32 tiles) are
quantized on the CPU with the repo's MXFP4 quantizer, moved to the GPU, and A W^T is timed both ways on the
device: ``fp4train.gemm`` (the float64 block reference) and ``mxint8.gemm_int8_rows`` (the Triton int8
engine for eligible rows, the reference for the rest). Every timed result is compared bit for bit with the
reference first; a difference exits 1. Times are the median of --reps calls between torch events after
one warm call. Development numbers on unlocked laptop or desktop clocks unless the run says otherwise
(set TRUESTAR_BENCH_CLOCK_LOCK_MHZ to record a lock), never a ranking number.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from truestar.quant import fp4train as T  # noqa: E402
from truestar.quant import mxint8 as X  # noqa: E402

from mxfp4_int8_rows import sample  # noqa: E402


def to_device(op, dev):
    """The operand with every tensor on ``dev`` (the fields test_mxint8 moves)."""
    return T.Operand(op.rc, op.codes.to(dev), op.bscale.to(dev), op.tscale, op.src.to(dev), op.stochastic,
                     op.key, None if op.exp is None else op.exp.to(dev))


def gpu_time(f, reps):
    f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        f()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) / 1e3)
    return statistics.median(ts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default="512x512x4096,2048x2048x4096,4096x4096x8192")
    ap.add_argument("--kinds", default="normal,t2")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        print("no GPU visible to torch")
        return 2
    dev = torch.device(a.device)
    rows, bad = [], 0
    for kind in [k for k in a.kinds.split(",") if k]:
        for s in [s for s in a.shapes.split(",") if s]:
            M, N, K = (int(v) for v in s.lower().split("x"))
            xq = T.quantize(sample(kind, (M, K), 7), "mxfp4")
            wq = T.quantize(sample("normal" if kind == "normal_outlier_channels" else kind, (N, K), 8), "mxfp4",
                            tile=True)
            xd, wd = to_device(xq, dev), to_device(wq, dev)
            ref = T.gemm(xd, wd, torch.float32)
            st = {}
            y = X.gemm_int8_rows(xd, wd, torch.float32, stats=st)
            nd = X.bits_differ(y, ref)
            bad += nd
            timed = a.device == "cuda"
            t_ref = gpu_time(lambda: T.gemm(xd, wd, torch.float32), a.reps) if timed else None
            t_i8 = gpu_time(lambda: X.gemm_int8_rows(xd, wd, torch.float32), a.reps) if timed else None
            row = {"kind": kind, "M": M, "N": N, "K": K, "engine": st.get("engine"),
                   "out_int8": st["outputs_int8"] / st["outputs"], "bits_differ": nd,
                   "t_float64_block_s": t_ref, "t_int8_rows_s": t_i8,
                   "speedup": (t_ref / t_i8) if timed and t_i8 else None}
            rows.append(row)
            print(f"{kind:7s} {M}x{N}x{K}: engine {row['engine']}, int8 outputs {row['out_int8']:.4f}, "
                  f"bits differ {nd}" + (f", float64 block {t_ref * 1e3:.2f} ms, int8 rows {t_i8 * 1e3:.2f} ms, "
                                         f"x{row['speedup']:.2f}" if timed else ""), flush=True)
    doc = {"device": torch.cuda.get_device_name(0) if a.device == "cuda" else a.device, "torch": torch.__version__,
           "hip": getattr(torch.version, "hip", None), "host": platform.node(),
           "clock_lock_mhz": os.environ.get("TRUESTAR_BENCH_CLOCK_LOCK_MHZ"),
           "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "reps": a.reps, "rows": rows,
           "label": "development number unless clock_lock_mhz is set on a datacenter GPU"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
