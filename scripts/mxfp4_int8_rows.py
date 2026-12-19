"""Pass rate and CPU timing of the MXFP4 int8 row path (quant/mxint8.py, docs/FP4_TRAINING.md).

For each data kind and K: activations x [M, K] (1 x 32 blocks, nearest), weights W [N, K] (32 x 32
tiles, nearest) and gradients dY [M, K] (keyed stochastic) are quantized with the repo's MXFP4
quantizer (``fp4train.quantize``). Reported: the fraction of rows with block exponent span <= 3
(the int8 path's rows) and the fraction of outputs of x W^T and dY W^T computed as int8 (both rows
eligible). Every GEMM is compared bit for bit with ``fp4train.gemm``; any difference exits 1.

Timing: median of --reps runs of ``fp4train.gemm`` and ``mxint8.gemm_int8_rows`` at one shape per
kind (row form included). CPU dev box only, not a ranking number.

    PYTHONPATH=src python scripts/mxfp4_int8_rows.py --out r.json [--threads 4]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import torch

from truestar.quant import fp4train as T
from truestar.quant import mxint8 as X

KINDS = ("normal", "laplace", "t4", "t2", "normal_outlier_channels")


def sample(kind: str, shape, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    if kind in ("normal", "normal_outlier_channels"):
        x = torch.randn(*shape, generator=g)
        if kind == "normal_outlier_channels":
            # 4 of every 1024 input channels 30x larger (a fixed set, as LLM activation outliers)
            ch = torch.randperm(shape[1], generator=g)[: max(1, shape[1] * 4 // 1024)]
            x[:, ch] *= 30.0
        return x
    if kind == "laplace":
        u = torch.rand(*shape, generator=g) - 0.5
        return -torch.sign(u) * torch.log1p(-2 * u.abs())
    dof = {"t4": 4.0, "t2": 2.0}[kind]
    z = torch.randn(*shape, generator=g)
    v = torch.zeros(*shape)
    for _ in range(int(dof)):                     # chi square with dof degrees: a sum of squares
        v += torch.randn(*shape, generator=g) ** 2
    return z / torch.sqrt(v / dof)


def rates(kind: str, M: int, N: int, K: int, seed: int):
    x = sample(kind, (M, K), seed)
    w = sample(kind if kind != "normal_outlier_channels" else "normal", (N, K), seed + 1)
    gy = sample(kind if kind != "normal_outlier_channels" else "normal", (M, K), seed + 2)
    xq = T.quantize(x, "mxfp4")
    wq = T.quantize(w, "mxfp4", tile=True)
    gq = T.quantize(gy, "mxfp4", stochastic=True, key=1, site="bench", step=0)
    row = {"kind": kind, "M": M, "N": N, "K": K,
           "rows_x": X.row_pass_rate(xq), "rows_w": X.row_pass_rate(wq), "rows_dy": X.row_pass_rate(gq)}
    bad = 0
    for name, a, b in (("out_xW", xq, wq), ("out_dyW", gq, wq)):
        st = {}
        y = X.gemm_int8_rows(a, b, torch.float32, stats=st)
        bad += X.bits_differ(y, T.gemm(a, b, torch.float32))
        row[name] = st["outputs_int8"] / st["outputs"]
    row["bits_differ"] = bad
    return row


def timing(kind: str, M: int, N: int, K: int, reps: int, device: str = "cpu"):
    xq = T.quantize(sample(kind, (M, K), 7).to(device), "mxfp4")
    wq = T.quantize(sample("normal" if kind == "normal_outlier_channels" else kind, (N, K), 8).to(device),
                    "mxfp4", tile=True)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)

    def med(f):
        f()
        sync()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            f()
            sync()
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts)

    t_old = med(lambda: T.gemm(xq, wq, torch.float32))
    t_new = med(lambda: X.gemm_int8_rows(xq, wq, torch.float32))
    st = {}
    y = X.gemm_int8_rows(xq, wq, torch.float32, stats=st)
    return {"kind": kind, "M": M, "N": N, "K": K, "t_float64_block_s": t_old, "t_int8_rows_s": t_new,
            "speedup": t_old / t_new, "out_int8": st["outputs_int8"] / st["outputs"], "device": device,
            "bits_differ": X.bits_differ(y, T.gemm(xq, wq, torch.float32)),
            "label": ("dev record, not a ranking number" if device == "cuda"
                      else "CPU dev box only, not a ranking number")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ks", default="1024,4096,8192")
    ap.add_argument("--M", type=int, default=256)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"),
                    help="where the timing runs (cuda: the Triton int8 kernel, a dev record, roadmap 04-14)")
    ap.add_argument("--timing-only", action="store_true", help="skip the pass rate table (device independent)")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    ks = [int(k) for k in args.ks.split(",")]
    res = {"rates": [], "timing": [], "torch": torch.__version__, "threads": args.threads, "device": args.device}
    if args.device == "cuda":
        res["gpu"] = torch.cuda.get_device_name(0)
    print("kind K rows_x rows_w rows_dy out_xW out_dyW bits_differ")
    for kind in () if args.timing_only else KINDS:
        for K in ks:
            r = rates(kind, args.M, args.N, K, seed=K)
            res["rates"].append(r)
            print(kind, K, *(f"{r[c]:.4f}" for c in ("rows_x", "rows_w", "rows_dy", "out_xW", "out_dyW")),
                  r["bits_differ"], flush=True)
    print(f"timing on {args.device} (dev only, not a ranking number)")
    for kind in ("normal", "t2"):
        t = timing(kind, 512, 512, 4096, args.reps, args.device)
        res["timing"].append(t)
        print(kind, f"float64 block {t['t_float64_block_s'] * 1e3:.1f} ms, int8 rows "
              f"{t['t_int8_rows_s'] * 1e3:.1f} ms, {t['speedup']:.2f}x, int8 outputs {t['out_int8']:.4f}",
              flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    return 1 if any(r["bits_differ"] for r in res["rates"] + res["timing"]) else 0


if __name__ == "__main__":
    sys.exit(main())
