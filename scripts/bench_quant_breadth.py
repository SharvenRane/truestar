"""Timing of Truestar's kernels for imported quantized layouts against each format's own runtime kernel,
for the locked bench pass (bench freeze until then; not run during development).

| layout | Truestar | theirs (when importable) |
|---|---|---|
| bitsandbytes int8 | affine8:g0:d127 (quant/affine.py) | bitsandbytes Linear8bitLt (threshold 0) |
| HQQ 4 bit g64 | affine4:g64 | hqq HQQLinear forward (its fastest available backend) |
| Marlin int4 g128 | int4:g128 (quant/kernels.py) | marlin.mul |

GPTQ 8 bit and EXL2 sides are not written yet: their runtimes need a Linux CUDA build (Kaggle or a
rented L4); add them there with the tensors of the Kaggle EXL2 fixture run.

Every row runs the same weights through both sides (imported from the other side's own tensors), checks
Truestar's result with its first call verdict (a) and times both with CUDA events after a warm up,
interleaved, median of `--reps`. Output: one JSON line per (layout, N, K, M).

    python scripts/bench_quant_breadth.py --out results/quant/breadth_<date>.json [--reps 50] [--only bnb,hqq]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import torch

sys.path.insert(0, "src")
from truestar.quant import affine as A          # noqa: E402
from truestar.quant import ckpt                 # noqa: E402
from truestar.quant import verify as V          # noqa: E402

SHAPES = ((4096, 4096), (11008, 4096), (4096, 11008))
MS = (1, 16, 256)


def timed(fn, reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


def rows_bnb(N, K):
    import bitsandbytes as bnb
    from bitsandbytes import functional as BF
    w = (torch.randn(N, K) * 0.02).half()
    lin = bnb.nn.Linear8bitLt(K, N, bias=False, has_fp16_weights=False, threshold=0.0)
    lin.weight = bnb.nn.Int8Params(w, requires_grad=False, has_fp16_weights=False)
    lin = lin.cuda()
    CB, SCB, _ = BF.int8_vectorwise_quant(w.cuda())
    ours = ckpt.from_bnb_int8(CB.cpu(), SCB.cpu()).to("cuda")
    return ours, (lambda x: lin(x))


def rows_hqq(N, K):
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
    lin = torch.nn.Linear(K, N, bias=False).half()
    h = HQQLinear(lin, BaseQuantizeConfig(nbits=4, group_size=64, axis=1), compute_dtype=torch.float16,
                  device="cuda")
    st = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in h.state_dict().items() if k != "bias"}
    ours, _ = ckpt.from_hqq(st)
    return ours.to("cuda"), (lambda x: h(x))


def rows_marlin(N, K):
    import marlin
    lay = marlin.Layer(K, N, groupsize=128)
    q = torch.randint(-8, 8, (N, K))
    s = (torch.rand(N, K // 128) * 0.01 + 1e-3).half()
    lin = torch.nn.Linear(K, N, bias=False).half()
    lin.weight.data = (q.float().view(N, K // 128, 128) * s.float()[:, :, None]).view(N, K).half()
    lay.pack(lin, s)
    ours = ckpt.from_marlin(lay.B, lay.s, group_size=128).to("cuda")
    lay = lay.cuda()
    return ours, (lambda x: lay(x))


SIDES = {"bnb": rows_bnb, "hqq": rows_hqq, "marlin": rows_marlin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--only", default=",".join(SIDES))
    a = ap.parse_args()
    rows = []
    for name in a.only.split(","):
        for N, K in SHAPES:
            try:
                ours, theirs = SIDES[name](N, K)
            except Exception as e:  # noqa: BLE001 (their runtime is not installed or not built here)
                rows.append({"layout": name, "N": N, "K": K, "skipped": repr(e)[:200]})
                continue
            for M in MS:
                x = torch.randn(M, K, device="cuda", dtype=torch.float16)
                y = A.quantized_matmul(x, ours)
                chk = V.check_matmul(x, ours, y)
                t_ours = timed(lambda: A.quantized_matmul(x, ours), a.reps)
                t_theirs = timed(lambda: theirs(x), a.reps)
                rows.append({"layout": name, "spec": ours.fmt.spec, "N": N, "K": K, "M": M,
                             "ours_ms": t_ours, "theirs_ms": t_theirs, "speedup": t_theirs / t_ours,
                             "verdict_a_ok": chk.ok, "gpu": torch.cuda.get_device_name(),
                             "time": time.strftime("%Y-%m-%d %H:%M:%S")})
                print(json.dumps(rows[-1]), flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
