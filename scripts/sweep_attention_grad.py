"""Block table sweep for attention_grad (compiler/attention_bwd.py) on the training benchmark shapes.

    PYTHONPATH=src python scripts/sweep_attention_grad.py --cases llama94m,amp_llama,amp_tel --dtypes float32,bfloat16

For each case and dtype: torch's SDPA backward, Truestar's current table, then each kernel's
(BM, BN, warps) swept with the others at their current best, at each stage count of --stages (one
count for both gradient kernels; the stage count never changes a sum's order). Prints JSON lines;
the last line per case is the best table found.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from truestar.compiler import attention_bwd as AB  # noqa: E402
from truestar.ir.attention_grad import reference_grad  # noqa: E402

CASES = {"llama94m": (8, 16, 512, 64, True), "amp_llama": (8, 8, 256, 64, True), "amp_tel": (32, 8, 256, 64, False),
         # the S3 bench rows (16384 tokens): D64 16 heads, D128 8 heads
         "s3_d64_2048c": (8, 16, 2048, 64, True), "s3_d64_2048f": (8, 16, 2048, 64, False),
         "s3_d128_4096c": (4, 8, 4096, 128, True), "s3_d128_1024f": (16, 8, 1024, 128, False)}


def timed(fn, reps=15):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def run(case, dtn, grid, kerns, stage_list):
    B, H, T, D, causal = CASES[case]
    dt = getattr(torch, dtn)
    g = torch.Generator().manual_seed(0)
    q, k, v, do = (torch.randn((B, T, H, D), generator=g).cuda().to(dt).transpose(1, 2) for _ in range(4))
    do = do.contiguous()
    scale = D ** -0.5
    o = F.scaled_dot_product_attention(q, k, v, is_causal=causal).contiguous()
    ql, kl, vl = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ot = F.scaled_dot_product_attention(ql, kl, vl, is_causal=causal)
    tb = timed(lambda: torch.autograd.grad(ot, (ql, kl, vl), do, retain_graph=True))
    ref = reference_grad(*(t[:1, :2].double() for t in (q, k, v, do)), scale, causal)   # two heads of row 0
    tg = torch.autograd.grad(ot, (ql, kl, vl), do, retain_graph=True)
    head = {"case": case, "dtype": dtn, "shape": [B, H, T, D], "causal": causal, "torch_ms": round(tb, 4),
            "torch_err": [float((x.double() - r).norm() / r.norm()) for x, r in zip((x[:1, :2] for x in tg), ref)]}
    prec = AB.precision(dt, False)
    head["prec"] = prec
    best = dict(AB.configs(D, dt, prec))
    best_ns = AB.stages(D, dt, AB._smem_per_block(q.device), prec)

    def total(cfg, ns):
        return timed(lambda: AB._triton(q, k, v, o, do, scale, causal, False, cfg=cfg, num_stages=ns))
    cur = total(best, best_ns)
    head["truestar_now_ms"] = round(cur, 4)
    head["stages_now"] = best_ns
    print(json.dumps(head), flush=True)
    best_ms = cur
    for kern in kerns:
        rows = []
        for c, ns in itertools.product(grid, stage_list):
            cfg = dict(best)
            cfg[kern] = c
            try:
                ms = total(cfg, ns)
            except Exception as e:  # noqa: BLE001 (out of resources)
                rows.append({"cfg": c, "stages": ns, "err": type(e).__name__})
                continue
            rows.append({"cfg": c, "stages": ns, "ms": round(ms, 4)})
            if ms < best_ms * 0.99:
                best_ms, best, best_ns = ms, cfg, ns
        ok = sorted([r for r in rows if "ms" in r], key=lambda r: r["ms"])
        print(json.dumps({"case": case, "dtype": dtn, "kernel": kern, "top": ok[:5],
                          "failed": len(rows) - len(ok)}), flush=True)
    got = AB._triton(q, k, v, o, do, scale, causal, False, cfg=best, num_stages=best_ns)
    again = AB._triton(q, k, v, o, do, scale, causal, False, cfg=best, num_stages=best_ns)
    err = [float((x.double() - r).norm() / r.norm()) for x, r in zip((x[:1, :2] for x in got), ref)]
    print(json.dumps({"case": case, "dtype": dtn, "best": best, "stages": best_ns, "best_ms": round(best_ms, 4),
                      "err": err, "repeat_bitwise": bool(torch.equal(got, again))}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="llama94m,amp_llama,amp_tel")
    ap.add_argument("--dtypes", default="float32,bfloat16")
    ap.add_argument("--kernels", default="kv,q,rowstats")
    ap.add_argument("--stages", default="1,2,3")
    a = ap.parse_args()
    grid = [(bm, bn, w) for (bm, bn), w in itertools.product(
        ((32, 32), (32, 64), (64, 32), (64, 64), (128, 64), (64, 128), (128, 32), (32, 128)), (4, 8))]
    kerns = a.kernels.split(",")
    stage_list = [int(x) for x in a.stages.split(",")]
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}), flush=True)
    for case in a.cases.split(","):
        for dtn in a.dtypes.split(","):
            try:
                run(case, dtn, grid, kerns, stage_list)
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"case": case, "dtype": dtn, "failed": f"{type(e).__name__}: {str(e)[:300]}"}))


if __name__ == "__main__":
    main()
