"""attention_grad (compiler/attention_bwd.py) against torch's SDPA backward, one layer's shapes.

    PYTHONPATH=src python scripts/bench_attention_grad.py --B 8 --H 16 --T 512 --D 64 --dtype bfloat16 --sweep

Times each kernel (row statistics, dk and dv, dq) with the default block table, the whole op, and
torch's ``scaled_dot_product_attention`` backward (its default backend for the dtype), and prints
the error of each against float64. ``--sweep`` times every candidate block config of each kernel
in turn (each config is a fixed function of the shapes once chosen; the sweep is how the table in
``configs`` was picked) at 1 and 2 stages.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import truestar_bench_det as DET  # noqa: E402
import truestar_bench_lock as BL  # noqa: E402

from truestar.compiler import attention_bwd as AB  # noqa: E402
from truestar.ir.attention_grad import reference_grad  # noqa: E402

ORDER = ["rowstats", "q", "kv"]


def timed(fn, reps=20):
    BL.require("a kernel time")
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


def per_kernel(call, reps=8):
    per = []
    for _ in range(reps):
        ev = []
        call(ev)
        torch.cuda.synchronize()
        per.append([ev[i].elapsed_time(ev[i + 1]) for i in range(3)])
    per.sort(key=sum)
    return dict(zip(ORDER, (round(x, 4) for x in per[len(per) // 2])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--noncausal", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--kernels", default="kv,q")
    ap.add_argument("--det-baseline", action="store_true",
                    help="add the informational row 'best deterministic baseline': torch's SDPA backward, eager and "
                         "through torch.compile max-autotune, under torch.use_deterministic_algorithms (child process)")
    ap.add_argument("--deterministic", action="store_true", help="the child of --det-baseline")
    a = ap.parse_args()
    if a.deterministic:
        det_child(a)
        return
    with BL.timed_region("attention_grad kernels"):      # every part of this script is timed
        run(a)
    if a.det_baseline:
        # informational: the gate stays torch_sdpa_bwd_ms above
        r = DET.run_child(__file__, ["--deterministic", "--B", a.B, "--H", a.H, "--T", a.T, "--D", a.D, "--dtype", a.dtype])
        arms = {d["arm"]: d for d in r["rows"]}
        name, ms = DET.best({k: d.get("ms") for k, d in arms.items()})
        print(json.dumps({DET.COLUMN: {"arm": name, "ms": ms, "arms": arms, "error": r["error"]}}), flush=True)
    print(json.dumps({"lock": BL.summary()}), flush=True)


def det_child(a):
    """torch's SDPA backward under deterministic settings, one DETROW per arm."""
    info = DET.enable()
    dt = getattr(torch, a.dtype)
    g = torch.Generator().manual_seed(0)
    shp = (a.B, a.T, a.H, a.D)
    q, k, v, do = (torch.randn(shp, generator=g).cuda().to(dt).transpose(1, 2) for _ in range(4))
    do = do.contiguous()

    def sdpa(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    for arm, fwd in (("eager", lambda: sdpa), ("compile max-autotune", lambda: torch.compile(sdpa, mode="max-autotune"))):
        def run_arm():
            ql, kl, vl = (t.detach().clone().requires_grad_() for t in (q, k, v))
            ot = fwd()(ql, kl, vl)

            def tb():
                return torch.autograd.grad(ot, (ql, kl, vl), do, retain_graph=True)
            same = DET.same_bits(tb, 3)
            with BL.timed_region(f"deterministic {arm} SDPA backward", warm=tb):
                return round(timed(tb), 4), same
        got, err = DET.attempt(arm, run_arm)
        DET.emit({"arm": arm, "ms": got and got[0], "runs_bitwise_equal": got and got[1], "error": err, "settings": info})


def run(a):
    dt = getattr(torch, a.dtype)
    causal = not a.noncausal
    g = torch.Generator().manual_seed(0)
    shp = (a.B, a.T, a.H, a.D)
    q, k, v, do = (torch.randn(shp, generator=g).cuda().to(dt).transpose(1, 2) for _ in range(4))
    do = do.contiguous()
    scale = a.D ** -0.5
    o = F.scaled_dot_product_attention(q, k, v, is_causal=causal).contiguous()
    res = {"gpu": torch.cuda.get_device_name(), "shape": [a.B, a.H, a.T, a.D], "dtype": a.dtype, "causal": causal,
           "stages": AB.stages(a.D, dt, AB._smem_per_block(q.device))}
    ql, kl, vl = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ot = F.scaled_dot_product_attention(ql, kl, vl, is_causal=causal)

    def tb():
        torch.autograd.grad(ot, (ql, kl, vl), do, retain_graph=True)
    res["torch_sdpa_bwd_ms"] = round(timed(tb), 4)
    res["truestar_ms"] = round(timed(lambda: AB._triton(q, k, v, o, do, scale, causal, False)), 4)
    res["truestar_kernels_ms"] = per_kernel(lambda ev: AB._triton(q, k, v, o, do, scale, causal, False, events=ev))
    got = AB._triton(q, k, v, o, do, scale, causal, False)
    tg = torch.autograd.grad(ot, (ql, kl, vl), do, retain_graph=True)
    if a.B * a.H * a.T * a.T <= 2 ** 28:
        ref = reference_grad(*(t.double() for t in (q, k, v, do)), scale, causal)
        res["rel_err_truestar"] = [float((x.double() - r).norm() / r.norm()) for x, r in zip(got, ref)]
        res["rel_err_torch"] = [float((x.double() - r).norm() / r.norm()) for x, r in zip(tg, ref)]
    print(json.dumps(res), flush=True)
    if not a.sweep:
        return
    base = AB.configs(a.D, dt)
    for kern in a.kernels.split(","):
        rows = []
        for bm, bn, w, ns in itertools.product((32, 64, 128), (32, 64, 128), (4, 8), (1, 2)):
            cfg = dict(base)
            cfg[kern] = (bm, bn, w)
            try:
                r = per_kernel(lambda ev: AB._triton(q, k, v, o, do, scale, causal, False, cfg=cfg, events=ev,
                                                     num_stages=ns))
            except Exception as e:  # noqa: BLE001 (out of shared memory and the like)
                rows.append({"cfg": [bm, bn, w, ns], "error": type(e).__name__})
                continue
            rows.append({"cfg": [bm, bn, w, ns], "ms": r[kern]})
        ok = sorted([r for r in rows if "ms" in r], key=lambda r: r["ms"])
        print(json.dumps({"kernel": kern, "best": ok[:8], "failed": len(rows) - len(ok)}), flush=True)


if __name__ == "__main__":
    main()
