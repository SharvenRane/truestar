"""Block size sweep for truestar.moe.routed's kernels on one GPU (used once to fill routed.config).

    PYTHONPATH=src python scripts/moe_routed_sweep.py [--quick]

Times the forward with the up kernel's config varied (the rest fixed), then the down kernel's, then
the backward with the weight gradient kernel's; median of 5 after 2 warm up calls. Prints the best
few of each, per dtype and shape.
"""

from __future__ import annotations

import statistics
import sys

import torch

from truestar.moe import routed as R

torch.backends.cuda.matmul.allow_tf32 = False


def tm(f, n=5):
    for _ in range(2):
        f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        f()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def data(T, E, H, I, k, dt):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(T, H, generator=g)
    w, idx = torch.softmax(torch.randn(T, E, generator=g), -1).topk(k, -1)
    gu = torch.randn(E, 2 * I, H, generator=g) / H ** 0.5
    dn = torch.randn(E, H, I, generator=g) / I ** 0.5
    return [t.to("cuda", dt) for t in (x, w, gu, dn)], idx.cuda()


def main():
    quick = "--quick" in sys.argv
    base = R.config
    shapes = [(8192, 8, 1024, 3584, 2), (8192, 64, 2048, 768, 8), (512, 64, 2048, 768, 8), (512, 8, 1024, 3584, 2)]
    for dt in (torch.bfloat16, torch.float32):
        bks = (32, 64) if dt != torch.float32 else (16, 32)
        for shp in shapes:
            T, E, H, I, k = shp
            (x, w, gu, dn), idx = data(*shp, dt)
            fl = R.flops(T, k, H, I)

            def fwd():
                return R.routed_experts(x, idx, w, gu, dn, "silu")

            def run(over, part, f):
                def cfg(*a):
                    c = {kk: (dict(v) if isinstance(v, dict) else v) for kk, v in base(*a).items()}
                    for kk, v in over.items():
                        if kk in ("BM", "BK") and part != "wg":
                            c[kk] = v
                        else:
                            c[part][kk] = v
                    return c
                R.config = cfg
                try:
                    return tm(f)
                except Exception as e:  # noqa: BLE001
                    return float("inf")
                finally:
                    R.config = base

            print(f"== {str(dt)[6:]} T{T} E{E} H{H} I{I} k{k}: default fwd {tm(fwd):.3f} ms "
                  f"({fl / tm(fwd) / 1e9:.1f} TF/s)", flush=True)
            for part in ("up", "rows"):
                res = []
                for bm in (64, 128):
                    for bk in bks:
                        for bn in (32, 64, 128):
                            for wp in (4, 8):
                                for st in (2, 3, 4):
                                    if quick and st == 4:
                                        continue
                                    o = dict(BM=bm, BK=bk, BN=bn, num_warps=wp, num_stages=st)
                                    res.append((run(o, part, fwd), o))
                res.sort(key=lambda r: r[0])
                print(f"  {part}:", "; ".join(f"{t:.3f} {o}" for t, o in res[:4]), flush=True)
            ls = [t.clone().requires_grad_(True) for t in (x, w, gu, dn)]
            out = R.routed_experts(ls[0], idx, ls[1], ls[2], ls[3], "silu")
            g = torch.ones_like(out)

            def bwd():
                torch.autograd.grad(out, ls, g, retain_graph=True)
            res = []
            for bm in (64, 128):
                for bn in (64, 128):
                    for bk in bks:
                        for wp in (4, 8):
                            for st in (2, 3):
                                o = dict(BM=bm, BN=bn, BK=bk, num_warps=wp, num_stages=st)
                                res.append((run(o, "wg", bwd), o))
            res.sort(key=lambda r: r[0])
            print(f"  bwd default {tm(bwd):.3f}; wg:", "; ".join(f"{t:.3f} {o}" for t, o in res[:4]), flush=True)


if __name__ == "__main__":
    main()
