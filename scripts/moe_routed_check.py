"""Quick check of truestar.moe.routed on CUDA: float64 error forward and backward, two runs bitwise.

    PYTHONPATH=src python scripts/moe_routed_check.py [T E H I k]
"""

from __future__ import annotations

import sys

import torch

from truestar.moe import routed as R
from truestar.moe.experts import grouped_experts_unchecked as reference_experts

torch.backends.cuda.matmul.allow_tf32 = False


def args(T, E, H, I, k, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g, dtype=torch.float64)
    logits = torch.randn(T, E, generator=g, dtype=torch.float64)
    w, idx = torch.softmax(logits, -1).topk(k, -1)
    w = w / w.sum(-1, keepdim=True)
    gu = torch.randn(E, 2 * I, H, generator=g, dtype=torch.float64) / H ** 0.5
    dn = torch.randn(E, H, I, generator=g, dtype=torch.float64) / I ** 0.5
    return x, idx, w, gu, dn


def rel(a, b):
    return ((a.double().cpu() - b).abs().max() / b.abs().max()).item()


def main():
    T, E, H, I, k = (int(v) for v in sys.argv[1:6]) if len(sys.argv) > 5 else (300, 8, 128, 96, 2)
    x, idx, w, gu, dn = args(T, E, H, I, k, torch.float64)
    dout = torch.randn(T, H, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    leaves = [t.clone().requires_grad_(True) for t in (x, w, gu, dn)]
    ref = reference_experts(leaves[0], idx, leaves[1], leaves[2], leaves[3], torch.nn.functional.silu)
    ref.backward(dout)
    rg = [t.grad for t in leaves]
    for act in R.ACTS:
        for dt in (torch.float32, torch.bfloat16):
            def run():
                ls = [t.to("cuda", dt).requires_grad_(True) for t in (x, w, gu, dn)]
                o = R.routed_experts(ls[0], idx.cuda(), ls[1], ls[2], ls[3], act)
                o.backward(dout.to("cuda", dt))
                return [o.detach()] + [t.grad for t in ls]
            a, b = run(), run()
            same = all(torch.equal(p, q) for p, q in zip(a, b))
            if act == "silu":
                errs = [rel(a[0], ref.detach())] + [rel(p, q) for p, q in zip(a[1:], rg)]
            else:
                ls = [t.clone().requires_grad_(True) for t in (x, w, gu, dn)]
                r2 = reference_experts(ls[0], idx, ls[1], ls[2], ls[3], R.act_fn(act))
                r2.backward(dout)
                errs = [rel(a[0], r2.detach())] + [rel(p, t.grad) for p, t in zip(a[1:], ls)]
            print(act, str(dt), "bitwise" if same else "NOT BITWISE", " ".join(f"{e:.2e}" for e in errs))


if __name__ == "__main__":
    main()
