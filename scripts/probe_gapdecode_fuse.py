"""Why a grouped query decode attention is not one fused kernel: print every Unschedulable reason.

    PYTHONPATH=src python scripts/probe_gapdecode_fuse.py
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecodeAttn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


class PlainAttn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)


def main():
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.compiler import lower as L
    orig = L.gpu_plan

    def spy(k):
        try:
            return orig(k)
        except L.Unschedulable as e:
            print("   unschedulable:", str(e)[:300])
            raise
    L.gpu_plan = spy
    dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    N = 4096
    for name, m, hk in (("gqa", DecodeAttn(), 4), ("plain", PlainAttn(), 16)):
        ex = (torch.randn(1, 16, 1, 128), torch.randn(1, hk, N, 128), torch.randn(1, hk, N, 128))
        prog = ir.import_module(m, ex, name=name)
        print(name)
        print(prog)
        cp = compile_program(prog, dev, "bfloat16")
        for e in cp.report.entries:
            if e["kind"] == "kernel":
                print("  kernel", e["name"])


if __name__ == "__main__":
    main()
