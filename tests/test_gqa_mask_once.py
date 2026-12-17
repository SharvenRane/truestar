"""Grouped query attention layers that share one attention mask split it once (ir/importer.py
``_gqa_grouped``): before 2026-12-10 every layer emitted its own reshape of the mask, so a bool mask got
one cast to the float form kernels load per layer (eight small launches in a gptfast decode step)."""

import torch
import torch.nn.functional as F
from torch import nn

from truestar import ir
from truestar.compiler import compile_program


class Layers(nn.Module):
    def forward(self, q, k, v, mask):
        o = q
        for _ in range(3):
            o = F.scaled_dot_product_attention(o, k, v, attn_mask=mask, enable_gqa=True)
        return o


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(2, 8, 1, 16, generator=g, dtype=torch.float64)
    k = torch.randn(2, 2, 40, 16, generator=g, dtype=torch.float64)
    v = torch.randn(2, 2, 40, 16, generator=g, dtype=torch.float64)
    mask = torch.zeros(1, 1, 1, 40, dtype=torch.bool)
    mask[..., :23] = True
    return q, k, v, mask


def test_layers_share_one_split_and_one_cast_of_the_mask():
    q, k, v, mask = _inputs()
    prog = ir.import_module(Layers(), (q, k, v, mask), name="gqa_mask_once")
    m = prog.inputs[3]
    readers = [n for n in prog.nodes if any(x is m for x in n.inputs)]
    assert len(readers) == 1 and readers[0].op == "reshape"
    att = [n for n in prog.nodes if n.op == "attention"]
    assert len(att) == 3 and len({id(n.inputs[3]) for n in att}) == 1
    cp = compile_program(prog, "cpu", "float32")
    assert sum(s.kind == "adapter" for _, s in cp.plan.all_steps()) <= 1
    got = cp([t.float() for t in (q, k, v)] + [mask])[0]
    want = Layers()(q, k, v, mask)
    assert ((got.double() - want).abs().max() / want.abs().max()).item() < 1e-5
