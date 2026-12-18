"""Weights read into L2 on a second stream ahead of the product that needs them (compiler/weight_warm.py):
a decode layer's output projection weight is read during the KV cache writes and the attention that
come between the q, k, v product and it. Reads only, so the outputs keep their bits."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
LAYERS, B, H, HD, NMAX = 3, 8, 8, 128, 256
DIM = H * HD


class _Dec(nn.Module):
    """LAYERS decode layers: q (and k, v) product, two KV cache writes, attention, output product."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(11)
        P = lambda *s: nn.Parameter(torch.randn(*s, generator=g) / 32, requires_grad=False)  # noqa: E731
        self.wq = nn.ParameterList([P(DIM, DIM) for _ in range(LAYERS)])
        self.wo = nn.ParameterList([P(DIM, DIM) for _ in range(LAYERS)])
        self.register_buffer("causal", torch.ones(NMAX, NMAX, dtype=torch.bool).tril())

    def forward(self, x, pos, *caches):
        mask = self.causal.index_select(0, pos).view(1, 1, 1, NMAX)
        new = []
        for i in range(LAYERS):
            q = F.linear(x, self.wq[i]).view(B, 1, H, HD).transpose(1, 2)
            kc = caches[2 * i].index_copy(2, pos, q)
            vc = caches[2 * i + 1].index_copy(2, pos, q * 0.5)
            o = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask)
            x = x + F.linear(o.transpose(1, 2).reshape(B, 1, DIM), self.wo[i])
            new += [kc, vc]
        return (x,) + tuple(new)


def _compiled():
    from truestar import ir
    from truestar.compiler import compile_program
    g = torch.Generator().manual_seed(5)
    x = torch.randn(B, 1, DIM, generator=g)
    caches = [torch.randn(B, H, NMAX, HD, generator=g) for _ in range(2 * LAYERS)]
    ex = [x, torch.tensor([7])] + caches
    prog = ir.import_module(_Dec().eval(), tuple(ex), name="warm_dec")
    cp = compile_program(prog, "cuda", "bfloat16")
    return cp, [t.cuda() for t in ex[:2]] + [c.cuda().to(torch.bfloat16) for c in caches]


def _run(on: bool, graphed: bool):
    from truestar.compiler import weight_warm as WW
    old = WW.WARM
    WW.WARM = on
    try:
        cp, xs = _compiled()
        f = cp.graphed() if graphed else cp
        outs = []
        for p in (7, 8, 9, 9):
            xs[1].fill_(p)
            outs = [o.clone() for o in f(xs)]
        torch.cuda.synchronize()
        return cp, outs
    finally:
        WW.WARM = old


@gpu
def test_a_decode_plan_reads_the_output_weights_ahead():
    from truestar.compiler import weight_warm as WW
    cp, _ = _run(True, graphed=False)
    plan = WW.warm_plan(cp.plan)
    assert plan, "no stretch before a large product was found"
    sizes = sorted({w.nbytes for ws in plan.values() for w in ws})
    assert sizes == [DIM * DIM * 2], sizes      # the bfloat16 output projection weights
    assert len(plan) == LAYERS, sorted(plan)


@gpu
@pytest.mark.parametrize("graphed", [False, True])
def test_reading_weights_ahead_keeps_the_bits(graphed):
    _, off = _run(False, graphed)
    _, on = _run(True, graphed)
    assert len(off) == len(on)
    for a, b in zip(off, on):
        assert torch.equal(a.view(torch.int16) if a.dtype == torch.bfloat16 else a,
                           b.view(torch.int16) if b.dtype == torch.bfloat16 else b)


@gpu
def test_each_layer_launches_a_warm_read():
    from truestar.compiler import weight_warm as WW
    old = WW.WARM
    WW.WARM = True
    try:
        cp, xs = _compiled()
        cp(xs)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            cp(xs)
            torch.cuda.synchronize()
    finally:
        WW.WARM = old
    # kernels only (the profiler also lists each launch call and its correlation under the same name)
    names = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    # at least one per layer (torch's profiler may list one Triton launch under more than one record)
    assert sum('ts_l2_warm' in n for n in names) >= LAYERS, [n for n in names if 'warm' in n]
