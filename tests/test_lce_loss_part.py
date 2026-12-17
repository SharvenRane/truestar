"""The mean loss of the compiled linear cross entropy as a declared part of its own (fused_ce
``_linear_triton``): ``torch.sum(nll, dim=0, out=total)`` then ``torch.div(total, count, out=mean)``
inside ``branched.declare``, so in a branched replay the products after the step wait for its
gradients and not for its loss.

The rules under test: the out forms give the bits of ``nll.sum() / count`` they replace, and a
branched repeat graph of a training step still gives the plain call's loss and state bit for bit.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.train.compiled import CompiledTrainStep

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("n", [1, 64, 512, 2040, 4097, 100000])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_out_forms_are_the_bits_of_the_sum_over_the_count(n, dtype):
    g = torch.Generator(device="cuda").manual_seed(n)
    nll = torch.randn(n, device="cuda", dtype=dtype, generator=g).abs() * 3
    count = torch.tensor(float(max(n - 3, 1)), device="cuda", dtype=dtype)
    want = nll.sum() / count
    total = torch.empty((), dtype=dtype, device="cuda")
    mean = torch.empty((), dtype=dtype, device="cuda")
    torch.sum(nll, dim=0, out=total)
    torch.div(total, count, out=mean)
    assert torch.equal(mean, want)


def _mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10)).eval()


@cuda
def test_a_branched_repeat_graph_keeps_the_plain_loss_and_state():
    model = _mlp()

    def step():
        prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
        return T.build_train_step(prog, T.CrossEntropy(), T.AdamW(1e-3, weight_decay=0.01), params=model)

    g = torch.Generator().manual_seed(2)
    x, y = torch.randn(64, 32, generator=g).cuda(), torch.randint(0, 10, (64,), generator=g).cuda()
    one = CompiledTrainStep(step(), "cuda", graph=False)
    rep = CompiledTrainStep(step(), "cuda", graph=True, branched=True, repeat=5)
    for _ in range(4):
        head = rep(x, y, lr=1e-3)
        for _ in range(5):
            want = one(x, y, lr=1e-3)
    assert rep._g is not None and rep.branch_summary is not None
    assert torch.equal(head[0].cpu(), want[0].cpu())
    sa, sb = one.carried_state(), rep.carried_state()
    for k in sa:
        assert torch.equal(sa[k].cpu(), sb[k].cpu()), k


@cuda
def test_with_the_products_parts_off_the_loss_is_a_unit_of_its_own_at_the_s6_shape(monkeypatch):
    """The S6 MLP (256, 512, 512, 10, batch 64), TRUESTAR_LCE_PARTS=0, 20 steps in one branched graph:
    the loss parts add units, with the same nodes and bits. Not every step's part is taken: torch's
    reduce kernel passes a parameter block of 131 words, and a word that holds a stale value inside a
    device allocation outside the declared tensors makes branched._declared_covers refuse that
    step's part (the strict side: that step stays one unit). Measured on an L40S, torch 2.15: 197 of
    200 parts taken. Fails before: the loss was in each step's one chain."""
    from truestar.compiler import fused_ce as FC
    monkeypatch.setenv("TRUESTAR_LCE_PARTS", "0")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)).eval()
    g = torch.Generator().manual_seed(3)
    x, y = torch.randn(64, 256, generator=g).cuda(), torch.randint(0, 10, (64,), generator=g).cuda()
    got = {}
    for on in (True, False):
        if not on:
            monkeypatch.setattr(FC, "_declare_loss", lambda reads, writes: FC._Nothing())
        prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 256),), dynamic_shapes=({0: Dim("B", max=128)},))
        st = T.build_train_step(prog, T.CrossEntropy(), T.AdamW(1e-3, weight_decay=0.01), params=model)
        cs = CompiledTrainStep(st, "cuda", graph=True, branched=True, repeat=20)
        losses = [cs(x, y, lr=1e-3)[0].item() for _ in range(4)]
        got[on] = (cs.branch_summary, losses)
    (s1, l1), (s0, l0) = got[True], got[False]
    assert s1["nodes"] == s0["nodes"] and s1["units"] - s0["units"] >= 10, (s1, s0)
    assert l1 == l0
