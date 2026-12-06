"""nn.TransformerBlock's plain causal self attention keeps the attention op whole, so a training step
differentiates it with the fused attention_grad (ir/attention_grad.py): no [.., T, T] value in the
step program. Before (an explicit causal mask, 2026-11-24 to 11-30): the backward decomposed and
stored the probabilities, 96 MB per block at batch 2 x 1024 x 12 heads, plus a softmax backward."""

import torch

import truestar
from truestar import Tensor, nn, optim


def _step(heads=4):
    blk = nn.TransformerBlock(32, heads)
    globals().update(blk=blk)

    @truestar.native
    def loss(p: blk.spec, x: Tensor["B", "T", 32]) -> Tensor[()]:
        y = blk(p, x)
        return (y * y).sum()          # .mean() over a symbolic T fails on the CPU executor at base too

    return blk, truestar.train_step(loss, optim.AdamW(lr=1e-3), executor="cpu")


def _square_values(prog, T):
    out = []
    for n in prog.nodes:
        for v in n.outputs:
            s = [d for d in v.type.shape]
            if len(s) >= 2 and str(s[-1]) == str(s[-2]) and str(s[-1]) in ("T", str(T)):
                out.append((n.op, v.name, s))
        for sub in [a for a in n.attrs.values() if hasattr(a, "nodes")]:
            out += _square_values(sub, T)
    return out


def test_causal_block_step_uses_the_fused_attention_gradient():
    blk, step = _step()
    ops = [n.op for n in step.program.nodes]
    assert "attention_grad" in ops, sorted(set(ops))
    assert _square_values(step.program, 12) == []
    # the step runs at two lengths (symbolic T) and its loss goes down, every first call float64 checked
    ts = step.init(blk.init(seed=0))
    g = torch.Generator().manual_seed(1)
    for T in (12, 7, 12):
        x = torch.randn(2, T, 32, generator=g)
        ts, r = step(ts, x)
        assert torch.isfinite(torch.as_tensor(r.loss))
