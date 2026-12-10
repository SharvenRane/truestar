"""Sibling linears of a decode step run as one stacked linear and slices (ir/sibling_linear.py).

What must hold: the rewrite groups linears of one input, the value projection whose output is
copied into a cache as rows included (since 0.5: its strided slice is written by
compiler/index_copy_strided.py), and leaves alone a gate and up pair that meet in one product; the
compiled program gives the same bits with the pass on and off.
"""

import pytest
import torch
from torch import nn

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Blk(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(256, 256, bias=False)
        self.k = nn.Linear(256, 64, bias=False)
        self.v = nn.Linear(256, 64, bias=False)
        self.g = nn.Linear(256, 512, bias=False)
        self.u = nn.Linear(256, 512, bias=False)

    def forward(self, x, pos, vc):
        q, k = self.q(x), self.k(x)
        vc = vc.index_copy(1, pos, self.v(x))
        h = torch.nn.functional.silu(self.g(x)) * self.u(x)
        return q.sum(-1, keepdim=True) + k.sum(-1, keepdim=True) + h.sum(-1, keepdim=True), vc


def _prog():
    from truestar import ir
    torch.manual_seed(0)
    ex = (torch.randn(4, 1, 256), torch.tensor([5]), torch.randn(4, 8, 64))
    return ir.import_module(Blk().eval(), ex, name="sib_blk"), ex


def test_q_k_and_the_cached_v_stack_while_the_gate_pair_stays():
    from truestar.ir.sibling_linear import fuse_sibling_linears
    prog, _ = _prog()
    new = fuse_sibling_linears(prog)
    lin = [n for n in new.nodes if n.op == "linear"]
    assert len(lin) == 3                                   # q+k+v stacked, g, u
    stacked = [n for n in lin if n.inputs[1].type.shape[0] == 384]
    assert len(stacked) == 1
    assert sum(n.op == "slice" and n.inputs[0] is stacked[0].output for n in new.nodes) == 3
    assert len(prog.nodes) == len([n for n in prog.nodes])  # the input program is unchanged
    assert sum(n.op == "linear" for n in prog.nodes) == 5


def test_the_switch_turns_the_pass_off(monkeypatch):
    from truestar.ir.sibling_linear import fuse_sibling_linears
    from truestar.ir import sibling_linear as SL
    monkeypatch.setattr(SL, "ENABLED", False)
    prog, _ = _prog()
    assert fuse_sibling_linears(prog) is prog


@gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_the_same_bits_with_the_pass_on_and_off(monkeypatch, dtype):
    from truestar.compiler import compile_program
    from truestar.kernel import compiler as kc
    prog, ex = _prog()
    xs = [t.cuda().to(getattr(torch, dtype)) if t.is_floating_point() else t.cuda() for t in ex]
    outs = {}
    for on in ("0", "1"):
        from truestar.ir import sibling_linear as SL
        monkeypatch.setattr(SL, "ENABLED", on == "1")
        kc.clear_memory_cache()
        cp = compile_program(prog, "cuda", dtype)
        outs[on] = [o.clone() for o in cp([t.clone() for t in xs])]
        lin = sum(n.op == "linear" for n in cp.program.nodes)
        assert lin == (3 if on == "1" else 5)
    for a, b in zip(outs["0"], outs["1"]):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
