"""ir.autodiff.PW_GRAD16 (ir/autodiff.py _pw_grad16, PLAN_06 M9 fix b): off by default, the cotangent of a
pointwise op keeps its value's dtype; with 1 the float32 cotangent of a pointwise op that reads a 16 bit
operand is rounded to that dtype before the op's rule runs. The switch waits on the owner (bits change),
so the default must stay off and give the program it gave before."""

from __future__ import annotations

import torch
from torch import nn

from truestar import ir


class _Rope(nn.Module):
    """A 16 bit product times a float32 table (the rotary embedding of a mixed precision step)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("cos", torch.linspace(0.1, 1.0, 8))

    def forward(self, x):
        return (x.to(torch.bfloat16) * 2).float() * 0 + (x.to(torch.bfloat16) * self.cos)


def _grad(monkeypatch, value):
    if value is None:
        monkeypatch.setattr("truestar.ir.autodiff.PW_GRAD16", False)
    else:
        monkeypatch.setattr("truestar.ir.autodiff.PW_GRAD16", value != "0")
    prog = ir.import_module(_Rope(), (torch.randn(4, 8),))
    return ir.grad(prog, [v.name for v in prog.inputs], seed="ones")


def _bf16_casts_of_float32(g):
    return [n for n in g.nodes if n.op == "cast" and n.attrs.get("dtype") == torch.bfloat16
            and n.inputs[0].type.dtype == torch.float32]


def test_off_by_default_and_on_rounds_the_pointwise_cotangent(monkeypatch):
    off = _grad(monkeypatch, None)
    zero = _grad(monkeypatch, "0")
    on = _grad(monkeypatch, "1")
    assert off.op_counts() == zero.op_counts()
    assert len(_bf16_casts_of_float32(on)) > len(_bf16_casts_of_float32(off))
    x = torch.randn(4, 8, dtype=torch.float64)
    a, b = ir.run(off, x), ir.run(on, x)
    assert all(torch.isfinite(t).all() for t in b)
    # the forward output is the same program either way
    assert torch.equal(a[0], b[0])
