"""An output over the end to end float64 bar that the derived bound accepts is named, never silent
(TS784), and every compile option reaches every part of a program chain.

The case: examples/check_model.py, a layer norm written as mean(x * x) - mean(x) ** 2 on inputs near
3000. Every correct float32 execution loses the variance's digits, so the compiled output is about
200x its float64 scale off, like eager float32, and within the bound derived from the program. The
first call accepted it with no word (2026-12-03); it now warns TS784 with the numbers and lists the
output in derived_accepts under every end to end rule that reaches the derived bound."""

import warnings

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler.runtime import DerivedBoundAcceptWarning

pytest.importorskip("numba")


class OnePassNorm(nn.Module):
    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = (x * x).mean(-1, keepdim=True) - mean * mean
        return (x - mean) * torch.rsqrt(var.clamp_min(0) + 1e-5)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = OnePassNorm()
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(self.norm(x))))


def _net(offset):
    torch.manual_seed(0)
    model = Net().eval()
    torch.manual_seed(1)
    x = offset + torch.randn(8, 32)
    return model, x, ir.import_module(model, (x,))


@pytest.mark.parametrize("end_to_end", ["auto", "bar", "derived", "noise"])
def test_an_ill_conditioned_output_accepted_by_the_derived_bound_is_named(end_to_end):
    model, x, prog = _net(3000.0)
    ref = model.double()(x.double())
    cp = compile_program(prog, "cpu", "float32", deterministic=True, end_to_end=end_to_end)
    with pytest.warns(DerivedBoundAcceptWarning, match=r"\[TS784\].*%linear_1 error") as rec:
        y = cp([x])[0]
    assert cp.verified
    rel = ((y.double() - ref).abs().max() / ref.abs().max()).item()
    assert rel > 10.0                          # far from float64: the program, not the kernels
    msg = str(rec[0].message)
    assert "truestar.check" in msg and ("derived bound" in msg or "noise bar" in msg)
    if end_to_end != "noise":                  # "noise" judges it by an independent float32 run
        rows = [r for r in cp.derived_accepts if r["output"] == "linear_1"]
        assert rows and rows[0]["error"] > 100 * rows[0]["fixed_bar"] and rows[0]["worst_ratio"] <= 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", DerivedBoundAcceptWarning)
        cp([x])                                # later calls are not checked again: no repeat


def test_a_well_conditioned_program_does_not_warn():
    _, x, prog = _net(0.0)
    cp = compile_program(prog, "cpu", "float32", deterministic=True, end_to_end="derived")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DerivedBoundAcceptWarning)
        cp([x])
    assert cp.verified and not cp.derived_accepts


class _Select(nn.Module):
    def forward(self, x):
        return x.masked_select(x > 0.3) * 2.0


def _chain():
    x = torch.randn(3, 4, 5, generator=torch.Generator().manual_seed(2))
    return ir.import_module(_Select(), (x,)), x


def test_a_chain_gets_every_option():
    from truestar.ir.split_import import ProgramChain
    prog, x = _chain()
    assert isinstance(prog, ProgramChain)
    cp = compile_program(prog, "cpu", "float32", end_to_end="derived", accept_ill_conditioned=True,
                         memory_reuse=False)
    assert cp.parts and all(p.end_to_end == "derived" for p in cp.parts)
    assert all(p.opts.accept_ill_conditioned and not p.opts.memory_reuse for p in cp.parts)
    cp([x])


def test_a_chain_refuses_same_bits_where_a_program_does():
    prog, _ = _chain()
    with pytest.raises(Exception) as e:
        compile_program(prog, "cpu", "float32", same_bits=True)
    assert "TS1330" in str(e.value) or getattr(e.value, "code", None) == "TS1330"
