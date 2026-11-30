"""nonzero, masked_select and argwhere as a chain of programs split at the op (ir/split_import.py):
values equal torch's in float64, every count from 0 to all entries, bitwise reruns, compiled CPU
parts, refusals (TS861 for dynamic shapes, TS862 for a CUDA graph capture)."""

import pytest
import torch

from truestar import ir
from truestar.ir.core import UnsupportedOpError
from truestar.ir.split_import import ProgramChain

F64 = torch.float64


class _Call(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


FNS = {
    "nonzero_sum": lambda x: x.flatten()[torch.nonzero(x.flatten() > 0)[:, 0]].sum(),
    "masked_select_sum": lambda x: x.masked_select(x > 0).sum(),
    "masked_select_values": lambda x: x.masked_select(x > 0.3) * 2.0,
    "nonzero_coords": lambda x: torch.nonzero(x > 0).to(x.dtype) + 1.0,
    "argwhere": lambda x: torch.argwhere(x < -0.2).to(x.dtype),
    "two_splits": lambda x: x.masked_select(x > 0).sum() + x.masked_select(x < 0).abs().max(),
    "after_and_before": lambda x: (x * 3).masked_select(x.flip(0) > 0).mean() + x.exp().sum(),
}


@pytest.mark.parametrize("name", sorted(FNS))
def test_the_chain_equals_torch_float64_at_every_count(name):
    fn = FNS[name]
    x = torch.randn(3, 4, 5, generator=torch.Generator().manual_seed(1), dtype=F64)
    prog = ir.import_module(_Call(fn), (x,))
    assert isinstance(prog, ProgramChain)
    for k, t in enumerate([x, -x, x.abs() + 1.0, torch.zeros_like(x), torch.randn(3, 4, 5, dtype=F64)]):
        if name == "two_splits" and (t > 0).all() | (t < 0).all() | (t == 0).all():
            continue                      # torch itself raises on max of an empty selection
        if name == "after_and_before" and not (t.flip(0) > 0).any():
            continue                      # mean of nothing: NaN in torch, checked below
        want = fn(t)
        got = ir.run(prog, t)[0]
        assert got.shape == want.shape, (name, k, got.shape, want.shape)
        assert torch.equal(got.to(want.dtype), want) or (got - want).abs().max() <= 1e-12 * want.abs().max(), (name, k)


def test_an_empty_selection_has_torchs_shape_and_value():
    fn = FNS["masked_select_values"]
    x = torch.zeros(3, 4, dtype=F64)
    prog = ir.import_module(_Call(fn), (torch.randn(3, 4, dtype=F64),))
    got = ir.run(prog, x)[0]
    assert got.shape == (0,) and fn(x).shape == (0,)
    mean = ir.import_module(_Call(lambda t: t.masked_select(t > 5).mean()), (torch.randn(3, 4, dtype=F64),))
    assert torch.isnan(ir.run(mean, x)[0]) and torch.isnan(x.masked_select(x > 5).mean())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_compiled_parts_are_bitwise_on_rerun(device):
    from truestar.compiler import compile_program

    x = torch.randn(3, 4, 5, generator=torch.Generator().manual_seed(2), dtype=F64)
    prog = ir.import_module(_Call(FNS["masked_select_values"]), (x,))
    cp = compile_program(prog, device, "float32")
    for t in (x, -x, torch.zeros_like(x)):
        a, b = (cp([t.float().to(device)])[0].cpu() for _ in range(2))
        want = FNS["masked_select_values"](t)
        assert torch.equal(a, b) and a.shape == want.shape
        assert (a.double() - want).abs().max() <= 1e-6 * max(want.abs().max().item(), 1.0) if want.numel() else True
    with pytest.raises(UnsupportedOpError) as e:
        cp.graphed()
    assert e.value.code == "TS862"


def test_dynamic_shapes_are_refused_with_ts861():
    x = torch.randn(4, 5, dtype=F64)
    B = torch.export.Dim("B", min=2, max=16)
    with pytest.raises(UnsupportedOpError) as e:
        ir.import_module(_Call(FNS["masked_select_sum"]), (x,), dynamic_shapes=({0: B},))
    assert e.value.code == "TS861" and "chain of programs" in str(e.value)


def test_an_empty_selection_where_the_rest_is_undefined_raises_as_torch_does():
    fn = FNS["two_splits"]
    x = torch.randn(3, 4, 5, generator=torch.Generator().manual_seed(1), dtype=F64)
    prog = ir.import_module(_Call(fn), (x,))
    with pytest.raises(RuntimeError):
        fn(x.abs() + 1)                     # torch: max of an empty selection
    with pytest.raises(UnsupportedOpError, match="selected nothing"):
        ir.run(prog, x.abs() + 1)
