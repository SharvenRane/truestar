"""A reduction over neighbouring static dims runs as one axis (compiler/lower.py _reduce_runs,
2026-11-30): a batch norm's weight gradient over (N, H, W) was one kernel per reduced dim.

Scope (2026-12-01): TRUESTAR_REDUCE_MERGE and REDUCE_MERGE_MAX govern the lowering of a sum, and of a
mean whose reduced dims include the first one. A mean over neighbouring dims after the first imports
as ONE mean over their flattened size (ir/importer.py image_mean, shapes03 and shapes03b): one axis
whether the sizes are fixed or symbolic, so a program over images of any size has the static
compile's bits by construction; the switch has nothing left to merge there."""

import pytest
import torch

from truestar import ir
from truestar.compiler import compile_program


class _SumNHW(torch.nn.Module):
    def forward(self, x):
        return (x * x).sum((0, 2, 3))


class _SumHW(torch.nn.Module):
    def forward(self, x):
        return x.sum((2, 3))


class _MeanNC(torch.nn.Module):
    """A mean over the first two dims: the importer keeps it a mean over two dims, so the lowering's
    merge rule decides its kernels."""

    def forward(self, x):
        return x.mean((0, 1))


class _MeanHW(torch.nn.Module):
    def forward(self, x):
        return x.mean((2, 3))


class _MeanCH(torch.nn.Module):
    def forward(self, x):
        return x.mean((1, 2))


def _compiled(m, x, monkeypatch, merge):
    monkeypatch.setenv("TRUESTAR_REDUCE_MERGE", "1" if merge else "0")
    prog = ir.import_module(m.eval(), (x,))
    return compile_program(prog, "cpu", "float32")


@pytest.mark.parametrize("mod", [_SumNHW, _MeanNC])
def test_neighbouring_dims_reduce_in_one_kernel(mod, monkeypatch):
    """Fails before: three kernels for (N, H, W), two for (N, C)."""
    x = torch.randn(4, 8, 14, 14, generator=torch.Generator().manual_seed(0))
    merged = _compiled(mod(), x, monkeypatch, True)
    apart = _compiled(mod(), x, monkeypatch, False)
    assert merged.num_kernels == apart.num_kernels - 1
    want = mod()(x.double())
    for cp in (merged, apart):
        got = cp([x])[0]
        assert torch.allclose(got.double(), want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mod", [_MeanHW, _MeanCH])
def test_a_mean_over_trailing_neighbouring_dims_is_one_flat_mean(mod, monkeypatch):
    """The image mean: one mean over the flattened dims at import, so one reduction kernel with the
    switch on or off, and the same bits either way (one axis, one order)."""
    x = torch.randn(4, 8, 14, 14, generator=torch.Generator().manual_seed(1))
    prog = ir.import_module(mod().eval(), (x,))
    assert [n.op for n in prog.nodes].count("mean") == 1
    merged = _compiled(mod(), x, monkeypatch, True)
    apart = _compiled(mod(), x, monkeypatch, False)
    assert merged.num_kernels == apart.num_kernels
    assert torch.equal(merged([x])[0], apart([x])[0])
    assert torch.allclose(merged([x])[0].double(), mod()(x.double()), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mod", [_SumHW, _MeanNC])
def test_a_long_merged_row_stays_apart(mod, monkeypatch):
    """A run over more than REDUCE_MERGE_MAX terms keeps one axis per kernel (a loss's mean over
    256 x 512 per sample would leave one program per sample)."""
    from truestar.compiler import lower
    x = torch.randn(160, 128, 2, 2) if mod is _MeanNC else torch.randn(2, 2, 160, 128)
    assert 160 * 128 > lower.REDUCE_MERGE_MAX
    merged = _compiled(mod(), x, monkeypatch, True)
    apart = _compiled(mod(), x, monkeypatch, False)
    assert merged.num_kernels == apart.num_kernels
