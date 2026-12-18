"""x[i, j] = values with several integer index tensors on neighbouring dims (ir/importer.py
_index_put_adjacent): refused before (TS860, "use one index tensor"), now one index_copy over the
flattened dims; Longformer's global attention rows write this way."""

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.ir.core import UnsupportedOpError


class _Put2(nn.Module):
    def forward(self, x, i, j, v):
        y = x.clone()
        y[i, j] = v
        return y * 2.0


class _Put2Scalar(nn.Module):
    def forward(self, x, i, j):
        y = x.clone()
        y[:, i, j] = -7.0
        return y


class _PutApart(nn.Module):
    def forward(self, x, i, j):
        y = x.clone()
        y[i, :, j] = 1.0
        return y


g = torch.Generator().manual_seed(0)


def test_two_index_tensors_write_rows_and_match_float64():
    x = torch.randn(4, 5, 3, dtype=torch.float64, generator=g)
    i = torch.tensor([0, 3, -1])
    j = torch.tensor([4, 0, 2])
    v = torch.randn(3, 3, dtype=torch.float64, generator=g)
    m = _Put2()
    prog = ir.import_module(m, (x, i, j, v))
    got = ir.run(prog, x, i, j, v)[0]
    assert torch.equal(got, m(x, i, j, v))


def test_two_index_tensors_after_a_slice_with_a_scalar_value():
    x = torch.randn(2, 4, 6, 3, dtype=torch.float64, generator=g)
    i = torch.tensor([1, 2])
    j = torch.tensor([5, -6])
    m = _Put2Scalar()
    prog = ir.import_module(m, (x, i, j))
    x2 = torch.randn(2, 4, 6, 3, dtype=torch.float64, generator=g)
    assert torch.equal(ir.run(prog, x2, i, j)[0], m(x2, i, j))


def test_index_tensors_on_dims_apart_stay_refused():
    x = torch.randn(3, 4, 5, dtype=torch.float64, generator=g)
    with pytest.raises(UnsupportedOpError, match="neighbouring dims"):
        ir.import_module(_PutApart(), (x, torch.tensor([0, 2]), torch.tensor([1, 4])))
