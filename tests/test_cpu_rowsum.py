"""CPU row sums of a float32 matrix (cpu_backend.emit_rowsum, kernel/cpu_bits.rowsum16): a gradient
norm's sum of squares per row and a plain sum per row, ROWSUM_ROWS rows at a time transposed in
registers, with the bits of the plain loop nests (cpu_backend.TILE off) and of numpy loops in r
order, on NaN, infinities, signed zeros, subnormal and huge values; shapes the form does not take
keep the scalar form."""

import importlib.util
import math

import numpy as np
import pytest
import torch

from truestar import kernel as K
from truestar.kernel import ir

pytestmark = pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="needs numba")

SPECIAL = [math.nan, math.inf, -math.inf, 1e-40, -1e-40, 1e-45, 3e38, -3e38, 0.0, -0.0, 1e30, 1e20]


def _kernel(n, r, sq):
    x = K.buffer("x", (n, r))
    j, k = K.axis("j", n), K.axis("r", r)
    body = ir.round32(x[j, k] * x[j, k]) if sq else x[j, k]
    return K.kernel("rs", [K.output("y", (j,), K.reduce_sum(k, body))])


def _numpy(x, sq):
    out = np.empty(x.shape[0], dtype=np.float32)
    for j in range(x.shape[0]):
        acc = 0.0
        for v in x[j]:
            acc += float(np.float32(v * v)) if sq else float(v)
        out[j] = np.float32(acc)
    b = out.view(np.int32).copy()
    b[np.isnan(out)] = 0x7FC00000
    return b


def _fill(n, r, seed, special):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, r, generator=g) * torch.exp(torch.randn(n, r, generator=g) * 4)
    if special:
        flat = x.view(-1)
        idx = torch.randperm(flat.numel(), generator=g)[:4 * len(SPECIAL)]
        flat[idx] = torch.tensor(SPECIAL * 4)
        x[1] = 0.0          # a row of zeros: +0.0
        x[2] = -0.0         # a row of negative zeros: 0.0 + -0.0 is +0.0
        x[3, :] = 3e38      # overflow of the float32 squares
    return x


@pytest.mark.parametrize("sq", [True, False])
@pytest.mark.parametrize("n,r", [(16, 8), (64, 40), (1024, 256), (32, 1024)])
def test_row_sums_match_the_loop_nests(monkeypatch, sq, n, r):
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", False)
    old = K.compile(_kernel(n, r, sq), "cpu")
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    new = K.compile(_kernel(n, r, sq), "cpu")
    assert "row sums" in new.art.source and "row sums" not in old.art.source
    for special in (False, True):
        x = _fill(n, r, n + r, special)
        a, b = old(x=x), new(x=x)
        want = _numpy(x.numpy(), sq)
        assert np.array_equal(b.numpy().view(np.int32), want), (sq, n, r, special)
        nan = torch.isnan(a)
        assert torch.equal(nan, torch.isnan(b))
        assert torch.equal(a[~nan].view(torch.int32), b[~nan].view(torch.int32))


@pytest.mark.parametrize("n,r", [(10, 1024), (24, 40), (64, 36)])
def test_other_shapes_keep_the_scalar_form(monkeypatch, n, r):
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    ck = K.compile(_kernel(n, r, True), "cpu")
    assert "row sums" not in ck.art.source
    x = _fill(n, r, 5, True)
    assert np.array_equal(ck(x=x).numpy().view(np.int32), _numpy(x.numpy(), True))


def test_rows_per_call_agree():
    from truestar.kernel import cpu_backend, cpu_bits
    assert cpu_backend.ROWSUM_ROWS == cpu_bits.ROWSUM_ROWS
