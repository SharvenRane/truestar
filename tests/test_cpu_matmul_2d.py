"""compiler/cpu_matmul.matmul of two float32 matrices takes a short path (the same views and the same
mm32 call without the broadcast steps): its bits are those of the general path, which a leading
batch dim of one takes, at 1, 2 and 4 numba threads, transposed views, one row, one column and
special values included."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
numba = pytest.importorskip("numba")

from truestar.compiler import cpu_matmul as CM  # noqa: E402

SHAPES = [(64, 1024, 10), (64, 10, 1024), (10, 64, 1024), (1, 37, 5), (7, 1, 9), (33, 65, 1), (5, 3, 70)]


def _bits(t):
    return t.contiguous().view(torch.int32)


def _ops(i, m, k, n):
    g = torch.Generator().manual_seed(500 + i)
    a = torch.randn(m, k, generator=g) * 3
    b = torch.randn(k, n, generator=g) / 8
    if m * k >= 3:
        a.view(-1)[:3] = torch.tensor([math.nan, math.inf, -0.0])
    if i % 2:      # a transposed view, as the cross entropy's w.T and g.T
        b = b.t().contiguous().t()
    return a, b


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_two_matrices_take_the_general_paths_bits(threads):
    old = numba.get_num_threads()
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    try:
        for i, (m, k, n) in enumerate(SHAPES):
            a, b = _ops(i, m, k, n)
            fast = CM.matmul(a, b)
            general = CM.matmul(a.unsqueeze(0), b.unsqueeze(0))[0]
            assert fast.shape == (m, n) and fast.dtype == torch.float32
            assert torch.equal(_bits(fast), _bits(general)), (m, k, n)
    finally:
        numba.set_num_threads(old)
