"""routed.plan on CUDA: the stable sort, then one Triton launch (``_plan_kernel``) for what
``plan_torch`` does in about twenty small torch ops (their host time left the GPU idle before the
first expert kernel at small batches). The same integers as ``plan_torch``, in- and out-of-range ids,
no host sync, and it records into a CUDA graph."""

from __future__ import annotations

import pytest
import torch

from truestar.moe import routed as R

_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and R.available()), reason="needs CUDA and Triton")
NAMES = ("order", "inv", "offsets", "tile_expert", "tile_row", "bad")
CASES = [(1, 1, 2, 64), (3, 2, 5, 128), (7, 2, 8, 128), (203, 3, 9, 64), (512, 2, 8, 128), (1031, 2, 6, 128),
         (2048, 2, 8, 128), (8192, 8, 64, 128), (4096, 8, 384, 64), (300, 1, 1, 128)]


def _check(idx, E, BM):
    got, want = R.plan(idx, E, BM), R.plan_torch(idx, E, BM)
    for nm, p, q in zip(NAMES, got, want):
        assert p.dtype == q.dtype and p.shape == q.shape and torch.equal(p, q), (nm, idx.shape, E, BM)


@_cuda
@pytest.mark.parametrize("T,k,E,BM", CASES)
def test_cuda_plan_equals_the_torch_plan(T, k, E, BM):
    g = torch.Generator(device="cuda").manual_seed(T + E)
    idx = torch.randint(0, E, (T, k), device="cuda", generator=g)
    _check(idx, E, BM)
    _check(torch.zeros_like(idx), E, BM)                        # every row on one expert
    _check(torch.full_like(idx, E - 1), E, BM)
    for v in (-1, E, E + 7):                                    # an id outside 0..E-1: bad set, same tiles
        bad = idx.clone()
        bad[T // 2, 0] = v
        _check(bad, E, BM)
        assert bool(R.plan(bad, E, BM)[5])


@_cuda
def test_cuda_plan_is_one_launch_after_the_sort_and_syncs_nothing():
    from torch.profiler import ProfilerActivity, profile
    idx = torch.randint(0, 8, (512, 2), device="cuda")

    def kernels(fn):
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            fn()
            torch.cuda.synchronize()
        return [e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]

    sort = kernels(lambda: torch.sort(idx.reshape(-1).to(torch.int64), stable=True))
    got = kernels(lambda: R.plan(idx, 8, 128))
    assert len(got) == len(sort) + 1 and got[-1].startswith("_plan_kernel"), got
    torch.cuda.set_sync_debug_mode("error")
    try:
        R.plan(idx, 8, 128)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@_cuda
def test_cuda_plan_records_into_a_cuda_graph():
    idx = torch.randint(0, 8, (512, 2), device="cuda")
    R.plan(idx, 8, 128)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        R.plan(idx, 8, 128)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        got = R.plan(idx, 8, 128)
    for _ in range(2):
        idx.copy_(torch.randint(0, 8, (512, 2), device="cuda"))
        g.replay()
        torch.cuda.synchronize()
        for nm, p, q in zip(NAMES, got, R.plan_torch(idx, 8, 128)):
            assert torch.equal(p, q), nm
