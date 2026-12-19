"""The split sum logits of a small float32 head (compiler/fused_ce.py ``ksplit_of``, ``_lce_gemm_ks``).

The rules under test: only the strict float32 logits of a head of at most KSPLIT_N classes, with no
accumulate and no scale, split their sum; the split count follows the classes and k only; each chunk's sum is the one
chain of that chunk (the bits of the plain kernel on the chunk), the chunk sums are added in a fixed
order, and the result is the same on every run and for a row in any batch. Fails before: ksplit_of did
not exist. (A first cut keyed the split on the tile count, so on the rows: a row's logits then
depended on its batch, which test_linear_ce.py::test_cuda_rows_do_not_depend_on_the_batch caught.)
"""

from __future__ import annotations

import pytest
import torch

from truestar.compiler import fused_ce as F

cuda = pytest.mark.skipif(not torch.cuda.is_available() or F.triton is None, reason="needs CUDA and Triton")
f32 = torch.float32


def test_the_s6_head_splits_its_sum_in_eight():
    assert F.ksplit_of(f32, "logits", 64, 10, 512, False, False, None) == 8


@pytest.mark.parametrize("args", [
    (torch.bfloat16, "logits", 64, 10, 512, False, False, None),   # 16 bit operands
    (f32, "dx", 64, 512, 10, False, False, None),                  # not the logits
    (f32, "dw", 10, 512, 64, False, False, None),
    (f32, "logits", 64, 10, 512, True, False, None),               # tf32 asked for
    (f32, "logits", 64, 10, 512, False, True, None),               # accumulates into C
    (f32, "logits", 64, 10, 512, False, False, object()),          # scaled
    (f32, "logits", 64, 10, 63, False, False, None),               # too short to split
    (f32, "logits", 64, 65, 512, False, False, None),              # more than KSPLIT_N classes
])
def test_other_products_keep_the_one_chain(args):
    assert F.ksplit_of(*args) == 1


def test_the_split_count_is_a_function_of_the_classes_and_k_alone():
    # chunks of at least KSPLIT_MIN, at most KSPLIT of them; no device is asked (none on a CPU run)
    got = [F.ksplit_of(f32, "logits", m, n, k, False, False, None)
           for m, n, k in ((64, 10, 512), (33, 7, 1000), (128, 16, 256), (64, 10, 100), (64, 10, 64))]
    assert got == [8, 8, 8, 2, 2]


def _logits(a, w, bias):
    out = torch.empty(a.shape[0], w.shape[0], device="cuda")
    F._gemm(a, w, out, a.shape[0], w.shape[0], a.shape[1], (a.stride(0), 1), (w.stride(0), 1), bias=bias)
    return out


@cuda
@pytest.mark.parametrize("shape", [(64, 10, 512), (33, 7, 1000), (64, 10, 300), (128, 16, 256)])
def test_two_chunks_are_the_two_chains_added_then_the_bias(monkeypatch, shape):
    m, n, k = shape
    g = torch.Generator(device="cuda").manual_seed(3)
    a = torch.randn(m, k, device="cuda", generator=g)
    w = torch.randn(n, k, device="cuda", generator=g)
    bias = torch.randn(n, device="cuda", generator=g)
    monkeypatch.setattr(F, "KSPLIT", 2)
    assert F.ksplit_of(f32, "logits", m, n, k, False, False, None) == 2
    got = _logits(a, w, bias)
    monkeypatch.setattr(F, "KSPLIT", 1)
    ch = -(-k // 2)
    p0 = _logits(a[:, :ch].contiguous(), w[:, :ch].contiguous(), None)
    p1 = _logits(a[:, ch:].contiguous(), w[:, ch:].contiguous(), None)
    want = (p0 + p1) + bias
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@cuda
@pytest.mark.parametrize("shape", [(64, 10, 512), (33, 7, 1000), (64, 10, 300)])
def test_eight_chunks_are_the_same_every_run_and_near_the_exact_sum(shape):
    m, n, k = shape
    g = torch.Generator(device="cuda").manual_seed(4)
    a = torch.randn(m, k, device="cuda", generator=g)
    w = torch.randn(n, k, device="cuda", generator=g)
    bias = torch.randn(n, device="cuda", generator=g)
    assert F.ksplit_of(f32, "logits", m, n, k, False, False, None) == 8
    first = _logits(a, w, bias)
    for _ in range(3):
        assert torch.equal(_logits(a, w, bias).view(torch.int32), first.view(torch.int32))
    exact = a.double() @ w.double().T + bias.double()
    # k products of unit normals: each partial sum stays within a few sqrt(k), so k float32 roundings
    bound = k * 2.0 ** -24 * 4 * k ** 0.5
    assert (first.double() - exact).abs().max().item() <= bound


def test_the_split_never_follows_the_rows():
    for n, k in ((10, 512), (64, 300), (7, 1000)):
        assert len({F.ksplit_of(f32, "logits", m, n, k, False, False, None) for m in (1, 3, 64, 1000, 65536)}) == 1


@cuda
def test_a_row_has_the_same_logits_in_any_batch():
    g = torch.Generator(device="cuda").manual_seed(5)
    a = torch.randn(300, 512, device="cuda", generator=g)
    w = torch.randn(10, 512, device="cuda", generator=g)
    bias = torch.randn(10, device="cuda", generator=g)
    whole = _logits(a, w, bias)
    for lo, hi in ((0, 1), (7, 40), (0, 64), (100, 300)):
        part = _logits(a[lo:hi].contiguous(), w, bias)
        assert torch.equal(part.view(torch.int32), whole[lo:hi].view(torch.int32)), (lo, hi)
