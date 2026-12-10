"""The CPU linear_cross_entropy of one block of rows (compiler/fused_ce._linear_one_block) has the
bits of ir/fused_ce.linear_reference, the definition it replaces there (its matrix products
the CPU executor's fixed order GEMM, fused_ce._cpu_mm), those bits at every torch thread count, and
the CPU target check (compiler/runtime._ce_targets) raises as before."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from truestar.compiler import fused_ce as F  # noqa: E402
from truestar.ir import fused_ce as IF  # noqa: E402


def _bits(t):
    t = t.contiguous()
    return t.view(torch.int32 if t.dtype == torch.float32 else torch.int64)


def _case(seed, n, c, d, special, dtype):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(n, d, generator=g) * 3).to(dtype)
    w = (torch.randn(c, d, generator=g) / 8).to(dtype)
    b = (torch.randn(c, generator=g)).to(dtype)
    t = torch.randint(0, c, (n,), generator=g)
    t[: max(1, n // 7)] = -100          # ignored rows
    if n > 3:
        t[3] = c + 2                     # out of range: a row without loss or gradient
    if special and n >= 5 and d >= 3:
        x[0, 0], x[1, 1], x[2, 2] = math.nan, math.inf, -0.0
        w[0, 1] = -0.0
        x[min(4, n - 1)] = 0.0
    return x, w, b, t


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("bias", [True, False])
def test_one_block_has_the_bits_of_the_reference(dtype, reduction, bias):
    for seed, (n, c, d) in enumerate([(64, 10, 1024), (5, 3, 7), (33, 17, 65), (1, 2, 4)]):
        for special in (False, True):
            x, w, b, t = _case(seed, n, c, d, special, dtype)
            b = b if bias else None
            ref = IF.linear_reference(x, w, b, t, reduction, -100, True, block_elements=F.WORK_ELEMENTS,
                                      mm=F._mm_for(x))
            got = F._linear_one_block(x, w, b, t, reduction, -100)
            assert len(ref) == len(got)
            for r, o in zip(ref, got):
                assert r.shape == o.shape and r.dtype == o.dtype
                assert torch.equal(_bits(r), _bits(o)), (seed, special)


def test_every_row_ignored_gives_zero_gradients_as_the_reference():
    x, w, b, t = _case(3, 8, 4, 16, False, torch.float32)
    t[:] = -100
    ref = IF.linear_reference(x, w, b, t, "mean", -100, True, block_elements=F.WORK_ELEMENTS, mm=F._mm_for(x))
    got = F._linear_one_block(x, w, b, t, "mean", -100)
    for r, o in zip(ref, got):
        assert torch.equal(_bits(r), _bits(o))


def test_cpu_path_takes_the_one_block_form(monkeypatch):
    seen = []
    real = F._linear_one_block
    monkeypatch.setattr(F, "_linear_one_block", lambda *a: seen.append(1) or real(*a))
    x, w, b, t = _case(1, 64, 10, 32, False, torch.float32)
    out = F.linear_cross_entropy(x, w, b, t, "mean", -100, grads=True)
    assert seen and len(out) == 4
    ref = IF.linear_reference(x, w, b, t, "mean", -100, True, block_elements=F.WORK_ELEMENTS, mm=F._mm_for(x))
    for r, o in zip(ref, out):
        assert torch.equal(_bits(r), _bits(o))


@pytest.mark.parametrize("bad", [None, -1, 10, -100])
def test_cpu_target_check_flags_as_before(bad):
    from types import SimpleNamespace
    from truestar.compiler import runtime as R
    t = torch.randint(0, 10, (64,))
    if bad is not None:
        t[5] = bad
    rt = SimpleNamespace(checked={}, pending=[], node=None)
    flag = torch.zeros((), dtype=torch.bool)
    R._ce_targets(rt, "linear_cross_entropy", t, 10, -100, flag)
    assert bool(flag) == (bad in (-1, 10))
    # a second run in the same call ORs into the flag
    R._ce_targets(rt, "linear_cross_entropy", torch.zeros(4, dtype=torch.int64), 10, -100, flag)
    assert bool(flag) == (bad in (-1, 10))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("bias", [True, False])
def test_every_row_counted_form_has_the_bits_of_the_masked_form(monkeypatch, dtype, reduction, bias):
    """Every target a class and none ignored: _linear_one_block takes the form without the masks
    (_linear_one_block_all), whose results are bitwise those of the masked form (forced here) and of
    the reference, special values (NaN, inf, -0.0, a zero row) included."""
    seen = []
    real = F._linear_one_block_all
    monkeypatch.setattr(F, "_linear_one_block_all", lambda *a: seen.append(1) or real(*a))
    for seed, (n, c, d) in enumerate([(64, 10, 1024), (5, 3, 7), (33, 17, 65), (1, 2, 4)]):
        for special in (False, True):
            x, w, b, _ = _case(seed, n, c, d, special, dtype)
            b = b if bias else None
            t = torch.randint(0, c, (n,), generator=torch.Generator().manual_seed(seed))
            t[0], t[-1] = 0, c - 1
            assert F._every_row_counted(t, c, -100)
            ref = IF.linear_reference(x, w, b, t, reduction, -100, True, block_elements=F.WORK_ELEMENTS,
                                      mm=F._mm_for(x))
            del seen[:]
            got = F._linear_one_block(x, w, b, t, reduction, -100)
            assert seen == [1]
            with monkeypatch.context() as m:
                m.setattr(F, "_every_row_counted", lambda *a: False)
                masked = F._linear_one_block(x, w, b, t, reduction, -100)
            assert seen == [1]
            for r, o, q in zip(ref, got, masked):
                assert r.shape == o.shape and r.dtype == o.dtype
                assert torch.equal(_bits(q), _bits(o)), (seed, special)
                assert torch.equal(_bits(r), _bits(o)), (seed, special)


def test_every_row_counted_needs_every_target_a_class():
    t = torch.tensor([0, 3, 9, 2])
    assert F._every_row_counted(t, 10, -100)
    assert not F._every_row_counted(t, 9, -100)                     # 9 is out of range
    assert not F._every_row_counted(torch.tensor([0, -100, 2]), 10, -100)
    assert not F._every_row_counted(torch.tensor([0, -1, 2]), 10, -100)
    assert not F._every_row_counted(t, 10, 3)                       # ignore_index is a class
    assert not F._every_row_counted(torch.zeros(0, dtype=torch.int64), 10, -100)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("blocks", ["one", "many"])
def test_loss_and_gradients_have_the_same_bits_at_1_2_and_4_torch_threads(monkeypatch, dtype, blocks):
    """Fail before (2026-12-09): dw was torch.matmul (MKL), whose sums over the batch rows follow its
    thread count: on an A10G box the dw of a 16 row, 64 wide, 10 class batch differed between 1 and
    2 torch threads, and tests/test_dp_memory.py compared a 1 thread step with 2 thread ranks. Now
    the product is the CPU executor's fixed order GEMM (fused_ce._cpu_mm)."""
    if blocks == "many":
        monkeypatch.setattr(F, "WORK_ELEMENTS", 640)     # blocks of 64 rows at 10 classes
    n0 = torch.get_num_threads()
    try:
        for seed, (n, c, d) in enumerate([(16, 10, 64), (256, 10, 64), (512, 10, 1024), (200, 17, 65)]):
            x, w, b, t = _case(seed, n, c, d, False, dtype)
            got = {}
            for th in (1, 2, 4):
                torch.set_num_threads(th)
                got[th] = F.linear_cross_entropy(x, w, b, t, "mean", -100, grads=True)
            for th in (2, 4):
                for name, r, o in zip(("loss", "dx", "dw", "db"), got[1], got[th]):
                    assert torch.equal(_bits(r), _bits(o)), (seed, th, name)
    finally:
        torch.set_num_threads(n0)
