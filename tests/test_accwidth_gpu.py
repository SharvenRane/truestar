"""The int8 W8A8 kernel's int32 accumulator under the range contract (docs/ACC_WIDTH.md), on CUDA.

Skips without CUDA (listed in OWED_GPU.md)."""

from __future__ import annotations

import pytest
import torch

from truestar.kernel import accwidth as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="quantized kernels need CUDA")


def _qw(data):
    from truestar.quant import formats as F
    N, K = data.shape
    return F.QuantWeight(F.parse("int8_dyn"), (N, K), data, torch.ones(N, device=data.device))


def _qa(data):
    from truestar.quant import formats as F
    return F.QuantAct(F.parse("int8_dyn"), data, torch.ones(data.shape[0], device=data.device))


def test_i8_kernel_refuses_a_call_that_could_wrap():
    from truestar.quant import kernels as Q
    K = 140_000                                       # 127 * 127 * K > 2**31 - 1
    qw = _qw(torch.full((16, K), 127, dtype=torch.int8, device="cuda"))
    with pytest.raises(W.AccumulatorWidthError, match="TS1341"):
        Q.matmul_i8(_qa(torch.full((16, K), -127, dtype=torch.int8, device="cuda")), qw, torch.float32)


def test_i8_kernel_long_k_certified_by_the_weight_norm_is_exact():
    """K above the dtype worst case (133,143) with small weights: the contract certifies int32 and
    the kernel's output is the exact integer, rounded once to float32."""
    from truestar.quant import kernels as Q
    K = 140_000
    g = torch.Generator().manual_seed(0)
    w = torch.randint(-1, 2, (32, K), generator=g, dtype=torch.int8)
    x = torch.randint(-127, 128, (16, K), generator=g, dtype=torch.int8)
    qw = _qw(w.cuda())
    assert Q.i8_accumulator_plan(qw).width == "int32"
    y = Q.matmul_i8(_qa(x.cuda()), qw, torch.float32).cpu()
    exact = x.to(torch.int64) @ w.to(torch.int64).t()
    assert torch.equal(y, exact.to(torch.float32))


def test_i8_kernel_bits_unchanged_by_the_guard(monkeypatch):
    from truestar.quant import kernels as Q
    g = torch.Generator().manual_seed(1)
    x = torch.randint(-127, 128, (33, 4096), generator=g, dtype=torch.int8).cuda()
    w = torch.randint(-127, 128, (300, 4096), generator=g, dtype=torch.int8).cuda()
    xa = Q.QuantAct(Q.parse("int8_dyn"), x, torch.rand(33, generator=g).cuda())
    qw = Q.QuantWeight(Q.parse("int8_dyn"), (300, 4096), w, torch.rand(300, generator=g).cuda())
    y = Q.matmul_i8(xa, qw, torch.float16)
    monkeypatch.setattr(Q, "check_i8_accumulator", lambda xq, qw: None)
    assert torch.equal(y.view(torch.int16), Q.matmul_i8(xa, qw, torch.float16).view(torch.int16))
