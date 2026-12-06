"""Lumen computes element offsets in 32 bit registers (tile kernels: mad.lo.s32 then mul.wide.s32;
GEMMs: mad.lo.u32), so a tensor whose largest element offset passes 2^31 - 1 must be refused
before any launch (TS1600, Triton keeps the call) instead of wrapping to an address outside the
tensor (review r3, Lumen s32 stride overflow). Meta tensors carry the real shapes and strides
without the memory, so these run on the CPU."""
import warnings

import pytest
import torch

from truestar import kernel as K
from truestar.lumen import gemm, gemm_f32
from truestar.lumen.backend import LumenKernel, Routed
from truestar.lumen.errors import Unsupported

BIG = (1 << 16, (1 << 15) + 16)            # 2^31 + 2^20 elements: offsets past 2^31 - 1


def meta(shape, dtype=torch.float32, stride=None):
    if stride is None:
        return torch.empty(shape, dtype=dtype, device="meta")
    return torch.empty_strided(shape, stride, dtype=dtype, device="meta")


def test_the_largest_offset_decides_at_the_32_bit_boundary():
    from truestar.lumen.errors import I32_MAX, refuse_over_i32
    refuse_over_i32(meta((I32_MAX + 1,), torch.int8), "x")          # last offset 2^31 - 1: fits
    with pytest.raises(Unsupported, match="32 bit"):
        refuse_over_i32(meta((I32_MAX + 2,), torch.int8), "x")
    # four elements, but the second row starts at 2^31: the stride decides, not numel
    with pytest.raises(Unsupported, match="TS1600.*32 bit"):
        refuse_over_i32(meta((2, 2), stride=(1 << 31, 1)), "x")
    refuse_over_i32(meta((1, 2), stride=(1 << 40, 1)), "x")         # a size 1 axis is never stepped
    refuse_over_i32(meta((0, 2), stride=(1 << 40, 1)), "x")         # empty: nothing is read


def _scale_kernel():
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N)); w = K.buffer("w", (N,))
    i, j = K.axis("i", M), K.axis("j", N)
    return K.kernel("scale", [K.output("y", (i, j), x[i, j] * w[j])])


def test_a_tile_kernel_refuses_a_tensor_past_32_bit_offsets_before_building():
    lk = LumenKernel(_scale_kernel())
    with pytest.raises(Unsupported, match="TS1600.*32 bit"):
        lk(x=meta(BIG), w=meta((BIG[1],)))


def test_the_routing_hook_keeps_triton_for_a_tensor_past_32_bit_offsets():
    calls = []

    def triton(*args, **kwargs):
        calls.append(1)
        return "triton result"

    r = Routed(triton, LumenKernel(_scale_kernel()))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert r(x=meta(BIG), w=meta((BIG[1],))) == "triton result"
    assert calls == [1] and r.lumen_launches == 0
    assert any("TS1610" in str(x.message) and "32 bit" in str(x.message) for x in w)


@pytest.mark.parametrize("mod", [gemm, gemm_f32], ids=["gemm16", "gemm32"])
def test_gemm_operands_past_32_bit_offsets_are_refused(mod):
    dt = torch.float16 if mod is gemm else torch.float32
    with pytest.raises(Unsupported, match="TS1600.*32 bit"):
        mod._check_operand(meta(BIG, dt), "a")
    mod._check_operand(meta((1 << 15, 1 << 15), dt), "a")             # 2^30 elements: fits


def test_gemm16_refuses_an_output_past_32_bit_offsets_before_allocating_it():
    a = meta((1 << 16, 8), torch.float16)
    b = meta((8, (1 << 15) + 8), torch.float16)                       # C has 2^31 + 2^19 elements
    with pytest.raises(Unsupported, match="TS1600.*32 bit"):
        gemm.matmul(a, b)
