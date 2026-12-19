"""SEM-CAST-5, NaN: a cast to float16 or bfloat16 gives the same NaN bits on every CPU.

0.6 J4 on a Graviton (c7g, arm64) against the x86 record: the witness case cast_bf16/halfway_overflow
gave 0x7FC00000 for the default NaN where x86 recorded 0xFFFF0000, because PyTorch's x86 vector
conversion to bfloat16 turns every NaN into 0xFFFF. The cast now builds the NaN from its float32
pattern (ir/reference.nan_to_16). The vector path is taken for tensors of 16 or more elements, so
the tests use long rows.
"""

import struct

import pytest
import torch

from truestar.ir import reference


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


NANS = [0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF812345, 0x7FFFFFFF, 0x7FA5A5A5, 0xFFE00000]


def _want(bits, dtype):
    if dtype == torch.bfloat16:
        return ((bits >> 16) & 0xFFFF) | 0x0040
    return ((bits >> 16) & 0x8000) | 0x7E00 | ((bits >> 13) & 0x03FF)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("src", [torch.float32, torch.float64])
def test_nan_to_16_keeps_sign_and_payload(dtype, src):
    x = torch.tensor([_f32(b) for b in NANS] * 8, dtype=torch.float32).to(src)
    got = reference.nan_to_16(x, dtype).view(torch.int16).to(torch.int64) & 0xFFFF
    assert got.tolist() == [_want(b, dtype) for b in NANS] * 8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_cast_gives_the_rule_bits_on_long_rows(dtype):
    vals = [_f32(b) for b in NANS] + [1.0, -2.5, 65520.0, 3.4e38, float("inf"), -0.0]
    x = torch.tensor(vals * 8, dtype=torch.float32)
    out = reference._cast({"dtype": dtype}, [x.to(reference.compute_dtype())], tuple(x.shape))
    n = len(vals)
    for k in range(8):
        part = out[k * n:k * n + len(NANS)]
        assert bool(torch.isnan(part).all())
        o32 = part.to(torch.float32).contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        if dtype == torch.bfloat16:
            assert o32.tolist() == [_want(b, dtype) << 16 for b in NANS]
        else:
            got = ((o32 >> 16) & 0x8000) | 0x7C00 | ((o32 >> 13) & 0x03FF)
            assert got.tolist() == [_want(b, dtype) for b in NANS]
        fin = out[k * n + len(NANS):(k + 1) * n].to(torch.float32)
        assert torch.equal(fin, torch.tensor(vals[len(NANS):], dtype=torch.float32).to(dtype).to(torch.float32))
