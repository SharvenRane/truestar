"""ckpt.to_gptq writes the tensors ckpt.from_gptq reads: a round trip keeps every dequantized value bit for bit,
for GPTQ v1 and v2 and for an act order weight, and a weight GPTQ cannot hold is refused with TS464."""

import pytest
import torch

from truestar.quant import ckpt
from truestar.quant import formats as F


def _qw(n=16, k=64, g=32, seed=0):
    w = torch.randn(n, k, generator=torch.Generator().manual_seed(seed))
    return F.quantize_weight(w, f"int4:g{g}:zp")


@pytest.mark.parametrize("fmt", ["gptq", "gptq_v2"])
def test_round_trip_is_bit_exact(fmt):
    qw = _qw()
    t = ckpt.to_gptq(qw, checkpoint_format=fmt)
    assert t["qweight"].dtype == torch.int32 and tuple(t["qweight"].shape) == (8, 16)
    assert t["qzeros"].dtype == torch.int32 and tuple(t["qzeros"].shape) == (2, 2)
    assert t["scales"].dtype == torch.float16 and tuple(t["scales"].shape) == (2, 16)
    assert t["g_idx"].dtype == torch.int32 and torch.equal(t["g_idx"].long(), torch.arange(64) // 32)
    back, _ = ckpt.from_gptq(t["qweight"], t["qzeros"], t["scales"], t["g_idx"], group_size=32,
                             checkpoint_format=fmt)
    assert torch.equal(back.dequantize(), qw.dequantize())
    assert torch.equal(back.codes(), qw.codes())


def test_act_order_round_trip_keeps_the_model_order():
    qw = _qw(seed=1)
    perm = torch.randperm(64, generator=torch.Generator().manual_seed(5))
    qw.perm = perm
    t = ckpt.to_gptq(qw)
    assert not torch.equal(t["g_idx"].long(), torch.arange(64) // 32)
    back, _ = ckpt.from_gptq(t["qweight"], t["qzeros"], t["scales"], t["g_idx"], group_size=32)
    assert back.perm is not None
    assert torch.equal(back.dequantize(), qw.dequantize())


def test_a_weight_gptq_cannot_hold_is_refused():
    w = torch.randn(16, 64, generator=torch.Generator().manual_seed(2))
    with pytest.raises(ckpt.QuantImportError, match="TS464.*int4:gG:zp"):
        ckpt.to_gptq(F.quantize_weight(w, "int4:g32"))
    with pytest.raises(ckpt.QuantImportError, match="checkpoint_format"):
        ckpt.to_gptq(_qw(), checkpoint_format="awq")
    with pytest.raises(ckpt.QuantImportError, match="multiples of 8"):
        ckpt.to_gptq(_qw(n=12))
