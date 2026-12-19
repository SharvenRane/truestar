"""Small float32 products of the compiled linear cross entropy take smaller tiles (fused_ce.small_fit):
the tile rule on CPU, and on CUDA the products give the table tile's bits exactly."""

import pytest
import torch

from truestar.compiler import fused_ce as F

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_small_products_get_more_programs_and_keep_bk():
    # the S6 training head: 64 rows, 10 classes, 512 features
    assert F.gemm_config(torch.float32, "logits", 64, 10) == (16, 16, 32, 4, 3)
    assert F.gemm_config(torch.float32, "dw", 10, 512)[:3] == (16, 16, 32)
    assert F.gemm_config(torch.float32, "dx", 64, 512)[:3] == (16, 32, 32)
    for role in ("logits", "dx", "dw"):
        for m, n in ((64, 10), (10, 512), (1, 1), (64, 512), (3000, 7)):
            c = F.gemm_config(torch.float32, role, m, n)
            assert c[2] == F.GEMM_TILES[("f32", role)][2]          # the K walk is the table's
            assert c[0] >= 16 and c[1] >= 16 and c[3] >= 1


def test_large_float32_and_other_dtypes_keep_the_table():
    assert F.gemm_config(torch.float32, "dx", 2040, 512) == F.GEMM_TILES[("f32", "dx")]
    assert F.gemm_config(torch.float32, "logits", 8192, 4096) == F.GEMM_TILES[("f32", "logits")]
    assert F.gemm_config(torch.bfloat16, "logits", 64, 10) == F.GEMM_TILES[("low", "logits")]
    assert F.gemm_config(torch.float64, "logits", 64, 10) == F.GEMM_TILES[("f64", "logits")]
    assert F.gemm_config(torch.float32, "logits") == F.GEMM_TILES[("f32", "logits")]


@cuda
@pytest.mark.parametrize("shape", [(64, 10, 512), (10, 512, 64), (64, 512, 10), (10, 1, 64), (37, 23, 300),
                                   (128, 48, 1000), (5, 700, 33)])
@pytest.mark.parametrize("extra", ["plain", "bias", "acc_scale"])
def test_small_tiles_give_the_table_bits_cuda(shape, extra):
    """Fails if a shrunk tile changes any element's sum: every small product's output equals the
    table tile's output bit for bit."""
    m, n, k = shape
    g = torch.Generator(device="cuda").manual_seed(m * 1000 + n * 10 + k)
    a = torch.randn(m, k, device="cuda", generator=g)
    b = torch.randn(n, k, device="cuda", generator=g)
    bias = torch.randn(n, device="cuda", generator=g) if extra == "bias" else None
    scale = torch.tensor([0.37], device="cuda") if extra == "acc_scale" else None
    start = torch.randn(m, n, device="cuda", generator=g)
    outs = []
    for cfg in (F.GEMM_TILES[("f32", "logits")], F.small_fit(F.GEMM_TILES[("f32", "logits")], m, n)):
        c = start.clone()
        bm, bn, bk, warps, stages = cfg
        args = (a, b, c, bias if bias is not None else c, scale if scale is not None else c, m, n, k,
                a.stride(0), 1, b.stride(0), 1, c.stride(0), c.stride(1))
        F._lce_gemm[(-(-m // bm), -(-n // bn))](
            *args, HAS_BIAS=bias is not None, HAS_SCALE=scale is not None, ACC=extra == "acc_scale", F64=False,
            OVERFLOW=0.0, PREC="ieee", BM=bm, BN=bn, BK=bk, num_warps=warps, num_stages=stages,
            enable_fp_fusion=False)
        outs.append(c)
    torch.cuda.synchronize()
    assert torch.equal(outs[0].view(torch.int32), outs[1].view(torch.int32))
