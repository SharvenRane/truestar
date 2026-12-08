"""scripts/bench_lumen_gemm.py, schedules added 12-07 (L40S sweeps of the S5 square rows):

* half precision: 256 x 64 blocks on 8 warps (64 x 32 warp tiles) over 3 and 4 stages;
* TF32: 64 x 128 blocks of four 64 x 32 warp tiles and 128 x 64 blocks, BK 32;
* every one passes its config check and fits the L40S shared memory;
* CUDA (sm_80 and up): each gives the bits of the list's first schedule on a ragged shape.
"""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

from truestar.lumen import gemm, gemm_f32 as g32  # noqa: E402

NEW_HALF = (gemm.GemmConfig(256, 64, 32, 4, 2, 3, fragpipe=True), gemm.GemmConfig(256, 64, 32, 4, 2, 4, fragpipe=True))
NEW_TF32 = (gemm.GemmConfig(64, 128, 32, 1, 4, 4, fragpipe=True), gemm.GemmConfig(128, 64, 32, 2, 2, 3, fragpipe=True),
            gemm.GemmConfig(64, 128, 32, 1, 4, 3, fragpipe=True))


def _bench():
    pytest.importorskip("triton")
    import bench_lumen_gemm as B
    return B


def test_new_schedules_are_in_the_bench_lists_and_valid():
    B = _bench()
    have = {str(c) for c in B.LUMEN_CANDIDATES}
    for c in NEW_HALF:
        assert str(c) in have, c
        c.check("kn")
        assert c.smem_bytes() <= 99 * 1024, c
    have = {str(c) for c in B.F32_CANDIDATES["tf32"]}
    for c in NEW_TF32:
        assert str(c) in have, c
        g32.check_tf32(c, "kn")
        assert g32.smem_bytes(c, "kn") <= 99 * 1024, c


_sm80 = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)),
                           reason="needs an sm_80 or newer GPU")


@_sm80
def test_new_half_schedules_keep_the_bits():
    g = torch.Generator(device="cuda").manual_seed(3)
    a = torch.randn(300, 200, device="cuda", generator=g).half()
    b = torch.randn(200, 264, device="cuda", generator=g).half()
    ref = gemm.matmul(a, b, b_layout="kn", config=gemm.GemmConfig(128, 128, 32, 2, 2, 4))
    for c in NEW_HALF:
        assert torch.equal(gemm.matmul(a, b, b_layout="kn", config=c).view(torch.int16), ref.view(torch.int16)), c


@_sm80
def test_new_tf32_schedules_keep_the_bits():
    g = torch.Generator(device="cuda").manual_seed(4)
    a = torch.randn(300, 200, device="cuda", generator=g)
    b = torch.randn(200, 264, device="cuda", generator=g)
    ref = g32.matmul(a, b, b_layout="kn", precision="tf32", config=gemm.GemmConfig(128, 128, 16, 2, 2, 4))
    for c in NEW_TF32:
        got = g32.matmul(a, b, b_layout="kn", precision="tf32", config=c)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32)), c
