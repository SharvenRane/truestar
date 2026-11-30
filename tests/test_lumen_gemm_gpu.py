"""Lumen E2 contraction backend on a GPU: device bits equal the CPU spec emulator of the declared
order (so every schedule gives the same bits), repeated runs are bitwise identical, the result is
within the order's bound of the float64 product, the compile record names the pinned ptxas and the
declared order, and nothing routes here unless asked. Skipped without CUDA."""
import numpy as np
import pytest
import torch

from truestar.lumen import driver, gemm
from truestar.lumen.errors import Unsupported

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not driver.available(),
                                reason="needs CUDA and the CUDA driver library")

TD = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def _bits(t):
    t = t.contiguous().cpu()
    iv = {2: torch.int16, 4: torch.int32}[t.element_size()]
    return t.view(iv).numpy()


def _operands(M, N, K, dt, bl, seed=0, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = (torch.randn(M, K, device="cuda", generator=g) * scale).to(TD[dt])
    b = (torch.randn(K, N, device="cuda", generator=g) * scale).to(TD[dt])
    return a, b, (b if bl == "kn" else b.t().contiguous())


SHAPES = [(256, 256, 256), (77, 136, 200), (1, 64, 64), (130, 520, 1000), (64, 8, 24)]


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
@pytest.mark.parametrize("bl", ["kn", "nk"])
@pytest.mark.parametrize("od", [None, "float32"])
def test_device_equals_spec_for_every_schedule(dt, bl, od):
    arch = driver.arch(0)
    for M, N, K in SHAPES:
        a, b, bb = _operands(M, N, K, dt, bl, seed=M + N + K)
        want = gemm.spec(a.float().cpu().numpy(), b.float().cpu().numpy(), arch, dt, "kn", od)
        want_t = torch.from_numpy(want).to(torch.float32 if od == "float32" else TD[dt])
        for name, cfg in gemm.CONFIGS.items():
            c = gemm.matmul(a, bb, b_layout=bl, out_dtype=od, config=cfg)
            torch.cuda.synchronize()
            assert np.array_equal(_bits(c), _bits(want_t)), (name, M, N, K)


def test_repeated_runs_and_autotune_choices_are_bitwise_identical():
    a, b, _ = _operands(512, 1024, 4096, "float16", "kn", seed=7)
    first = gemm.matmul(a, b, config=gemm.CONFIGS["large"])
    ref = _bits(first)
    for _ in range(5):
        for cfg in gemm.CONFIGS.values():
            assert np.array_equal(_bits(gemm.matmul(a, b, config=cfg)), ref)


def test_within_float64_bound_and_cublas_class():
    """|C - exact| within the chain's bound of the float64 product (accumulator before the
    output rounding), on a long K."""
    M, N, K = 64, 128, 8192
    a, b, _ = _operands(M, N, K, "bfloat16", "kn", seed=11)
    c = gemm.matmul(a, b, out_dtype="float32").double()
    exact = a.double() @ b.double()
    absum = a.double().abs() @ b.double().abs()
    steps = K // 16
    assert torch.all((c - exact).abs() <= steps * 2.0 ** -21 * absum)
    # at the operand dtype output, no worse than cuBLAS against float64
    ours = gemm.matmul(a, b).double()
    cub = torch.matmul(a, b).double()
    e_ours = ((ours - exact).norm() / exact.norm()).item()
    e_cub = ((cub - exact).norm() / exact.norm()).item()
    assert e_ours <= 1.05 * e_cub


def test_special_values_and_zero_sizes():
    a = torch.zeros(5, 32, device="cuda", dtype=torch.float16)
    b = torch.zeros(32, 16, device="cuda", dtype=torch.float16)
    c = gemm.matmul(a, b, out_dtype="float32")
    assert torch.equal(_bits_t(c), torch.zeros_like(_bits_t(c)))      # +0.0, never -0.0
    a[0, 0] = float("inf")
    b[0, 0] = 1.0
    c = gemm.matmul(a, b, out_dtype="float32")
    assert torch.isinf(c[0, 0]) and c[0, 0] > 0
    e = gemm.matmul(torch.empty(0, 32, device="cuda", dtype=torch.float16), b)
    assert e.shape == (0, 16)


def _bits_t(t):
    return t.contiguous().view(torch.int32)


def test_record_and_refusals():
    k = gemm.compile_gemm(gemm.CONFIGS["mid"], "float16", "kn")
    r = k.record
    assert r["order"] == str(gemm.ORDER)
    assert r["validated"] and r["validator"]["mma_nodes"] > 0
    assert r["assembler"] == "ptxas" and r["flags"] == "-O3 --fmad=false" and r["ptxas"]
    assert r["arch"] in r["same_bits_archs"]
    with pytest.raises(Unsupported):
        gemm.matmul(torch.zeros(4, 12, device="cuda", dtype=torch.float16),
                    torch.zeros(12, 16, device="cuda", dtype=torch.float16))
    with pytest.raises(Unsupported):
        gemm.matmul(torch.zeros(4, 16, device="cuda"), torch.zeros(16, 16, device="cuda"))


def test_not_routed_by_default(monkeypatch):
    """torch.matmul and Truestar's executor never reach Lumen E2 on their own."""
    monkeypatch.delenv("TRUESTAR_LUMEN", raising=False)
    before = gemm.stats["compiles"]
    from truestar import lumen
    assert not lumen.enabled()
    a, b, _ = _operands(64, 64, 64, "float16", "kn")
    torch.matmul(a, b)
    assert gemm.stats["compiles"] == before
