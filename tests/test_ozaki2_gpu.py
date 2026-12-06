"""Ozaki scheme II on a CUDA GPU: the kernels equal their NumPy twin bit for bit, the exact paths
agree where both are exact, and the float64 matmul meets its bound."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
if torch.cuda.get_device_capability() < (8, 0):
    pytest.skip("the CRT and portable Ozaki II kernels need int8 tensor cores of sm_80 or newer; "
                "older GPUs refuse them with TS1430 (tests/test_lumen_sm75.py)", allow_module_level=True)
pytest.importorskip("triton")

from truestar.kernel import ozaki2 as O  # noqa: E402
from truestar.kernel import tcexact as T  # noqa: E402
from truestar.kernel import f64emu  # noqa: E402


def _bits(x):
    return x.detach().float().cpu().numpy().view(np.int32)


@pytest.mark.parametrize("dt", ["float16", "bfloat16", "tf32"])
@pytest.mark.parametrize("M,K,N", [(1, 4096, 384), (64, 1000, 96), (130, 64, 70), (8, 7000, 40)])
def test_portable_kernel_equals_emulation(dt, M, K, N):
    g = torch.Generator().manual_seed(M + K + N)
    a = torch.randn(M, K, generator=g)
    b = torch.randn(K, N, generator=g)
    a[0, :7] *= 1e-4
    td = torch.float32 if dt == "tf32" else getattr(torch, dt)
    a, b = a.to(td), b.to(td)
    got = O.portable_matmul(a.cuda(), b.cuda(), tf32=dt == "tf32")
    want = O.emulate_portable(a.float().numpy(), b.float().numpy(), tf32=dt == "tf32")
    assert np.array_equal(_bits(got), want.view(np.int32))
    # transposed (strided) operands give the same bits
    got_t = O.portable_matmul(a.t().contiguous().cuda().t(), b.t().contiguous().cuda().t(),
                              tf32=dt == "tf32")
    assert np.array_equal(_bits(got_t), want.view(np.int32))


def test_portable_tile_configs_same_bits():
    g = torch.Generator().manual_seed(1)
    a = torch.randn(200, 512, generator=g).half().cuda()
    b = torch.randn(512, 300, generator=g).half().cuda()
    outs = [O.crt_matmul(a, b, 21, 21, False, False, False, blk, w, s)[0]
            for blk, w, s in [((128, 128, 64), 8, 3), ((64, 64, 64), 4, 2), ((32, 128, 128), 4, 3)]]
    assert all(torch.equal(outs[0].view(torch.int32), o.view(torch.int32)) for o in outs[1:])


def test_portable_equals_digit_kernel_where_both_exact():
    g = torch.Generator().manual_seed(2)
    a = torch.randint(-8, 9, (70, 640), generator=g).half()
    b = torch.randint(-8, 9, (640, 50), generator=g).half()
    crt = O.portable_matmul(a.cuda(), b.cuda())
    dig = T.emulate_matmul(a.float().numpy(), b.float().numpy())
    assert np.array_equal(_bits(crt), dig.view(np.int32))
    assert torch.equal(crt.cpu(), (a.double() @ b.double()).float())


@pytest.mark.parametrize("out", ["float32", "float64"])
def test_exact_matmul_multi_limb(out):
    g = torch.Generator().manual_seed(3)
    a = torch.randn(33, 300, generator=g, dtype=torch.float64)
    b = torch.randn(300, 41, generator=g, dtype=torch.float64)
    a = a.float().double()                      # float32 values: exact at modest bits
    b = b.float().double()
    od = getattr(torch, out)
    C, n = O.exact_matmul(a.cuda(), b.cuda(), od)
    ba, bb = O.exact_bits(a.numpy(), 1), O.exact_bits(b.numpy(), 0)
    want = O.emulate(a.numpy(), b.numpy(), ba, bb, True, False, out == "float64")
    assert n > O.MAX_SINGLE
    assert np.array_equal(C.cpu().numpy(), want)


def test_exact_matmul_refuses_wide_rows():
    a = torch.tensor([[1.0, 2.0 ** -70]], dtype=torch.float64).cuda()
    b = torch.ones(2, 1, dtype=torch.float64).cuda()
    with pytest.raises(O.Ozaki2Error) as e:
        O.exact_matmul(a, b)
    assert e.value.code == "TS1431"


def test_f64_integers_equal_sliced_and_native():
    g = torch.Generator().manual_seed(4)
    a = torch.randint(-1000, 1000, (300, 700), generator=g).double().cuda()
    b = torch.randint(-1000, 1000, (700, 200), generator=g).double().cuda()
    crt, info = O.crt_matmul_f64(a, b)
    sl, sinfo = f64emu.sliced_matmul(a, b)
    nat = (a.cpu() @ b.cpu())
    assert torch.equal(crt.cpu(), nat) and torch.equal(sl.cpu(), nat)
    assert info.gemms < sinfo.gemms


@pytest.mark.parametrize("wide", [False, True])
def test_f64_bound_and_accuracy(wide):
    g = torch.Generator().manual_seed(5 + wide)
    a = torch.randn(256, 1024, generator=g, dtype=torch.float64)
    b = torch.randn(1024, 192, generator=g, dtype=torch.float64)
    if wide:
        a = a * torch.exp2(torch.randint(-20, 21, a.shape, generator=g).double())
    C, info = O.crt_matmul_f64(a.cuda(), b.cuda(), check_cpu=True)
    assert info.cpu_checked and info.worst_bound_ratio <= 1.0
    from fractions import Fraction
    A, Bt, Cc = a.tolist(), b.t().tolist(), C.cpu()
    for i, j in [(0, 0), (17, 191), (255, 3), (100, 100), (31, 77)]:
        ex = sum(Fraction(x) * Fraction(y) for x, y in zip(A[i], Bt[j]))
        sc = sum(abs(x * y) for x, y in zip(A[i], Bt[j]))
        assert float(abs(Fraction(float(Cc[i, j])) - ex)) / sc < 2.3e-16
