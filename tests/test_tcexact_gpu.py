"""Portable tensor cores on a GPU (sm_80 and newer): compiled contraction kernels equal the NumPy
emulation bit for bit, for every launch config the tuner may pick. Skipped without CUDA."""
import numpy as np
import pytest
import torch

from truestar import kernel as K
from truestar.kernel import Graph
from truestar.kernel import tcexact as X
from truestar.kernel import triton_backend as tb

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() == 0
                                or torch.cuda.get_device_capability() < (8, 0), reason="needs sm_80+")

TD = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def _out(x):
    return x["c"] if isinstance(x, dict) else x


def _mm(dtype):
    g = Graph()
    a = g.input("a", (K.sym("M"), K.sym("K")), dtype)
    b = g.input("b", (K.sym("K"), K.sym("N")), dtype)
    return g.fuse({"c": a @ b})[0][1]


@pytest.mark.parametrize("dtype,tf32", [("float16", False), ("bfloat16", False), ("float32", True)])
@pytest.mark.parametrize("shape", [(37, 50, 200), (128, 96, 1024)])
def test_contraction_equals_emulation_for_every_config(dtype, tf32, shape):
    M, N, Kd = shape
    rs = np.random.RandomState(M + N)
    a = torch.from_numpy(rs.standard_normal((M, Kd)).astype(np.float32)).to(TD[dtype])
    b = torch.from_numpy(rs.standard_normal((Kd, N)).astype(np.float32)).to(TD[dtype])
    want = X.emulate_matmul(a.float().numpy(), b.float().numpy(), X.PORTABLE_BK, tf32)
    want = torch.from_numpy(want).to(TD[dtype]).float().numpy()   # stored in the operand dtype
    kern = _mm(dtype)
    ck = K.compile(kern, "cuda", allow_tf32=tf32, portable_tensor_cores=True)
    ag, bg = a.cuda(), b.cuda()
    got = _out(ck(a=ag, b=bg)).float().cpu().numpy()
    assert np.array_equal(got.view(np.int32), want.view(np.int32))
    for cfg in ((16, 32, 64, 4, 3), (64, 64, 64, 4, 2), (128, 64, 64, 8, 2)):
        c = tb._cfg(*cfg)
        other = K.compile(kern, "cuda", allow_tf32=tf32, portable_tensor_cores=True, _config=c)
        out = _out(other(a=ag, b=bg)).float().cpu().numpy()
        assert np.array_equal(out.view(np.int32), want.view(np.int32)), cfg


def test_plain_mode_unchanged():
    kern = _mm("float16")
    ck = K.compile(kern, "cuda")
    a = torch.randn(64, 128, device="cuda").half()
    b = torch.randn(128, 32, device="cuda").half()
    torch.testing.assert_close(_out(ck(a=a, b=b)).float(), (a.float() @ b.float()), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype,tf32", [("float16", False), ("float32", True)])
def test_non_finite_inputs_equal_the_emulation_and_ieee(dtype, tf32):
    """K-02: the device engines and the NumPy twin give the same IEEE values for inf and NaN
    inputs (inf with finite partners is +-inf, not NaN), for every config the tuner may pick."""
    rs = np.random.RandomState(5)
    M, Kd, N = 40, 200, 24
    a = rs.standard_normal((M, Kd)).astype(np.float32)
    b = rs.standard_normal((Kd, N)).astype(np.float32)
    a[0, 3], a[1, 70], a[2, 150] = np.inf, -np.inf, np.nan
    b[70, 4] = 0.0
    b[120, 9] = -np.inf
    a[6, 120] = 0.0
    a = torch.from_numpy(a).to(TD[dtype])
    b = torch.from_numpy(b).to(TD[dtype])
    want = X.emulate_matmul(a.float().numpy(), b.float().numpy(), X.PORTABLE_BK, tf32)
    want = torch.from_numpy(want).to(TD[dtype]).float().numpy()
    with np.errstate(invalid="ignore", over="ignore"):
        a64, b64 = a.double().numpy(), b.double().numpy()
        ieee = (a64[:, :, None] * b64[None, :, :]).sum(axis=1)
    bad = ~np.isfinite(ieee)
    assert np.isposinf(ieee[0]).any() and np.isneginf(ieee[0]).any() and np.isnan(ieee[6, 9])
    assert np.array_equal(np.isnan(want[bad]), np.isnan(ieee[bad]))
    assert np.array_equal(want[bad & ~np.isnan(ieee)], ieee[bad & ~np.isnan(ieee)].astype(np.float32))
    kern = _mm(dtype)
    ag, bg = a.cuda(), b.cuda()
    for c in (None, (16, 32, 64, 4, 3), (64, 64, 64, 4, 2)):
        kw = {} if c is None else {"_config": tb._cfg(*c)}
        ck = K.compile(kern, "cuda", allow_tf32=tf32, portable_tensor_cores=True, **kw)
        got = _out(ck(a=ag, b=bg)).float().cpu().numpy()
        nan = np.isnan(want)
        assert np.array_equal(np.isnan(got), nan), c
        assert np.array_equal(got[~nan].view(np.int32), want[~nan].view(np.int32)), c
