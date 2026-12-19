"""The products of the CPU contraction contracts (kernel/cpu_wide.py, kernel/cpu_backend.acc_mode).

The float32 contract (the default from 0.3.1): each product of two float32 values goes into the
float32 accumulator by one fused multiply add, so the product itself is never rounded (the bits of
tests/cpu_acc_ref.py). TRUESTAR_CPU_ACC=float64 (0.3.0): every float64 accumulated sum takes the
product exactly (operands widened to float64), so its only rounding is the add. Checked for
compiled kernels with tiling on and off under both, for the shared kernels' float64 accumulators
against the exactly rounded sum (math.fsum), and for the same bits at every batch size and thread
count. The float32 product contract from before 0.3.0 (a product rounded to float32, then added), a
planted error of real bug size, differs on every case, and so does the other contract at k >= 33."""

import math
import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))
np = pytest.importorskip("numpy")
numba = pytest.importorskip("numba")

import cpu_acc_ref as R  # noqa: E402
from truestar import kernel as K  # noqa: E402


def _matmul():
    M, N, Kd = K.sym("M"), K.sym("N"), K.sym("Kd")
    a, w = K.buffer("a", (M, Kd)), K.buffer("w", (N, Kd))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    return K.kernel("mmx", [K.output("y", (i, j), K.reduce_sum(r, a[i, r] * w[j, r]))])


def _wide_range(m, kd, seed):
    """float32 rows whose columns span 2**-24 .. 2**24: the products' low bits matter."""
    g = np.random.default_rng(seed)
    a = g.standard_normal((m, kd)) * (2.0 ** (12 * (np.arange(kd) % 5 - 2)))
    return a.astype(np.float32)


def _model(a, w, exact=True):
    """float64 accumulators in k order; products exact (widened) or rounded to float32 first."""
    acc = np.zeros((a.shape[0], w.shape[0]))
    for k in range(a.shape[1]):
        if exact:
            p = a[:, k:k + 1].astype(np.float64) * w[:, k].astype(np.float64)[None, :]
        else:
            p = (a[:, k:k + 1] * w[:, k][None, :]).astype(np.float64)
        acc = acc + p
    return acc


SHAPES = [(1, 7, 40), (3, 33, 5), (8, 130, 96), (64, 70, 64), (5, 257, 33)]


def _acc(monkeypatch, acc):
    if acc == "float64":
        monkeypatch.setenv("TRUESTAR_CPU_ACC", "float64")
    else:
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)


@pytest.mark.parametrize("acc", ["float32", "float64"])
@pytest.mark.parametrize("tile", ["0", "1"])
@pytest.mark.parametrize("m,n,kd", SHAPES)
def test_compiled_contraction_takes_exact_products(monkeypatch, tile, m, n, kd, acc):
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")      # wide range rows: the bits are the check here
    _acc(monkeypatch, acc)
    f = K.compile(_matmul(), "cpu")
    src = f.art.source
    a = _wide_range(m, kd, m * 31 + n)
    w = np.random.default_rng(n).standard_normal((n, kd)).astype(np.float32)
    y = f(a=torch.from_numpy(a), w=torch.from_numpy(w)).numpy()
    f64 = _model(a, w).astype(np.float32)
    f32 = R.matmul_array(a, np.ascontiguousarray(w.T))
    old = _model(a, w, exact=False).astype(np.float32)
    # the two contracts give other bits on every shape with a k of 33 or more (at k = 5 the 15
    # sums of the (3, 33, 5) case happen to round alike)
    differ = kd >= 33
    if acc == "float32":
        # one fma32 per product (the plain loop nest, or the float32 tiles of kernel/cpu_mm32.py)
        assert "_fma32(" in src or "_mm.mm32(" in src
        assert "_wide(" not in src and "_sh.contract" not in src
        want = f32
        assert not differ or not np.array_equal(y.view(np.int32), f64.view(np.int32)), "the float64 contract must differ"
    else:
        assert "_wide(" in src or "_sh.contract(" in src or "_sh.contract32(" in src
        assert "_fma32(" not in src
        want = f64
        assert not differ or not np.array_equal(y.view(np.int32), f32.view(np.int32)), "the float32 contract must differ"
    assert np.array_equal(y.view(np.int32), want.view(np.int32)), (tile, m, n, kd, acc)
    assert not np.array_equal(y.view(np.int32), old.view(np.int32)), "the float32 product contract must differ"


def test_shared_kernel_accumulators_are_closer_to_the_exact_sum():
    """contract's float64 accumulators: the exact product path's error against the exactly
    rounded sum (math.fsum of the exact products) is below the float32 product path's."""
    from numpy.lib.stride_tricks import as_strided
    from truestar.kernel import cpu_shared as S
    errs = {}
    for m, n, kd in [(4, 64, 256), (1, 33, 1024), (16, 96, 512)]:
        a = np.random.default_rng(kd).standard_normal((m, kd)).astype(np.float32)
        w = np.random.default_rng(kd + 1).standard_normal((kd, n)).astype(np.float32)
        va = as_strided(a, shape=(1, 1, m, kd), strides=(0, 0, a.strides[0], a.strides[1]))
        vb = as_strided(w, shape=(1, 1, m, kd, n), strides=(0, 0, 0, w.strides[0], w.strides[1]))
        c = np.empty((m, n))
        S.contract(va, vb, c, 0, m)
        exact = np.array([[math.fsum(a[i].astype(np.float64) * w[:, j].astype(np.float64)) for j in range(n)]
                          for i in range(m)])
        rounded = _model(a, np.ascontiguousarray(w.T), exact=False)
        scale = np.abs(a).astype(np.float64) @ np.abs(w).astype(np.float64)
        errs[(m, n, kd)] = (float(np.max(np.abs(c - exact) / scale)), float(np.max(np.abs(rounded - exact) / scale)))
    print("max error / sum |a b| vs fsum (exact product path, float32 product path):", errs)
    for key, (now, before) in errs.items():
        assert now < before / 1000, (key, now, before)
        assert now < 2.0 ** -40, (key, now)


@pytest.mark.parametrize("acc", ["float32", "float64"])
@pytest.mark.parametrize("tile", ["0", "1"])
def test_rows_keep_their_bits_at_every_batch_size_and_thread_count(monkeypatch, tile, acc):
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    _acc(monkeypatch, acc)
    f = K.compile(_matmul(), "cpu")
    a = _wide_range(64, 96, 3)
    w = np.random.default_rng(4).standard_normal((70, 96)).astype(np.float32)
    tw = torch.from_numpy(w)
    full = f(a=torch.from_numpy(a), w=tw).numpy().copy()
    threads = numba.get_num_threads()
    try:
        for t in sorted({1, min(2, numba.config.NUMBA_NUM_THREADS)}):
            numba.set_num_threads(t)
            assert np.array_equal(f(a=torch.from_numpy(a), w=tw).numpy().view(np.int32), full.view(np.int32)), t
            for m in (1, 2, 3, 5, 8, 17):
                part = f(a=torch.from_numpy(np.ascontiguousarray(a[-m:])), w=tw).numpy()
                assert np.array_equal(part.view(np.int32), full[-m:].view(np.int32)), (t, m)
    finally:
        numba.set_num_threads(threads)


def test_wide_leaves_integers_and_float64_alone():
    from truestar.kernel.cpu_wide import wide
    f = numba.njit(lambda x: wide(x))
    big = np.int64(2 ** 62 + 1)
    assert f(big) == big and numba.typeof(f(big)) == numba.int64
    assert numba.typeof(f(np.float32(0.1))) == numba.float64 and f(np.float32(0.1)) == float(np.float32(0.1))
    assert f(0.1) == 0.1
    assert wide(np.float32(0.5)) == 0.5 and isinstance(wide(np.float32(0.5)), np.float64)
