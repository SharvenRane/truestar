"""kernel/cpu_shared.contract packs B into float64 column panels when its columns are contiguous and
N is a multiple of VEC_COLS (direct_b): the backward matmuls of a linear layer, dX = dY W with W
[out, in] read as [K, N] and dW = dY^T X. The rows of A are widened once and the register tiles
(_tilew_ir) take the widened values. Every element must still be the plain loop nest's: float64
products of the widened float32 values (exact) added in k order to accumulators from 0.0."""

import numpy as np
import pytest
from numpy.lib.stride_tricks import as_strided

from truestar.kernel import cpu_shared as S

SPECIAL = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30, -3e38]


def _ref(a, b):
    """The loop nest in numpy: a [M, K], b [K, N], products in float64, k in order."""
    acc = np.zeros((a.shape[0], b.shape[1]))
    for k in range(a.shape[1]):
        acc = acc + a[:, k:k + 1].astype(np.float64) * b[k:k + 1, :].astype(np.float64)
    return acc


def _same(c, ref, case):
    assert np.array_equal(np.isnan(c), np.isnan(ref)), case
    ok = ~np.isnan(ref)
    assert np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64)), case


def _views(a, b):
    va = as_strided(a, shape=(1, 1) + a.shape, strides=(0, 0) + a.strides)
    vb = as_strided(b, shape=(1, 1, a.shape[0]) + b.shape, strides=(0, 0, 0) + b.strides)
    return va, vb


def test_backward_layouts_take_the_packed_panels():
    """dX = dY W and dW = dY^T X of a 1024 wide linear layer read B packed; columns that are not
    contiguous or N not a multiple of VEC_COLS keep the copy."""
    rng = np.random.default_rng(0)
    dy = rng.standard_normal((64, 1024)).astype(np.float32)
    w = rng.standard_normal((1024, 1024)).astype(np.float32)
    x = rng.standard_normal((64, 256)).astype(np.float32)
    c = np.empty((64, 1024))
    assert S.direct_b(*_views(dy, w), c)                                   # dX: W as [K, N]
    assert S.direct_b(*_views(dy.T, x), np.empty((1024, 256)))             # dW: A strided along k
    assert S.direct_b(*_views(dy.astype(np.float64), w.astype(np.float64)), c)
    assert not S.direct_b(*_views(dy, w.T), c)                             # columns strided: swapped roles
    assert not S.direct_b(*_views(dy, w[:, :1000]), np.empty((64, 1000)))  # N not a multiple of 32
    assert not S.direct_b(*_views(dy, w.astype(np.float64)), c)            # mixed dtypes: no register tiles


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("m,kd,n,trans_a", [(64, 1024, 1024, False), (1024, 64, 256, True), (5, 300, 32, False),
                                            (3, 1, 64, True), (67, 129, 160, False), (1, 7, 96, True),
                                            (4, 0, 32, False), (600, 1000, 32, False), (7, 257, 1056, False),
                                            (66, 200, 1024, True)])
def test_packed_panels_match_the_loop_nest(dtype, m, kd, n, trans_a):
    """Four and one row tiles, a narrow last panel (160 = 128 + 32), an empty sum, A strided along k
    (dW), rows times K over AW_MAX (each tile widens its own rows), and LOCAL_PANELS panels or more
    with many k rows (each task packs its own panel; 1056 = 8 x 128 + 32): the loop nest's bits,
    with infinities, signed zeros, subnormal and huge values in A and B."""
    rng = np.random.default_rng(m * 7 + kd + n)
    a = rng.standard_normal((kd, m) if trans_a else (m, kd)).astype(dtype)
    b = rng.standard_normal((kd, n)).astype(dtype)
    for t in (a, b):
        if t.size > 20:
            t.reshape(-1)[rng.permutation(t.size)[:len(SPECIAL)]] = SPECIAL
    a = a.T if trans_a else a
    va, vb = _views(a, b)
    c = np.full((m, n), 7.0)
    assert S.direct_b(va, vb, c) or kd == 0     # numpy's strides of an empty dim are its own
    S.contract(va, vb, c, 0, m)
    _same(c, _ref(a, b), (dtype, m, kd, n, trans_a))


@pytest.mark.parametrize("m", [6, 12, 13, 17, 64, 65])
def test_local_panels_six_row_tiles_match_the_loop_nest(m):
    """dX = dY W over LOCAL_PANELS panels or more: tiles of LOCAL_ROWS rows (_tile6w), then four
    and one row tiles for the rest; the loop nest's bits with special values, and the 6 row tile
    alone (a [6, K] block against one panel) is the loop nest too."""
    assert S.LOCAL_ROWS == 6
    rng = np.random.default_rng(m)
    kd, n = 160, 1024
    a = rng.standard_normal((m, kd)).astype(np.float32)
    b = rng.standard_normal((kd, n)).astype(np.float32)
    for t in (a, b):
        t.reshape(-1)[rng.permutation(t.size)[:len(SPECIAL)]] = SPECIAL
    a[0, :3] = [np.nan, 0.0, -0.0]
    va, vb = _views(a, b)
    c = np.full((m, n), 7.0)
    S.contract(va, vb, c, 0, m)
    _same(c, _ref(a, b), ("local", m))
    _same(_tile6(a[:6].astype(np.float64), b[:, :32].astype(np.float64)), _ref(a[:6], b[:, :32]), "tile6")


def _tile6(aw, bw):
    import numba

    @numba.njit
    def run(aw, bw, c):
        pa = aw.ctypes.data
        K = aw.shape[1]
        S._tile6w(pa, pa + 8 * K, pa + 16 * K, pa + 24 * K, pa + 32 * K, pa + 40 * K, 1, bw.ctypes.data,
                  bw.shape[1], c.ctypes.data, c.shape[1], K)
    c = np.empty((6, bw.shape[1]))
    run(np.ascontiguousarray(aw), np.ascontiguousarray(bw), c)
    return c


def test_packed_panels_of_batched_b_and_row_ranges():
    """B with its own block per batch (e0 > 1: the rows of one tile can fall in two blocks, then
    each takes one row tiles) and a range of rows q0 .. q0 + nr."""
    rng = np.random.default_rng(3)
    R0, R2, kd, n = 3, 5, 40, 64
    a = rng.standard_normal((R0, R2, kd)).astype(np.float32)
    b = rng.standard_normal((R0, kd, n)).astype(np.float32)
    va = a.reshape(R0, 1, R2, kd)
    vb = as_strided(b, shape=(R0, 1, R2, kd, n), strides=(b.strides[0], 0, 0, b.strides[1], b.strides[2]))
    c = np.empty((R0 * R2, n))
    assert S.direct_b(va, vb, c)
    S.contract(va, vb, c, 0, R0 * R2)
    ref = np.concatenate([_ref(a[i], b[i]) for i in range(R0)])
    _same(c, ref, "batched")
    part = np.empty((7, n))
    S.contract(va, vb, part, 6, 7)
    _same(part, ref[6:13], "rows 6 .. 13")


def test_packed_panels_catch_a_planted_order_change():
    """The bitwise check above would see a sum in another order (columns of A over a wide range of
    scales, where float64 sums of float32 products are not exact)."""
    rng = np.random.default_rng(9)
    a = rng.standard_normal((8, 96)).astype(np.float32)
    a = (a * (2.0 ** (12 * (np.arange(96) % 5 - 2)))).astype(np.float32)
    b = rng.standard_normal((96, 64)).astype(np.float32)
    c = np.empty((8, 64))
    S.contract(*_views(a, b), c, 0, 8)
    rev = _ref(a[:, ::-1], b[::-1])
    assert not np.array_equal(c.view(np.int64), rev.view(np.int64))
    _same(c, _ref(a, b), "order")


# ----------------------------------------------------------------------------- float32 results
# A kernel whose output is the product itself (a weight gradient dW = dY^T X) calls contract32,
# which stores float32 results from the register tiles: the generated epilogue's rounding and its
# canonical NaN, without a float64 buffer of the whole product.

def _epilogue(c64):
    o = c64.astype(np.float32)
    o.view(np.int32)[np.isnan(c64)] = 0x7FC00000
    return o


@pytest.mark.parametrize("m,kd,n,batched", [(1024, 64, 1024, False), (1024, 64, 256, False), (5, 7, 32, False),
                                            (3, 33, 40, False), (70, 1000, 64, False), (15, 9, 96, True),
                                            (2, 0, 32, False)])
def test_contract32_is_contract_then_the_epilogue(m, kd, n, batched):
    """Register tile stores (direct32) and the fallback (N not a multiple of 32): the bits of
    contract's float64 accumulators stored by the epilogue, with NaN, infinities, float32 overflow
    and subnormal values."""
    rng = np.random.default_rng(m + kd + n)
    if batched:
        R0, R2 = 3, m // 3
        a = rng.standard_normal((R0, R2, kd)).astype(np.float32)
        b = rng.standard_normal((R0, kd, n)).astype(np.float32)
        a.reshape(-1)[:4] = [np.nan, np.inf, 3e38, 1e-40]
        va = a.reshape(R0, 1, R2, kd)
        vb = as_strided(b, shape=(R0, 1, R2, kd, n), strides=(b.strides[0], 0, 0, b.strides[1], b.strides[2]))
    else:
        a = rng.standard_normal((kd, m)).astype(np.float32)
        b = rng.standard_normal((kd, n)).astype(np.float32)
        if a.size > 10:
            a.reshape(-1)[:5] = [np.inf, -np.inf, np.nan, 3e38, 1e-40]
            b.reshape(-1)[7:9] = [np.inf, 3e38]
        va, vb = _views(a.T, b)
    c = np.empty((m, n))
    S.contract(va, vb, c, 0, m)
    o = np.full((m, n), 5.0, np.float32)
    assert S.direct32(va, vb, o, m) == (n % 32 == 0) or kd == 0     # numpy strides of an empty dim
    with np.errstate(over="ignore", invalid="ignore"):
        want = _epilogue(c)
    S.contract32(va, vb, o, 0, m)
    assert np.array_equal(o.view(np.int32), want.view(np.int32)), (m, kd, n, batched)


def _direct32(src: str, acc: str) -> bool:
    """Whether src stores a product only output from the register tiles: contract32 under the
    float64 contract, kernel/cpu_mm32.mm32 into the output itself (not into a buffer for an
    epilogue) under the float32 contract."""
    import re
    if acc == "float64":
        return "contract32" in src
    return re.search(r"_mm\.mm32\(\w+, \w+, o\d+, 0,", src) is not None


@pytest.mark.parametrize("acc", ["float32", "float64"])
def test_a_product_only_kernel_calls_contract32_with_the_loop_nest_bits(monkeypatch, acc):
    """The generated kernel of y = a^T b (dW) calls contract32 (under the float32 contract mm32
    into the output) and gives the plain loop nest's bits (cpu_backend.TILE off) of its contract up
    to the canonical NaN; with an epilogue it keeps contract (mm32 into a buffer)."""
    import torch
    from truestar import kernel as K
    monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    M, N, R = K.sym("M"), 64, K.sym("R")
    a, b = K.buffer("a", (R, M)), K.buffer("b", (R, N))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", R)
    k = K.kernel("dw", [K.output("y", (i, j), K.reduce_sum(r, a[r, i] * b[r, j]))])
    kr = K.kernel("dwr", [K.output("y", (i, j), K.relu(K.reduce_sum(r, a[r, i] * b[r, j])))])
    fs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        fs.append(K.compile(k, "cpu"))
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    old, new = fs
    assert _direct32(new.art.source, acc) and not _direct32(old.art.source, acc)
    assert "_mm." not in old.art.source and "_sh." not in old.art.source
    with_epilogue = K.compile(kr, "cpu").art.source
    assert not _direct32(with_epilogue, acc)
    assert ("_sh.contract(" if acc == "float64" else "_mm.mm32(") in with_epilogue
    g = torch.Generator().manual_seed(4)
    for m, rr in ((96, 64), (7, 33), (130, 5)):
        x, y = torch.randn(rr, m, generator=g), torch.randn(rr, N, generator=g)
        assert torch.equal(old(a=x, b=y).view(torch.int32), new(a=x, b=y).view(torch.int32)), (m, rr)


@pytest.mark.parametrize("acc", ["float32", "float64"])
def test_a_product_only_kernel_compiles_without_a_numba_warning(monkeypatch, tmp_path, acc):
    """contract32's kernel has no parallel loop of its own: it is compiled serial, so numba never
    prints a NumbaPerformanceWarning (examples/cookbook scripts must run with a clean stderr)."""
    import warnings

    import torch
    from truestar import kernel as K
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))     # a cold compile, not a cache hit
    monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    K.clear_memory_cache()
    M, N, R = K.sym("M"), 32, K.sym("R")
    a, b = K.buffer("a", (R, M)), K.buffer("b", (R, N))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", R)
    k = K.kernel("dw_quiet", [K.output("y", (i, j), K.reduce_sum(r, a[r, i] * b[r, j]))])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f = K.compile(k, "cpu")
        f(a=torch.randn(9, 40), b=torch.randn(9, N))
    assert _direct32(f.art.source, acc) and "parallel=False" in f.art.source
    assert not [x for x in w if "Numba" in type(x.message).__name__], [str(x.message)[:200] for x in w]


@pytest.mark.parametrize("acc", ["float32", "float64"])
def test_contract32_refuses_non_float32_output(monkeypatch, acc):
    """A product only kernel whose output is float16 or bfloat16 must not use contract32:
    contract32 writes float32 results, so a narrower output would get wrong values and a
    buffer overrun (E-1)."""
    import torch
    from truestar import kernel as K
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    M, N, R = K.sym("M"), 32, K.sym("R")
    a, b = K.buffer("a", (R, M)), K.buffer("b", (R, N))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", R)
    prod = K.reduce_sum(r, a[r, i] * b[r, j])
    for dt in ("float16", "bfloat16"):
        k = K.kernel(f"dw_{dt}", [K.output("y", (i, j), prod, dtype=dt)])
        f = K.compile(k, "cpu")
        assert not _direct32(f.art.source, acc), f"{dt} output must not use contract32"
    k32 = K.kernel("dw_f32", [K.output("y", (i, j), prod)])
    f32 = K.compile(k32, "cpu")
    assert _direct32(f32.art.source, acc), "float32 output should use contract32"
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
