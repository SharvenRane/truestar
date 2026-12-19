"""kernel/cpu_shared.contract's narrow form (narrow_b): a linear layer's [out, in] weight with at
most NARROW_N output columns (a classifier head, Linear 1024 to 10 of the S7 bench row mlp_fwd).
Each task copies the weight's rows as the columns of a float64 block and runs register tiles of
NARROW_ROWS rows of A across every column. Every element must still be the plain loop nest's:
float64 products of the widened float32 values (exact) added in k order to accumulators from 0.0
(float64 operands: the product rounded, then the add)."""

import numpy as np
import pytest
from numpy.lib.stride_tricks import as_strided

from truestar.kernel import cpu_shared as S

SPECIAL32 = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30, -3e38, np.nan]
SPECIAL64 = [np.inf, -np.inf, 5e-320, 1e200, -0.0, 1e300, -1e200, np.nan]


def _ref(a, w):
    """The loop nest in numpy: a [M, K], w [N, K] (y = a w^T), products in float64, k in order."""
    acc = np.zeros((a.shape[0], w.shape[0]))
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(a.shape[1]):
            acc = acc + a[:, k:k + 1].astype(np.float64) * w[:, k].astype(np.float64)[None, :]
    return acc


def _same(c, ref, case):
    assert np.array_equal(np.isnan(c), np.isnan(ref)), case
    ok = ~np.isnan(ref)
    assert np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64)), case


def _views(a, w):
    """A [1, 1, M, K] and B [1, 1, M, K, N] over w [N, K] read as [K, N] (the generated kernel's)."""
    va = as_strided(a, shape=(1, 1) + a.shape, strides=(0, 0) + a.strides)
    vb = as_strided(w, shape=(1, 1, a.shape[0], w.shape[1], w.shape[0]), strides=(0, 0, 0, w.strides[1], w.strides[0]))
    return va, vb


def test_a_classifier_head_takes_the_narrow_form():
    """Linear 1024 to 10 at 64 rows, and 2 to NARROW_N columns, take it; 17 columns, contiguous
    columns, fewer than VEC_COLS rows or mixed dtypes do not."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 1024)).astype(np.float32)
    w = rng.standard_normal((17, 1024)).astype(np.float32)
    assert S.NARROW_N == 16
    for n in (2, 10, 16):
        assert S.narrow_b(*_views(x, w[:n]), np.empty((64, n)), 64), n
    assert S.narrow_b(*_views(x.astype(np.float64), w[:10].astype(np.float64)), np.empty((64, 10)), 64)
    assert not S.narrow_b(*_views(x, w), np.empty((64, 17)), 64)                      # 17 columns
    wt = np.ascontiguousarray(w[:10].T)                                                   # [K, N], columns contiguous
    vb = as_strided(wt, shape=(1, 1, 64, 1024, 10), strides=(0, 0, 0) + wt.strides)
    assert not S.narrow_b(_views(x, w)[0], vb, np.empty((64, 10)), 64)
    assert not S.narrow_b(*_views(x[:31], w[:10]), np.empty((31, 10)), 31)              # few rows
    assert not S.narrow_b(*_views(x, w[:10].astype(np.float64)), np.empty((64, 10)), 64)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("m,kd", [(64, 1024), (32, 1), (33, 7), (70, 9), (41, 257), (96, 1027), (39, 0)])
def test_narrow_form_matches_the_loop_nest(dtype, m, kd):
    """N tails 1 .. 17 (1 and 17 take other forms), row tails (row tiles and task groups
    partly filled), K tails (widened eight at a time, then one by one) and an empty sum, with
    infinities, NaN, signed zeros, subnormal values and products that overflow float32."""
    rng = np.random.default_rng(m * 31 + kd)
    sp = SPECIAL32 if dtype == np.float32 else SPECIAL64
    for n in range(1, 18):
        a = rng.standard_normal((m, kd)).astype(dtype)
        w = rng.standard_normal((n, kd)).astype(dtype)
        for t in (a, w):
            if t.size > 40:
                t.reshape(-1)[rng.permutation(t.size)[:len(sp)]] = sp
        va, vb = _views(a, w)
        c = np.full((m, n), 7.0)
        # numpy's strides of a dim of size 0 or 1 are its own: the layout test needs K > 1
        assert S.narrow_b(va, vb, c, m) == (2 <= n <= 16) or kd <= 1
        S.contract(va, vb, c, 0, m)
        _same(c, _ref(a, w), (dtype, m, kd, n))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_narrow_form_of_strided_rows_and_row_ranges(dtype):
    """A strided along k (no widening eight at a time), rows from a batched A ([R0, R1, R2, K]
    flattened), a range of rows q0 .. q0 + nr, and a C wider than N (row stride over N)."""
    rng = np.random.default_rng(5)
    kd, n = 300, 10
    big = rng.standard_normal((48, 2 * kd)).astype(dtype)
    a = big[:, ::2]                                             # k stride 2 elements
    w = rng.standard_normal((n, kd)).astype(dtype)
    va, vb = _views(a, w)
    assert va.strides[3] != va.itemsize
    c = np.empty((48, n))
    assert S.narrow_b(va, vb, c, 48)
    S.contract(va, vb, c, 0, 48)
    _same(c, _ref(a, w), "strided k")
    a3 = rng.standard_normal((3, 2, 9, kd)).astype(dtype)
    va3 = a3
    vb3 = as_strided(w, shape=(3, 2, 9, kd, n), strides=(0, 0, 0, w.strides[1], w.strides[0]))
    ref = _ref(a3.reshape(-1, kd), w)
    c3 = np.empty((54, n))
    S.contract(va3, vb3, c3, 0, 54)
    _same(c3, ref, "batched rows")
    part = np.empty((40, n))
    assert S.narrow_b(va3, vb3, part, 40)
    S.contract(va3, vb3, part, 7, 40)
    _same(part, ref[7:47], "rows 7 .. 47")
    wide = np.full((48, 2 * n), 3.0)
    S.contract(va, vb, wide[:, :n], 0, 48)
    _same(wide[:, :n], _ref(a, w), "C row stride")
    assert np.all(wide[:, n:] == 3.0)


def test_narrow_form_catches_a_planted_order_change():
    """The bitwise check above would see a sum in another order (columns of A over a wide range
    of scales, where float64 sums of float32 products are not exact)."""
    rng = np.random.default_rng(9)
    a = rng.standard_normal((40, 96)).astype(np.float32)
    a = (a * (2.0 ** (12 * (np.arange(96) % 5 - 2)))).astype(np.float32)
    w = rng.standard_normal((10, 96)).astype(np.float32)
    c = np.empty((40, 10))
    S.contract(*_views(a, w), c, 0, 40)
    assert not np.array_equal(c.view(np.int64), _ref(a[:, ::-1], w[:, ::-1]).view(np.int64))
    _same(c, _ref(a, w), "order")


@pytest.mark.parametrize("acc", ["float32", "float64"])
def test_a_classifier_head_kernel_gives_the_loop_nest_bits(monkeypatch, acc):
    """The generated kernel of y = x w^T + b with 10 columns calls contract (narrow form; under
    the float32 contract kernel/cpu_mm32.mm32, its swapped roles) and gives the plain loop nests'
    bits (cpu_backend.TILE off) of its contract, NaN and float32 overflow included (the first call's
    check against float64 is off: an overflow to inf is the point here)."""
    import torch
    from truestar import kernel as K
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    M, KD, N = K.sym("M"), 1024, 10
    x, w, b = K.buffer("x", (M, KD)), K.buffer("w", (N, KD)), K.buffer("b", (N,))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", KD)
    k = K.kernel("head", [K.output("y", (i, j), K.reduce_sum(r, x[i, r] * w[j, r]) + b[j])])
    fs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        fs.append(K.compile(k, "cpu"))
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    old, new = fs
    form = "_sh.contract(" if acc == "float64" else "_mm.mm32("
    assert form in new.art.source and form not in old.art.source
    g = torch.Generator().manual_seed(4)
    for m in (64, 33, 100):
        xv, wv, bv = torch.randn(m, KD, generator=g), torch.randn(N, KD, generator=g), torch.randn(N, generator=g)
        xv[0, :4] = torch.tensor([float("inf"), -0.0, 1e-40, 3e38])
        xv[1, 5] = float("nan")
        wv[2, 0] = 3e38
        want = old(x=xv, w=wv, b=bv)
        assert torch.equal(want.view(torch.int32), new(x=xv, w=wv, b=bv).view(torch.int32)), m
