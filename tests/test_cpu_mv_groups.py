"""contract's scalar form (few rows, a linear layer's [out, in] weight: decode) runs MV_GROUPS groups
of 8 columns per register call (cpu_shared._mv_ir groups), each group its own accumulator chain. Every
column must still be the plain sum: acc = 0.0, then for k in order acc + float64(a[k]) * float64(w[n, k])
(an exact product for float32 operands, rounded once by the add; for float64 operands the product
rounded, then the add), bit for bit, on every column block, tail and K tail."""

import numpy as np
import pytest

numba = pytest.importorskip("numba")

from numpy.lib.stride_tricks import as_strided  # noqa: E402

from truestar.kernel import cpu_shared as S  # noqa: E402


def _plain(x, W):
    """The loop nest's sums in numpy float64: k in order, one rounding per add (exact products for
    float32 operands; float64 operands round the product first, as the loop nest does)."""
    x64 = x.astype(np.float64)
    W64 = W.astype(np.float64)
    acc = np.zeros((x.shape[0], W.shape[0]))
    for k in range(x.shape[1]):
        acc = acc + x64[:, k:k + 1] * W64[:, k][None, :]
    return acc


def _contract(x, W):
    R, K = x.shape
    N = W.shape[0]
    A = as_strided(x, shape=(1, 1, R, K), strides=(0, 0, x.strides[0], x.strides[1]))
    # B has the row axes of A at stride 0, as a generated kernel passes it (cpu_backend)
    B = as_strided(W, shape=(1, 1, R, K, N), strides=(0, 0, 0, W.strides[1], W.strides[0]))
    C = np.full((R, N), np.nan)
    S.contract(A, B, C, 0, R)
    return C


def test_the_scalar_form_takes_groups_of_columns():
    assert S.MV_GROUPS >= 2 and S.MV_COLS == 8 * S.MV_GROUPS


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("R", [1, 3])
@pytest.mark.parametrize("K,N", [(256, 704), (13, 32), (8, 40), (7, 75), (64, 31), (33, 3)])
def test_every_column_is_the_plain_sum_bit_for_bit(dtype, R, K, N):
    rng = np.random.default_rng(K * 1000 + N + R)
    # wide exponent range, so a reordered or fused sum would show in the bits
    x = (rng.standard_normal((R, K)) * np.exp2(rng.integers(-20, 20, (R, K)))).astype(dtype)
    W = (rng.standard_normal((N, K)) * np.exp2(rng.integers(-20, 20, (N, K)))).astype(dtype)
    got = _contract(x, W)
    want = _plain(x, W)
    assert np.array_equal(got.view(np.int64), want.view(np.int64))


def test_strided_rows_of_a_and_b():
    rng = np.random.default_rng(7)
    xb = rng.standard_normal((2, 300)).astype(np.float32)
    Wb = rng.standard_normal((140, 300)).astype(np.float32)
    x, W = xb[:, ::2], Wb[::2, ::2]      # k strided in A and in B, rows of B strided
    got = _contract(x, W)
    assert np.array_equal(got.view(np.int64), _plain(x, W).view(np.int64))


SPECIAL = [np.inf, -np.inf, np.nan, -0.0, 1e-40, -1e-45, 3e38, -3e38]


def _same(c, ref, case):
    """Bit for bit, a NaN as a NaN (its payload is stored canonical by every epilogue)."""
    assert np.array_equal(np.isnan(c), np.isnan(ref)), case
    ok = ~np.isnan(ref)
    assert np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64)), case


def test_float32_decode_shapes_take_the_wide_form():
    """float32 rows against a weight read along k (decode's linear layers, the vocab head, the
    attention scores) run the wide form (_mvw_ir); float64 operands, K below MVW_K and a k strided
    weight keep the grouped form."""
    def views(x, W):
        R, K = x.shape
        A = as_strided(x, shape=(1, 1, R, K), strides=(0, 0, x.strides[0], x.strides[1]))
        B = as_strided(W, shape=(1, 1, R, K, W.shape[0]), strides=(0, 0, 0, W.strides[1], W.strides[0]))
        return A, B, np.empty((R, W.shape[0]))
    f = np.float32
    for K, N in ((256, 704), (704, 256), (256, 2048), (32, 256), (16, 8)):
        assert S.mv_wide(*views(np.ones((1, K), f), np.ones((N, K), f)), 1), (K, N)
    assert not S.mv_wide(*views(np.ones((1, 256)), np.ones((64, 256))), 1)          # float64
    assert not S.mv_wide(*views(np.ones((1, 15), f), np.ones((64, 15), f)), 1)      # K < MVW_K
    W = np.ones((64, 512), f)[:, ::2]                                               # k strided
    assert not S.mv_wide(*views(np.ones((1, 256), f), W), 1)


@pytest.mark.parametrize("R", [1, 2, 3])
@pytest.mark.parametrize("K,N", [(256, 704), (16, 8), (17, 9), (31, 15), (48, 64), (100, 23), (300, 7),
                                 (704, 40)])
def test_wide_form_is_the_plain_sum_with_tails_and_specials(R, K, N):
    """Every column of the wide form is the loop nest's sum: full blocks of 16 k, the k tail, the
    column tail past the last block of 8, inf, -inf, NaN, -0, subnormals and values near the top
    of the float32 range (products of 1e38 scale overflow nothing: float64 is wide)."""
    rng = np.random.default_rng(K * 31 + N * 7 + R)
    x = (rng.standard_normal((R, K)) * np.exp2(rng.integers(-30, 30, (R, K)))).astype(np.float32)
    W = (rng.standard_normal((N, K)) * np.exp2(rng.integers(-30, 30, (N, K)))).astype(np.float32)
    flat = W.reshape(-1)
    pos = rng.choice(flat.size, size=min(flat.size // 4, 40), replace=False)
    flat[pos] = np.array(SPECIAL * 5, dtype=np.float32)[:pos.size]
    x[0, 0] = -0.0
    if K > 20:
        x[-1, K - 3] = 1e-42
    with np.errstate(over="ignore", invalid="ignore"):
        _same(_contract(x, W), _plain(x, W), (R, K, N))
    # all zero products of signed zeros: +0.0 stays +0.0 (the accumulator starts at +0.0)
    z = np.full((R, K), -0.0, np.float32)
    w0 = np.where(np.isfinite(W), np.abs(W) * 0, np.float32(0.0)).astype(np.float32)
    _same(_contract(z, w0), _plain(z, w0), "zeros")


def test_wide_form_on_strided_views_and_separate_weights_per_row():
    """Rows of A with a stride, weight rows with a stride (a slice of a wider buffer), and a weight
    per row (the attention scores: B indexed by the row axes, as a GQA head group)."""
    rng = np.random.default_rng(11)
    xb = rng.standard_normal((3, 2, 96)).astype(np.float32)
    Wb = rng.standard_normal((2, 50, 200)).astype(np.float32)
    x = xb[:, 1, :]                 # rows 2 * 96 floats apart
    W = Wb[0, :, 8:104]             # rows 200 floats apart, k contiguous
    with np.errstate(over="ignore", invalid="ignore"):
        _same(_contract(x, W), _plain(x, W), "strided")
    # one weight per row (three rows: the scalar form): B indexed by the row axis
    K, N = 96, 50
    Wr = rng.standard_normal((3, N, 120)).astype(np.float32)[:, :, :K]
    A = as_strided(x, shape=(1, 1, 3, K), strides=(0, 0, x.strides[0], x.strides[1]))
    B = as_strided(Wr, shape=(1, 1, 3, K, N), strides=(0, 0, Wr.strides[0], Wr.strides[2], Wr.strides[1]))
    C = np.full((3, N), np.nan)
    assert S.mv_wide(A, B, C, 3)
    S.contract(A, B, C, 0, 3)
    for r in range(3):
        _same(C[r:r + 1], _plain(x[r:r + 1], Wr[r]), r)


def test_wide_form_takes_attention_rows_with_a_weight_per_row():
    """Attention scores of a decode step: 8 rows (2 kv heads x 4 query heads), each row's weight the
    K cache of its kv head, K = head_dim. Rows up to MVW_ROWS with a weight indexed by the row axes
    take the wide form; a weight shared by every row (a linear layer) at 4 rows or more keeps the
    vector form. Bit for bit the plain sums, with specials in q and the cache."""
    rng = np.random.default_rng(13)
    for G, D, P in ((4, 32, 256), (3, 40, 37), (2, 17, 70)):
        q = (rng.standard_normal((2, G, D)) * np.exp2(rng.integers(-20, 20, (2, G, D)))).astype(np.float32)
        kc = (rng.standard_normal((2, P, D)) * np.exp2(rng.integers(-20, 20, (2, P, D)))).astype(np.float32)
        flat = kc.reshape(-1)
        flat[rng.choice(flat.size, 16, replace=False)] = np.array(SPECIAL * 2, dtype=np.float32)
        q[0, 0, 0] = -0.0
        A = as_strided(q, shape=(1, 2, G, D), strides=(0, q.strides[0], q.strides[1], q.strides[2]))
        B = as_strided(kc, shape=(1, 2, G, D, P), strides=(0, kc.strides[0], 0, kc.strides[2], kc.strides[1]))
        C = np.full((2 * G, P), np.nan)
        assert S.mv_wide(A, B, C, 2 * G) and 2 * G <= S.MVW_ROWS
        with np.errstate(over="ignore", invalid="ignore"):
            S.contract(A, B, C, 0, 2 * G)
            for h in range(2):
                for g in range(G):
                    _same(C[h * G + g:h * G + g + 1], _plain(q[h, g][None, :], kc[h]), (G, D, P, h, g))


def test_attention_scores_kernel_calls_contract_with_the_loop_nest_bits(monkeypatch):
    """A scores kernel with four row axes ([batch, kv head, group, query] x positions, the masked
    softmax input of GQA decode) calls contract once per batch index; the values (positions along
    k, head_dim the contiguous columns) keep the tiled loop nest. Bits of TRUESTAR_CPU_TILE=0."""
    import math
    import torch
    from truestar import kernel as K
    B_, T, Sq = K.sym("B"), K.sym("T"), K.sym("S")
    q = K.buffer("q", (B_, 2, 4, T, 32))
    kc = K.buffer("kc", (B_, 2, 1, Sq, 32))
    m = K.buffer("m", (1, 1, 1, T, Sq))
    b, h, g, t, s, d = (K.axis(n, z) for n, z in (("b", B_), ("h", 2), ("g", 4), ("t", T), ("s", Sq), ("d", 32)))
    dot = K.reduce_sum(d, q[b, h, g, t, d] * kc[b, h, 0, s, d])
    k = K.kernel("scores4", [K.output("y", (b, h, g, t, s), K.where(K.ne(m[0, 0, 0, t, s], 0.0), dot * 0.1767766952966369, -math.inf))])
    fs = []
    for tile in ("0", "1"):
        monkeypatch.setenv("TRUESTAR_CPU_TILE", tile)
        fs.append(K.compile(k, "cpu"))
    monkeypatch.delenv("TRUESTAR_CPU_TILE")
    old, new = fs
    assert "_sh.contract(" in new.art.source and "_sh.contract(" not in old.art.source
    gen = torch.Generator().manual_seed(3)
    for bb, tt, ss in ((1, 1, 256), (2, 3, 37)):
        qq = torch.randn(bb, 2, 4, tt, 32, generator=gen)
        kk = torch.randn(bb, 2, 1, ss, 32, generator=gen)
        kk.view(-1)[:6] = torch.tensor([math.inf, -math.inf, math.nan, -0.0, 1e-40, 3e38])
        mm = (torch.rand(1, 1, 1, tt, ss, generator=gen) > 0.3).float()
        a, c = old(q=qq, kc=kk, m=mm), new(q=qq, kc=kk, m=mm)
        nan = torch.isnan(a)
        assert torch.equal(torch.isnan(c), nan)
        assert torch.equal(a[~nan].view(torch.int32), c[~nan].view(torch.int32)), (bb, tt, ss)
