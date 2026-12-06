"""Certified order free sums (kernel/certsum.py, docs/ORDER_FREE_SUM.md "Certify or fall back"):
a fast float64 pass plus a proven bound decides most rows, the exact integer path the rest, and
the bits equal ordersum.order_free_sum for every input."""
import itertools

import numpy as np
import pytest
import torch

from truestar.kernel import ordersum as O

numba = pytest.importorskip("numba")

from truestar.kernel import certsum as C  # noqa: E402

F32_MAX = float(np.finfo(np.float32).max)


def bits(t):
    return t.contiguous().view(torch.int32)


def check_equal(x, **kw):
    """Certified result against both exact definitions (torch and NumPy); returns the counts."""
    got, cnt = C.certified_order_free_sum(x, 1, return_counts=True, **kw)
    want = O.order_free_sum(x, 1)
    alt = torch.from_numpy(O.order_free_sum_numpy(x.numpy(), 1))
    assert torch.equal(bits(want), bits(alt))
    bad = (bits(got) != bits(want)).nonzero().flatten()
    assert bad.numel() == 0, (f"{bad.numel()} rows differ, first row {bad[:5].tolist()}: "
                              f"{got[bad[:5]].tolist()} vs {want[bad[:5]].tolist()}")
    assert cnt.rows == x.shape[0]
    assert cnt.certified + cnt.fallback + cnt.special + cnt.zero == cnt.rows
    return cnt


def mismatches(x, **kw):
    got = C.certified_order_free_sum(x, 1, **kw)
    return int((bits(got) != bits(O.order_free_sum(x, 1))).sum())


def pad(rows):
    """Rows of different lengths as one float32 matrix (zeros never change an order free sum)."""
    n = max(len(r) for r in rows)
    out = torch.zeros(len(rows), n)
    for i, r in enumerate(rows):
        out[i, :len(r)] = torch.tensor(r, dtype=torch.float32)
    return out


def exact_total(row):
    """(T, emax) of one row by the definition's own integer steps."""
    emax = O.anchor(row[None], 1)
    q, _, _, _ = O.quantize(row[None], emax)
    return int(q.sum()), int(emax)


def to_midpoint(row):
    """Append terms that put the row's exact grid total T on a float32 rounding midpoint, or
    None when that fails (a total below 2**24 grid steps, or a piece beyond float32)."""
    T, emax = exact_total(row)
    if T <= 0:
        return None
    p = T.bit_length() - 1
    if p < 24:
        return None
    spacing = 1 << (p - 23)
    mid = (T // spacing) * spacing + spacing // 2
    L = emax - 126 - O.PRECISION_BITS
    # the gap in grid steps, cut into pieces of at most 24 significant bits (each a float32 that
    # is an integer number of grid steps, so the grid keeps it exactly)
    D, pieces = mid - T, []
    while D:
        a = abs(D)
        cut = max(a.bit_length() - 24, 0)
        piece = (a >> cut) << cut
        pieces.append(float(np.float32(np.sign(D) * piece * 2.0 ** L)))
        D -= int(np.sign(D)) * piece
    if not all(np.isfinite(pieces)):
        return None
    out = torch.cat([row, torch.tensor(pieces, dtype=torch.float32)])
    T2, emax2 = exact_total(out)
    return out if (T2 == mid and emax2 == emax) else None


# --------------------------------------------------------------------------- hand built rows


def adversarial_rows():
    ulp1 = 2.0 ** -23
    rows = [
        [1.0, 2.0 ** -24],                       # exact tie, to even (down)
        [1.0 + ulp1, 2.0 ** -24],                # exact tie, to even (up)
        [2.0 ** -24, 1.0],                       # order does not matter
        [1.0, 2.0 ** -24, 2.0 ** -45],           # true sum above the tie, grid sum on it
        [1.0, 2.0 ** -24, -(2.0 ** -45)],
        [1.0, 2.0 ** -24, 2.0 ** -39],           # half a grid step: ties to even on the grid
        [1.0, 2.0 ** -24, 3 * 2.0 ** -39],
        [1.0, -(2.0 ** -24), 2.0 ** -45],        # tie of the binade below
        [2.0 ** 60, 1.0, -(2.0 ** 60)],          # 1.0 lost on the grid: total 0
        [2.0 ** 60, 2.0 ** 45, -(2.0 ** 60)],    # 2**45 kept: on the grid
        [1e4, -1e4, 1e-3],
        [F32_MAX, 2.0 ** 103],                   # tie at the top: rounds to 2**128, inf
        [F32_MAX, 2.0 ** 102],
        [F32_MAX, F32_MAX],                      # overflow to inf
        [-F32_MAX, -F32_MAX],
        [F32_MAX, -F32_MAX, 1.0],
        [1e-45, 1e-45, 1e-45],                   # subnormal terms
        [1e-45, -1e-45],
        [2.0 ** -126, -(2.0 ** -149)],
        [2.0 ** -100, -(2.0 ** -100) + 2.0 ** -123, 2.0 ** -148],   # subnormal result
        [2.0 ** -89, -(2.0 ** -89) * (1 - 2.0 ** -23), 2.0 ** -150 * 3],
        [2.0 ** -88, -(2.0 ** -88), 2.0 ** -149],                    # the low branch edge
        [-0.0, -0.0],
        [0.0, -0.0],
        [5e-324 * 0, 0.0],
        [1.0],
        [-1.0],
        [7.0, -7.0],
    ]
    return pad(rows)


def test_hand_built_boundary_rows_equal_the_exact_path():
    cnt = check_equal(adversarial_rows())
    assert cnt.fallback >= 8
    assert cnt.zero >= 3


def test_special_values_follow_the_counts():
    x = torch.randn(6, 50, generator=torch.Generator().manual_seed(3))
    x[0, 3] = float("nan")
    x[1, 5] = float("inf")
    x[2, 1], x[2, 7] = float("inf"), float("-inf")
    x[3, 0] = float("-inf")
    x[4, :] = float("inf")
    x[5, 9] = float("nan")
    x[5, 10] = float("-inf")
    cnt = check_equal(x)
    assert cnt.special == 6


def test_edge_shapes_dims_and_refusals():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(3, 5, 7, generator=g)
    for dim in (0, 1, 2, -1):
        for keepdim in (False, True):
            got = C.certified_order_free_sum(x, dim, keepdim)
            want = O.order_free_sum(x, dim, keepdim)
            assert got.shape == want.shape and torch.equal(bits(got), bits(want))
    assert torch.equal(bits(C.certified_order_free_sum(torch.zeros(4, 0), 1)), bits(torch.zeros(4)))
    assert C.certified_order_free_sum(torch.zeros(0, 5), 1).shape == (0,)
    s = torch.tensor(3.5)
    assert C.certified_order_free_sum(s).item() == 3.5
    with pytest.raises(O.OrderFreeSumError):
        C.certified_order_free_sum(torch.ones(3, dtype=torch.float64))
    noncontig = torch.randn(9, 40, generator=g).t()
    assert torch.equal(bits(C.certified_order_free_sum(noncontig, 1)), bits(O.order_free_sum(noncontig, 1)))


def test_counts_and_process_totals():
    C.reset_counts()
    x = torch.randn(64, 300, generator=torch.Generator().manual_seed(5))
    _, a = C.certified_order_free_sum(x, 1, return_counts=True)
    _, b = C.certified_order_free_sum(adversarial_rows(), 1, return_counts=True)
    assert C.TOTALS.rows == a.rows + b.rows
    assert C.TOTALS.fallback == a.fallback + b.fallback
    assert 0.0 <= a.fallback_rate <= 1.0
    assert set(a.as_dict()) >= {"rows", "certified", "recounted", "fallback", "special", "zero",
                                "fallback_rate"}
    _, e = C.certified_order_free_sum(x, 1, return_counts=True, _force_exact=True)
    assert e.fallback == e.rows


# --------------------------------------------------------------------------- exhaustive small domains


def small_values():
    """Float32 values with 3 bit significands across every binade class: zeros, subnormals, the
    low branch (below 2**-88), ordinary, near overflow, both signs."""
    vals = {0.0, -0.0}
    for e in list(range(-149, -140)) + [-127, -126, -125, -100, -90, -89, -88, -87, -40, -24, -1,
                                         0, 1, 23, 24, 60, 100, 126, 127]:
        for m in (1.0, 1.25, 1.5, 1.75):
            v = float(np.float32(m * 2.0 ** e))
            if v != 0.0 and np.isfinite(v):
                vals.add(v)
                vals.add(-v)
    vals.add(F32_MAX)
    vals.add(-F32_MAX)
    return sorted(vals, key=lambda v: (v, np.copysign(1, v)))


def test_exhaustive_pairs_of_the_small_domain():
    v = small_values()
    x = torch.tensor(list(itertools.product(v, repeat=2)), dtype=torch.float32)
    cnt = check_equal(x)
    assert cnt.fallback > 0


def test_exhaustive_triples_of_a_reduced_domain():
    v = small_values()[::4]
    x = torch.tensor(list(itertools.product(v, repeat=3)), dtype=torch.float32)
    cnt = check_equal(x)
    assert cnt.fallback > 0 and cnt.certified > 0


# --------------------------------------------------------------------------- built to straddle


def midpoint_rows(count, n, seed, long_float64_error=False):
    """`count` rows whose exact grid total is a float32 rounding midpoint, each followed by rows
    a few grid steps (or float64 steps, for long rows) to either side of it."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    found = 0
    tries = 0
    while found < count and tries < 20 * count:
        tries += 1
        if long_float64_error:
            # all positive, half the terms near the maximum and half 2**-15 below it with bits
            # down to the grid step: every partial sum of the float64 pass, in any lane split,
            # needs more than 53 bits, so it rounds again and again
            big = 1 + torch.rand(n // 2, generator=g)
            small = (1 + torch.rand(n - n // 2, generator=g)) * 2.0 ** -15
            row = torch.cat([big, small])[torch.randperm(n, generator=g)]
        else:
            kind = tries % 4
            row = torch.randn(n, generator=g)
            if kind == 1:
                row = row * torch.exp2(torch.randint(-30, 10, (n,), generator=g).float())
            elif kind == 2:
                row = row.abs()
            elif kind == 3:
                row = torch.randint(-1000, 1000, (n,), generator=g).float() * 2.0 ** -10
        m = to_midpoint(row)
        if m is None:
            continue
        found += 1
        rows.append(m)
        T, emax = exact_total(m)
        L = emax - 126 - O.PRECISION_BITS
        if long_float64_error:
            # a float64 step of the total is 2**(p - 52) grid steps; go 1/16 to 8 of them either way.
            # With 512 bit vectors (8 lanes, several accumulators) the fast pass's partial sums are
            # short and round less, so only the sub step offsets show the wrong side there
            step = T.bit_length() - 53
            extras = [s * 2.0 ** (L + step + j) for j in range(-4, 4) for s in (1, -1)]
        else:
            # one grid step either side, and the true sum off the midpoint by terms the grid drops
            extras = [2.0 ** L, -(2.0 ** L), 2.0 ** (L - 3), -(2.0 ** (L - 3))]
        for extra in extras:
            rows.append(torch.cat([m, torch.tensor([extra], dtype=torch.float32)]))
    return pad([r.tolist() for r in rows])


def test_rows_on_rounding_midpoints_fall_back_and_equal_the_exact_path():
    x = midpoint_rows(60, 257, seed=10)
    assert x.shape[0] >= 200
    cnt = check_equal(x)
    assert cnt.fallback >= x.shape[0] // 5


def test_the_grid_term_of_the_bound_is_needed():
    """Rows whose true sum is off a midpoint only by terms the grid drops: without the grid part
    of the bound the certificate would accept the wrong side."""
    x = midpoint_rows(60, 257, seed=11)
    assert mismatches(x, _grid_term=False) > 0
    check_equal(x)


def test_the_float64_part_of_the_bound_is_needed():
    """Long rows where the float64 pass rounds: with the bound scaled away the certificate takes
    the wrong side of a midpoint; with the proven bound every row is right."""
    x = midpoint_rows(3, 1 << 20, seed=12, long_float64_error=True)
    assert mismatches(x, _bound_scale=0.0, _grid_term=False) > 0
    check_equal(x)


# --------------------------------------------------------------------------- large randomized


def random_rows(seed, rows, n):
    g = torch.Generator().manual_seed(seed)
    kind = seed % 8
    if kind == 0:
        x = torch.randn(rows, n, generator=g)
    elif kind == 1:   # huge spread: 2**-120 to 2**120
        x = torch.randn(rows, n, generator=g) * torch.exp2(torch.randint(-120, 120, (rows, n), generator=g).float())
    elif kind == 2:   # cancelling halves
        a = torch.randn(rows, n // 2, generator=g) * 1e6
        x = torch.cat([a, -a + torch.randn(rows, n // 2, generator=g)], 1)
    elif kind == 3:   # subnormals and the low branch
        x = torch.randn(rows, n, generator=g) * torch.exp2(torch.randint(-150, -80, (rows, n), generator=g).float())
    elif kind == 4:   # small integers on a coarse grid: many exact ties
        x = torch.randint(-4, 5, (rows, n), generator=g).float() * 2.0 ** -24 \
            + (torch.rand(rows, 1, generator=g) < 0.5).float()
    elif kind == 5:   # near overflow
        x = torch.randn(rows, n, generator=g) * 1e38
    elif kind == 6:   # random bit patterns, specials included
        x = torch.randint(-2 ** 31, 2 ** 31 - 1, (rows, n), generator=g, dtype=torch.int64).to(torch.int32).view(torch.float32)
    else:             # heavy tail with zeros
        x = torch.randn(rows, n, generator=g) ** 5 * (torch.rand(rows, n, generator=g) < 0.7).float()
    return x


@pytest.mark.parametrize("seed", range(16))
def test_large_randomized_rows_equal_the_exact_path(seed):
    n = [1, 2, 3, 7, 64, 1000, 4097, 333][seed % 8 if seed < 8 else (seed + 3) % 8]
    rows = max(64, 200_000 // max(n, 1))
    check_equal(random_rows(seed, rows, n))


def test_cancellation_to_a_subnormal_total_through_both_roundings():
    """The low branch rounds twice (24 bits, then the subnormal grid): rows built to land there."""
    g = torch.Generator().manual_seed(13)
    a = torch.rand(4000, 1, generator=g) * 2.0 ** -95 + 2.0 ** -96
    off = torch.randint(-2 ** 20, 2 ** 20, (4000, 1), generator=g).float() * 2.0 ** -150
    x = torch.cat([a, -(a + off), torch.randint(-3, 4, (4000, 3), generator=g).float() * 2.0 ** -151], 1)
    cnt = check_equal(x)
    assert cnt.fallback > 0


def test_fallback_rate_is_small_on_gaussian_rows():
    """Not a bit claim: the filter only pays when most rows certify."""
    x = torch.randn(2048, 1024, generator=torch.Generator().manual_seed(14))
    cnt = check_equal(x)
    assert cnt.fallback_rate < 0.02


def test_the_ordersum_hard_rows_equal_the_exact_path():
    from test_ordersum import hard_rows
    for seed in range(4):
        check_equal(hard_rows(n=600 + 2 * seed, seed=seed))


def test_equal_to_the_kernel_ir_order_free_sum_on_the_cpu():
    from truestar import kernel as K
    from test_ordersum import hard_rows
    M, N = K.sym("M"), K.sym("N")
    xb = K.buffer("x", (M, N), "float32")
    i, r = K.axis("i", M), K.axis("r", N)
    fn = K.compile(K.kernel("osum_rows_cert", [K.output("y", (i,), K.order_free_sum(r, xb[i, r]))]), "cpu")
    x = hard_rows(n=514, seed=7)
    assert torch.equal(bits(C.certified_order_free_sum(x, 1)), bits(fn(x=x)))
    m = midpoint_rows(20, 513, seed=8)
    assert torch.equal(bits(C.certified_order_free_sum(m, 1)), bits(fn(x=m)))
