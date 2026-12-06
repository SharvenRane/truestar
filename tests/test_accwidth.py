"""Range contracts for exact integer accumulators (src/truestar/kernel/accwidth.py, docs/ACC_WIDTH.md).

* the chunk rule, exhaustively on narrow registers: every partial sum of every order fits, and one
  more column does not;
* the int32 boundary with the real torch int32 matmul: a weight set exactly at the limit, and one
  past it;
* both widths give the same exact integers (int32, int32 chunks, int64, Python integers);
* the sticky flag stays zero on valid data and a violating operand is refused (TS1340);
* the wired paths: tcexact's digit sums, ozaki2's residue GEMMs, the int8 W8A8 kernel guard.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from truestar import codes
from truestar.kernel import accwidth as W


# ----------------------------------------------------------------------------- the rule, exhaustive


def _register_run(a, w, order, chunk, limit):
    """(exact total, wrapped total, every partial in range) of sum a_k w_k accumulated chunk by
    chunk in a signed register holding [-(limit + 1), limit], in the given order inside each chunk;
    chunk totals added exactly."""
    mod = 2 * (limit + 1)
    total, wrapped, inside = 0, 0, True
    K = len(w)
    for k0 in range(0, K, chunk):
        idx = [k for k in order if k0 <= k < k0 + chunk]
        exact = reg = 0
        for k in idx:
            exact += int(a[k]) * int(w[k])
            inside &= -(limit + 1) <= exact <= limit
            reg = (reg + int(a[k]) * int(w[k]) + limit + 1) % mod - (limit + 1)
        total += exact
        wrapped += reg
    return total, wrapped, inside


@pytest.mark.parametrize("limit", [3, 7, 15])
@pytest.mark.parametrize("A", [1, 2])
def test_chunk_rule_exhaustive_on_narrow_registers(limit, A):
    K = 3
    acts = list(itertools.product(range(-A, A + 1), repeat=K))
    orders = list(itertools.permutations(range(K)))
    for w in itertools.product(range(-2, 3), repeat=K):
        wabs = np.abs(np.asarray([w], dtype=np.int64))
        L = W._largest_chunk(wabs, A, limit, 1)
        if L == 0:      # a single product can exceed the register
            assert A * int(wabs.max()) > limit
            continue
        for a in acts:
            for order in orders:
                exact, wrapped, inside = _register_run(a, w, order, L, limit)
                assert inside and wrapped == exact, (w, A, limit, L, a, order)
        if L < K:       # one more column: some window and some activation leave the register
            worst = max(abs(sum(int(a[k]) * w[k] for k in range(s, s + L + 1)))
                        for s in range(K - L) for a in acts)
            assert worst > limit, (w, A, limit, L)


def test_window_l1_is_the_largest_window_sum():
    rng = np.random.default_rng(3)
    w = np.abs(rng.integers(-9, 10, (5, 17)))
    for L in range(1, 18):
        ref = max(int(w[n, s:s + L].sum()) for n in range(5) for s in range(17 - L + 1))
        assert W.max_window_l1(w, L) == ref
    assert W.max_window_l1(w, 40) == int(w.sum(1).max())


# ----------------------------------------------------------------------------- the int32 boundary


def _raw_int32(a, w):
    return (torch.from_numpy(a).to(torch.int32) @ torch.from_numpy(w).to(torch.int32).t()).to(torch.int64)


def test_weight_set_exactly_at_the_int32_limit_and_one_past():
    a = np.ones((1, 3), dtype=np.int64)              # the worst activation for nonnegative w
    w = np.array([[2 ** 30, 2 ** 30 - 1, 0]], dtype=np.int64)   # L1 = 2**31 - 1 exactly
    cw = W.certify_weight(w, 1)
    p = cw.plan
    assert p.width == "int32" and p.bound == W.INT32_MAX and p.chunks == 1
    assert int(W.contract(a, cw)) == 2 ** 31 - 1 == int(_raw_int32(a, w))
    w[0, 2] = 1                                       # L1 = 2**31: one past
    assert int(W.contract(a, cw)) == 2 ** 31 - 1      # the certified copy is unchanged
    cw = W.certify_weight(w, 1)
    p = cw.plan
    assert p.width == "int32_chunks" and p.bound == W.INT32_MAX + 1
    assert int(W.contract(a, cw)) == 2 ** 31          # exact
    assert int(_raw_int32(a, w)) == -2 ** 31          # what one int32 would have returned


def test_int8_activation_boundary_at_127():
    l1 = W.INT32_MAX // 127                           # 16,909,320
    k = -(-l1 // 127)
    w = np.full((1, k), 127, dtype=np.int64)
    w[0, -1] -= 127 * k - l1                          # sum |w| = l1 exactly
    a = np.full((1, k), 127, dtype=np.int64)
    cw = W.certify_weight(w, 127)
    assert cw.plan.width == "int32" and 127 * cw.plan.l1_max <= W.INT32_MAX
    assert int(W.contract(a, cw)) == 127 * l1 == int(_raw_int32(a, w))
    w[0, -1] += 1
    cw = W.certify_weight(w, 127)
    assert cw.plan.width == "int32_chunks" and cw.plan.chunks == 2
    assert int(W.contract(a, cw)) == 127 * (l1 + 1)
    assert int(_raw_int32(a, w)) != 127 * (l1 + 1)    # the raw int32 sum wraps


def test_a_single_product_beyond_int32_takes_int64():
    w = np.array([[2 ** 31, 3]], dtype=np.int64)
    cw = W.certify_weight(w, 1)
    assert cw.plan.width == "int64" and cw.plan.chunk == 0 and cw.data.dtype == torch.int64
    a = np.array([[1, -1]], dtype=np.int64)
    assert int(W.contract(a, cw)) == 2 ** 31 - 3


def test_beyond_int64_is_refused():
    w = np.full((1, 4), 2 ** 61, dtype=np.int64)
    with pytest.raises(W.AccumulatorWidthError, match="TS1341"):
        W.certify(w, 2)
    p = W.certify(np.full((1, 4), 3, dtype=np.int64), 1)
    p.require_width("int32")
    q = W.certify(np.full((1, 4), 2 ** 30, dtype=np.int64), 1)
    with pytest.raises(W.AccumulatorWidthError, match="TS1341"):
        q.require_width("int32", "a fixed kernel")


# ----------------------------------------------------------------------------- same integers


@pytest.mark.parametrize("act_bound,expect", [(127, "int32"), (127 * 300, "int32_chunks"), (2 ** 40, "int64")])
def test_every_width_gives_the_exact_integer(act_bound, expect):
    rng = np.random.default_rng(7)
    K = 2048
    w = rng.integers(-127, 128, (24, K))
    if expect == "int64":
        w[0, 0] = 2 ** 10
    cw = W.certify_weight(w, act_bound)
    assert cw.plan.width == expect
    a = rng.integers(-act_bound, act_bound + 1, (5, K), dtype=np.int64)
    a[0] = act_bound * np.sign(w[int(np.argmax(np.abs(w).sum(1)))])   # the worst row
    got = W.contract(a, cw).numpy()
    ref = W.contract_reference(a, w)
    assert (got.astype(object) == ref).all()
    assert (got == (torch.from_numpy(a) @ torch.from_numpy(w).t()).numpy()).all()   # int64 path


def test_chunk_is_aligned_and_certified():
    rng = np.random.default_rng(1)
    w = rng.integers(-127, 128, (8, 1000))
    p = W.certify(w, 127 * 1000, align=64)
    assert p.width == "int32_chunks" and p.chunk % 64 == 0
    assert 127 * 1000 * W.max_window_l1(np.abs(w), p.chunk) <= W.INT32_MAX
    assert 127 * 1000 * W.max_window_l1(np.abs(w), p.chunk + 64) > W.INT32_MAX


def test_plan_record():
    p = W.certify(np.ones((3, 5), dtype=np.int8), 128)
    d = p.as_dict()
    assert d["width"] == "int32" and d["l1_max"] == 5 and d["bound"] == 640 and d["channels_int32"] == 3
    assert len(d["fingerprint"]) == 16 and d["headroom_bits"] > 20
    assert W.certify(np.ones((3, 5), dtype=np.int8), 128).fingerprint == p.fingerprint


# ----------------------------------------------------------------------------- sticky flag


def test_flag_stays_zero_on_valid_data():
    rng = np.random.default_rng(0)
    w = rng.integers(-127, 128, (16, 256))
    cw = W.certify_weight(w, 127)
    flag = W.OverflowFlag()
    for _ in range(50):
        a = rng.integers(-127, 128, (4, 256))
        W.contract(a, cw, flag=flag)
    assert not flag.set and int(flag.word[0]) == 0
    flag.check()


def test_a_violating_operand_is_refused_and_the_flag_sticks():
    cw = W.certify_weight(np.ones((2, 8), dtype=np.int64), 127)
    flag = W.OverflowFlag()
    a = np.full((1, 8), 127, dtype=np.int64)
    a[0, 3] = -128
    with pytest.raises(W.AccumulatorRangeError, match="TS1340") as e:
        W.contract(a, cw, flag=flag)
    assert e.value.code == "TS1340" and flag.set
    with pytest.raises(W.AccumulatorRangeError):       # sticky: a later valid call still sees it
        W.contract(np.zeros((1, 8), dtype=np.int64), cw, flag=flag)
    flag.reset()
    assert int(W.contract(np.zeros((1, 8), dtype=np.int64), cw, flag=flag).sum()) == 0


def test_int8_minus_128_counts_as_128():
    cw = W.certify_weight(torch.ones((1, 4), dtype=torch.int8), 127)
    with pytest.raises(W.AccumulatorRangeError):
        W.contract(torch.tensor([[-128, 0, 0, 0]], dtype=torch.int8), cw)


def test_a_weight_plan_needs_its_certified_weight():
    w = np.ones((2, 4), dtype=np.int64)
    with pytest.raises(W.AccumulatorWidthError, match="TS1341"):
        W.contract(np.ones((1, 4), dtype=np.int64), w, W.certify(w, 1))
    sp = W.static_plan(4, 3, 2)
    assert int(W.contract(np.full((1, 4), 3), np.full((1, 4), -2), sp)) == -24
    with pytest.raises(W.AccumulatorRangeError, match="TS1340"):     # the weight side is checked too
        W.contract(np.ones((1, 4), dtype=np.int64), np.full((1, 4), 3), sp)


def test_codes_are_registered():
    for c in W.CODES:
        assert c in codes.CODES and codes.CODES[c][0] == codes.ERROR
    assert codes.slug("TS1340") == "accumulator_range_violated"
    assert codes.slug("TS1341") == "accumulator_width_refused"


# ----------------------------------------------------------------------------- wired paths


def _digit_sums_int64(da, db):
    return (da[0] @ db[0], da[0] @ db[1] + da[1] @ db[0], da[0] @ db[2] + da[1] @ db[1] + da[2] @ db[0])


def _emulate_block_int64(a, b):
    from truestar.kernel import tcexact as X
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    da, ea = X.block_digits(a, 1)
    db, eb = X.block_digits(b, 0)
    f0, f1, f2 = (f.astype(np.float32) for f in _digit_sums_int64(da, db))
    w = np.float32(2.0 ** -X.DIGIT_BITS)
    s = ((f2 * w).astype(np.float32) + f1).astype(np.float32)
    s = ((s * w).astype(np.float32) + f0).astype(np.float32)
    with np.errstate(over="ignore", under="ignore"):
        s = ((s * X._p2(ea - X.TOP)[:, None]).astype(np.float32) * X._p2(eb - X.TOP)[None, :]).astype(np.float32)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        s = X.ieee_special(a, b, s)
    return s


@pytest.mark.parametrize("kb", [16, 32, 64, 128])
def test_tcexact_digit_sums_int32_equal_int64(kb):
    from truestar.kernel import tcexact as X
    assert X.acc_plan(kb).width == "int32"
    rng = np.random.default_rng(kb)
    for trial in range(4):
        a = rng.standard_normal((33, kb)).astype(np.float32) * np.float32(2.0 ** rng.integers(-8, 8))
        b = rng.standard_normal((kb, 29)).astype(np.float32)
        if trial == 3:      # worst case: every digit at its largest magnitude
            a = np.full((33, kb), 127.0 / 128.0 * (1 + 2 ** -7 + 2 ** -14), dtype=np.float32)
            b = -a[:29].T.copy()
        da, _ = X.block_digits(a, 1)
        db, _ = X.block_digits(b, 0)
        for got, ref in zip(X.digit_sums(da, db), _digit_sums_int64(da, db)):
            assert got.dtype == np.int64 and (got == ref).all()
        assert (X.emulate_block(a, b).view(np.int32) == _emulate_block_int64(a, b).view(np.int32)).all()


def test_tcexact_non_finite_blocks_bits_unchanged():
    from truestar.kernel import tcexact as X
    rng = np.random.default_rng(2)
    a = rng.standard_normal((12, 64)).astype(np.float32)
    b = rng.standard_normal((64, 10)).astype(np.float32)
    a[1, 5], a[4, 0], a[7, 63] = np.inf, np.nan, -np.inf
    b[3, 2], b[9, 9], b[0, 0] = -np.inf, np.nan, 0.0
    with np.errstate(invalid="ignore", over="ignore"):
        got = X.emulate_block(a, b)
        ref = _emulate_block_int64(a, b)
    assert (got.view(np.int32) == ref.view(np.int32)).all()


def test_tcexact_matmul_bits_unchanged():
    from truestar.kernel import tcexact as X
    rng = np.random.default_rng(11)
    a = rng.standard_normal((17, 200)).astype(np.float32)
    b = rng.standard_normal((200, 23)).astype(np.float32)
    got = X.emulate_matmul(a, b)
    acc = np.zeros((17, 23), dtype=np.float32)
    for k0 in range(0, 200, 64):
        ab = np.zeros((17, 64), np.float32)
        bb = np.zeros((64, 23), np.float32)
        w = min(64, 200 - k0)
        ab[:, :w], bb[:w] = a[:, k0:k0 + w], b[k0:k0 + w]
        acc = (acc + _emulate_block_int64(ab, bb)).astype(np.float32)
    assert (got.view(np.int32) == acc.view(np.int32)).all()


def test_tcexact_refuses_a_digit_outside_its_range():
    from truestar.kernel import tcexact as X
    da = [np.zeros((2, 32), np.int64) for _ in range(3)]
    db = [np.zeros((32, 2), np.int64) for _ in range(3)]
    da[1][0, 0] = 200
    with pytest.raises(W.AccumulatorRangeError, match="TS1340"):
        X.digit_sums(da, db)


def test_ozaki2_residue_products_int32_equal_int64():
    from truestar.kernel import ozaki2 as O
    rng = np.random.default_rng(5)
    a = rng.standard_normal((9, 300))
    b = rng.standard_normal((300, 7))
    n = O.moduli_for(300, 21, 21)
    xa, _ = O.emulate_prep(a.astype(np.float32), 1, 21, False)
    xb, _ = O.emulate_prep(b.astype(np.float32), 0, 21, False)
    ra, rb = O.residues(xa, n), O.residues(xb, n)
    got = O.residue_products(ra, rb, 300)
    for j in range(n):
        assert (got[j] == np.mod(ra[j] @ rb[j], O.MODULI[j])).all()


def test_ozaki2_worst_case_at_max_k():
    from truestar.kernel import ozaki2 as O
    K = O.MAX_K
    ra = [np.full((2, K), -128, dtype=np.int64)]
    rb = [np.full((K, 2), -128, dtype=np.int64)]
    assert K * 128 * 128 <= W.INT32_MAX
    got = O.residue_products(ra, rb, K)[0]
    assert (got == (K * 128 * 128) % O.MODULI[0]).all()
    rb[0][5, 1] = 129
    with pytest.raises(W.AccumulatorRangeError, match="TS1340"):
        O.residue_products(ra, rb, K)


def _qw(data):
    from truestar.quant import formats as F
    N, K = data.shape
    return F.QuantWeight(F.parse("int8_dyn"), (N, K), data, torch.ones(N))


def _qa(data):
    from truestar.quant import formats as F
    return F.QuantAct(F.parse("int8_dyn"), data, torch.ones(data.shape[0]))


def test_i8_guard_is_free_for_usual_weights():
    from truestar.quant import kernels as Q
    qw = _qw(torch.randint(-127, 128, (64, 4096), dtype=torch.int8))
    p = Q.check_i8_accumulator(_qa(torch.randint(-128, 128, (3, 4096), dtype=torch.int8)), qw)
    assert p.width == "int32" and p.act_bound == 128
    assert Q.i8_accumulator_plan(qw) is p                       # certified once, cached
    qw.data[0, 0] = 5                                           # an in place change re-certifies
    assert Q.i8_accumulator_plan(qw) is not p


def test_i8_guard_refuses_a_wrapping_call():
    from truestar.quant import kernels as Q
    K = 140_000                                  # 127 * 127 * K > 2**31 - 1
    qw = _qw(torch.full((2, K), 127, dtype=torch.int8))
    assert Q.i8_accumulator_plan(qw).width == "int64"
    with pytest.raises(W.AccumulatorWidthError, match="TS1341"):
        Q.check_i8_accumulator(_qa(torch.full((1, K), -127, dtype=torch.int8)), qw)
    small = torch.zeros((1, K), dtype=torch.int8)
    small[0, :10] = 100                          # 100 * 127 * K fits int32: accepted
    assert Q.check_i8_accumulator(_qa(small), qw).width == "int64"
