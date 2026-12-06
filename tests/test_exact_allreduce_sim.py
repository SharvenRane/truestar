"""Schedule simulation proof of the integer gradient all reduce (truestar.parallel.dsim, plan item 5).

Every rank's decoded gradient bits equal the single process reference for every drawn world size,
unit partition, bucket split, bucket order, algorithm (ring, tree, recursive halving and doubling,
arrival order fold, SimTransport threads in bytes and native mode) and message arrival order; the
same schedules on float32 partials show order dependence (the negative control).
"""

from __future__ import annotations

import math
import random
import time
from fractions import Fraction

import pytest
import torch

from truestar.parallel import dsim
from truestar.parallel import fixedpoint as fp
from truestar.parallel.transport import exact_all_reduce, reduce_by_bytes

WORLDS = (1, 2, 3, 4, 5, 8, 16)


@pytest.fixture(autouse=True)
def _one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def summary():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return dsim.run_schedules(range(520), worlds=WORLDS, thread_every=26, max_delay_ms=0.3)
    finally:
        torch.set_num_threads(old)


def test_random_schedules_bitwise_identical(summary):
    assert summary["schedules"] >= 2000
    per = summary["schedules_per_algorithm"]
    for alg in dsim.PURE_ALGORITHMS + dsim.THREAD_ALGORITHMS:
        assert per[alg] > 0, alg
    assert set(summary["schedules_per_world"]) == {str(w) for w in WORLDS}
    ints = summary["integer"]
    assert ints["mismatches"] == []
    assert ints["schedules_differing_from_reference"] == 0
    assert ints["max_distinct_hashes_per_case"] == 1
    assert ints["cases_with_more_than_one_hash"] == 0


def test_float32_negative_control_sees_order(summary):
    ctrl = summary["float32_control"]
    # the same schedules on float32 partials give more than one bit pattern in most cases
    assert ctrl["cases_with_more_than_one_bit_pattern"] > summary["seeds"] // 4
    assert ctrl["schedules_differing_from_unit_order_sum"] > 0


def test_float_rank_order_sum_depends_on_world_size():
    found = None
    for seed in range(100):
        case = dsim.Case(seed)
        if case.n < 4:
            continue
        f2 = dsim.float_rank_order_sum(case, 2).view(torch.int32)
        f4 = dsim.float_rank_order_sum(case, 4).view(torch.int32)
        if not torch.equal(f2, f4):
            found = case
            break
    assert found is not None
    # the integer path on the same case agrees at W = 2 and W = 4
    for w in (2, 4):
        for alg in dsim.PURE_ALGORITHMS:
            assert dsim.run_pure(found, alg, w, 1000 + w)["ok"]


def test_simulator_catches_a_broken_algorithm():
    case = next(c for c in map(dsim.Case, range(50)) if c.n >= 3 and bool((c.q != 0).any()))
    bufs = [case.q[i] for i in range(3)]
    good = dsim.simulate("ring", bufs, dsim.add, random.Random(0))
    drop = dsim.simulate("ring", bufs, lambda a, b: a, random.Random(0))  # a fold that loses a message
    exact = bufs[0] + bufs[1] + bufs[2]
    assert all(torch.equal(g, exact) for g in good)
    assert not all(torch.equal(d, exact) for d in drop)


@pytest.mark.parametrize("alg", dsim.PURE_ALGORITHMS)
@pytest.mark.parametrize("w", WORLDS)
def test_algorithms_reduce_exactly(alg, w):
    g = torch.Generator().manual_seed(w)
    for seed in range(8):
        n = random.Random(seed).randint(0, 40)
        bufs = [torch.randint(-2 ** 40, 2 ** 40, (n,), generator=g) for _ in range(w)]
        total = bufs[0].clone()
        for b in bufs[1:]:
            total += b
        mx = torch.stack(bufs).max(0).values if n else total
        outs = dsim.simulate(alg, bufs, dsim.add, random.Random(seed))
        maxs = dsim.simulate(alg, bufs, dsim.maximum, random.Random(seed), identity=dsim.INT64_MIN)
        assert len(outs) == w and all(torch.equal(o, total) for o in outs)
        assert all(torch.equal(m, mx) for m in maxs)


# ----------------------------------------------------------------------------------------------------
# SimTransport threads


def test_simtransport_schedules_exact_all_reduce():
    rng = random.Random(7)
    runs = 0
    for seed in range(130):
        case = dsim.Case(10_000 + seed, max_units=24, max_numel=120)
        for mode in ("bytes", "native"):
            w = rng.choice(WORLDS)
            res = dsim.run_threads(case, mode, w, rng.getrandbits(32), max_delay_ms=0.3, delay_prob=0.2)
            assert res["ok"], (seed, mode, w)
            assert res["hashes"] == {dsim.digest(case.ref)}
            runs += 1
    assert runs >= 260


def test_simtransport_byte_paths_are_identity():
    w = 5

    def fn(tr):
        g = torch.Generator().manual_seed(tr.rank)
        mine = torch.randint(0, 256, (37,), generator=g, dtype=torch.uint8)
        gathered = tr.all_gather_bytes(mine)
        chunks = [torch.full((3,), 10 * tr.rank + j, dtype=torch.uint8) for j in range(w)]
        a2a = tr.all_to_all_bytes(chunks)
        bc = tr.broadcast_bytes(mine if tr.rank == 2 else torch.zeros(37, dtype=torch.uint8), 2)
        if tr.rank == 0:
            tr.send_bytes(mine, 1)
        got = tr.recv_bytes(37, 0) if tr.rank == 1 else None
        t = torch.tensor([tr.rank, -tr.rank, 2 ** 60 - tr.rank], dtype=torch.int64)
        return mine, gathered, a2a, bc, got, tr.all_reduce_int64(t, "sum"), tr.all_reduce_int64(t, "max"), \
            reduce_by_bytes(tr, t, "sum")

    outs = dsim.run_ranks(w, fn, seed=3, max_delay_ms=0.5, delay_prob=0.5)
    mines = [o[0] for o in outs]
    for r, (mine, gathered, a2a, bc, got, s, m, sb) in enumerate(outs):
        assert all(torch.equal(x, y) for x, y in zip(gathered, mines))
        assert [int(c[0]) for c in a2a] == [10 * j + r for j in range(w)]
        assert torch.equal(bc, mines[2])
        if r == 1:
            assert torch.equal(got, mines[0])
        total = sum(range(w))
        assert s.tolist() == [total, -total, w * 2 ** 60 - total]
        assert torch.equal(s, sb)
        assert m.tolist() == [w - 1, 0, 2 ** 60]


def test_simtransport_failure_does_not_hang():
    def raises(tr):
        if tr.rank == 2:
            raise KeyError("rank 2 fails")
        return tr.all_gather_bytes(torch.zeros(4, dtype=torch.uint8))

    t0 = time.monotonic()
    with pytest.raises(KeyError):
        dsim.run_ranks(4, raises, timeout=20.0)
    outs = dsim.run_ranks(4, raises, timeout=20.0, return_exceptions=True)
    assert isinstance(outs[2], KeyError)
    assert all(isinstance(o, dsim.SimAborted) for i, o in enumerate(outs) if i != 2)
    assert time.monotonic() - t0 < 10.0

    def absent(tr):  # rank 0 never joins the collective and returns without raising
        if tr.rank == 0:
            return None
        return tr.all_gather_bytes(torch.zeros(4, dtype=torch.uint8))

    with pytest.raises(dsim.SimTimeout):
        dsim.run_ranks(3, absent, timeout=0.5)

    def mismatched(tr):
        if tr.rank == 0:
            return tr.broadcast_bytes(torch.zeros(2, dtype=torch.uint8), 0)
        return tr.all_gather_bytes(torch.zeros(2, dtype=torch.uint8))

    with pytest.raises(fp.FixedPointError, match="TS1942"):
        dsim.run_ranks(3, mismatched, timeout=5.0)


@pytest.mark.parametrize("mode", ["bytes", "native"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_raises_ts1940_on_every_rank(mode, bad):
    case = dsim.Case(5)
    w = 4
    units = [[t.clone() for t in u] for u in case.units]
    units[case.n - 1][0].reshape(-1)[0] = bad
    ranks = [list(range(case.n))[r * case.n // w:(r + 1) * case.n // w] for r in range(w)]
    cuts = [(0, case.plan.numel)]

    def fn(tr):
        return dsim.rank_exact_reduce(tr, [units[i] for i in ranks[tr.rank]], case.plan, case.n, mode=mode,
                                      cuts=cuts, order=[0], inner=[None])

    outs = dsim.run_ranks(w, fn, seed=11, max_delay_ms=0.3, return_exceptions=True)
    assert all(isinstance(o, fp.FixedPointError) and o.code == "TS1940" for o in outs), outs
    # pure algorithms: the MAX carries the sentinel to every rank
    exps = [torch.stack([fp.block_exponents(units[i], case.plan) for i in r]).max(0).values if r else
            torch.full((case.plan.nblocks,), fp.ZERO, dtype=torch.int64) for r in ranks]
    for alg in dsim.PURE_ALGORITHMS:
        for e in dsim.simulate(alg, exps, dsim.maximum, random.Random(alg), identity=dsim.INT64_MIN):
            with pytest.raises(fp.FixedPointError, match="TS1940"):
                fp.check_finite(e, case.plan)


# ----------------------------------------------------------------------------------------------------
# headroom lemma and error bound


def _ulp32(v: float) -> Fraction:
    m, e = math.frexp(abs(v))
    return Fraction(2) ** max(-149, e - 24)


def _exact(values) -> Fraction:
    return sum((Fraction(float(v)) for v in values), Fraction(0))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("n", [3, 7, 8, 63, 64, 1023, 1024])
def test_headroom_worst_case_never_overflows(dtype, sign, n):
    mant = 24 if dtype == torch.float32 else 53
    for e in (-100, -1, 0, 1, 30, 100):
        if dtype == torch.float32 and not -125 <= e <= 127:
            continue
        x = sign * (1.0 - 2.0 ** -mant) * 2.0 ** e  # the largest value below 2**e
        units = [[torch.full((5,), x, dtype=dtype)] for _ in range(n)]
        plan = fp.ScalePlan.of(units[0], block=2)
        exps = fp.block_exponents(units[0], plan)
        assert int(exps.max()) == e
        s = fp.shifts(exps, n)
        q = fp.encode(units[0], plan, s)
        c = fp.summand_bits(n)
        assert int(q.abs().max()) <= 2 ** (62 - c)
        assert n * int(q.abs().max()) <= 2 ** 62
        bufs = [q.clone() for _ in range(n)]
        want = n * int(q[0])
        for k, alg in enumerate(dsim.PURE_ALGORITHMS):
            # the units folded in random trees, rings and arrival orders: every partial sum fits
            group = [torch.stack(bufs[i::7]).sum(0) for i in range(min(7, n))]
            for out in dsim.simulate(alg, group, dsim.add, random.Random(k * 31 + n), identity=0):
                assert out.tolist() == [want] * 5
        dec = fp.decode(torch.full((5,), want, dtype=torch.int64), plan, s)[0]
        bound = fp.error_bound(plan, s, n)
        exact = n * Fraction(x)
        for d, b in zip(dec.tolist(), bound.tolist()):
            # the integer sum is within the bound; float64(S) adds at most half a float64 ulp
            assert abs(Fraction(want) * Fraction(2) ** -int(s[0]) - exact) <= Fraction(b)
            assert abs(Fraction(d) - exact) <= Fraction(b) + abs(exact) * Fraction(2) ** -52


def test_headroom_at_the_summand_limit():
    for n in (2 ** fp.MAX_C, 2 ** fp.MAX_C - 1, 2 ** 20 + 1):
        c = fp.summand_bits(n)
        x = torch.tensor([-(1.0 - 2.0 ** -53)], dtype=torch.float64)
        plan = fp.ScalePlan.of([x])
        s = fp.shifts(fp.block_exponents([x], plan), n)
        q = int(fp.encode([x], plan, s)[0])
        assert abs(q) <= 2 ** (62 - c) and n * abs(q) <= 2 ** 62 < 2 ** 63
    with pytest.raises(fp.FixedPointError, match="TS1941"):
        fp.summand_bits(2 ** fp.MAX_C + 1)
    with pytest.raises(fp.FixedPointError, match="TS1941"):
        fp.shifts(torch.zeros(3, dtype=torch.int64), 2 ** 30)


def test_zeros_negative_zero_and_subnormals():
    tiny = 2.0 ** -149
    for w in (1, 2, 3, 5, 8):
        units = [[torch.tensor([0.0, -0.0, tiny * (i + 1), -tiny * 3, 2.0 ** -127, 0.0], dtype=torch.float32)]
                 for i in range(9)]
        units.append([torch.tensor([-0.0, -0.0, 0.0, 0.0, 0.0, -0.0], dtype=torch.float32)])
        plan = fp.ScalePlan.of(units[0], block=3)
        e = torch.stack([fp.block_exponents(u, plan) for u in units]).max(0).values
        s = fp.shifts(e, len(units))
        q = torch.stack([fp.encode(u, plan, s) for u in units])
        ranks = [q[r::w].sum(0) for r in range(w)]
        for alg in dsim.PURE_ALGORITHMS:
            for out in dsim.simulate(alg, ranks, dsim.add, random.Random(w), identity=0):
                dec = fp.decode(out, plan, s, dtypes=[torch.float32])[0]
                for j in range(6):
                    exact = _exact(u[0][j] for u in units)
                    assert Fraction(float(dec[j])) == exact  # subnormal sums are exact on this grid
                assert dec.view(torch.int32)[0] == 0 and dec.view(torch.int32)[1] == 0  # +0.0, not -0.0


def test_zero_summand_keeps_a_small_block_fine():
    # a unit whose block is all zeros must not raise the block exponent of its peers (regression)
    a = [torch.full((4,), 1e-20, dtype=torch.float32)]
    z = [torch.zeros(4, dtype=torch.float32)]
    plan = fp.ScalePlan.of(a)
    e = torch.maximum(fp.block_exponents(a, plan), fp.block_exponents(z, plan))
    s = fp.shifts(e, 2)
    out = fp.decode(fp.encode(a, plan, s) + fp.encode(z, plan, s), plan, s, dtypes=[torch.float32])[0]
    assert torch.equal(out, a[0])
    allzero = fp.block_exponents(z, plan)
    assert int(allzero[0]) == fp.ZERO
    s0 = fp.shifts(allzero, 3)
    assert fp.decode(fp.encode(z, plan, s0), plan, s0)[0].abs().sum() == 0
    assert torch.isfinite(fp.error_bound(plan, s0, 3)).all()


def test_large_float64_values_keep_headroom():
    # e_b near 1024 needs a shift below -960 (regression: the old clamp wrapped 1e308 to a negative)
    for v in (1e308, -1e308, 2.0 ** 1020, 1.7e308):
        x = [torch.tensor([v, v / 3], dtype=torch.float64)]
        plan = fp.ScalePlan.of(x)
        s = fp.shifts(fp.block_exponents(x, plan), 2)
        q = fp.encode(x, plan, s)
        assert int(q.abs().max()) <= 2 ** 61
        half = fp.decode(q, plan, s)[0]
        assert torch.equal(half, x[0])


@pytest.mark.parametrize("seed", range(12))
def test_error_bound_against_exact_sum(seed):
    case = dsim.Case(500 + seed)
    bound = fp.error_bound(case.plan, case.s, case.n).tolist()
    total = case.ref_int.tolist()
    dec = torch.cat([d.reshape(-1) for d in case.decode(case.ref_int)]).tolist()
    scale = case.s[case.plan.block_index()].tolist()
    cols = case.flat.t().tolist()
    for j in range(case.plan.numel):
        exact = _exact(cols[j])
        grid = Fraction(total[j]) * Fraction(2) ** -scale[j]
        assert abs(grid - exact) <= Fraction(bound[j])
        # float32 output: one more rounding (via float64) of at most one float32 ulp of the result
        assert abs(Fraction(dec[j]) - exact) <= Fraction(bound[j]) + _ulp32(dec[j])


@pytest.mark.slow
def test_ten_thousand_seeds():
    out = dsim.run_schedules(range(10_000), thread_every=50, max_delay_ms=0.5)
    assert out["schedules"] >= 40_000
    assert out["integer"]["max_distinct_hashes_per_case"] == 1
    assert out["integer"]["schedules_differing_from_reference"] == 0
    assert out["float32_control"]["cases_with_more_than_one_bit_pattern"] > 2_000


def test_exact_all_reduce_options_refused():
    tr = dsim.SimHub(1).transports()[0]
    with pytest.raises(fp.FixedPointError, match="TS1944"):
        exact_all_reduce(torch.zeros(3, dtype=torch.int64), tr, mode="float")
    with pytest.raises(fp.FixedPointError, match="TS1944"):
        exact_all_reduce(torch.zeros(3, dtype=torch.int64), tr, buckets=[1, 1])
    with pytest.raises(fp.FixedPointError, match="TS1944"):
        tr.all_reduce_int64(torch.zeros(3), "sum")
