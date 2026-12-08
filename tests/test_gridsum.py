"""Order free gradient all reduce (parallel/gridsum.py, docs/PARALLEL.md): the same float32 bits at any
world size, arrival order, chunking and bucket split, proven by seeded schedules (parallel/schedsim.py),
real threads with real sleeps, real gloo processes, and training steps through GradientSync."""

import math
import os
import sys
import threading
from fractions import Fraction

import numpy as np
import pytest
import torch

from truestar.codes import CODES
from truestar.kernel import ordersum as O
from truestar.parallel import gridsum as GS
from truestar.parallel import schedsim as S
from truestar.parallel.comm import Comm, ThreadComm, _Hub

HERE = os.path.dirname(os.path.abspath(__file__))
WORLDS = (1, 2, 3, 4, 8)

needs_gloo = pytest.mark.skipif(not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
                                reason="needs torch.distributed with gloo")


def bits(t):
    return t.contiguous().view(torch.int32)


def on_threads(world, body, timeout=60.0):
    hub = _Hub(timeout)
    comms = [ThreadComm(hub, r, world) for r in range(world)]
    out, errs = [None] * world, []

    def run(r):
        try:
            out[r] = body(comms[r])
        except GS.OrderFreeReduceError as e:   # raised on every rank after the last collective
            errs.append(e)
        except BaseException as e:  # noqa: BLE001
            errs.append(e)
            hub.abort()

    ths = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(world)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout + 30)
    return out, errs


# ----------------------------------------------------------------------------- the headroom lemma


def test_code_registered():
    assert CODES["TS1088"][1] == "order_free_all_reduce_refused"
    assert GS.OrderFreeReduceError.code == "TS1088"


def test_headroom_lemma_and_largest_grid_integer():
    # the lemma: every accepted count times the largest grid integer stays below 2**63
    assert GS.SUMMAND_LIMIT * GS.GRID_TOP < GS.INT64_LIMIT == 2 ** 63
    assert GS.headroom_ok(GS.SUMMAND_LIMIT) and not GS.headroom_ok(GS.SUMMAND_LIMIT + 1)
    assert GS.GRID_TOP == 2 ** 39 - 2 ** 15
    # GRID_TOP is what quantize really returns at most: the largest significand at the anchor exponent
    top = torch.tensor([3.4028234663852886e38, -3.4028234663852886e38, 1.9999999, -1.9999999], dtype=torch.float32)
    for v in top:
        x = v.reshape(1, 1)
        q, *_ = O.quantize(x, O.anchor(x, dim=0, keepdim=True))
        assert abs(int(q)) == GS.GRID_TOP
    g = torch.Generator().manual_seed(1)
    x = torch.randn(64, 512, generator=g) * torch.exp2(torch.randint(-120, 120, (64, 512), generator=g).float())
    q, *_ = O.quantize(x, O.anchor(x, dim=0, keepdim=True))
    assert int(q.abs().max()) <= GS.GRID_TOP


def test_more_contributions_than_the_headroom_are_refused_on_every_rank():
    world, per = 3, GS.SUMMAND_LIMIT // 3 + 1              # 16777218 contributions in all
    out, errs = on_threads(world, lambda c: GS.order_free_all_reduce(c, torch.ones(per, 1), tuple(range(world))))
    assert len(errs) == world and all(isinstance(e, GS.OrderFreeReduceError) for e in errs), errs
    assert all("TS1088" in str(e) and "16777218 contributions" in str(e) for e in errs)


def test_the_largest_accepted_count_is_exact():
    r = GS.order_free_all_reduce(ThreadComm(_Hub(5.0), 0, 1), torch.ones(GS.SUMMAND_LIMIT, 1), (0,))
    assert float(r) == float(GS.SUMMAND_LIMIT)


def test_refuses_other_dtypes():
    for dt in (torch.float64, torch.float16, torch.bfloat16):
        with pytest.raises(GS.OrderFreeReduceError, match="TS1088"):
            GS.order_free_all_reduce(ThreadComm(_Hub(5.0), 0, 1), torch.ones(4, dtype=dt), (0,))


# ----------------------------------------------------------------------------- what it equals


def test_encode_is_ordersum_quantize():
    """The float64 encoding gives exactly ordersum's integer grid values, ties and subnormals included."""
    cases = [S.case_data(s) for s in range(40)]
    g = torch.Generator().manual_seed(8)
    wide = torch.randn(16, 4096, generator=g) * torch.exp2(torch.randint(-150, 128, (16, 4096), generator=g).float())
    cases.append(torch.where(torch.isfinite(wide), wide, 1.0))
    tie = torch.zeros(6, 3)
    tie[0], tie[1, 0], tie[2, 0], tie[3, 0], tie[4, 1], tie[5, 2] = 1.0, 2.0 ** -39, 3 * 2.0 ** -39, -5 * 2.0 ** -39, \
        1e-45, -1e-45
    cases.append(tie)
    for x in cases:
        emax = O.anchor(x, dim=0, keepdim=True)
        q, *_ = O.quantize(x, emax)
        assert torch.equal(GS.encode(x, emax.reshape(-1)), q)


def _split(x, world, seed):
    rng = np.random.default_rng(seed)
    owner = rng.integers(0, world, size=x.shape[0])
    return [x[torch.from_numpy(np.flatnonzero(owner == r)).long()] for r in range(world)]


def test_round_back_is_ordersum_finish():
    g = torch.Generator().manual_seed(9)
    n = 20000
    total = torch.randint(-2 ** 62, 2 ** 62, (n,), generator=g) >> torch.randint(0, 62, (n,), generator=g)
    total[:50] = 0
    for emax in (torch.randint(1, 255, (n,), generator=g, dtype=torch.int32), torch.ones(n, dtype=torch.int32),
                 torch.full((n,), 254, dtype=torch.int32), torch.randint(1, 40, (n,), generator=g, dtype=torch.int32)):
        z = torch.zeros(n, dtype=torch.int64)
        assert torch.equal(bits(GS.round_back(total, emax)), bits(O.finish(total, emax, z, z, z)))


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_equals_the_order_free_sum_of_every_contribution(world):
    for seed in range(6):
        x = S.case_data(seed)
        parts = _split(x, world, seed)
        out, errs = on_threads(world, lambda c: GS.order_free_all_reduce(c, parts[c.rank], tuple(range(world))))
        assert not errs, errs
        ref = torch.from_numpy(O.order_free_sum_numpy(x.numpy(), axis=0))    # an independent definition
        for r in out:
            assert torch.equal(bits(r), bits(ref)), seed
        assert torch.equal(bits(GS.reference(x)), bits(ref))


def test_special_values_and_signed_zero():
    nan, inf = float("nan"), float("inf")
    rank0 = torch.tensor([[1.0, inf, inf, -0.0, nan, 2.0, -inf]])
    rank1 = torch.tensor([[2.0, 1.0, -inf, -0.0, 1.0, -2.0, 3.0]])
    out, errs = on_threads(2, lambda c: GS.order_free_all_reduce(c, (rank0, rank1)[c.rank], (0, 1)))
    assert not errs
    r = out[0]
    assert float(r[0]) == 3.0 and r[1] == inf and math.isnan(r[2]) and math.isnan(r[4]) and r[6] == -inf
    assert bits(r[3:4]).item() == 0 and bits(r[5:6]).item() == 0      # +0.0, also from -0.0 summands
    assert torch.equal(bits(r), bits(out[1]))
    # a rank that holds no special value and a rank that holds none at all take part in the flags round
    out, errs = on_threads(3, lambda c: GS.order_free_all_reduce(
        c, (rank0, torch.zeros(0, 7), rank1)[c.rank], (0, 1, 2)))
    assert not errs and torch.equal(bits(out[2]), bits(r))


def test_error_bound_against_the_exact_sum():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(40, 300, generator=g) * torch.exp2(torch.randint(-40, 40, (40, 300), generator=g).float())
    x[:20, :100] = x[20:, :100] * -1.0
    x[0, :100] += 1e-6
    parts = _split(x, 4, 0)
    out, errs = on_threads(4, lambda c: GS.order_free_all_reduce(c, parts[c.rank], (0, 1, 2, 3)))
    assert not errs
    r, bound = out[0], GS.error_bound(x)
    worst = 0.0
    for j in range(x.shape[1]):
        exact = sum(Fraction(float(v)) for v in x[:, j])
        err = abs(Fraction(float(r[j])) - exact)
        half_ulp = Fraction(float(np.spacing(np.abs(np.float32(r[j]))))) / 2
        assert err <= Fraction(float(bound[j])) + half_ulp, j
        worst = max(worst, float(err / (Fraction(float(bound[j])) + half_ulp)))
    assert worst > 0.0      # the bound is reached in part, not vacuous


# ----------------------------------------------------------------------------- seeded schedules


FAST_SEEDS = range(300)


def _sweep(seeds):
    for seed in seeds:
        x = S.case_data(seed)
        ref = S.digest([torch.from_numpy(O.order_free_sum_numpy(x.numpy(), axis=0))])
        got = S.sweep_case(seed, WORLDS, data=x)
        assert set(got) == set(WORLDS)
        assert all(h == ref for h in got.values()), (seed, got, ref)


def test_seeded_schedules_fast_subset():
    """300 seeds: random buckets, partitions, local orders, chunks, trees and 0 to 20 ms simulated
    sleeps; equal hashes at W = 1, 2, 3, 4, 8, equal to the one process definition."""
    _sweep(FAST_SEEDS)


def test_the_schedules_change_float_bits():
    """The sweep has teeth: under the same schedules a plain float32 sum gives other bits at another
    world size for nearly every seed, and other bits on two ranks of one run for some."""
    differ = sum(len(set(S.sweep_case(s, WORLDS, make_program=S.float_program, ranks_agree=False).values())) > 1
                 for s in range(60))
    assert differ >= 50, differ
    split = 0
    for s in range(60):
        try:
            S.sweep_case(s, (8,), make_program=S.float_program)
        except AssertionError:
            split += 1
    assert split >= 10, split


def test_collective_mismatch_is_named():
    progs = [GS.program(torch.ones(1, 3)), GS.program(torch.ones(1, 4))]
    with pytest.raises(S.CollectiveMismatch):
        S.run_ranks(progs, S.Schedule(0, 2))


CHUNKS = 20


@pytest.mark.slow
@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_seeded_schedules_ten_thousand(chunk):
    """10,000 seeds in all (20 slices of 500), every one at W = 1, 2, 3, 4, 8."""
    per = 10_000 // CHUNKS
    _sweep(range(chunk * per, (chunk + 1) * per))


# ----------------------------------------------------------------------------- real threads, real sleeps


@pytest.mark.parametrize("world", [2, 3, 4, 8])
def test_real_threads_with_random_sleeps_sum_in_arrival_order(world):
    """ArrivalComm sums in the order threads really arrive after sleeping 0 to 20 ms: the order free
    result does not move; the arrival orders do."""
    x = S.case_data(11)
    ref = GS.reference(x)
    orders = set()
    for seed in range(3):
        parts = _split(x, world, seed)
        comms = S.ArrivalComm.make(world, seed)
        out, errs = [None] * world, []

        def run(r):
            try:
                out[r] = GS.order_free_all_reduce(comms[r], parts[r], tuple(range(world)))
            except BaseException as e:  # noqa: BLE001
                errs.append(e)
                comms[r].hub.barrier.abort()

        ths = [threading.Thread(target=run, args=(r,)) for r in range(world)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(60)
        assert not errs, errs
        for r in out:
            assert torch.equal(bits(r), bits(ref))
        orders.update(tuple(a) for a in comms[0].arrivals)
    assert len(orders) >= 2, orders


# ----------------------------------------------------------------------------- comm plumbing


class _GatherOnly(Comm):
    """A communicator with an all gather only (like tree.HostGlooComm): the MAX falls back to it."""

    def __init__(self, comms, rank):
        super().__init__()
        self.inner, self.rank = comms, rank

    def all_gather(self, t, group, dim, purpose):
        return self.inner.all_gather(t, group, dim, purpose)

    def all_reduce(self, t, group, purpose):
        return self.inner.all_reduce(t, group, purpose)


def test_max_falls_back_to_all_gather_and_group_view_translates():
    from truestar.parallel.devices import GroupView

    x = S.case_data(3)
    parts = _split(x, 3, 1)
    out, errs = on_threads(3, lambda c: GS.order_free_all_reduce(_GatherOnly(c, c.rank), parts[c.rank], (0, 1, 2)))
    assert not errs and all(torch.equal(bits(o), bits(GS.reference(x))) for o in out)
    # a view of ranks (1, 2) of a world of 3: positions 0 and 1 of the view are ranks 1 and 2
    def body(c):
        if c.rank == 0:
            return None
        v = GroupView(c, (1, 2))
        return v.all_reduce_maximum(torch.tensor([c.rank, 10 - c.rank], dtype=torch.uint8), (0, 1), "max")
    out, errs = on_threads(3, body)
    assert not errs and out[1].tolist() == [2, 9] == out[2].tolist()


def test_wire_bytes_match_the_collectives_logged():
    x = S.case_data(5)
    parts = _split(x, 2, 0)
    n = x.shape[1]
    comms = []

    def body(c):
        comms.append(c)
        return GS.order_free_all_reduce(c, parts[c.rank], (0, 1))
    out, errs = on_threads(2, body)
    assert not errs
    special = bool((~torch.isfinite(x)).any())
    want = GS.wire_bytes(n, special)
    log = [e for e in comms[0].log]
    sizes = {"all_reduce_maximum": 1, "all_reduce": 8}
    got = sum(math.prod(shape) * sizes[op] for op, _, _, shape in log)
    assert got == want["order_free"] and want["float32"] == 4 * n
    assert GS.wire_bytes(1 << 20)["ratio"] == pytest.approx(2.25, rel=1e-5)


# ----------------------------------------------------------------------------- GradientSync training


ROWS, CONTRIB = 8, 4      # 8 rows, 4 contributions of 2 rows: each rank holds 4 / W of them


def _model():
    m = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    g = torch.Generator().manual_seed(0)      # its own generator: ranks build models on threads at once
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.4)
    return m


def _data():
    g = torch.Generator().manual_seed(2)
    return torch.randn(ROWS, 6, generator=g), torch.randn(ROWS, 3, generator=g)


def train(comm, rank, world, sum_mode, steps=3, bucket_bytes=64):
    from truestar.parallel.gradsync import GradientSync

    m = _model()
    x, y = _data()
    sync = GradientSync(list(m.named_parameters()), comm, tuple(range(world)), bucket_bytes=bucket_bytes,
                        sum_mode=sum_mode)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, foreach=False)
    xs, ys = x.chunk(CONTRIB), y.chunk(CONTRIB)
    mine = list(range(rank * CONTRIB // world, (rank + 1) * CONTRIB // world))
    for _ in range(steps):
        m.zero_grad(set_to_none=True)
        for j, c in enumerate(mine):
            loss = ((m(xs[c]) - ys[c]) ** 2).sum() / ROWS
            if j < len(mine) - 1:
                with sync.no_sync():
                    loss.backward()
            else:
                loss.backward()
        sync.finish()
        opt.step()
    sync.remove()
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def _threads_train(world, sum_mode):
    out, errs = on_threads(world, lambda c: train(c, c.rank, world, sum_mode))
    assert not errs, errs
    for o in out[1:]:
        assert torch.equal(bits(o), bits(out[0]))
    return out[0]


def test_training_steps_are_bitwise_equal_at_one_two_and_four_ranks():
    got = {w: _threads_train(w, "order_free") for w in (1, 2, 4)}
    assert torch.equal(bits(got[2]), bits(got[1])) and torch.equal(bits(got[4]), bits(got[1]))
    # the default rank order sum is not: ((g0 + g1) + g2) + g3 on one rank, (g0 + g1) + (g2 + g3) on two
    plain = {w: _threads_train(w, "rank_order") for w in (1, 2)}
    assert not torch.equal(bits(plain[1]), bits(plain[2]))


def test_default_mode_is_the_rank_order_sum():
    """sum_mode defaults to "rank_order" and its bits are those of the rank order float sum: each rank's
    accumulated gradient added in rank order, the path of the base branch."""
    from truestar.parallel.gradsync import GradientSync

    sync = GradientSync(list(_model().named_parameters()), None, (0,))
    assert sync.sum_mode == "rank_order"
    world = 2
    got = _threads_train(world, "rank_order")
    m = _model()
    x, y = _data()
    xs, ys = x.chunk(CONTRIB), y.chunk(CONTRIB)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, foreach=False)
    for _ in range(3):
        acc = None
        for r in range(world):
            m.zero_grad(set_to_none=True)
            for c in range(r * CONTRIB // world, (r + 1) * CONTRIB // world):
                (((m(xs[c]) - ys[c]) ** 2).sum() / ROWS).backward()
            gs = [p.grad.clone() for p in m.parameters()]
            acc = gs if acc is None else [a + b for a, b in zip(acc, gs)]
        for p, a in zip(m.parameters(), acc):
            p.grad = a
        opt.step()
    ref = torch.cat([p.detach().reshape(-1) for p in m.parameters()])
    assert torch.equal(bits(got), bits(ref))
    assert not torch.equal(bits(_threads_train(world, "order_free")), bits(got))   # a different mode


def test_gradient_sync_refuses_what_it_cannot_sum():
    from truestar.parallel.gradsync import GradientSync

    m = _model().double()
    with pytest.raises(GS.OrderFreeReduceError, match="TS1088"):
        GradientSync(list(m.named_parameters()), None, (0,), sum_mode="order_free")
    with pytest.raises(GS.OrderFreeReduceError, match="TS1088"):
        GradientSync(list(_model().named_parameters()), None, (0,), sum_mode="fastest")
    GradientSync(list(m.named_parameters()), None, (0,))            # the default takes float64


def test_parameter_with_a_gradient_only_in_an_early_micro_batch_keeps_it():
    from truestar.parallel.gradsync import GradientSync

    a, b = torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.ones(2))
    sync = GradientSync([("a", a), ("b", b)], ThreadComm(_Hub(5.0), 0, 1), (0,), sum_mode="order_free")
    with sync.no_sync():
        (a.sum() * 2 + b.sum()).backward()
    assert a.grad is None and b.grad is None      # set apart as one contribution
    (a.sum() * 3).backward()
    sync.finish()
    assert a.grad.tolist() == [5.0] * 3 and b.grad.tolist() == [1.0] * 2


# ----------------------------------------------------------------------------- real gloo processes


def _gloo_rank(rank, world, d):
    sys.path.insert(0, HERE)
    import test_multirank as M
    from truestar.parallel.devices import leave

    comm = M._join(rank, world, d)
    out = {"hashes": []}
    for seed in range(4):
        x = S.case_data(seed)
        out["hashes"].append(S.digest([GS.order_free_all_reduce(comm, _split(x, world, seed)[rank],
                                                                tuple(range(world)))]))
    out["params"] = train(comm, rank, world, "order_free")
    torch.save(out, os.path.join(d, f"g{rank}.pt"))
    leave()


@needs_gloo
@pytest.mark.parametrize("world", [2, 4])
def test_gloo_processes_give_the_one_rank_bits(tmp_path, world):
    sys.path.insert(0, HERE)
    import test_multirank as M

    codes = M._spawn(_gloo_rank, world, str(tmp_path))
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"g{r}.pt"), weights_only=False) for r in range(world)]
    want = [S.digest([GS.reference(S.case_data(s))]) for s in range(4)]
    one = _threads_train(1, "order_free")
    for g in got:
        assert g["hashes"] == want
        assert torch.equal(bits(g["params"]), bits(one))


# ----------------------------------------------------------------------------- GPU (owed: OWED_GPU.md)


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
two_gpus = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 2),
                              reason="needs two CUDA devices")


@cuda_only
@pytest.mark.parametrize("world", [1, 2, 4])
def test_cuda_tensors_give_the_cpu_bits(world):
    """The encoding, the integer sum and the rounding back on CUDA tensors (simulated ranks) give the
    bits of the CPU definition."""
    for seed in range(20):
        x = S.case_data(seed)
        parts = [p.cuda() for p in _split(x, world, seed)]
        out, errs = on_threads(world, lambda c: GS.order_free_all_reduce(c, parts[c.rank], tuple(range(world))))
        assert not errs, errs
        ref = torch.from_numpy(O.order_free_sum_numpy(x.numpy(), axis=0))
        for r in out:
            assert r.is_cuda and torch.equal(bits(r.cpu()), bits(ref)), seed


def _nccl_rank(rank, world, d):
    import time

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave
    import torch.distributed as dist

    info = join(rank, world, file_init_method(os.path.join(d, "init")), device=f"cuda:{rank}", backend="nccl",
                timeout=120)
    g = tuple(range(world))
    comm = DeviceComm(rank, world, info.device, info.backend, {g: dist.new_group(list(g))})
    out = {"hashes": []}
    for seed in range(8):
        x = S.case_data(seed)
        r = GS.order_free_all_reduce(comm, _split(x, world, seed)[rank].to(info.device), g)
        out["hashes"].append(S.digest([r.cpu()]))
    n = 1 << 22
    xb = torch.randn(n, device=info.device)
    times = {}
    for name, fn in (("float32", lambda: comm.all_reduce(xb, g, "float32")),
                     ("order_free", lambda: GS.order_free_all_reduce(comm, xb, g))):
        ts = []
        for i in range(12):
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        times[name] = sorted(ts[2:])[len(ts[2:]) // 2]
    out["times"] = times
    torch.save(out, os.path.join(d, f"n{rank}.pt"))
    leave()


@two_gpus
def test_nccl_ranks_give_the_one_rank_bits(tmp_path):
    """Two NCCL processes, one GPU each: the order free all reduce gives the one process bits; records
    the median time of a 2**22 entry float32 all reduce against the order free one."""
    sys.path.insert(0, HERE)
    import test_multirank as M

    world = 2
    codes = M._spawn(_nccl_rank, world, str(tmp_path))
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"n{r}.pt"), weights_only=False) for r in range(world)]
    want = [S.digest([GS.reference(S.case_data(s))]) for s in range(8)]
    for g in got:
        assert g["hashes"] == want
    print("nccl 2**22 entries, median s:", got[0]["times"])
