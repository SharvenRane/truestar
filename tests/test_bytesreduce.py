"""Bytes only order free all reduce (parallel/bytesreduce.py, docs/PARALLEL.md "Mixed vendor all reduce"):
the transport only moves uint8 bytes, every maximum and integer addition is Truestar's, the bits equal
gridsum's all reduce at W 1, 2, 4 (threads, gloo processes, seeded schedules), and the transparency test
catches a flipped bit, a dropped byte and a reordered chunk on every path, refusing with TS1084 on every
rank; a run without a passing record of this process is refused with TS1087."""

import multiprocessing
import os
import sys
import threading

import numpy as np
import pytest
import torch

from truestar.codes import CODES
from truestar.kernel import ordersum as O
from truestar.parallel import bytesreduce as B
from truestar.parallel import gridsum as GS
from truestar.parallel import schedsim as S
from truestar.parallel.comm import Comm, ThreadComm, _Hub

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_gridsum as TG  # noqa: E402  (the shared training loop and thread harness)

needs_gloo = pytest.mark.skipif(not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
                                reason="needs torch.distributed with gloo")
SMALL = 1 << 14 | 3      # the longest probe message in the fast tests


def bits(t):
    return t.contiguous().view(torch.int32)


def on_threads(world, body, timeout=60.0, wrap=None):
    """`body(comm)` on `world` thread ranks; `wrap(comm)` (optional) puts a transport around each."""
    hub = _Hub(timeout)
    comms = [ThreadComm(hub, r, world) for r in range(world)]
    if wrap is not None:
        comms = [wrap(c) for c in comms]
    out, errs = [None] * world, [None] * world

    def run(r):
        try:
            out[r] = body(comms[r])
        except B.BytesReduceError as e:          # raised on every rank after the last collective
            errs[r] = e
        except BaseException as e:  # noqa: BLE001
            errs[r] = e
            hub.abort()

    ths = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(world)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout + 30)
    return out, errs


def _split(x, world, seed):
    return TG._split(x, world, seed)


# ----------------------------------------------------------------------------- codes


def test_codes_registered():
    assert CODES["TS1084"][1] == "byte_transport_not_transparent"
    assert CODES["TS1087"][1] == "byte_transport_unverified"
    assert B.TransportNotTransparent.code == "TS1084" and B.TransportUnverified.code == "TS1087"


# ----------------------------------------------------------------------------- equal bits to gridsum


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("mover", ["all_gather", "broadcast"])
def test_equal_bits_to_the_int64_sum_all_reduce_on_threads(world, mover):
    g = tuple(range(world))

    def body(c):
        rec = B.verify_transport(c, g, longest=SMALL)
        assert rec.ok, rec.failures()
        out = []
        for seed in range(8):
            mine = _split(S.case_data(seed), world, seed)[c.rank]
            a = B.bytes_only_all_reduce(c, mine, g, mover=mover)
            b = GS.order_free_all_reduce(c, mine, g)
            out.append((a, b))
        return out

    out, errs = on_threads(world, body)
    assert errs == [None] * world, errs
    for seed in range(8):
        ref = GS.reference(S.case_data(seed))
        for r in range(world):
            a, b = out[r][seed]
            assert torch.equal(bits(a), bits(b)) and torch.equal(bits(a), bits(ref)), (seed, r)


def test_special_values_signed_zero_and_empty_ranks():
    nan, inf = float("nan"), float("inf")
    r0 = torch.tensor([[1.0, inf, inf, -0.0, nan, 2.0, -inf]])
    r1 = torch.tensor([[2.0, 1.0, -inf, -0.0, 1.0, -2.0, 3.0]])
    parts = (r0, torch.zeros(0, 7), r1)

    def body(c):
        B.verify_transport(c, (0, 1, 2), longest=SMALL)
        return B.bytes_only_all_reduce(c, parts[c.rank], (0, 1, 2)), GS.order_free_all_reduce(c, parts[c.rank],
                                                                                               (0, 1, 2))
    out, errs = on_threads(3, body)
    assert errs == [None] * 3
    for a, b in out:
        assert torch.equal(bits(a), bits(b))
    assert bits(out[0][0][3:4]).item() == 0          # +0.0 from -0.0 summands


def test_more_contributions_than_the_headroom_are_refused_on_every_rank():
    world, per = 3, GS.SUMMAND_LIMIT // 3 + 1

    def body(c):
        B.verify_transport(c, tuple(range(world)), longest=SMALL)
        return B.bytes_only_all_reduce(c, torch.ones(per, 1), tuple(range(world)))
    hub = _Hub(60.0)
    comms = [ThreadComm(hub, r, world) for r in range(world)]
    errs = [None] * world

    def run(r):
        try:
            body(comms[r])
        except BaseException as e:  # noqa: BLE001
            errs[r] = e

    ths = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    [t.start() for t in ths]
    [t.join(120) for t in ths]
    assert all(isinstance(e, GS.OrderFreeReduceError) and "TS1088" in str(e) for e in errs), errs


def test_messages_are_never_longer_than_the_longest_probe():
    longest = 1000
    x = torch.randn(3, 777, generator=torch.Generator().manual_seed(0))
    logs = {}

    def body(c):
        B.verify_transport(c, (0, 1), longest=longest)
        c.log.clear()
        r = B.bytes_only_all_reduce(c, x[c.rank:c.rank + 2], (0, 1))
        logs[c.rank] = list(c.log)
        return r
    out, errs = on_threads(2, body)
    assert errs == [None, None]
    assert torch.equal(bits(out[0]), bits(GS.reference(torch.cat([x[0:2], x[1:3]]))))
    sizes = [shape[-1] for op, _, _, shape in logs[0]]
    assert max(sizes) <= longest and len(sizes) > 3        # 6,224 bytes of integers went in 7 pieces


def test_wire_bytes_match_the_collectives_logged():
    for special in (False, True):
        x = S.case_data(5)
        if special:
            x[0, 0] = float("nan")
        else:
            x = torch.where(torch.isfinite(x), x, 0.0)
        parts = _split(x, 2, 0)
        n = x.shape[1]
        logs = {}

        def body(c):
            B.verify_transport(c, (0, 1), longest=SMALL)
            c.log.clear()
            r = B.bytes_only_all_reduce(c, parts[c.rank], (0, 1))
            logs[c.rank] = list(c.log)
            return r
        _, errs = on_threads(2, body)
        assert errs == [None, None]
        want = B.wire_bytes(n, 2, special)
        assert sum(shape[-1] for *_, shape in logs[0]) == want["payload"]
        assert want["gathered"] == 2 * want["payload"]
    w = {k: B.wire_bytes(6_553_600, k) for k in (2, 4, 8)}
    assert w[2]["ratio_to_int64_sum"] == pytest.approx(1.0, rel=1e-5)
    assert w[4]["ratio_to_int64_sum"] == pytest.approx(2.0, rel=1e-5)
    assert w[8]["ratio_to_int64_sum"] == pytest.approx(4.0, rel=1e-5)


# ----------------------------------------------------------------------------- seeded schedules


def _bytes_sweep(seeds, worlds=TG.WORLDS, against_gridsum=True):
    for seed in seeds:
        x = S.case_data(seed)
        ref = S.digest([torch.from_numpy(O.order_free_sum_numpy(x.numpy(), axis=0))])
        got = S.sweep_case(seed, worlds, make_program=B.program, data=x)
        assert all(h == ref for h in got.values()), (seed, got, ref)
        if against_gridsum:
            assert got == S.sweep_case(seed, worlds, data=x)   # gridsum's program, same schedules


def test_seeded_schedules_fast_subset():
    """200 seeds: random buckets, partitions, local orders, chunked deliveries in seeded arrival orders
    and simulated 0 to 20 ms sleeps; one hash at W = 1, 2, 3, 4, 8, gridsum's hash."""
    _bytes_sweep(range(200))


def _float_gather_program(x, purpose="float rows"):
    """Gathers float32 local sums and adds the rows in rank order: the fuzzer's teeth for gathers."""
    x = x.reshape(-1, x.shape[-1])
    local = x[0].clone() if x.shape[0] else torch.zeros(x.shape[-1])
    for row in x[1:]:
        local = local + row
    rows = (yield ("gather", local.view(torch.uint8), purpose)).view(torch.float32)
    acc = rows[0].clone()
    for r in rows[1:]:
        acc = acc + r
    return acc


def test_the_gather_schedules_change_float_bits():
    differ = sum(len(set(S.sweep_case(s, TG.WORLDS, make_program=_float_gather_program).values())) > 1
                 for s in range(40))
    assert differ >= 30, differ


def test_gather_schedule_delivers_every_row_in_place():
    sched = S.Schedule(3, 4)
    ts = [torch.arange(37, dtype=torch.uint8) + 50 * r for r in range(4)]
    for got in sched.gather(ts):
        assert torch.equal(got, torch.stack(ts))


CHUNKS = 20


@pytest.mark.slow
@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_seeded_schedules_ten_thousand(chunk):
    """10,000 seeds in all (20 slices of 500), every one at W = 1, 2, 3, 4, 8 against the one process
    definition (gridsum's sweep test checks the same seeds against it)."""
    per = 10_000 // CHUNKS
    _bytes_sweep(range(chunk * per, (chunk + 1) * per), against_gridsum=False)


# ----------------------------------------------------------------------------- the patterns


def test_patterns_cover_the_brief():
    cs = B.cases(0, 0, "cpu", SMALL)
    names = [n for n, _ in cs]
    allb = dict(cs)["all 256 byte values"]
    assert sorted(allb.tolist()) == list(range(256))
    ext = dict(cs)["int64 extremes"].view(torch.int64).tolist()
    assert -(2 ** 63) in ext and 2 ** 63 - 1 in ext
    f32 = dict(cs)["float32 NaN, infinity, zero and subnormal bit patterns"].view(torch.float32)
    assert int(torch.isnan(f32).sum()) >= 6 and bool(torch.isinf(f32).any())
    assert {0x7F800001, 0x7FC12345} <= {v & 0xFFFFFFFF for v in f32.view(torch.int32).tolist()}
    f64 = dict(cs)["float64 NaN, infinity, zero and subnormal bit patterns"].view(torch.float64)
    assert int(torch.isnan(f64).sum()) >= 6
    odd = [t.numel() for n, t in cs if n.startswith("odd length")]
    assert min(odd) == 1 and all(v % 2 for v in odd)
    offs = [t.storage_offset() % 8 for n, t in cs if n.startswith("offset")]
    assert sorted(offs) == [1, 2, 3, 4, 5, 6, 7]
    assert any(n.startswith("longest") for n in names)
    # every rank sends other bytes, and the host and device recipes agree
    assert not torch.equal(dict(B.cases(0, 1, "cpu", SMALL))["odd length 4099"], dict(cs)["odd length 4099"])
    # a NaN payload survives the views and copies (the view path's own check)
    rec = B.PathResult("view")
    B._probe_views(rec, cs)
    assert rec.ok and rec.cases == len(cs)


# ----------------------------------------------------------------------------- corrupting transports


class Corrupting(Comm):
    """A transport around a ThreadComm that changes the result of one call on one rank: one flipped
    bit, one dropped byte (the rest shifted up, a zero appended) or two chunks swapped. `changed` says
    whether the bytes really changed (a dropped byte between equal bytes changes nothing)."""

    def __init__(self, inner, kind, seed, ops, at_call, victim, row=None):
        super().__init__()
        self.inner, self.kind, self.ops, self.at_call, self.victim, self.row = inner, kind, ops, at_call, victim, row
        self.rank, self.world = inner.rank, inner.world
        self.rng = np.random.default_rng([seed, inner.rank])
        self.calls = 0
        self.changed = False

    def all_reduce(self, t, group, purpose):
        return self.inner.all_reduce(t, group, purpose)

    def _maybe(self, op, out):
        if op not in self.ops or out.dtype != torch.uint8:
            return out
        i = self.calls
        self.calls += 1
        if i != self.at_call or self.rank != self.victim:
            return out
        shape = out.shape
        if self.row is not None:
            flat = out.reshape(shape[0], -1)[self.row].clone()
        else:
            flat = out.reshape(-1).clone()
        n = flat.numel()
        if self.kind == "flip":
            p = int(self.rng.integers(0, n))
            new = flat.clone()
            new[p] ^= 1 << int(self.rng.integers(0, 8))
        elif self.kind == "drop":
            p = int(self.rng.integers(0, n))
            new = torch.cat([flat[:p], flat[p + 1:], torch.zeros(1, dtype=torch.uint8)])
        else:
            if n < 2:
                return out
            k = int(self.rng.integers(2, min(n, 8) + 1))
            cuts = sorted(self.rng.choice(np.arange(1, n), k - 1, replace=False).tolist())
            chunks = list(torch.tensor_split(flat, cuts))
            a = int(self.rng.integers(0, len(chunks) - 1))
            chunks[a], chunks[a + 1] = chunks[a + 1], chunks[a]
            new = torch.cat(chunks)
        self.changed = not torch.equal(new, flat)
        if self.row is not None:
            res = out.reshape(shape[0], -1).clone()
            res[self.row] = new
            return res.reshape(shape)
        return new.reshape(shape)

    def all_gather(self, t, group, dim, purpose):
        return self._maybe("all_gather", self.inner.all_gather(t, group, dim, purpose))

    def broadcast(self, t, src, group, purpose):
        return self._maybe("broadcast", self.inner.broadcast(t, src, group, purpose))


N_CASES = len(B.cases(0, 0, "cpu", SMALL))


def _corrupted_probe(world, kind, seed, op):
    rng = np.random.default_rng(seed)
    calls = N_CASES * (world if op == "broadcast" else 1)
    at, victim = int(rng.integers(0, calls)), int(rng.integers(0, world))
    wrapped = {}

    def wrap(c):
        wrapped[c.rank] = Corrupting(c, kind, seed, (op,), at, victim)
        return wrapped[c.rank]

    def body(c):
        rec = B.verify_transport(c, tuple(range(world)), longest=SMALL)
        try:
            B.bytes_only_all_reduce(c, torch.ones(1, 5), tuple(range(world)), mover=op)
        except B.BytesReduceError as e:
            return rec, e
        return rec, None
    out, errs = on_threads(world, body, wrap=wrap)
    assert errs == [None] * world, errs
    return out, wrapped[victim].changed, victim


@pytest.mark.parametrize("kind", ["flip", "drop", "reorder"])
@pytest.mark.parametrize("op", ["all_gather", "broadcast"])
def test_a_corrupting_transport_is_caught_on_every_rank(kind, op):
    changed_runs = 0
    for seed in range(12):
        world = (2, 3, 4)[seed % 3]
        out, changed, victim = _corrupted_probe(world, kind, seed, op)
        if not changed:
            assert all(rec.ok and err is None for rec, err in out)
            continue
        changed_runs += 1
        for r, (rec, err) in enumerate(out):
            assert not rec.ok, (seed, r)
            assert isinstance(err, B.TransportNotTransparent) and "TS1084" in str(err), (seed, r, err)
        vrec = out[victim][0]
        assert not vrec.paths[op].ok and vrec.paths[op].failure["case"]
        others = [rec for r, (rec, _) in enumerate(out) if r != victim]
        assert all(rec.paths[op].ok and rec.peers[victim]["verdict"] != "pass" for rec in others)
    assert changed_runs >= 10, changed_runs


@pytest.mark.parametrize("kind", ["flip", "drop", "reorder"])
def test_a_corrupting_host_copy_is_caught(kind, monkeypatch):
    for path, name in (("d2h", "to_host"), ("h2d", "to_device")):
        real = getattr(B, name)
        state = {"calls": 0, "changed": False, "done": False}
        lock = threading.Lock()

        def bad(t, *a, real=real, state=state):
            out = real(t, *a)
            with lock:
                state["calls"] += 1
                hit = (state["calls"] >= 9 and not state["done"] and out.dtype == torch.uint8
                       and out.numel() > 1)
                state["done"] = state["done"] or hit
            if not hit:
                return out
            c = Corrupting.__new__(Corrupting)
            c.kind, c.ops, c.at_call, c.victim, c.row, c.rank, c.calls = kind, ("x",), 0, 0, None, 0, 0
            c.rng = np.random.default_rng(5)
            res = c._maybe("x", out.clone())
            state["changed"] = c.changed
            return res
        monkeypatch.setattr(B, name, bad)
        out, errs = on_threads(2, lambda c: B.verify_transport(c, (0, 1), longest=SMALL))
        monkeypatch.setattr(B, name, real)
        assert errs == [None, None]
        assert state["changed"]
        assert all(not rec.ok for rec in out)
        assert any(not rec.paths[path].ok for rec in out), [rec.failures() for rec in out]


def test_a_corrupting_view_is_caught(monkeypatch):
    real = B.pack
    hits = {"n": 0}

    def bad(parts):
        out = real(parts)
        hits["n"] += 1
        if hits["n"] == 3:
            out = out.clone()
            out[0] ^= 0x10
        return out
    monkeypatch.setattr(B, "pack", bad)
    rec = B.verify_transport(ThreadComm(_Hub(5.0), 0, 1), (0,), longest=SMALL)
    assert not rec.ok and not rec.paths["view"].ok and rec.paths["view"].failure["case"]


def test_a_run_whose_own_row_changes_is_refused_on_every_rank():
    """The test passed, then the transport changes this rank's own row in a run: the echo check sees it
    and every rank refuses (TS1084), none returns a result."""
    world = 3
    probe_calls = N_CASES + 1                      # all gathers of the test, then the verdicts
    for kind in ("flip", "drop", "reorder"):
        def wrap(c):
            return Corrupting(c, kind, 1, ("all_gather",), probe_calls + 1, 1, row=1)

        def body(c):
            rec = B.verify_transport(c, tuple(range(world)), longest=SMALL)
            assert rec.ok
            return B.bytes_only_all_reduce(c, torch.randn(2, 300), tuple(range(world)))
        out, errs = on_threads(world, body, wrap=wrap)
        assert all(isinstance(e, B.TransportNotTransparent) and "ranks [1]" in str(e) for e in errs), (kind, errs)


# ----------------------------------------------------------------------------- the record


def test_without_a_record_the_run_is_refused():
    c = ThreadComm(_Hub(5.0), 0, 1)
    with pytest.raises(B.TransportUnverified, match="TS1087"):
        B.bytes_only_all_reduce(c, torch.ones(3), (0,))
    B.verify_transport(c, (0,), longest=SMALL)
    B.bytes_only_all_reduce(c, torch.ones(3), (0,))
    # another communicator, group or device has no record
    with pytest.raises(B.TransportUnverified, match="TS1087"):
        B.bytes_only_all_reduce(ThreadComm(_Hub(5.0), 0, 1), torch.ones(3), (0,))
    with pytest.raises(B.TransportUnverified, match="TS1087"):
        B.require_record(c, (0,), "meta", "all_gather")
    with pytest.raises(B.TransportUnverified, match="TS1087"):
        B.bytes_only_all_reduce(c, torch.ones(3), (0,), mover="all_reduce")
    B.forget(c)
    with pytest.raises(B.TransportUnverified, match="TS1087"):
        B.bytes_only_all_reduce(c, torch.ones(3), (0,))


def test_a_record_of_another_process_is_refused():
    c = ThreadComm(_Hub(5.0), 0, 1)
    rec = B.verify_transport(c, (0,), longest=SMALL)
    assert rec.ok and rec.pid == os.getpid()
    rec.pid = rec.pid + 1                           # as if this record had been made by another process
    with pytest.raises(B.TransportUnverified, match="TS1087"):
        B.bytes_only_all_reduce(c, torch.ones(3), (0,))
    rec.pid, rec.token = os.getpid(), "another process"
    with pytest.raises(B.TransportUnverified, match="TS1087"):
        B.bytes_only_all_reduce(c, torch.ones(3), (0,))


def _forked_child(q):
    try:
        B.bytes_only_all_reduce(_FORK_COMM, torch.ones(3), (0,))
        q.put("ran")
    except B.TransportUnverified as e:
        q.put(str(e))


_FORK_COMM = None


@pytest.mark.skipif(sys.platform == "win32" or "fork" not in multiprocessing.get_all_start_methods(),
                    reason="needs fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_forked_child_does_not_inherit_the_record():
    global _FORK_COMM
    _FORK_COMM = ThreadComm(_Hub(5.0), 0, 1)
    assert B.verify_transport(_FORK_COMM, (0,), longest=SMALL).ok
    B.bytes_only_all_reduce(_FORK_COMM, torch.ones(3), (0,))
    ctx = multiprocessing.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_forked_child, args=(q,))
    p.start()
    msg = q.get(timeout=60)
    p.join(60)
    assert "TS1087" in msg, msg


def test_a_communicator_without_broadcast_refuses_that_mover():
    x = S.case_data(2)
    parts = _split(x, 2, 0)

    def body(c):
        g = TG._GatherOnly(c, c.rank)
        rec = B.verify_transport(g, (0, 1), longest=SMALL)
        assert rec.ok and not rec.paths["broadcast"].available
        r = B.bytes_only_all_reduce(g, parts[c.rank], (0, 1))
        with pytest.raises(B.TransportUnverified, match="TS1087"):
            B.bytes_only_all_reduce(g, parts[c.rank], (0, 1), mover="broadcast")
        return r
    out, errs = on_threads(2, body)
    assert errs == [None, None] and all(torch.equal(bits(o), bits(GS.reference(x))) for o in out)


def test_record_reports_every_path_and_peer():
    out, errs = on_threads(2, lambda c: B.verify_transport(c, (0, 1), longest=SMALL))
    assert errs == [None, None]
    d = out[0].to_dict()
    assert set(d["paths"]) == set(B.PATHS) and all(p["ok"] and p["bytes"] > 0 for p in d["paths"].values())
    assert d["peers"] == {"0": {"verdict": "pass", "label": "cpu"}, "1": {"verdict": "pass", "label": "cpu"}}


# ----------------------------------------------------------------------------- GradientSync


def _bytes_train(world):
    def body(c):
        B.verify_transport(c, tuple(range(world)), longest=SMALL)
        return TG.train(c, c.rank, world, "order_free_bytes")
    out, errs = on_threads(world, body)
    assert errs == [None] * world, errs
    return out


def test_training_steps_equal_the_int64_sum_mode_at_one_two_and_four_ranks():
    one = TG._threads_train(1, "order_free")
    for w in (1, 2, 4):
        for o in _bytes_train(w):
            assert torch.equal(bits(o), bits(one)), w


def test_gradient_sync_bytes_mode_needs_a_record():
    from truestar.parallel.gradsync import GradientSync

    c = ThreadComm(_Hub(5.0), 0, 1)
    with pytest.raises(B.TransportUnverified, match="TS1087"):
        GradientSync(list(TG._model().named_parameters()), c, (0,), sum_mode="order_free_bytes")
    assert GradientSync(list(TG._model().named_parameters()), c, (0,)).sum_mode == "rank_order"


# ----------------------------------------------------------------------------- real gloo processes


def _gloo_rank(rank, world, d):
    sys.path.insert(0, HERE)
    import test_multirank as M
    from truestar.parallel.devices import leave

    comm = M._join(rank, world, d)
    g = tuple(range(world))
    rec = B.verify_transport(comm, g)              # the default longest message, 4 MiB and 5 bytes
    out = {"ok": rec.ok, "failures": rec.failures(), "hashes": [], "same": []}
    for seed in range(4):
        mine = _split(S.case_data(seed), world, seed)[rank]
        a = B.bytes_only_all_reduce(comm, mine, g)
        b = B.bytes_only_all_reduce(comm, mine, g, mover="broadcast")
        c = GS.order_free_all_reduce(comm, mine, g)
        out["hashes"].append(S.digest([a]))
        out["same"].append(torch.equal(bits(a), bits(b)) and torch.equal(bits(a), bits(c)))
    out["params"] = TG.train(comm, rank, world, "order_free_bytes")
    torch.save(out, os.path.join(d, f"b{rank}.pt"))
    leave()


@needs_gloo
@pytest.mark.parametrize("world", [2, 4])
def test_gloo_processes_give_the_one_rank_bits(tmp_path, world):
    import test_multirank as M

    codes = M._spawn(_gloo_rank, world, str(tmp_path))
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"b{r}.pt"), weights_only=False) for r in range(world)]
    want = [S.digest([GS.reference(S.case_data(s))]) for s in range(4)]
    one = TG._threads_train(1, "order_free")
    for g in got:
        assert g["ok"], g["failures"]
        assert g["hashes"] == want and all(g["same"])
        assert torch.equal(bits(g["params"]), bits(one))


# ----------------------------------------------------------------------------- GPU (owed: OWED_GPU.md)


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA or ROCm")
two_gpus = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 2),
                              reason="needs two CUDA or ROCm devices")


@cuda_only
@pytest.mark.parametrize("world", [1, 2, 4])
def test_cuda_tensors_give_the_cpu_bits(world):
    """Simulated ranks on GPU tensors: the transparency test on the real device to host and host to
    device copies and the device's views passes, and the result has the CPU definition's bits."""
    g = tuple(range(world))

    def body(c):
        rec = B.verify_transport(c, g, "cuda")
        assert rec.ok, rec.failures()
        res = []
        for seed in range(10):
            mine = _split(S.case_data(seed), world, seed)[c.rank].cuda()
            res.append(B.bytes_only_all_reduce(c, mine, g).cpu())
        return res
    out, errs = on_threads(world, body, timeout=300)
    assert errs == [None] * world, errs
    for seed in range(10):
        ref = torch.from_numpy(O.order_free_sum_numpy(S.case_data(seed).numpy(), axis=0))
        assert all(torch.equal(bits(o[seed]), bits(ref)) for o in out), seed


def _device_rank(rank, world, d, backend):
    import time

    import torch.distributed as dist

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave

    info = join(rank, world, file_init_method(os.path.join(d, "init")), device=f"cuda:{rank}", backend=backend,
                timeout=120)
    g = tuple(range(world))
    comm = DeviceComm(rank, world, info.device, info.backend, {g: dist.new_group(list(g))})
    rec = B.verify_transport(comm, g, info.device, longest=(1 << 24) + 5)
    out = {"record": rec.to_dict(), "hashes": []}
    if rec.ok:
        for seed in range(8):
            mine = _split(S.case_data(seed), world, seed)[rank].to(info.device)
            out["hashes"].append(S.digest([B.bytes_only_all_reduce(comm, mine, g).cpu()]))
        n = 1 << 22
        xb = torch.randn(n, device=info.device)
        times = {}
        for name, fn in (("float32", lambda: comm.all_reduce(xb, g, "float32")),
                         ("int64_sum", lambda: GS.order_free_all_reduce(comm, xb, g)),
                         ("bytes_only", lambda: B.bytes_only_all_reduce(comm, xb, g))):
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
    torch.save(out, os.path.join(d, f"d{rank}.pt"))
    leave()


@two_gpus
def test_nccl_bytes_only_gives_the_one_rank_bits(tmp_path):
    """Two processes, one GPU each, NCCL (RCCL under ROCm): the transparency test passes on every path
    and the bytes only all reduce gives the one process bits; prints the record and the median time of
    a 2**22 entry float32 all reduce, the int64 SUM path and the bytes only path."""
    import test_multirank as M

    codes = M._spawn(_device_rank, 2, str(tmp_path), "nccl")
    assert codes == [0, 0], codes
    got = [torch.load(os.path.join(str(tmp_path), f"d{r}.pt"), weights_only=False) for r in range(2)]
    want = [S.digest([GS.reference(S.case_data(s))]) for s in range(8)]
    for g in got:
        assert g["record"]["ok"], g["record"]
        assert g["hashes"] == want
    print("labels:", got[0]["record"]["peers"], "median s:", got[0]["times"])


TWO_VENDOR = os.environ.get("TRUESTAR_TWO_VENDOR_INIT")


@pytest.mark.skipif(not (TWO_VENDOR and torch.cuda.is_available()),
                    reason="two vendor run: set TRUESTAR_TWO_VENDOR_INIT=tcp://HOST:PORT and TRUESTAR_TWO_VENDOR_RANK "
                           "(0 or 1) and run this test at once on an NVIDIA host and an AMD host (OWED_GPU.md)")
def test_two_vendor_ranks_give_the_one_rank_bits(tmp_path):
    """Rank 0 on an NVIDIA GPU (CUDA), rank 1 on an AMD GPU (ROCm), joined by gloo over TCP with the
    device tensors staged through each host: the transport only moves bytes. Both ranks must pass the
    transparency test on every path and return the one process bits; the record lists both labels."""
    import json

    import torch.distributed as dist

    from truestar.parallel.devices import DeviceComm, join, leave

    rank = int(os.environ["TRUESTAR_TWO_VENDOR_RANK"])
    info = join(rank, 2, TWO_VENDOR, device="cuda", backend="gloo", timeout=300)
    g = (0, 1)
    comm = DeviceComm(rank, 2, info.device, info.backend, {g: dist.new_group(list(g))})
    rec = B.verify_transport(comm, g, info.device)
    hashes = []
    if rec.ok:
        for seed in range(8):
            mine = _split(S.case_data(seed), 2, seed)[rank].to(info.device)
            hashes.append(S.digest([B.bytes_only_all_reduce(comm, mine, g).cpu()]))
    out = os.environ.get("TRUESTAR_TWO_VENDOR_OUT", str(tmp_path))
    with open(os.path.join(out, f"two_vendor_rank{rank}.json"), "w") as f:
        json.dump({"record": rec.to_dict(), "hashes": hashes}, f, indent=1)
    leave()
    assert rec.ok, rec.failures()
    assert hashes == [S.digest([GS.reference(S.case_data(s))]) for s in range(8)]


def test_a_record_made_for_cuda_is_found_for_cuda_0(monkeypatch):
    """verify_transport(comm, group, "cuda") and a reduce of a tensor on "cuda:0" name one device:
    the record key carries the current index (an A10G run refused every reduce with TS1087 before)."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert B._key((0, 1), "cuda") == B._key((0, 1), "cuda:0") == B._key((0, 1), torch.device("cuda", 0))
    assert B._key((0,), "cpu") == ((0,), "cpu")
