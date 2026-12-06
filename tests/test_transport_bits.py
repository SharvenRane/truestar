"""Bit transparency of the byte transports (check_bit_transparency, TS1943) and the integer all reduce
built on them, on 2, 3, 4 and 8 real gloo processes on the CPU and on the loopback transport.

One spawned group per world size runs every check and saves what it saw; the tests below read it:

* check_bit_transparency passes on TorchDistTransport(gloo), on a subgroup of it (a peer named by its
  group rank) and on LoopbackTransport;
* exact_all_reduce with mode="bytes" equals mode="native" equals the exact Python integer sum (and
  max) for random int64 inputs, large values among them, and random bucket splits;
* every FaultyTransport fault, applied on the last rank alone, raises TS1943 on every rank;
* mode="bytes" calls no torch.distributed all reduce and moves only uint8 buffers; mode="native" calls
  an int64 all reduce and no float one.
"""

import os
import time

import pytest
import torch

from truestar.parallel.fixedpoint import FixedPointError
from truestar.parallel.transport import (FAULTS, LoopbackTransport, FaultyTransport, check_bit_transparency,
                                         exact_all_reduce)

needs_gloo = pytest.mark.skipif(not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
                                reason="needs torch.distributed with gloo")

WORLDS = (2, 3, 4, 8)
I64_MAX = (1 << 63) - 1
FAULT_PATHS = {"all_gather_bytes": "all_gather_bytes", "all_to_all_bytes": "all_to_all_bytes",
               "broadcast_bytes": "broadcast_bytes", "recv_bytes": "send_recv_bytes",
               "all_reduce_int64": "all_reduce_int64"}
FAULT_SIZES = (0, 1, 7, 4097)
TRIALS = 4


def _ints(world, trial, rank, op):
    """Random int64 summands: magnitudes up to (2**63 - 1) // world for a sum (so no partial sum leaves
    int64), the whole range for a max; a random length and a random bucket split."""
    g = torch.Generator().manual_seed(7919 * world + 31 * trial + (op == "max"))
    n = int(torch.randint(0, 3000, (1,), generator=g))
    cuts = sorted(torch.randint(0, n + 1, (int(torch.randint(0, 6, (1,), generator=g)),), generator=g).tolist())
    buckets = [b - a for a, b in zip([0] + cuts, cuts + [n])]
    g.manual_seed(7919 * world + 31 * trial + 1000 * (rank + 1) + (op == "max"))
    hi = torch.randint(-(1 << 31), 1 << 31, (n,), generator=g, dtype=torch.int64)
    lo = torch.randint(0, 1 << 32, (n,), generator=g, dtype=torch.int64)
    v = (hi << 32) | lo
    if op == "sum":
        lim = I64_MAX // world
        vals = [x % (2 * lim + 1) - lim for x in v.tolist()]
        if n >= 2:
            vals[0], vals[1] = lim, -lim
        v = torch.tensor(vals, dtype=torch.int64)
    return v, buckets


def _rank(rank, world, d):
    torch.set_num_threads(1)
    import datetime

    import torch.distributed as dist

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.transport import TorchDistTransport

    dist.init_process_group("gloo", init_method=file_init_method(os.path.join(d, "init")), rank=rank,
                            world_size=world, timeout=datetime.timedelta(seconds=60))
    tr = TorchDistTransport()
    out = {"name": tr.name}
    t0 = time.perf_counter()
    out["check"] = check_bit_transparency(tr, seed=world)
    out["check_all_pairs"] = check_bit_transparency(tr, seed=world + 100, sizes=(0, 1, 4097), pairs="all")
    if world >= 3:  # a subgroup without rank 0: peers are named by their group rank
        sub = dist.new_group(list(range(1, world)))
        if rank >= 1:
            out["sub"] = check_bit_transparency(TorchDistTransport(sub), seed=5)
    out["t_check"] = time.perf_counter() - t0

    for trial in range(TRIALS):
        for op in ("sum", "max"):
            x, buckets = _ints(world, trial, rank, op)
            out[f"bytes_{op}_{trial}"] = exact_all_reduce(x, tr, op, "bytes", buckets)
            out[f"native_{op}_{trial}"] = exact_all_reduce(x, tr, op, "native", buckets)
            out[f"bytes_onebucket_{op}_{trial}"] = exact_all_reduce(x, tr, op, "bytes")

    # which torch.distributed calls each mode makes, and on which dtypes
    calls = []
    saved = {k: getattr(dist, k) for k in ("all_reduce", "all_gather", "all_to_all_single", "broadcast")}

    def spy(k):
        def f(*a, **kw):
            t = a[0] if k != "all_gather" else a[1]
            calls.append((k, str(t.dtype)))
            return saved[k](*a, **kw)
        return f

    x, buckets = _ints(world, 0, rank, "sum")
    for k in saved:
        setattr(dist, k, spy(k))
    try:
        exact_all_reduce(x, tr, "sum", "bytes", buckets)
        out["calls_bytes"] = list(calls)
        calls.clear()
        exact_all_reduce(x, tr, "sum", "native", buckets)
        out["calls_native"] = list(calls)
    finally:
        for k, f in saved.items():
            setattr(dist, k, f)

    t0 = time.perf_counter()
    faults = {}
    for path in FAULT_PATHS:
        for fault in FAULTS:
            ft = FaultyTransport(tr, path, fault, on_rank=world - 1)
            try:
                check_bit_transparency(ft, seed=3, sizes=FAULT_SIZES, int_sizes=(1, 7))
                faults[(path, fault)] = ("passed", "")
            except FixedPointError as e:
                faults[(path, fault)] = (e.code, str(e))
    out["faults"] = faults
    out["t_faults"] = time.perf_counter() - t0
    dist.barrier()
    dist.destroy_process_group()
    torch.save(out, os.path.join(d, f"r{rank}.pt"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Start every world size's group at once, wait (at most 240 s), and load what each rank saved."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    dirs, procs = {}, {}
    for w in WORLDS:
        dirs[w] = str(tmp_path_factory.mktemp(f"w{w}"))
        procs[w] = [ctx.Process(target=_rank, args=(r, w, dirs[w])) for r in range(w)]
        for p in procs[w]:
            p.start()
    end = time.monotonic() + 240
    for w in WORLDS:
        for p in procs[w]:
            p.join(max(1.0, end - time.monotonic()))
    hung = [(w, r) for w in WORLDS for r, p in enumerate(procs[w]) if p.is_alive()]
    for w in WORLDS:
        for p in procs[w]:
            if p.is_alive():
                p.kill()
                p.join(5)
    res = {}
    for w in WORLDS:
        codes = [p.exitcode for p in procs[w]]
        res[w] = ([torch.load(os.path.join(dirs[w], f"r{r}.pt"), weights_only=False) for r in range(w)]
                  if codes == [0] * w else (codes, hung))
    return res


def _got(runs, world):
    r = runs[world]
    assert isinstance(r, list), f"world {world}: exit codes {r[0]}, hung ranks {r[1]}"
    return r


@needs_gloo
@pytest.mark.parametrize("world", WORLDS)
def test_gloo_identity_paths_are_bit_transparent(runs, world):
    got = _got(runs, world)
    rep = got[0]["check"]
    assert rep["transport"] == "torch.distributed:gloo" and rep["world"] == world
    assert set(rep["paths"]) == {"all_gather_bytes", "all_to_all_bytes", "broadcast_bytes", "send_recv_bytes",
                                 "all_reduce_int64:sum", "all_reduce_int64:max", "reduce_by_bytes:sum"}
    assert rep["pairs"] == (world * (world - 1) if world <= 4 else 2 * world)
    assert got[0]["check_all_pairs"]["pairs"] == world * (world - 1)
    for r in range(world):  # the same report on every rank
        assert got[r]["check"] == rep
        assert got[r]["check_all_pairs"] == got[0]["check_all_pairs"]
    if world >= 3:
        sub = [got[r]["sub"] for r in range(1, world)]
        assert all(s == sub[0] for s in sub) and sub[0]["world"] == world - 1
        assert sub[0]["pairs"] == ((world - 1) * (world - 2) if world - 1 <= 4 else 2 * (world - 1))


@needs_gloo
@pytest.mark.parametrize("world", WORLDS)
def test_bytes_mode_equals_native_mode_equals_python_ints(runs, world):
    got = _got(runs, world)
    for trial in range(TRIALS):
        for op in ("sum", "max"):
            rows = [_ints(world, trial, r, op)[0].tolist() for r in range(world)]
            ref = [sum(c) if op == "sum" else max(c) for c in zip(*rows)]
            assert all(abs(v) <= I64_MAX for v in ref)
            want = torch.tensor(ref, dtype=torch.int64)
            for r in range(world):
                for k in ("bytes", "native", "bytes_onebucket"):
                    t = got[r][f"{k}_{op}_{trial}"]
                    assert t.dtype == torch.int64 and t.equal(want), (world, trial, op, r, k)
    # the large values are there: some sums pass 2**60 in magnitude
    rows = [_ints(world, 0, r, "sum")[0].tolist() for r in range(world)]
    assert max(abs(sum(c)) for c in zip(*rows)) > 1 << 60


@needs_gloo
@pytest.mark.parametrize("world", WORLDS)
def test_every_fault_raises_ts1943_on_every_rank(runs, world):
    got = _got(runs, world)
    for path, named in FAULT_PATHS.items():
        for fault in FAULTS:
            for r in range(world):
                code, msg = got[r]["faults"][(path, fault)]
                assert code == "TS1943", (world, path, fault, r, msg)
                assert f"path {named}" in msg, (world, path, fault, r, msg)


@needs_gloo
@pytest.mark.parametrize("world", WORLDS)
def test_bytes_mode_uses_no_float_all_reduce(runs, world):
    got = _got(runs, world)
    for r in range(world):
        b, n = got[r]["calls_bytes"], got[r]["calls_native"]
        assert b and all(k in ("all_gather", "all_to_all_single") and dt == "torch.uint8" for k, dt in b), b
        assert n and all(k == "all_reduce" and dt == "torch.int64" for k, dt in n), n


def test_loopback_is_bit_transparent_and_faults_are_caught():
    rep = check_bit_transparency(LoopbackTransport(), seed=11)
    assert rep["world"] == 1 and "send_recv_bytes" not in rep["paths"] and rep["checks"] > 0
    x = torch.tensor([-(1 << 63), (1 << 63) - 1, 0, -1], dtype=torch.int64)
    for mode in ("bytes", "native"):
        assert exact_all_reduce(x, LoopbackTransport(), "sum", mode, [1, 0, 3]).equal(x)
    for path in ("all_gather_bytes", "all_to_all_bytes", "broadcast_bytes", "all_reduce_int64"):
        for fault in FAULTS:
            with pytest.raises(FixedPointError, match=r"TS1943.*path "):
                check_bit_transparency(FaultyTransport(LoopbackTransport(), path, fault), sizes=FAULT_SIZES,
                                       int_sizes=(1, 7))


def test_bad_options_are_ts1944():
    with pytest.raises(FixedPointError, match="TS1944"):
        FaultyTransport(LoopbackTransport(), "all_gather_bytes", "rot13")
    with pytest.raises(FixedPointError, match="TS1944"):
        FaultyTransport(LoopbackTransport(), "send_bytes", "flip_bit")
    with pytest.raises(FixedPointError, match="TS1944"):
        check_bit_transparency(LoopbackTransport(), sizes=(-1,))
