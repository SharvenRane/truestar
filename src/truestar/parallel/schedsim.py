"""Seeded schedules for collectives: run many ranks' programs in one process and let a seed choose
everything a real interconnect leaves open.

Docs: docs/PARALLEL.md, section "Order free gradient all reduce". Author: Sharven Rane, 2026-12-05.

A real all reduce does not say in which order the summands meet. A ring cuts the buffer into chunks
and every chunk travels its own way round; a tree pairs ranks by topology; a slow rank arrives last;
NCCL picks among algorithms by size. Any of these may change which partial sums a float addition
sees. The test method here runs the whole job inside one thread, with every choice taken from a seed,
so a sweep over thousands of seeds tries thousands of schedules and any failure replays from its seed:

* every rank's simulated clock advances by a random sleep of 0 to 20 ms before each collective, and
  ranks arrive in the order of their clocks (simulated time, nothing sleeps);
* every collective cuts its buffer into 1 to 8 chunks at random boundaries, and each chunk gets its own
  extra delay per rank, so the arrival order differs from chunk to chunk;
* each chunk is combined by a random binary tree over the arrivals (any two partials may meet), and
  with probability 1/2 every rank folds the chunk with a tree of its own (an all gather style
  reduction, where ranks may disagree unless the operation is exact);
* `sweep_case` also cuts the vector into random buckets, hands the contributions to the ranks in a
  random partition (some ranks may get none) and shuffles each rank's own order.

`run_ranks` drives the generator programs of gridsum.py and bytesreduce.py (a "gather" request gets
every rank's rows, delivered chunk by chunk in a seeded arrival order) for
every rank in lockstep and checks that every rank asks for the same collective. `ArrivalComm` is the
threaded counterpart: real threads, real sleeps of 0 to 20 ms, and every sum taken in the order the
ranks actually arrived, which is what a nondeterministic backend does.

Written from the definitions above; no code from any testing framework is used.
"""

from __future__ import annotations

import hashlib
import random
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from .comm import CollectiveAborted, Comm

SLEEP_CAP_S = 0.020


class CollectiveMismatch(RuntimeError):
    """TS2281: ranks asked for different collectives at the same point (another op, size or dtype)."""

    code = "TS2281"


class Schedule:
    """The choices of one simulated job, all drawn from `seed`."""

    def __init__(self, seed: int, world: int, max_chunks: int = 8) -> None:
        self.rng = np.random.default_rng(seed)
        self.py = random.Random(seed)         # scalar draws (the tree shapes), faster than numpy's
        self.world, self.max_chunks = world, max_chunks
        self.clock = np.zeros(world)          # simulated seconds per rank

    def _tree(self, parts: List[np.ndarray], op) -> np.ndarray:
        pool = list(parts)
        rnd = self.py
        while len(pool) > 1:
            i = rnd.randrange(len(pool))
            j = rnd.randrange(len(pool) - 1)
            j += j >= i
            i, j = min(i, j), max(i, j)
            b = pool.pop(j)
            a = pool.pop(i)
            pool.insert(rnd.randrange(len(pool) + 1), op(a, b) if rnd.random() < 0.5 else op(b, a))
        return pool[0]

    def reduce(self, op: str, tensors: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """Every rank's result of one collective of `op` ("sum" or "max") over `tensors` (rank order)."""
        arrays = [t.detach().cpu().numpy().reshape(-1) for t in tensors]
        f = np.add if op == "sum" else np.maximum
        with np.errstate(all="ignore"):     # inf - inf in the float baseline is NaN, as on a device
            return self._reduce(f, arrays, tensors)

    def _reduce(self, f, arrays, tensors) -> List[torch.Tensor]:
        w, n = len(arrays), arrays[0].size
        self.clock += self.rng.uniform(0.0, SLEEP_CAP_S, size=w)
        cuts = []
        if n > 1:
            c = int(self.rng.integers(1, min(n, self.max_chunks) + 1))
            cuts = sorted(self.rng.choice(np.arange(1, n), c - 1, replace=False).tolist()) if c > 1 else []
        bounds = [0] + cuts + [n]
        per_rank = self.py.random() < 0.5
        outs = [np.empty_like(arrays[0]) for _ in range(w)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            arrive = self.clock + self.rng.uniform(0.0, SLEEP_CAP_S, size=w)
            order = np.lexsort((self.rng.random(w), arrive))   # ties broken at random
            parts = [arrays[r][a:b] for r in order]
            if per_rank:
                for r in range(w):
                    outs[r][a:b] = self._tree(parts, f)
            else:
                v = self._tree(parts, f)
                for r in range(w):
                    outs[r][a:b] = v
        self.clock[:] = self.clock.max()      # a collective ends together
        return [torch.from_numpy(o.copy()).reshape(tensors[0].shape) for o in outs]

    def gather(self, tensors: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """Every rank's result of one all gather of `tensors` (rank order): the (W, m) rows. Each rank's
        buffer is cut into 1 to 8 chunks at random boundaries and every chunk of every source lands in
        its slot in its own random arrival order, as a transport that only moves bytes delivers them;
        a correct transport always fills the same rows, which is what the bytes only program relies on."""
        arrays = [t.detach().cpu().numpy().reshape(-1) for t in tensors]
        w, n = len(arrays), arrays[0].size
        self.clock += self.rng.uniform(0.0, SLEEP_CAP_S, size=w)
        outs = [np.zeros((w, n), dtype=arrays[0].dtype) for _ in range(w)]
        cuts = []
        if n > 1:
            c = int(self.rng.integers(1, min(n, self.max_chunks) + 1))
            cuts = sorted(self.rng.choice(np.arange(1, n), c - 1, replace=False).tolist()) if c > 1 else []
        bounds = [0] + cuts + [n]
        for dst in range(w):
            pieces = [(src, a, b) for src in range(w) for a, b in zip(bounds[:-1], bounds[1:])]
            arrive = self.clock[[p[0] for p in pieces]] + self.rng.uniform(0.0, SLEEP_CAP_S, size=len(pieces))
            for i in np.argsort(arrive, kind="stable"):
                src, a, b = pieces[i]
                outs[dst][src, a:b] = arrays[src][a:b]
        self.clock[:] = self.clock.max()
        return [torch.from_numpy(o).reshape((w,) + tuple(tensors[0].shape)) for o in outs]


def run_ranks(programs: Sequence, schedule: Schedule) -> List[torch.Tensor]:
    """Drive one generator per rank (gridsum.program protocol) in lockstep under `schedule`."""
    w = len(programs)
    results: List[Optional[torch.Tensor]] = [None] * w
    reqs: List[Optional[tuple]] = [None] * w
    for r, g in enumerate(programs):
        try:
            reqs[r] = next(g)
        except StopIteration as stop:
            results[r] = stop.value
    while any(q is not None for q in reqs):
        live = [r for r in range(w) if reqs[r] is not None]
        if len(live) != w:
            raise CollectiveMismatch(f"ranks {live} wait in a collective that ranks "
                                     f"{[r for r in range(w) if r not in live]} never call")
        kinds = {(reqs[r][0], tuple(reqs[r][1].shape), reqs[r][1].dtype) for r in range(w)}
        if len(kinds) != 1:
            raise CollectiveMismatch(f"ranks asked for different collectives: {sorted(map(str, kinds))}")
        if reqs[0][0] == "gather":
            got = schedule.gather([reqs[r][1] for r in range(w)])
        else:
            got = schedule.reduce(reqs[0][0], [reqs[r][1] for r in range(w)])
        for r, g in enumerate(programs):
            try:
                reqs[r] = g.send(got[r])
            except StopIteration as stop:
                reqs[r] = None
                results[r] = stop.value
    return results


def float_program(x: torch.Tensor, purpose: str = "float sum"):
    """The plain float32 sum with the same protocol: one "sum" collective of the rank's local sum.
    Its bits follow the schedule; the sweep uses it to show that the schedules do change float bits."""
    x = x.reshape(-1, x.shape[-1]) if x.dim() > 1 else x.reshape(1, -1)
    local = x[0].clone() if x.shape[0] else torch.zeros(x.shape[-1], dtype=x.dtype)
    for row in x[1:]:
        local = local + row
    return (yield ("sum", local, purpose))


def digest(ts: Sequence[torch.Tensor]) -> str:
    """SHA-256 of the bytes of `ts`, in order: equal digests mean equal bits."""
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def case_data(seed: int, contributions: int = 24, max_entries: int = 96) -> torch.Tensor:
    """The (contributions, n) float32 summands of one sweep case: wide exponents, cancellation,
    subnormals, signed zeros, grid ties and (in some cases) NaN and infinities, all from `seed`."""
    rng = np.random.default_rng(seed + 1_000_003)
    n = int(rng.integers(1, max_entries + 1))
    g = contributions
    kind = rng.integers(0, 6, size=n)
    x = np.zeros((g, n), dtype=np.float64)
    for j in range(n):
        k = kind[j]
        if k == 0:      # gaussian, one scale
            x[:, j] = rng.standard_normal(g) * 2.0 ** rng.integers(-30, 30)
        elif k == 1:    # every summand its own exponent
            x[:, j] = rng.standard_normal(g) * 2.0 ** rng.integers(-60, 60, size=g)
        elif k == 2:    # cancelling pairs plus a small rest
            h = rng.standard_normal(g // 2) * 2.0 ** rng.integers(0, 40)
            x[: g // 2, j], x[g // 2: 2 * (g // 2), j] = h, -h
            x[-1, j] += rng.standard_normal() * 2.0 ** -20
        elif k == 3:    # subnormals and tiny normals
            x[:, j] = rng.standard_normal(g) * 2.0 ** rng.integers(-149, -120, size=g)
        elif k == 4:    # signed zeros and a few values
            x[:, j] = np.where(rng.random(g) < 0.7, -0.0, rng.standard_normal(g))
        else:           # near overflow, and values on grid ties
            x[:, j] = rng.choice([1.0, -1.0], g) * (2.0 ** 127) * rng.uniform(1.0, 1.99, g) * (rng.random(g) < 0.3)
            x[:, j] += rng.choice([1.0, -1.0], g) * 2.0 ** rng.integers(80, 88)
    out = torch.from_numpy(x.astype(np.float32))
    if rng.random() < 0.15:
        for _ in range(int(rng.integers(1, 4))):
            out[int(rng.integers(0, g)), int(rng.integers(0, n))] = float(rng.choice([np.nan, np.inf, -np.inf]))
    return out


def sweep_case(seed: int, worlds: Sequence[int] = (1, 2, 3, 4, 8), make_program: Optional[Callable] = None,
               data: Optional[torch.Tensor] = None, ranks_agree: bool = True) -> Dict[int, str]:
    """Hash of the all reduced vector at every world size in `worlds`, for one seed: random buckets,
    a random partition of the contributions over the ranks, a shuffled order on every rank and a
    random schedule per collective. `make_program(x, purpose)` defaults to gridsum.program. With
    `ranks_agree` (default) raises AssertionError when two ranks of one run return other bits; the
    hash is rank 0's."""
    from .gridsum import program

    make_program = make_program or program
    x = case_data(seed) if data is None else data
    g, n = x.shape
    rng = np.random.default_rng(seed)
    nb = int(rng.integers(1, min(n, 4) + 1))
    cuts = sorted(rng.choice(np.arange(1, n), nb - 1, replace=False).tolist()) if nb > 1 else []
    bounds = [0] + cuts + [n]
    out = {}
    for w in worlds:
        owner = rng.integers(0, w, size=g)
        mine = [rng.permutation(np.flatnonzero(owner == r)) for r in range(w)]
        sched = Schedule(int(rng.integers(0, 2 ** 62)), w)
        pieces = []
        for b, (a, z) in enumerate(zip(bounds[:-1], bounds[1:])):
            progs = [make_program(x[torch.from_numpy(mine[r]).long(), a:z], f"bucket {b}") for r in range(w)]
            res = run_ranks(progs, sched)
            for r in range(1, w if ranks_agree else 1):
                assert torch.equal(res[r].view(torch.int32), res[0].view(torch.int32)), \
                    f"seed {seed}, world {w}, bucket {b}: rank {r} returned other bits than rank 0"
            pieces.append(res[0])
        out[w] = digest(pieces)
    return out


# ----------------------------------------------------------------------------- real threads


class _ArrivalHub:
    def __init__(self, world: int, timeout: float = 60.0) -> None:
        self.world, self.timeout = world, timeout
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(world, timeout=timeout)
        self.acc: Optional[torch.Tensor] = None
        self.order: List[int] = []


class ArrivalComm(Comm):
    """Simulated ranks as threads, each sleeping a seeded random 0 to 20 ms (real time) before every
    collective; a sum or maximum is taken in the order the ranks really arrive. Every rank reads the
    same result. Groups are the whole world only. `arrivals` records each collective's order."""

    def __init__(self, hub: _ArrivalHub, rank: int, seed: int) -> None:
        super().__init__()
        self.hub, self.rank, self.world = hub, rank, hub.world
        self.rng = np.random.default_rng([seed, rank])
        self.arrivals: List[List[int]] = []

    @staticmethod
    def make(world: int, seed: int) -> List["ArrivalComm"]:
        """One communicator per rank of a world of `world` threads, sleeps drawn from `seed`."""
        hub = _ArrivalHub(world)
        return [ArrivalComm(hub, r, seed) for r in range(world)]

    def _combine(self, t: torch.Tensor, group, op) -> torch.Tensor:
        if tuple(group) != tuple(range(self.world)):
            raise CollectiveMismatch(f"ArrivalComm runs collectives over the whole world only, not {tuple(group)}")
        if self.world == 1:
            return t.detach().clone()
        time.sleep(float(self.rng.uniform(0.0, SLEEP_CAP_S)))
        hub = self.hub
        try:
            with hub.lock:
                hub.acc = t.detach().clone() if hub.acc is None else op(hub.acc, t.detach())
                hub.order.append(self.rank)
            hub.barrier.wait()
            out = hub.acc.clone()
            order = list(hub.order)
            hub.barrier.wait()
            if self.rank == 0:
                hub.acc, hub.order = None, []
            hub.barrier.wait()
        except threading.BrokenBarrierError:
            raise CollectiveAborted("a collective could not complete: another rank failed") from None
        self.arrivals.append(order)
        return out

    def all_reduce(self, t, group, purpose):
        """Sum over the world, added in the order the ranks arrive."""
        self._note("all_reduce", purpose, group, t)
        return self._combine(t, group, torch.add)

    def all_reduce_maximum(self, t, group, purpose):
        """Elementwise maximum over the world, taken in arrival order."""
        self._note("all_reduce_maximum", purpose, group, t)
        return self._combine(t, group, torch.maximum)

    def all_gather(self, t, group, dim, purpose):
        """Not provided: ArrivalComm models sums and maxima only."""
        raise CollectiveMismatch("ArrivalComm has sums and maxima only, no all gather")


def run_threads(world: int, seed: int, body: Callable[[ArrivalComm], object]) -> List[object]:
    """`body(comm)` on `world` threads joined by ArrivalComm; returns each rank's result."""
    comms = ArrivalComm.make(world, seed)
    out: List[object] = [None] * world
    errs: List[BaseException] = []

    def run(r):
        try:
            out[r] = body(comms[r])
        except BaseException as e:  # noqa: BLE001
            errs.append(e)
            comms[r].hub.barrier.abort()

    ths = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(world)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(120)
    if errs:
        raise errs[0]
    return out


__all__ = ["Schedule", "run_ranks", "float_program", "digest", "case_data", "sweep_case", "ArrivalComm",
           "run_threads", "CollectiveMismatch", "SLEEP_CAP_S"]
