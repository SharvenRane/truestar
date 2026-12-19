"""Deterministic schedule simulation of the integer gradient all reduce (docs/DISTRIBUTED.md, item 5).

The claim under test: the integer path (``fixedpoint`` grid, int64 sum, ``transport.exact_all_reduce``)
gives bitwise identical gradients for every world size, bucket split, bucket order, collective
algorithm and message arrival order. The network runs inside one process and a seeded fuzzer picks
every order, so a failing schedule replays from its seed.

Two simulators:

* ``SimTransport``: W ranks as threads of one process sharing a ``SimHub``. Every collective is a
  rendezvous; the seed of (collective number, rank) picks the order in which the receiving rank takes
  its messages, optional per message sleeps (0 to ``max_delay_ms``), and, for ``all_reduce_int64``,
  the chunk boundaries and the fold order of the contributions. A rank that raises aborts the hub, so
  its peers leave their collectives with ``SimAborted`` instead of waiting; a rendezvous that waits
  past ``timeout`` raises ``SimTimeout`` on every rank.
* Pure algorithm simulators (no threads): ``ring_all_reduce``, ``tree_all_reduce``,
  ``halving_doubling_all_reduce`` and ``arrival_all_reduce`` take W rank buffers, a combine function and
  a ``random.Random``, and return every rank's final buffer. The same schedule runs with int64 addition
  (the integer path) and with float32 addition (the negative control, which shows the simulator sees
  order dependence when it exists).

``run_schedules`` draws cases from seeds and compares every rank's decoded bits with the single
process reference (all n units encoded and summed at W = 1 in unit order). The CLI writes its summary:

    python -m truestar.parallel.dsim --seeds 10000 --json-out results/dist_sim_10000.json

Written from the definitions above; no code from another simulator or collective library is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
import time
from collections import deque
from typing import Callable, Dict, List, Optional, Sequence

import torch

from . import fixedpoint as fp
from .transport import Transport, exact_all_reduce
from ..outflags import add_json_out as _add_json_out

Combine = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
PURE_ALGORITHMS = ("ring", "tree", "halving_doubling", "arrival")
THREAD_ALGORITHMS = ("sim_bytes", "sim_native")
WORLDS = (1, 2, 3, 4, 5, 6, 7, 8, 16)
INT64_MIN = torch.iinfo(torch.int64).min


def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """int64 or float addition, the combine of a sum."""
    return a + b


def maximum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise maximum, the combine of a MAX reduce."""
    return torch.maximum(a, b)


# ----------------------------------------------------------------------------------------------------
# threads: SimHub and SimTransport


class SimAborted(RuntimeError):
    """TS2236: a peer rank raised; this rank leaves its collective instead of waiting for it."""

    code = "TS2236"


class SimTimeout(RuntimeError):
    """A rendezvous waited past the hub's timeout (a rank never arrived)."""


class SimHub:
    """The in process network of one simulated job: rendezvous slots, point to point mailboxes and the
    seeded schedule."""

    def __init__(self, world: int, seed: int = 0, *, max_delay_ms: float = 2.0, delay_prob: float = 0.25,
                 timeout: float = 30.0) -> None:
        if world < 1:
            raise fp.FixedPointError("TS1944", f"world {world}: needs 1 or more ranks")
        self.world, self.seed = int(world), int(seed)
        self.max_delay = max(0.0, float(max_delay_ms)) / 1000.0
        self.delay_prob = float(delay_prob)
        self.timeout = float(timeout)
        self.cond = threading.Condition()
        self.slots: Dict[int, Dict[int, tuple]] = {}
        self.reads: Dict[int, int] = {}
        self.mail: Dict[tuple, deque] = {}
        self.error: Optional[BaseException] = None

    def schedule(self, seq: int, rank: int, what: str = "c") -> random.Random:
        """The schedule of one rank in one collective: a function of the seed alone, so it does not depend
        on the order in which threads happen to run."""
        return random.Random(f"{self.seed}:{what}:{seq}:{rank}")

    def pause(self, rng: random.Random) -> None:
        """Sleep the schedule's delay for one message (0 to max_delay_ms)."""
        if self.max_delay > 0 and rng.random() < self.delay_prob:
            time.sleep(rng.uniform(0.0, self.max_delay))

    def abort(self, exc: BaseException) -> None:
        """End every rank's collective with SimAborted because one rank raised."""
        with self.cond:
            if self.error is None:
                self.error = exc
            self.cond.notify_all()

    def transports(self) -> List["SimTransport"]:
        """One SimTransport per rank of the hub."""
        return [SimTransport(self, r) for r in range(self.world)]


class SimTransport(Transport):
    """One rank of a ``SimHub``: byte moving collectives whose delivery order the seed picks."""

    name = "dsim"

    def __init__(self, hub: SimHub, rank: int) -> None:
        self.hub, self.rank, self.world = hub, int(rank), hub.world
        self._seq = 0
        self._p2p = 0

    def _exchange(self, kind: tuple, payload) -> tuple:
        """Deposit this rank's payload for the next collective and wait for every rank's. Returns the
        payloads by rank and this rank's schedule for the collective."""
        hub, seq = self.hub, self._seq
        self._seq += 1
        rng = hub.schedule(seq, self.rank)
        hub.pause(rng)
        deadline = time.monotonic() + hub.timeout
        with hub.cond:
            if hub.error is not None:
                raise SimAborted(f"rank {self.rank}: a peer failed ({hub.error!r})")
            slot = hub.slots.setdefault(seq, {})
            slot[self.rank] = (kind, payload)
            hub.cond.notify_all()
            while len(slot) < self.world:
                if hub.error is not None:
                    raise SimAborted(f"rank {self.rank}: a peer failed ({hub.error!r})")
                left = deadline - time.monotonic()
                if left <= 0:
                    exc = SimTimeout(f"rank {self.rank}: collective {seq} ({kind[0]}) waited {hub.timeout} s for "
                                     f"ranks {sorted(set(range(self.world)) - set(slot))}")
                    hub.error = hub.error or exc
                    hub.cond.notify_all()
                    raise exc
                hub.cond.wait(left)
            got = dict(slot)
            hub.reads[seq] = hub.reads.get(seq, 0) + 1
            if hub.reads[seq] == self.world:
                del hub.slots[seq], hub.reads[seq]
        kinds = {k for k, _ in got.values()}
        if len(kinds) != 1:
            raise fp.FixedPointError("TS1942", f"collective {seq}: ranks called different collectives {sorted(kinds)}")
        return {r: p for r, (_, p) in got.items()}, rng

    def _deliver(self, rng: random.Random, sources: Sequence[int], take: Callable[[int], torch.Tensor]):
        """Take one message per source in a schedule chosen order (sleeping between them), returned in
        rank order."""
        order = list(sources)
        rng.shuffle(order)
        out = {}
        for src in order:
            self.hub.pause(rng)
            out[src] = take(src).clone()
        return [out[s] for s in sources]

    def all_gather_bytes(self, buf):
        """Every rank's buffer, in rank order."""
        got, rng = self._exchange(("all_gather", int(buf.numel())), buf.detach().clone())
        return self._deliver(rng, range(self.world), lambda s: got[s])

    def all_to_all_bytes(self, chunks):
        """chunks[j] to rank j; what every rank sent here, in rank order."""
        if len(chunks) != self.world:
            raise fp.FixedPointError("TS1944", f"all to all needs {self.world} chunks, got {len(chunks)}")
        lens = {int(c.numel()) for c in chunks}
        if len(lens) > 1:
            raise fp.FixedPointError("TS1944", f"all to all chunks of lengths {sorted(lens)}: one length")
        got, rng = self._exchange(("all_to_all", lens.pop() if lens else 0), [c.detach().clone() for c in chunks])
        return self._deliver(rng, range(self.world), lambda s: got[s][self.rank])

    def broadcast_bytes(self, buf, src):
        """The buffer of rank src on every rank."""
        got, rng = self._exchange(("broadcast", int(src), int(buf.numel())),
                                  buf.detach().clone() if self.rank == src else None)
        return self._deliver(rng, [src], lambda s: got[s])[0]

    def send_bytes(self, buf, dst):
        """Send the buffer to rank dst."""
        hub = self.hub
        rng = hub.schedule(self._p2p, self.rank, f"send{dst}")
        self._p2p += 1
        hub.pause(rng)
        with hub.cond:
            if hub.error is not None:
                raise SimAborted(f"rank {self.rank}: a peer failed ({hub.error!r})")
            hub.mail.setdefault((self.rank, int(dst)), deque()).append(buf.detach().clone())
            hub.cond.notify_all()

    def recv_bytes(self, nbytes, src):
        """Receive nbytes from rank src."""
        hub = self.hub
        deadline = time.monotonic() + hub.timeout
        with hub.cond:
            box = hub.mail.setdefault((int(src), self.rank), deque())
            while not box:
                if hub.error is not None:
                    raise SimAborted(f"rank {self.rank}: a peer failed ({hub.error!r})")
                left = deadline - time.monotonic()
                if left <= 0:
                    exc = SimTimeout(f"rank {self.rank}: recv from {src} waited {hub.timeout} s")
                    hub.error = hub.error or exc
                    hub.cond.notify_all()
                    raise exc
                hub.cond.wait(left)
            msg = box.popleft()
        if msg.numel() != nbytes:
            raise fp.FixedPointError("TS1942", f"recv of {nbytes} bytes from rank {src} got {msg.numel()}")
        return msg

    def all_reduce_int64(self, t, op):
        """The simulated library's int64 SUM or MAX: the seed picks chunk boundaries and, per chunk, the
        order in which the ranks' contributions are folded (a different order on every rank)."""
        if t.dtype not in (torch.int64, torch.int32):
            raise fp.FixedPointError("TS1944", f"the integer all reduce moves int64 or int32, got {t.dtype}")
        if op not in ("sum", "max"):
            raise fp.FixedPointError("TS1944", f"op {op!r}: sum or max")
        flat = t.detach().reshape(-1)
        got, rng = self._exchange(("all_reduce", op, int(flat.numel())), flat.clone())
        combine = add if op == "sum" else maximum
        cuts = random_cuts(rng, flat.numel(), rng.randint(1, 4))
        parts = []
        for lo, hi in cuts:
            order = list(range(self.world))
            rng.shuffle(order)
            acc = got[order[0]][lo:hi].clone()
            for r in order[1:]:
                self.hub.pause(rng)
                acc = combine(acc, got[r][lo:hi])
            parts.append(acc)
        out = torch.cat(parts) if parts else flat.clone()
        return out.view(t.shape)


def run_ranks(world: int, fn: Callable[[SimTransport], object], seed: int = 0, *, max_delay_ms: float = 2.0,
              delay_prob: float = 0.25, timeout: float = 30.0, return_exceptions: bool = False) -> list:
    """Run ``fn(transport)`` on ``world`` threads sharing one hub; returns every rank's result in rank
    order. A rank that raises aborts the hub, so no peer hangs. With ``return_exceptions`` the per rank
    exceptions are returned in place of results; otherwise the first exception that is not a
    ``SimAborted`` (the cause) is raised."""
    hub = SimHub(world, seed, max_delay_ms=max_delay_ms, delay_prob=delay_prob, timeout=timeout)
    results: list = [None] * world
    errors: List[Optional[BaseException]] = [None] * world

    def body(tr: SimTransport) -> None:
        try:
            results[tr.rank] = fn(tr)
        except BaseException as exc:  # noqa: BLE001 - recorded and re raised by the caller
            errors[tr.rank] = exc
            hub.abort(exc)

    threads = [threading.Thread(target=body, args=(tr,), daemon=True, name=f"dsim-rank{tr.rank}")
               for tr in hub.transports()]
    for th in threads:
        th.start()
    end = time.monotonic() + timeout + 5.0
    for th in threads:
        th.join(max(0.0, end - time.monotonic()))
    stuck = [i for i, th in enumerate(threads) if th.is_alive()]
    if stuck:
        exc = SimTimeout(f"ranks {stuck} did not finish within {timeout + 5.0} s")
        hub.abort(exc)
        raise exc
    if return_exceptions:
        return [errors[r] if errors[r] is not None else results[r] for r in range(world)]
    causes = [e for e in errors if e is not None and not isinstance(e, SimAborted)]
    if causes or any(errors):
        raise causes[0] if causes else next(e for e in errors if e is not None)
    return results


# ----------------------------------------------------------------------------------------------------
# pure algorithm simulators


def random_cuts(rng: random.Random, n: int, parts: int) -> List[tuple]:
    """``parts`` contiguous ranges covering ``[0, n)`` with random boundaries (empty ranges allowed)."""
    pts = sorted(rng.randint(0, n) for _ in range(max(1, parts) - 1))
    edges = [0] + pts + [n]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def ring_all_reduce(bufs: Sequence[torch.Tensor], combine: Combine, rng: random.Random) -> List[torch.Tensor]:
    """Ring reduce scatter then all gather, with random chunk boundaries and a random starting offset.
    In step t rank r sends its partial of chunk ``(r - t + k) mod W`` to rank ``r + 1``."""
    w = len(bufs)
    if w == 1:
        return [bufs[0].clone()]
    n = bufs[0].numel()
    cuts = random_cuts(rng, n, w)
    k = rng.randrange(w)
    acc = [b.clone() for b in bufs]
    for t in range(w - 1):
        # in place: rank r + 1 writes chunk c_r, and the one writer of rank r's buffer (rank r - 1)
        # writes chunk c_r + 1, so no message is overwritten before it is read
        for r in range(w):
            lo, hi = cuts[(r - t + k) % w]
            dst = acc[(r + 1) % w]
            dst[lo:hi] = combine(dst[lo:hi], acc[r][lo:hi])
    out = torch.empty_like(bufs[0])
    for c, (lo, hi) in enumerate(cuts):
        out[lo:hi] = acc[(c - k - 1) % w][lo:hi]
    return [out.clone() for _ in range(w)]


def tree_all_reduce(bufs: Sequence[torch.Tensor], combine: Combine, rng: random.Random) -> List[torch.Tensor]:
    """Reduce up a random tree (a random recursive tree or a k ary heap over a random rank order, random
    root), each node folding its own buffer and its children's partials in a random order, then a
    broadcast of the root's sum."""
    w = len(bufs)
    perm = list(range(w))
    rng.shuffle(perm)
    children: Dict[int, List[int]] = {r: [] for r in range(w)}
    arity = rng.choice([0, 2, 3, 4])
    for i in range(1, w):
        parent = perm[rng.randrange(i)] if arity == 0 else perm[(i - 1) // arity]
        children[parent].append(perm[i])
    val: Dict[int, torch.Tensor] = {}
    for node in reversed(perm):  # children follow their parents in perm
        items = [bufs[node]] + [val.pop(c) for c in children[node]]
        rng.shuffle(items)
        acc = items[0].clone()
        for x in items[1:]:
            acc = combine(acc, x)
        val[node] = acc
    root = val[perm[0]]
    return [root.clone() for _ in range(w)]


def halving_doubling_all_reduce(bufs: Sequence[torch.Tensor], combine: Combine, rng: random.Random,
                                identity) -> List[torch.Tensor]:
    """Recursive halving reduce scatter then recursive doubling all gather over ``P = 2**d >= W``
    virtual ranks (the ``P - W`` pads hold ``identity``), with a random placement of the real ranks, a
    random order of the bits and a random cut of every segment."""
    w = len(bufs)
    d = max(0, (w - 1).bit_length())
    p = 1 << d
    n = bufs[0].numel()
    slots = list(range(p))
    rng.shuffle(slots)
    real = {slots[i]: i for i in range(w)}  # virtual rank -> real rank
    acc = [bufs[real[v]].clone() if v in real else torch.full_like(bufs[0], identity) for v in range(p)]
    bits = list(range(d))
    rng.shuffle(bits)
    seg = [(0, n)] * p
    hist: List[List[tuple]] = [[] for _ in range(p)]
    cut_of: Dict[tuple, int] = {}
    # in place: partners v and v ^ 2**b write disjoint halves of their shared segment and read only
    # the half they write, so a step never reads a value the same step wrote
    for j, b in enumerate(bits):
        new_seg = [None] * p
        for v in range(p):
            lo, hi = seg[v]
            key = (j, lo, hi)
            if key not in cut_of:
                cut_of[key] = rng.randint(lo, hi)
            mid = cut_of[key]
            keep = (lo, mid) if not (v >> b) & 1 else (mid, hi)
            u = v ^ (1 << b)
            a, c = keep
            acc[v][a:c] = combine(acc[v][a:c], acc[u][a:c])
            new_seg[v] = keep
            hist[v].append((lo, hi))
        seg = new_seg
    for b in reversed(bits):
        for v in range(p):
            a, c = seg[v ^ (1 << b)]
            acc[v][a:c] = acc[v ^ (1 << b)][a:c]
        seg = [hist[v].pop() for v in range(p)]
    return [acc[slots[i]].clone() for i in range(w)]


def arrival_all_reduce(bufs: Sequence[torch.Tensor], combine: Combine, rng: random.Random) -> List[torch.Tensor]:
    """Contributions combined pairwise as they 'arrive': any two pending partials, picked at random, are
    folded (a random binary tree), then the sum is broadcast."""
    items = [b.clone() for b in bufs]
    while len(items) > 1:
        i, j = sorted(rng.sample(range(len(items)), 2))
        b = items.pop(j)
        a = items.pop(i)
        items.insert(rng.randrange(len(items) + 1), combine(a, b) if rng.random() < 0.5 else combine(b, a))
    return [items[0].clone() for _ in range(len(bufs))]


def simulate(algorithm: str, bufs: Sequence[torch.Tensor], combine: Combine, rng: random.Random,
             identity=0) -> List[torch.Tensor]:
    """Run one pure algorithm simulator by name on the rank buffers."""
    if algorithm == "ring":
        return ring_all_reduce(bufs, combine, rng)
    if algorithm == "tree":
        return tree_all_reduce(bufs, combine, rng)
    if algorithm == "halving_doubling":
        return halving_doubling_all_reduce(bufs, combine, rng, identity)
    if algorithm == "arrival":
        return arrival_all_reduce(bufs, combine, rng)
    raise fp.FixedPointError("TS1944", f"algorithm {algorithm!r}: one of {PURE_ALGORITHMS}")


# ----------------------------------------------------------------------------------------------------
# cases


def special_values(g: torch.Generator, n: int) -> torch.Tensor:
    """float32 values of mixed magnitude: zeros and negative zeros, subnormals, values at and just below
    powers of two, wide range normals, all signs."""
    kind = torch.randint(0, 8, (n,), generator=g)
    k = torch.randint(-30, 30, (n,), generator=g).to(torch.float64)
    sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0).to(torch.float64)
    normal = torch.randn(n, generator=g, dtype=torch.float64) * torch.exp2(k)
    below = (1.0 - 2.0 ** -24) * torch.exp2(k)          # largest float32 below 2**k
    at = torch.exp2(k)
    sub = torch.randint(1, 1 << 23, (n,), generator=g).to(torch.float64) * 2.0 ** -149
    x = torch.where(kind == 0, torch.zeros_like(normal), normal)
    x = torch.where(kind == 1, -torch.zeros_like(normal), x)
    x = torch.where(kind == 2, sign * sub, x)
    x = torch.where(kind == 3, sign * below, x)
    x = torch.where(kind == 4, sign * at, x)
    return x.to(torch.float32)


class Case:
    """One drawn problem: ``n`` units, each a list of float32 tensors of ``shapes``."""

    def __init__(self, seed: int, *, max_units: int = 40, max_numel: int = 300) -> None:
        self.seed = seed
        rng = random.Random(f"case:{seed}")
        g = torch.Generator().manual_seed(seed)
        ntensors = rng.randint(1, 4)
        shapes = []
        for _ in range(ntensors):
            dims = rng.randint(0, 3)
            shapes.append(torch.Size(rng.randint(1, 7) for _ in range(dims)))
        while sum(s.numel() for s in shapes) > max_numel:
            shapes.pop()
        self.shapes = shapes or [torch.Size([1])]
        self.block = rng.choice([1, 3, 8, 17, 64, fp.DEFAULT_BLOCK])
        self.n = rng.choice([1, 2, 3, 4, 7, 8, 16, 17, 31, 32]) if rng.random() < 0.3 else rng.randint(1, max_units)
        numel = sum(s.numel() for s in self.shapes)
        flat = special_values(g, self.n * numel).reshape(self.n, numel)
        # per tensor magnitudes so scale blocks differ
        off = 0
        for s in self.shapes:
            flat[:, off:off + s.numel()] *= float(2.0 ** rng.randint(-20, 20))
            off += s.numel()
        self.flat = flat  # [n, numel] float32
        self.units = []
        for i in range(self.n):
            parts, off = [], 0
            for s in self.shapes:
                parts.append(flat[i, off:off + s.numel()].reshape(s))
                off += s.numel()
            self.units.append(parts)
        self.plan = fp.ScalePlan(tuple(s.numel() for s in self.shapes), self.block)
        self.dtypes = [torch.float32] * len(self.shapes)
        self.ue = self.unit_exps()  # [n, nblocks] int64
        self.exps = fold_rows(self.ue, maximum)
        self.s = fp.shifts(self.exps, self.n)
        self.q = torch.stack([fp.encode(u, self.plan, self.s) for u in self.units])  # [n, numel] int64
        ref_int = torch.zeros(self.plan.numel, dtype=torch.int64)
        for i in range(self.n):  # unit order at W = 1
            ref_int = ref_int + self.q[i]
        self.ref_int = ref_int
        self.ref = flat_bits(self.decode(ref_int))
        ref_f = torch.zeros(self.plan.numel, dtype=torch.float32)
        for i in range(self.n):
            ref_f = ref_f + flat[i]
        self.ref_float = ref_f

    def unit_exps(self) -> torch.Tensor:
        """The block exponents MAX over every unit of the case."""
        return torch.stack([fp.block_exponents(u, self.plan) for u in self.units])

    def decode(self, total: torch.Tensor) -> List[torch.Tensor]:
        """Decode an integer sum of the case's units to its float tensors."""
        return fp.decode(total, self.plan, self.s, dtypes=self.dtypes, shapes=self.shapes)

    def partition(self, rng: random.Random, world: int) -> List[List[int]]:
        """Units over ranks: contiguous or scattered, sizes random, empty ranks allowed when n < W."""
        idx = list(range(self.n))
        if rng.random() < 0.5:
            rng.shuffle(idx)
        cuts = random_cuts(rng, self.n, world)
        return [idx[lo:hi] for lo, hi in cuts]


def fold_rows(x: torch.Tensor, combine: Combine) -> torch.Tensor:
    """Rows of a 2 dim tensor folded in row order (a rank's pre sum of its units)."""
    acc = x[0].clone()
    for row in x[1:]:
        acc = combine(acc, row)
    return acc


def flat_bits(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """The int32 bit patterns of float32 tensors, concatenated."""
    if not parts:
        return torch.zeros(0, dtype=torch.int32)
    return torch.cat([p.reshape(-1).contiguous().view(torch.int32) for p in parts])


def digest(bits: torch.Tensor) -> str:
    """sha256 of a bit tensor, the hash compared across schedules."""
    return hashlib.sha256(bits.contiguous().numpy().tobytes()).hexdigest()


def bucket_plan(rng: random.Random, numel: int) -> tuple:
    """Random bucket sizes, a random processing order, and a random inner split of every bucket."""
    cuts = random_cuts(rng, numel, rng.randint(1, 5))
    order = list(range(len(cuts)))
    rng.shuffle(order)
    inner = [[hi_ - lo_ for lo_, hi_ in random_cuts(rng, hi - lo, rng.randint(1, 3))] for lo, hi in cuts]
    return cuts, order, inner


def _rank_float(case: Case, ranks: List[List[int]]) -> List[torch.Tensor]:
    out = []
    for units in ranks:
        acc = torch.zeros(case.plan.numel, dtype=torch.float32)
        for i in units:
            acc = acc + case.flat[i]
        out.append(acc)
    return out


def float_rank_order_sum(case: Case, world: int) -> torch.Tensor:
    """The float32 sum a naive data parallel job computes: contiguous units per rank, each rank's sum in
    unit order, the rank partials added in rank order."""
    per = [list(range(lo, hi)) for lo, hi in
           [(r * case.n // world, (r + 1) * case.n // world) for r in range(world)]]
    acc = torch.zeros(case.plan.numel, dtype=torch.float32)
    for part in _rank_float(case, per):
        acc = acc + part
    return acc


def run_pure(case: Case, algorithm: str, world: int, sched_seed: int) -> dict:
    """One schedule of a pure algorithm: exponent MAX, bucketed int64 SUM in a random bucket order, decode
    on every rank; plus the same schedule on float32 partials (the negative control)."""
    rng = random.Random(f"sched:{sched_seed}")
    ranks = case.partition(rng, world)
    cuts, order, _ = bucket_plan(rng, case.plan.numel)
    zero_e = torch.full((case.plan.nblocks,), fp.ZERO, dtype=torch.int64)
    rank_e = [fold_rows(case.ue[r], maximum) if r else zero_e.clone() for r in ranks]
    exps = simulate(algorithm, rank_e, maximum, random.Random(f"max:{sched_seed}"), identity=INT64_MIN)
    ok_exps = all(torch.equal(e, case.exps) for e in exps)
    # encoding is a function of (unit, s); s is the reference's when the MAX matched
    bufs = [fold_rows(case.q[r], add) if r else torch.zeros(case.plan.numel, dtype=torch.int64) for r in ranks]
    fbufs = _rank_float(case, ranks)

    def bucketed(xs, combine, tag):
        brng = random.Random(f"sum:{sched_seed}:{tag}")
        outs = [torch.empty_like(xs[0]) for _ in xs]
        for b in order:
            lo, hi = cuts[b]
            res = simulate(algorithm, [x[lo:hi] for x in xs], combine, brng, identity=0)
            for o, r in zip(outs, res):
                o[lo:hi] = r
        return outs

    # one random stream drives both runs: the float run sees the same chunking and fold orders
    ints = bucketed(bufs, add, "x")
    floats = bucketed(fbufs, add, "x")
    # decode is a function of the integer sum alone, so each distinct integer result is decoded once
    distinct: List[torch.Tensor] = []
    for t in ints:
        if not any(torch.equal(t, d) for d in distinct):
            distinct.append(t)
    bits = [flat_bits(case.decode(t)) for t in distinct]
    fdistinct: List[torch.Tensor] = []
    for f in floats:
        fb = f.view(torch.int32)
        if not any(torch.equal(fb, d) for d in fdistinct):
            fdistinct.append(fb)
    return {"ok": ok_exps and all(torch.equal(b, case.ref) for b in bits),
            "hashes": {digest(b) for b in bits},
            "float_hashes": {digest(f) for f in fdistinct}}


def rank_exact_reduce(tr: Transport, units: Sequence[Sequence[torch.Tensor]], plan: fp.ScalePlan, n: int, *,
                      mode: str, cuts, order, inner, dtypes=(), shapes=()) -> List[torch.Tensor]:
    """What one rank of an exact data parallel step does: exponent MAX, TS1940 check, shift, encode and
    pre sum its units in int64, bucketed integer SUM in the given bucket order, decode."""
    e = torch.full((plan.nblocks,), fp.ZERO, dtype=torch.int64)
    for u in units:
        e = torch.maximum(e, fp.block_exponents(u, plan))
    e = exact_all_reduce(e, tr, "max", mode)
    fp.check_finite(e, plan)
    s = fp.shifts(e, n)
    buf = torch.zeros(plan.numel, dtype=torch.int64)
    for u in units:
        buf = buf + fp.encode(u, plan, s)
    out = torch.empty_like(buf)
    for b in order:
        lo, hi = cuts[b]
        out[lo:hi] = exact_all_reduce(buf[lo:hi], tr, "sum", mode, buckets=inner[b])
    return fp.decode(out, plan, s, dtypes=dtypes, shapes=shapes)


def run_threads(case: Case, mode: str, world: int, sched_seed: int, *, max_delay_ms: float = 2.0,
                delay_prob: float = 0.1) -> dict:
    """One schedule on ``SimTransport`` threads through ``exact_all_reduce``."""
    rng = random.Random(f"sched:{sched_seed}")
    ranks = case.partition(rng, world)
    cuts, order, inner = bucket_plan(rng, case.plan.numel)

    def fn(tr):
        return rank_exact_reduce(tr, [case.units[i] for i in ranks[tr.rank]], case.plan, case.n, mode=mode,
                                 cuts=cuts, order=order, inner=inner, dtypes=case.dtypes, shapes=case.shapes)

    outs = run_ranks(world, fn, sched_seed, max_delay_ms=max_delay_ms, delay_prob=delay_prob)
    bits = [flat_bits(o) for o in outs]
    return {"ok": all(torch.equal(b, case.ref) for b in bits), "hashes": {digest(b) for b in bits},
            "float_hashes": set()}


def run_schedules(seeds: Sequence[int], *, worlds: Sequence[int] = WORLDS, algorithms: Sequence[str] = PURE_ALGORITHMS,
                  thread_every: int = 10, thread_worlds: Optional[Sequence[int]] = None, max_delay_ms: float = 2.0,
                  delay_prob: float = 0.1, max_units: int = 40, max_numel: int = 300) -> dict:
    """Per seed, draw a case and run one schedule of every algorithm in ``algorithms`` (each with its own
    random W, unit partition, buckets and bucket order), plus, on every ``thread_every``-th seed, one
    ``SimTransport`` schedule in each of the bytes and native modes. Every rank's decoded bits are
    compared with the W = 1 reference; the float32 control counts cases whose schedules (and the float
    unit order reference) show more than one bit pattern."""
    t0 = time.perf_counter()
    per_alg = {a: 0 for a in list(algorithms) + list(THREAD_ALGORITHMS)}
    per_world: Dict[int, int] = {}
    mismatches: List[dict] = []
    max_distinct = 0
    int_multi = 0
    float_multi = 0
    float_sched_diff = 0
    float_sched = 0
    thread_worlds = list(thread_worlds or worlds)
    schedules = 0
    for seed in seeds:
        case = Case(seed, max_units=max_units, max_numel=max_numel)
        rng = random.Random(f"run:{seed}")
        hashes = {digest(case.ref)}
        fhashes = {digest(case.ref_float.view(torch.int32))}
        ref_fhash = digest(case.ref_float.view(torch.int32))
        jobs = [(a, rng.choice(list(worlds))) for a in algorithms]
        if thread_every and seed % thread_every == 0:
            jobs += [(a, rng.choice(thread_worlds)) for a in THREAD_ALGORITHMS]
        for k, (alg, w) in enumerate(jobs):
            sched_seed = rng.getrandbits(48)
            if alg in THREAD_ALGORITHMS:
                res = run_threads(case, alg.split("_")[1], w, sched_seed, max_delay_ms=max_delay_ms,
                                  delay_prob=delay_prob)
            else:
                res = run_pure(case, alg, w, sched_seed)
                float_sched += 1
                float_sched_diff += int(res["float_hashes"] != {ref_fhash})
            schedules += 1
            per_alg[alg] += 1
            per_world[w] = per_world.get(w, 0) + 1
            hashes |= res["hashes"]
            fhashes |= res["float_hashes"]
            if not res["ok"]:
                mismatches.append({"seed": seed, "algorithm": alg, "world": w, "schedule_seed": sched_seed})
        max_distinct = max(max_distinct, len(hashes))
        int_multi += int(len(hashes) > 1)
        float_multi += int(len(fhashes) > 1)
    return {
        "seeds": len(seeds),
        "schedules": schedules,
        "schedules_per_algorithm": per_alg,
        "schedules_per_world": {str(k): v for k, v in sorted(per_world.items())},
        "integer": {
            "cases": len(seeds),
            "max_distinct_hashes_per_case": max_distinct,
            "cases_with_more_than_one_hash": int_multi,
            "schedules_differing_from_reference": len(mismatches),
            "mismatches": mismatches[:20],
        },
        "float32_control": {
            "cases": len(seeds),
            "cases_with_more_than_one_bit_pattern": float_multi,
            "schedules": float_sched,
            "schedules_differing_from_unit_order_sum": float_sched_diff,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: run the seeds and write the summary JSON."""
    ap = argparse.ArgumentParser(prog="python -m truestar.parallel.dsim", description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=1000, help="number of seeds (cases), 0 .. N - 1")
    ap.add_argument("--start", type=int, default=0, help="first seed")
    ap.add_argument("--thread-every", type=int, default=10, help="SimTransport schedules every k-th seed (0: none)")
    ap.add_argument("--max-delay-ms", type=float, default=2.0)
    _add_json_out(ap, help="write the summary here", dest="json")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)  # tiny tensors: intra op threads only add contention
    summary = run_schedules(range(args.start, args.start + args.seeds), thread_every=args.thread_every,
                            max_delay_ms=args.max_delay_ms)
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(text + "\n")
    print(text)
    ok = (summary["integer"]["max_distinct_hashes_per_case"] == 1
          and summary["integer"]["schedules_differing_from_reference"] == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
