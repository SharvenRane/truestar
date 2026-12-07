"""Truestar's allocators: a planned arena and a caching pool (docs/RUNTIME_NATIVE.md, design 2.4
and 3.3). No torch.

Planned arena. A program's buffers are known ahead of time with their live ranges (first and last
step that touches them). ``plan_arena`` gives each a byte offset in one arena, 256 byte aligned,
so that two buffers whose live ranges overlap never share a byte; ``check_plan`` verifies a plan
independently of the planner (an O(n log n) sweep); ``Arena`` takes exactly ``plan.size`` bytes from
the device in one allocation and hands out views at the planned offsets. Nothing is allocated
during a call, so a planned call cannot run out of memory half way.

Caching pool. Buffers outside a plan (user tensors, transfers, DLPack imports) come from a pool
that keeps freed blocks by size class and reuses them. Memory goes back to the driver only at a
call boundary (``trim``, or when cached bytes exceed the fixed ``release_threshold``), never in the
middle of a ``with pool.call():`` block: a driver free would synchronize the device mid call, and a
block freed inside a call is not reused until the call ends. On CUDA a freed block remembers the
stream it was allocated for plus every other stream its Buffer was marked as used on
(``Buffer.record_stream``), with an event recorded on each of them at the free; reuse waits for
every event that is not on the reusing stream.

The 256 byte rule: every base address this module hands out is a multiple of 256 (the CUDA driver
aligns allocations to at least 256 bytes, the CPU provider is asked for 256).
"""

from __future__ import annotations

import bisect
import contextlib
import heapq
import threading
import weakref
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from .errors import DeviceOutOfMemory, PlanError
from .tensor import Buffer, Device, Tensor, as_device, dtype

ALIGN = 256


def round_up(n: int, a: int = ALIGN) -> int:
    """Round ``n`` up to the next multiple of ``a``.

    Args:
        n: the byte count, converted with int().
        a: the multiple to round to, 256 by default.

    Returns:
        The smallest multiple of ``a`` that is at least ``n``.
    """
    return -(-int(n) // a) * a


# --------------------------------------------------------------------------- memory providers

class CudaMemory:
    """Raw device memory from the driver (cuMemAlloc / cuMemFree)."""

    def __init__(self, dev):
        self.dev = dev
        self.device = Device("cuda", dev.index)

    def alloc(self, nbytes: int) -> int:
        """Allocate device memory through ``CudaDevice.alloc``.

        Args:
            nbytes: bytes to allocate.

        Returns:
            The device address as an int.
        """
        return self.dev.alloc(nbytes)

    def free(self, addr: int) -> None:
        """Give memory from ``alloc`` back to the driver through ``CudaDevice.free``.

        Args:
            addr: the device address returned by ``alloc``.
        """
        self.dev.free(addr)

    def default_stream(self):
        """The device's compute stream (``CudaDevice.stream``)."""
        return self.dev.stream()


def _cpu_memory():
    from .cpu import CpuMemory
    return CpuMemory(align=ALIGN)


def memory_for(device) -> object:
    """The raw memory provider of a device: a 256 byte aligned CpuMemory or a CudaMemory.

    Args:
        device: a Device or anything ``as_device`` accepts.

    Returns:
        A new provider with ``alloc``, ``free`` and ``device``.

    Raises:
        TensorError: TS1593 when the device type is neither cpu nor cuda (HIP included).
    """
    device = as_device(device)
    if device.type == "cpu":
        return _cpu_memory()
    if device.type == "cuda":
        from . import cuda
        return CudaMemory(cuda.device(device.index))
    from .errors import TensorError
    raise TensorError("TS1593", f"no allocator for {device} (HIP is written but unverified)")


def _host_view(mem, addr: int, nbytes: int):
    arr = getattr(mem, "array", None)
    if arr is None:
        return None
    base = mem.array(addr)
    return base[:nbytes]


# -------------------------------------------------------------------------------- arena plan

class Request(NamedTuple):
    """A buffer of ``nbytes`` live from step ``start`` to step ``end`` inclusive."""
    name: str
    nbytes: int
    start: int
    end: int


@dataclass
class ArenaPlan:
    """The result of ``plan_arena``: a byte offset and a reserved size per buffer name, the arena
    size, the liveness lower bound, the requests, the winning ordering and the alignment."""
    offsets: Dict[str, int]
    sizes: Dict[str, int]                 # reserved bytes (nbytes rounded up to the alignment)
    size: int                             # arena bytes = max(offset + reserved)
    lower_bound: int                      # max over steps of the reserved bytes live at that step
    requests: Tuple[Request, ...] = ()
    order: str = ""
    align: int = ALIGN

    def check(self) -> None:
        """Run ``check_plan`` on this plan and its own requests; raises PlanError (TS1595)."""
        check_plan(self, self.requests)

    def describe(self) -> str:
        """One line: arena bytes, buffer count, liveness lower bound and the ordering used."""
        return (f"arena {self.size} B for {len(self.offsets)} buffers (liveness lower bound "
                f"{self.lower_bound} B, ordering '{self.order}')")


def _lower_bound(reqs: Sequence[Request], align: int) -> int:
    ev = []
    for r in reqs:
        ev.append((r.start, 0, round_up(r.nbytes, align)))
        ev.append((r.end, 1, -round_up(r.nbytes, align)))
    ev.sort()
    cur = best = 0
    for _, _, d in ev:     # starts at a step before ends at that step: inclusive ranges
        cur += d
        best = max(best, cur)
    return best


def _place(order: Sequence[Request], align: int) -> Tuple[Dict[str, int], int]:
    placed: List[Tuple[int, int, int, int]] = []    # (start, end, offset, reserved)
    offs: Dict[str, int] = {}
    top = 0
    for r in order:
        need = round_up(r.nbytes, align)
        busy = sorted((o, o + sz) for (s, e, o, sz) in placed if s <= r.end and r.start <= e)
        at = 0
        for lo, hi in busy:
            if at + need <= lo:
                break
            at = max(at, hi)
        offs[r.name] = at
        placed.append((r.start, r.end, at, need))
        top = max(top, at + need)
    return offs, top


_ORDERS = {
    "size": lambda r: (-r.nbytes, r.start, r.name),
    "area": lambda r: (-r.nbytes * (r.end - r.start + 1), r.start, r.name),
    "start": lambda r: (r.start, -r.nbytes, r.name),
    "long": lambda r: (-(r.end - r.start), -r.nbytes, r.name),
}


def plan_arena(requests: Iterable, align: int = ALIGN, orders: Sequence[str] = tuple(_ORDERS)) -> ArenaPlan:
    """Assign offsets: greedy first fit over several orderings (largest first, by size times
    lifetime, by start step, longest lived first); the smallest arena wins, ties go to the
    earlier ordering. Deterministic: the same requests give the same plan."""
    reqs = tuple(r if isinstance(r, Request) else Request(*r) for r in requests)
    names = [r.name for r in reqs]
    if len(set(names)) != len(names):
        raise PlanError("TS1595", "two plan requests share a name")
    for r in reqs:
        if r.nbytes < 0 or r.end < r.start:
            raise PlanError("TS1595", f"request {r} has a negative size or an empty live range")
    if align <= 0 or align & (align - 1):
        raise PlanError("TS1595", f"alignment {align} is not a power of two")
    best = None
    for o in orders:
        offs, top = _place(sorted(reqs, key=_ORDERS[o]), align)
        if best is None or top < best[1]:
            best = (offs, top, o)
    offs, top, o = best if best else ({}, 0, "")
    plan = ArenaPlan(offsets=offs, sizes={r.name: round_up(r.nbytes, align) for r in reqs}, size=top,
                     lower_bound=_lower_bound(reqs, align), requests=reqs, order=o, align=align)
    check_plan(plan, reqs)
    return plan


def check_plan(plan: ArenaPlan, requests: Optional[Iterable] = None) -> None:
    """Independent check of a plan (it does not call the planner): every request has an offset,
    every offset is aligned, reserved sizes cover the requests, buffers with overlapping live
    ranges have disjoint byte ranges, and the arena size is exactly the highest end offset.
    Raises PlanError (TS1595) naming the first violation."""
    reqs = tuple(r if isinstance(r, Request) else Request(*r) for r in (requests if requests is not None
                                                                         else plan.requests))
    a = plan.align
    top = 0
    for r in reqs:
        if r.name not in plan.offsets:
            raise PlanError("TS1595", f"buffer {r.name!r} has no offset in the plan")
        o, sz = plan.offsets[r.name], plan.sizes.get(r.name, -1)
        if o < 0 or o % a:
            raise PlanError("TS1595", f"buffer {r.name!r} at offset {o} is not {a} byte aligned")
        if sz < r.nbytes or sz % a:
            raise PlanError("TS1595", f"buffer {r.name!r} reserves {sz} bytes for {r.nbytes}")
        top = max(top, o + sz)
    if reqs and plan.size != top:
        raise PlanError("TS1595", f"arena size {plan.size} is not the highest end offset {top}")
    if not reqs and plan.size != 0:
        raise PlanError("TS1595", f"an empty plan must have size 0, not {plan.size}")
    # sweep over steps; the active set is kept sorted by offset and is disjoint before each insert
    order = sorted(reqs, key=lambda r: (r.start, r.name))
    ends: List[Tuple[int, str]] = []
    active_offs: List[int] = []
    active: Dict[int, Tuple[int, str]] = {}      # offset -> (end offset, name)
    for r in order:
        while ends and ends[0][0] < r.start:
            _, nm = heapq.heappop(ends)
            o = plan.offsets[nm]
            if active.get(o, (None, None))[1] == nm:
                del active[o]
                active_offs.pop(bisect.bisect_left(active_offs, o))
        lo = plan.offsets[r.name]
        hi = lo + max(plan.sizes[r.name], 0)
        if hi == lo:
            continue          # an empty buffer holds no bytes
        i = bisect.bisect_right(active_offs, lo)
        if i > 0:
            po = active_offs[i - 1]
            if active[po][0] > lo:
                raise PlanError("TS1595", f"buffers {active[po][1]!r} and {r.name!r} are live together and "
                                          f"overlap at bytes [{lo}, {min(hi, active[po][0])})")
        if i < len(active_offs):
            so = active_offs[i]
            if so < hi:
                raise PlanError("TS1595", f"buffers {r.name!r} and {active[so][1]!r} are live together and "
                                          f"overlap at bytes [{so}, {min(hi, active[so][0])})")
        if lo in active:
            raise PlanError("TS1595", f"buffers {active[lo][1]!r} and {r.name!r} are live together at offset {lo}")
        active_offs.insert(i, lo)
        active[lo] = (hi, r.name)
        heapq.heappush(ends, (r.end, r.name))


class Arena:
    """One device allocation of exactly ``plan.size`` bytes with views at the planned offsets.

    ``tensor(name, shape, dtype)`` returns a Tensor over the planned bytes of ``name``.
    ``release()`` gives the memory back; inside ``with arena.call():`` the release waits for the
    end of the call. Tensors handed out are marked freed on release (UseAfterFree, TS1596)."""

    def __init__(self, plan: ArenaPlan, device="cpu", memory=None, check: bool = True):
        if check:
            check_plan(plan)
        self.plan = plan
        self.memory = memory if memory is not None else memory_for(device)
        self.device = self.memory.device
        self.base = self.memory.alloc(plan.size) if plan.size else 0
        self.bytes_mapped = plan.size
        self._views: List[weakref.ref] = []
        self._depth = 0
        self._release_pending = False
        self.released = False

    def buffer_of(self, name: str) -> Buffer:
        """A Buffer over the reserved bytes of ``name``, kept alive by the arena and marked freed
        when the arena is released.

        Args:
            name: a buffer name in the plan.

        Returns:
            A Buffer at the arena base plus the planned offset, ``plan.sizes[name]`` bytes long.

        Raises:
            UseAfterFree: TS1596 when the arena was released.
            PlanError: TS1595 when ``name`` is not in the plan.
        """
        if self.released:
            from .errors import UseAfterFree
            raise UseAfterFree("TS1596", "the arena was released")
        if name not in self.plan.offsets:
            raise PlanError("TS1595", f"{name!r} is not in the arena plan")
        off, sz = self.plan.offsets[name], self.plan.sizes[name]
        host = _host_view(self.memory, self.base, self.plan.size)
        b = Buffer(self.device, self.base + off, sz, keep=self,
                   host=None if host is None else host[off:off + sz])
        self._views.append(weakref.ref(b))
        return b

    def tensor(self, name: str, shape, dt="float32") -> Tensor:
        """A contiguous Tensor at offset 0 of the planned bytes of ``name``.

        Args:
            name: a buffer name in the plan.
            shape: the tensor shape.
            dt: the dtype, anything ``dtype`` accepts; float32 by default.

        Returns:
            The Tensor over ``buffer_of(name)``.

        Raises:
            PlanError: TS1595 when ``name`` is not in the plan or the shape needs more bytes than
                the plan reserved.
            UseAfterFree: TS1596 when the arena was released.
        """
        dt = dtype(dt)
        b = self.buffer_of(name)
        n = 1
        for s in shape:
            n *= int(s)
        if n * dt.itemsize > b.nbytes:
            raise PlanError("TS1595", f"{name!r}: {n * dt.itemsize} bytes asked, the plan reserved {b.nbytes}")
        return Tensor(b, 0, shape, None, dt)

    @contextlib.contextmanager
    def call(self):
        """A context manager marking a call; a ``release`` inside it runs when the outermost call
        ends. Yields the arena."""
        self._depth += 1
        try:
            yield self
        finally:
            self._depth -= 1
            if self._depth == 0 and self._release_pending:
                self._release_pending = False
                self.release()

    def release(self) -> None:
        """Mark every Buffer handed out as freed and free the arena memory; does nothing when
        already released, and is deferred to the end of the call inside ``call()``."""
        if self.released:
            return
        if self._depth:
            self._release_pending = True
            return
        self.released = True
        for w in self._views:
            b = w()
            if b is not None:
                b.freed = True
        self._views.clear()
        if self.plan.size:
            self.memory.free(self.base)


# ------------------------------------------------------------------------------ caching pool

def size_class(nbytes: int) -> int:
    """Blocks are kept by rounded size: 512 byte steps up to 1 MiB, then 1 MiB steps."""
    n = max(int(nbytes), 1)
    return round_up(n, 512) if n <= (1 << 20) else round_up(n, 1 << 20)


@dataclass
class Block:
    """A pool block: address, size class bytes, the stream it was allocated for, and the streams
    and events that reuse waits on."""
    addr: int
    size: int
    stream: object = None          # stream the block was allocated for (CUDA)
    event: object = None           # recorded on that stream when the block was freed
    uses: list = field(default_factory=list)      # other streams that used it (record_stream)
    events: list = field(default_factory=list)    # (stream, event) for every use, at the free


@dataclass
class PoolStats:
    """Counters of a CachingPool: live, cached, reserved and peak reserved bytes, driver allocs and
    frees, block reuses and frees deferred to the end of a call."""
    live_bytes: int = 0
    cached_bytes: int = 0
    reserved_bytes: int = 0
    peak_reserved_bytes: int = 0
    driver_allocs: int = 0
    driver_frees: int = 0
    reuses: int = 0
    deferred_frees: int = 0


class CachingPool:
    """A caching allocator over a memory provider (see module docstring).

    release_threshold: cached free bytes kept at a call boundary; above it, the largest cached
    blocks go back to the driver. A fixed number (default 1 GiB on a GPU, 256 MiB on the CPU),
    reported in ``stats``; never adjusted behind the user's back."""

    def __init__(self, memory, release_threshold: Optional[int] = None):
        self.memory = memory
        self.device = memory.device
        if release_threshold is None:
            release_threshold = (1 << 30) if self.device.type != "cpu" else (256 << 20)
        self.release_threshold = int(release_threshold)
        self._free: Dict[int, List[Block]] = {}
        self._deferred: List[Block] = []
        self._live: Dict[int, Block] = {}
        self._depth = 0
        self._trim_pending = False
        self._lock = threading.RLock()
        self.stats = PoolStats()

    # -- the call boundary
    @contextlib.contextmanager
    def call(self):
        """Inside: frees are deferred (blocks are not reused until the call ends) and nothing goes
        back to the driver."""
        with self._lock:
            self._depth += 1
        try:
            yield self
        finally:
            with self._lock:
                self._depth -= 1
                if self._depth == 0:
                    for b in self._deferred:
                        self._free.setdefault(b.size, []).append(b)
                    self._deferred.clear()
                    if self._trim_pending or self.stats.cached_bytes > self.release_threshold:
                        self._trim_pending = False
                        self._trim_to(self.release_threshold)

    @property
    def in_call(self) -> bool:
        """True inside a ``with pool.call():`` block."""
        return self._depth > 0

    # -- allocation
    def _default_stream(self):
        f = getattr(self.memory, "default_stream", None)
        return f() if f is not None else None

    def alloc_block(self, nbytes: int, stream=None) -> Block:
        """A block of the size class of ``nbytes``, reused from the cache when one is free, else
        allocated from the driver. A cached block whose stream and every recorded use are
        ``stream`` is preferred; otherwise ``stream`` waits for each event recorded on another
        stream.

        Args:
            nbytes: bytes needed; rounded up by ``size_class``.
            stream: the stream that uses the block; None means the provider's default stream.

        Returns:
            The live Block.

        Raises:
            DeviceOutOfMemory: TS1592 when the driver allocation fails inside a call or with
                nothing cached to free.
        """
        sz = size_class(nbytes)
        if stream is None:
            stream = self._default_stream()
        with self._lock:
            lst = self._free.get(sz)
            blk = None
            if lst:
                for i in range(len(lst) - 1, -1, -1):       # same stream, no other uses: no wait needed
                    if lst[i].stream is stream and all(s is stream for s, _ in lst[i].events):
                        blk = lst.pop(i)
                        break
                if blk is None:
                    blk = lst.pop()
                if stream is not None:
                    for s, ev in blk.events:
                        if ev is not None and s is not stream:
                            stream.wait(ev)          # every other stream's last use comes first
                self.stats.cached_bytes -= sz
                self.stats.reuses += 1
            else:
                blk = Block(self._driver_alloc(sz), sz)
            blk.stream, blk.event, blk.events = stream, None, []
            blk.uses.clear()
            self._live[blk.addr] = blk
            self.stats.live_bytes += sz
            return blk

    def _driver_alloc(self, sz: int) -> int:
        try:
            addr = self.memory.alloc(sz)
        except DeviceOutOfMemory:
            if self.in_call or not self.stats.cached_bytes:
                raise DeviceOutOfMemory("TS1592", f"pool on {self.device}: {sz} bytes could not be allocated "
                                                  f"({self.stats.live_bytes} live, {self.stats.cached_bytes} "
                                                  f"cached; no driver frees inside a call)") from None
            self._trim_to(0)
            addr = self.memory.alloc(sz)
        self.stats.driver_allocs += 1
        self.stats.reserved_bytes += sz
        self.stats.peak_reserved_bytes = max(self.stats.peak_reserved_bytes, self.stats.reserved_bytes)
        return addr

    def free_block(self, blk: Block) -> None:
        """Return a live block to the cache, recording an event on its stream and on every stream
        in ``uses``. Inside a call the block is deferred; outside, the cache is trimmed to
        ``release_threshold`` when it exceeds it.

        Args:
            blk: a block from ``alloc_block`` of this pool.

        Raises:
            UseAfterFree: TS1596 when the block was freed already or is not from this pool.
        """
        with self._lock:
            if self._live.pop(blk.addr, None) is None:
                from .errors import UseAfterFree
                raise UseAfterFree("TS1596", f"block 0x{blk.addr:x} freed twice or not from this pool")
            self.stats.live_bytes -= blk.size
            blk.events = []
            for s in [blk.stream] + [u for u in blk.uses if u is not blk.stream]:
                if s is not None:
                    blk.events.append((s, s.record()))
            blk.uses.clear()
            blk.event = blk.events[0][1] if blk.events else None
            self.stats.cached_bytes += blk.size
            if self._depth:
                self._deferred.append(blk)
                self.stats.deferred_frees += 1
            else:
                self._free.setdefault(blk.size, []).append(blk)
                if self.stats.cached_bytes > self.release_threshold:
                    self._trim_to(self.release_threshold)

    def buffer(self, nbytes: int, stream=None) -> Buffer:
        """A Buffer of nbytes that returns its block to the pool when released."""
        blk = self.alloc_block(nbytes, stream)
        host = _host_view(self.memory, blk.addr, int(nbytes))
        pool = self
        return Buffer(self.device, blk.addr, int(nbytes), release=lambda: pool.free_block(blk), host=host,
                      uses=blk.uses)

    # -- giving memory back
    def trim(self, keep_bytes: int = 0) -> int:
        """Return cached blocks to the driver until at most keep_bytes stay cached. Inside a call
        nothing is freed; the trim runs when the call ends. Returns the bytes freed now."""
        with self._lock:
            if self._depth:
                self._trim_pending = True
                return 0
            return self._trim_to(keep_bytes)

    def _trim_to(self, keep: int) -> int:
        freed = 0
        sizes = sorted(self._free, reverse=True)
        for sz in sizes:
            lst = self._free[sz]
            while lst and self.stats.cached_bytes > keep:
                b = lst.pop()
                for _, ev in b.events:
                    if ev is not None:
                        ev.synchronize()
                self.memory.free(b.addr)
                self.stats.cached_bytes -= sz
                self.stats.reserved_bytes -= sz
                self.stats.driver_frees += 1
                freed += sz
            if not lst:
                del self._free[sz]
        return freed

    def empty_cache(self) -> int:
        """``trim(0)``: return every cached block to the driver; returns the bytes freed now."""
        return self.trim(0)


_pools: Dict[Device, CachingPool] = {}
_pools_lock = threading.Lock()


def default_pool(device) -> CachingPool:
    """The process wide caching pool of ``device``."""
    device = as_device(device)
    p = _pools.get(device)
    if p is None:
        with _pools_lock:
            p = _pools.get(device)
            if p is None:
                p = CachingPool(memory_for(device))
                _pools[device] = p
    return p
