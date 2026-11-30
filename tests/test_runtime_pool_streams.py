"""R3-2: pool reuse across streams.

A block used on a side stream (a launch on a stream other than the one the memory was taken for)
must not be handed out again before that side stream's work is done. Fake streams and events make
this deterministic on the CPU: each record() returns a new event naming its stream, each wait()
is logged.
"""

import gc

from truestar.runtime import tensor as T
from truestar.runtime.alloc import CachingPool
from truestar.runtime.cpu import CpuMemory


class _Event:
    def __init__(self, stream, seq):
        self.stream, self.seq, self.synced = stream, seq, False

    def synchronize(self):
        self.synced = True


class _Stream:
    def __init__(self, name):
        self.name, self.handle, self.recorded, self.waits = name, 1, [], []

    def record(self, event=None):
        ev = _Event(self, len(self.recorded))
        self.recorded.append(ev)
        return ev

    def wait(self, event):
        self.waits.append(event)


class _Mem(CpuMemory):
    def __init__(self):
        super().__init__(align=256)
        self.compute = _Stream("compute")

    def default_stream(self):
        return self.compute


def _pool():
    mem = _Mem()
    return CachingPool(mem, release_threshold=1 << 30), mem.compute, _Stream("side")


def test_empty_takes_the_launch_stream():
    pool, compute, side = _pool()
    t = T.empty((64,), "float32", "cpu", allocator=pool, stream=side)
    del t
    gc.collect()
    assert side.recorded and not compute.recorded       # the free was recorded on the launch stream
    u = T.empty((64,), "float32", "cpu", allocator=pool)  # reuse on compute waits for side
    assert compute.waits == [side.recorded[-1]]
    del u


def test_record_stream_makes_reuse_wait_for_every_use():
    pool, compute, side = _pool()
    b = pool.buffer(1000)                    # taken for the compute stream
    addr = b.addr
    b.record_stream(side)                    # and read by a launch on the side stream
    b.release()
    assert len(side.recorded) == 1 and len(compute.recorded) == 1
    c = pool.buffer(1000)                    # same stream as the allocation, same block
    assert c.addr == addr
    assert compute.waits == [side.recorded[0]]    # it must still wait for the side stream
    c.release()
    d = pool.buffer(1000)                    # no side use this time: no wait
    assert d.addr == addr and compute.waits == [side.recorded[0]]
    d.release()


def test_same_stream_block_without_other_uses_is_preferred():
    pool, compute, side = _pool()
    a = pool.buffer(1000)
    a.record_stream(side)
    b = pool.buffer(1000)
    a_addr, b_addr = a.addr, b.addr
    a.release()
    b.release()
    c = pool.buffer(1000)
    assert c.addr == b_addr and not compute.waits     # the clean block, no wait
    c.release()


def test_trim_synchronizes_every_use_event():
    pool, compute, side = _pool()
    b = pool.buffer(1000)
    b.record_stream(side)
    b.release()
    pool.trim(0)
    assert compute.recorded[-1].synced and side.recorded[-1].synced


def test_record_stream_on_tensor_and_none_is_a_no_op():
    pool, compute, side = _pool()
    t = T.empty((8,), "float32", "cpu", allocator=pool)
    assert t.record_stream(None) is t and t.buffer.uses == []
    t.record_stream(side).record_stream(side)
    assert t.buffer.uses == [side]                       # recorded once
    del t
    gc.collect()
    assert len(side.recorded) == 1
