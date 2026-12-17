"""Shared memory batch transfer for process workers.

The main process owns a ring of shared memory slots. With each job it hands a worker the name of a
free slot; the worker writes the batch's numeric arrays into that slot and sends back only a small
description (structure, dtypes, shapes, offsets). The main process maps the arrays straight out of
the slot without a copy. A slot goes back to the ring when the last array, view or tensor of its
batch is gone, so a batch the caller keeps is never overwritten.

Batches that are not trees of tuples, dicts and numeric arrays, or that do not fit the slot, travel
the old way (pickled through the pipe); the first such result sizes the slots for the rest.

Cleanup: only the main process creates and unlinks segments, so a worker that dies leaks nothing.
``Ring.close`` (called by ``Loader.close``, by the loader's finalizer and at interpreter exit)
unlinks every segment and unmaps the ones no batch uses; a slot whose arrays the caller still holds
stays mapped (and readable) until they are dropped. If the main process itself is killed, Windows frees the segments with the
last handle and Python's resource tracker unlinks them on Linux.
"""

from __future__ import annotations

import collections
import contextlib
import os
import sys
import threading
import weakref
from multiprocessing import shared_memory
from typing import Any, Optional, Tuple

import numpy as np

from .collate import set_allocator

ALIGN = 64
_KINDS = "biufc"
_POSIX = os.name != "nt"


class _Lease(np.ndarray):
    """The view every array of a mapped batch hangs from; its finalizer frees the slot. A subclass,
    so numpy keeps it in the base chain of every view instead of collapsing past it."""


class _NotShareable(Exception):
    pass


def plan(batch: Any) -> Tuple[Any, int, list]:
    """(spec, bytes needed, [(offset, array)]) of a batch made of tuples, dicts and numeric arrays;
    raises _NotShareable for anything else."""
    leaves: list = []
    total = 0

    def walk(b):
        nonlocal total
        if isinstance(b, tuple):
            return ("t", [walk(x) for x in b])
        if isinstance(b, dict):
            return ("d", list(b), [walk(v) for v in b.values()])
        if type(b) is np.ndarray and b.dtype.kind in _KINDS:
            off = total
            total += -(-b.nbytes // ALIGN) * ALIGN
            leaves.append((off, b))
            return ("a", off, b.dtype.str, b.shape)
        raise _NotShareable

    spec = walk(batch)
    return spec, total, leaves


def _drop_fd(shm: shared_memory.SharedMemory) -> None:
    # the mapping stays valid without the descriptor; closing it keeps a long run under the fd limit
    if _POSIX and getattr(shm, "_fd", -1) >= 0:
        os.close(shm._fd)
        shm._fd = -1


# ----------------------------------------------------------------------------- worker side
_ATTACHED: "collections.OrderedDict[str, shared_memory.SharedMemory]" = collections.OrderedDict()


def _attach(name: str, keep: int) -> shared_memory.SharedMemory:
    shm = _ATTACHED.pop(name, None)
    if shm is None:
        if sys.version_info >= (3, 13):
            shm = shared_memory.SharedMemory(name, track=False)
        else:
            shm = shared_memory.SharedMemory(name)
            if _POSIX:  # attaching registered it; the main process owns the segment, not this worker
                from multiprocessing import resource_tracker

                resource_tracker.unregister(shm._name, "shared_memory")
        _drop_fd(shm)
    _ATTACHED[name] = shm
    while len(_ATTACHED) > keep:
        _, old = _ATTACHED.popitem(last=False)
        try:
            old.close()
        except BufferError:
            pass
    return shm


@contextlib.contextmanager
def filling(name: Optional[str], size: int, keep: int):
    """In a worker, around building one batch: the default collate allocates its arrays straight in
    slot ``name``, at the offsets ``plan`` gives them, so ``put`` finds them in place and copies
    nothing. Arrays that do not fit are allocated as usual."""
    if name is None or size <= 0:
        yield
        return
    buf = np.ndarray((size,), np.uint8, buffer=_attach(name, keep).buf)
    used = [0]

    def alloc(shape: tuple, dtype: np.dtype) -> Optional[np.ndarray]:
        n = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        off, end = used[0], used[0] + -(-n // ALIGN) * ALIGN
        if end > size:
            return None
        used[0] = end
        return buf[off:off + n].view(dtype).reshape(shape)

    set_allocator(alloc)
    try:
        yield
    finally:
        set_allocator(None)


def _addr(a: np.ndarray) -> int:
    return a.__array_interface__["data"][0]


def put(batch: Any, name: Optional[str], size: int, keep: int):
    """In a worker: write ``batch`` into slot ``name`` and return ("shm", spec), or return
    ("obj", batch, bytes needed or None) when it is not shareable or does not fit. Arrays already at
    their place in the slot (built there under ``filling``) are not copied."""
    try:
        spec, total, leaves = plan(batch)
    except _NotShareable:
        return ("obj", batch, None)
    if name is None or total > size:
        return ("obj", batch, total)
    shm = _attach(name, keep)
    buf = np.ndarray((size,), np.uint8, buffer=shm.buf)
    lo = _addr(buf)
    todo = []
    for off, a in leaves:
        p = _addr(a)
        if a.nbytes and lo <= p < lo + size:
            if p == lo + off and a.flags.c_contiguous:
                continue                      # built in place
            a = a.copy()                      # in the slot at another offset: a later copy could overwrite it
        todo.append((off, a))
    for off, a in todo:
        np.copyto(buf[off:off + a.nbytes].view(a.dtype).reshape(a.shape), a, casting="no")
    del buf
    return ("shm", spec)


# ----------------------------------------------------------------------------- main side
class _Slot:
    __slots__ = ("shm", "name", "size", "base", "leased", "locked", "_unlock")

    def __init__(self, size: int):
        self.shm = shared_memory.SharedMemory(create=True, size=size)
        _drop_fd(self.shm)
        self.name, self.size = self.shm.name, size
        self.base = np.ndarray((size,), np.uint8, buffer=self.shm.buf)
        self.leased = False
        self.locked = False         # page locked for direct device copies (Ring.lock_pages)
        self._unlock = None

    def destroy(self) -> None:
        """Unlink the name; unmap only when no batch maps the slot. numpy does not hold a buffer export
        on the mapping, so unmapping under live arrays would leave them dangling: a leased slot is
        unmapped by its lease's finalizer instead. A page locked slot is unlocked before it is unmapped."""
        try:
            self.shm.unlink()
        except (FileNotFoundError, OSError):
            pass
        if not self.leased:
            if self._unlock is not None:
                unlock, self._unlock, self.locked = self._unlock, None, False
                try:
                    unlock(_addr(self.base))
                except Exception:  # noqa: BLE001 (unmapping goes ahead; the driver drops the lock with it)
                    pass
            self.base = None
            try:
                self.shm.close()
            except BufferError:
                pass


def _build(sp: Any, lease: _Lease) -> Any:
    # a plain function, not a closure: a recursive closure is a reference cycle that would keep the
    # lease (and so the slot) alive until the next garbage collection
    if sp[0] == "t":
        return tuple(_build(x, lease) for x in sp[1])
    if sp[0] == "d":
        return {k: _build(v, lease) for k, v in zip(sp[1], sp[2])}
    _, off, dt, shape = sp
    dt = np.dtype(dt)
    n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
    return np.asarray(lease[off:off + n]).view(dt).reshape(shape)


class Ring:
    """The main process's slots: free ones, leased ones, the current slot size."""

    def __init__(self, keep: int):
        if _POSIX:  # start the resource tracker before the workers, so they share it with this process
            from multiprocessing import resource_tracker

            resource_tracker.ensure_running()
        self.keep = keep            # free slots kept for reuse; more are unlinked
        self.size = 0               # bytes per slot, 0 until the first batch has been seen
        self.free: list = []
        self.slots: dict = {}       # name -> slot, every segment not yet destroyed
        self.lock = threading.RLock()   # a finalizer may release a slot from inside a locked section
        self.closed = False
        self.created = 0
        self.pager: Optional[Tuple[Any, Any]] = None    # (lock(addr, size) -> bool, unlock(addr))

    def lock_pages(self, lock: Any, unlock: Any) -> None:
        """Page lock every slot from now on, once when it is created, so a device copy reads the slot
        directly. ``lock(address, size)`` returns whether it worked (a slot it refuses stays ordinary
        memory); ``unlock(address)`` runs before the slot is unmapped.

        Args:
            lock: the lock function.
            unlock: the unlock function.
        """
        with self.lock:
            self.pager = (lock, unlock)

    def grow(self, need: Optional[int]) -> None:
        """Raise the slot size to fit ``need`` bytes, in 64 KiB steps.

        Args:
            need: the bytes, or None.
        """
        if need:
            with self.lock:
                self.size = max(self.size, -(-need // 65536) * 65536)

    def acquire(self) -> Optional[_Slot]:
        """A free shared memory slot of the current size, or a new one.

        Returns:
            The slot, or None when the ring is closed, has no size yet, or shared memory is unavailable.
        """
        with self.lock:
            if self.closed or self.size == 0:
                return None
            while self.free:
                s = self.free.pop()
                if s.size >= self.size:
                    return s
                self._destroy(s)
            size = self.size
            pager = self.pager
        try:
            s = _Slot(size)
        except OSError:  # no shared memory available (full /dev/shm, ...): pickle instead
            return None
        if pager is not None:
            try:
                if pager[0](_addr(s.base), size):
                    s.locked, s._unlock = True, pager[1]
            except Exception:  # noqa: BLE001 (an unlocked slot is still a correct slot, only copied once more)
                pass
        with self.lock:
            if self.closed:
                s.destroy()
                return None
            self.slots[s.name] = s
            self.created += 1
        return s

    def release(self, s: Optional[_Slot]) -> None:
        """Return a slot; it is destroyed when the ring is closed, the slot is too small or enough are kept.

        Args:
            s: the slot, or None.
        """
        if s is None:
            return
        with self.lock:
            s.leased = False
            if self.closed or s.size < self.size or len(self.free) >= self.keep:
                self._destroy(s)
            else:
                self.free.append(s)

    def _destroy(self, s: _Slot) -> None:
        self.slots.pop(s.name, None)
        s.destroy()

    def view(self, s: _Slot, spec: Any) -> Any:
        """The batch described by ``spec`` as arrays mapped from slot ``s``; ``s`` returns to the ring
        when they are all gone."""
        s.leased = True
        lease = s.base.view(_Lease)
        f = weakref.finalize(lease, self.release, s)
        f.atexit = False
        return _build(spec, lease)

    def names(self) -> list:
        """The names of every live slot."""
        with self.lock:
            return list(self.slots)

    def close(self) -> None:
        """Close the ring and destroy every slot."""
        with self.lock:
            self.closed = True
            slots, self.slots, self.free = list(self.slots.values()), {}, []
        for s in slots:
            s.destroy()


__all__ = ["Ring", "put", "plan", "ALIGN"]
