"""The deterministic loader: the same batches on every machine, OS, worker count and worker mode.

A batch is a pure function of (seed, epoch, rank, world, batch number) and the data: the order comes
from the keyed RNG (``order.epoch_order``), the rank's positions from a stride over it
(``order.shard``), and a transform's randomness from the per sample key (``order.sample_key``).
Workers only compute those batches; the loader hands them out in batch order whatever order they
finish in. The position (epoch, samples consumed) is saved with ``state_dict`` and a resumed loader
serves exactly the batches the uninterrupted one would have.
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import concurrent.futures.process as cfp
import weakref
from typing import Any, Callable, Dict, Iterator, Optional

import numpy as np

from .collate import collate as default_collate, to_torch
from .errors import DataError, raise_
from .order import epoch_order, sample_keys, shard, usable
from . import shm as _shm
from .sources import ArraySource, fingerprint_of

STATE_VERSION = 1
MODES = ("thread", "process")


class _Job:
    """What a worker needs to build a batch from its sample indices. Picklable when the source, the
    transform and the collate function are."""

    def __init__(self, source, transform, collate, seed):
        self.source, self.transform, self.collate, self.seed = source, transform, collate, int(seed)
        has_batch = callable(getattr(source, "get_batch", None))
        # whole batch reads: no transform, or one with a ``batch(samples, keys)`` form; no custom collate
        self.batched = collate is None and has_batch and (transform is None or callable(getattr(transform, "batch", None)))

    def __call__(self, epoch: int, number: int, indices: np.ndarray):
        try:
            if self.batched:
                batch = self.source.get_batch(indices)
                if self.transform is None:
                    return batch
                return self.transform.batch(batch, sample_keys(self.seed, epoch, indices))
            if self.transform is None:
                samples = [self.source[int(i)] for i in indices]
            else:
                keys = sample_keys(self.seed, epoch, indices).tolist()
                samples = [self.transform(self.source[int(i)], k) for i, k in zip(indices, keys)]
            fn = self.collate or default_collate
            return fn(samples) if self.collate else fn(samples, f"epoch {epoch} batch {number}")
        except DataError:
            raise
        except BaseException as e:  # noqa: BLE001 - any failure is reported with where it happened
            shown = ", ".join(str(int(i)) for i in indices[:8]) + (", ..." if len(indices) > 8 else "")
            raise DataError("TS1384", f"loading epoch {epoch} batch {number} (samples {shown}) raised "
                                      f"{type(e).__name__}: {e}") from None


_WORKER_JOB: Optional[_Job] = None


def _init_worker(job: _Job) -> None:
    global _WORKER_JOB
    _WORKER_JOB = job


def _run_in_worker(epoch: int, number: int, indices: np.ndarray):
    return _WORKER_JOB(epoch, number, indices)


def _run_in_worker_shm(epoch: int, number: int, indices: np.ndarray, slot: Optional[str], size: int, keep: int):
    if _WORKER_JOB.batched or _WORKER_JOB.collate is not None:     # no default collate to build in place
        return _shm.put(_WORKER_JOB(epoch, number, indices), slot, size, keep)
    with _shm.filling(slot, size, keep):     # the default collate builds the batch inside the slot
        batch = _WORKER_JOB(epoch, number, indices)
    return _shm.put(batch, slot, size, keep)


class Loader:
    """Batches of ``source`` for one data parallel rank.

    ``source``: a ``truestar.data`` source, any object with ``len`` and ``[i]``, or a numpy array /
    torch tensor (wrapped in ``ArraySource``). ``transform(sample, key)`` gets each sample with its
    int64 key (use it for random augmentation: ``rng.generate(..., key=key)``); a transform with a
    ``batch(samples, keys)`` method gets whole batches from sources with ``get_batch`` and must give
    the same bits as the per sample call. ``collate(samples)`` replaces the default stacking. ``workers`` threads or processes (``mode``) build batches ahead,
    at most ``prefetch`` per worker; the output order never depends on them. ``pin_memory`` puts the
    tensors in page locked memory when CUDA is available (``self.pinned`` says whether it did) and
    ``device`` moves them there without blocking. ``shared_memory`` (process workers only): workers
    write batches of numeric arrays into a ring of shared memory slots that the loader maps without a
    copy, instead of pickling them through a pipe; the batches are the same bits either way.

    One ``for batch in loader`` serves the rest of the current epoch, then moves to the next epoch.

    Args:
        source: the data, as above.
        batch_size: samples per batch, an int of at least 1.
        seed: keys the epoch order and every sample's transform key; default 0.
        shuffle: True (default) serves each epoch in its keyed order; False in index order.
        drop_last: False (default) serves every sample (the last batch of a rank may be short); True
            serves only as many samples as fill whole batches on every rank.
        rank: this data parallel rank, in [0, world); default 0.
        world: the number of data parallel ranks, at least 1; default 1.
        transform: ``transform(sample, key)``, as above; default None.
        collate: ``collate(samples)``, as above; default None (stack arrays, keep tuples and dicts).
        workers: worker threads or processes, at least 0; default 0 builds batches in the caller.
        mode: "thread" (default) or "process".
        prefetch: batches in flight per worker, at least 1; default 2.
        pin_memory: False (default); True pins the tensors when CUDA is available.
        device: where to move each batch, for example "cuda"; default None keeps it on the CPU.
        as_torch: True (default) gives torch tensors; False keeps numpy arrays.
        shared_memory: True (default; process workers only) passes batches through shared memory.
    Returns:
        The loader. Iterating it yields batches in the structure of a sample (a tensor, a tuple or a
        dict of tensors). ``len(loader)`` is the batches per epoch on this rank, ``epoch`` and
        ``position`` say where it is, ``state_dict()`` and ``load_state_dict(state)`` save and
        resume that position, ``batches(epoch)`` serves one epoch without moving it, and ``close()``
        (or ``with``) stops the workers.
    Raises:
        TS1380 (DataError): for a bad setting (``batch_size``, ``world``, ``rank``, ``mode``,
            ``workers`` or ``prefetch``).
        TS1381 (DataError): when the source is invalid, for example an array source read out of range.
        TS1384 (DataError): while iterating, when loading a batch raised or a worker process died;
            the message names the epoch, batch and samples.
        TS1385 (DataError): while iterating, when the default collate cannot stack the samples.
        TS1382 (DataError): from ``load_state_dict``, when the saved position has other settings.
        TS1383 (DataError): from ``load_state_dict``, when the dataset changed.
    Example:
        import numpy as np
        import torch
        from truestar.data import ArraySource, Loader

        x = np.arange(30, dtype=np.float32).reshape(10, 3)
        y = np.arange(10, dtype=np.int64)
        loader = Loader(ArraySource(x, y), 4, seed=7)
        assert len(loader) == 3
        epoch0 = list(loader)                       # batches of 4, 4 and 2
        assert [len(b[1]) for b in epoch0] == [4, 4, 2]
        assert isinstance(epoch0[0][0], torch.Tensor) and epoch0[0][0].shape == (4, 3)
        assert sorted(torch.cat([b[1] for b in epoch0]).tolist()) == list(range(10))
        assert loader.epoch == 1

        with Loader(ArraySource(x, y), 4, seed=7, workers=2) as threaded:
            same = list(threaded)                   # the same batches for any worker count
        assert all(torch.equal(a[1], b[1]) for a, b in zip(epoch0, same))

        first = Loader(ArraySource(x, y), 4, seed=7)
        it = iter(first)
        next(it)
        state = first.state_dict()                  # plain JSON: settings, dataset identity, position
        resumed = Loader(ArraySource(x, y), 4, seed=7)
        resumed.load_state_dict(state)
        rest = list(resumed)
        assert [b[1].tolist() for b in rest] == [b[1].tolist() for b in epoch0[1:]]
    """

    def __init__(self, source: Any, batch_size: int, *, seed: int = 0, shuffle: bool = True,
                 drop_last: bool = False, rank: int = 0, world: int = 1,
                 transform: Optional[Callable[[Any, int], Any]] = None,
                 collate: Optional[Callable[[list], Any]] = None, workers: int = 0, mode: str = "thread",
                 prefetch: int = 2, pin_memory: bool = False, device: Any = None, as_torch: bool = True,
                 shared_memory: bool = True):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise_("TS1380", f"batch_size must be an int of at least 1, got {batch_size!r}")
        if not isinstance(world, int) or world < 1:
            raise_("TS1380", f"world must be an int of at least 1, got {world!r}")
        if not isinstance(rank, int) or not 0 <= rank < world:
            raise_("TS1380", f"rank must be in [0, {world}), got {rank!r}")
        if mode not in MODES:
            raise_("TS1380", f"mode must be one of {MODES}, got {mode!r}")
        if not isinstance(workers, int) or workers < 0 or prefetch < 1:
            raise_("TS1380", f"workers must be an int of at least 0 and prefetch at least 1, got {workers!r}, "
                             f"{prefetch!r}")
        if not (hasattr(source, "__len__") and hasattr(source, "__getitem__")) or _is_array(source):
            source = ArraySource(source)
        self.source, self.batch_size, self.seed = source, batch_size, int(seed)
        self.shuffle, self.drop_last, self.rank, self.world = bool(shuffle), bool(drop_last), rank, world
        self.workers, self.mode, self.prefetch = workers, mode, int(prefetch)
        self.device, self.as_torch = device, as_torch
        self.pinned = False
        if pin_memory:
            import torch

            self.pinned = bool(torch.cuda.is_available())
        self._job = _Job(source, transform, collate, self.seed)
        self._pool: Optional[cf.Executor] = None
        self.shared_memory = bool(shared_memory) and mode == "process"
        self._ring: Optional[_shm.Ring] = None
        self._ring_closer = None
        self.epoch = 0
        self.position = 0           # positions of this epoch's order consumed across all ranks
        self._order_cache = (None, None)

    # ------------------------------------------------------------------ sizes and order
    def __len__(self) -> int:
        """Batches per epoch on this rank."""
        return self._rank_batches(0)

    @property
    def epoch_size(self) -> int:
        """Samples served per epoch across all ranks."""
        return usable(len(self.source), self.world, self.batch_size, self.drop_last)

    def _rank_batches(self, start: int) -> int:
        k = len(range(self.rank, max(self.epoch_size - start, 0), self.world))
        return -(-k // self.batch_size)

    def order(self, epoch: Optional[int] = None) -> np.ndarray:
        """The global sample order of ``epoch`` (default: the current one).

        Args:
            epoch: epoch number (int, default None, the current epoch).
        Returns:
            An int64 numpy array with the dataset indices in the order they are served.
        """
        e = self.epoch if epoch is None else int(epoch)
        if self._order_cache[0] != e:
            self._order_cache = (e, epoch_order(len(self.source), self.seed, e, self.shuffle))
        return self._order_cache[1]

    def set_epoch(self, epoch: int) -> None:
        """Start epoch ``epoch`` from its beginning.

        Args:
            epoch: epoch number (int); the position within it is reset to 0.
        """
        self.epoch, self.position = int(epoch), 0

    # ------------------------------------------------------------------ iteration
    def _executor(self) -> Optional[cf.Executor]:
        if self.workers == 0:
            return None
        if self._pool is None:
            if self.mode == "thread":
                self._pool = cf.ThreadPoolExecutor(self.workers, thread_name_prefix="truestar-data")
            else:
                if self.shared_memory:
                    # created before the workers (see Ring)
                    self._ring = _shm.Ring(keep=self.workers * self.prefetch + 4)
                    self._ring_closer = weakref.finalize(self, self._ring.close)
                self._pool = cf.ProcessPoolExecutor(self.workers, initializer=_init_worker, initargs=(self._job,))
        return self._pool

    def _finish(self, batch):
        return to_torch(batch, self.pinned, self.device) if self.as_torch else batch

    def __iter__(self) -> Iterator[Any]:
        epoch, start = self.epoch, self.position
        mine = shard(self.order(epoch), self.rank, self.world, start, self.epoch_size)
        B, step = self.batch_size, self.batch_size * self.world
        jobs = [(epoch, k, mine[k * B:(k + 1) * B]) for k in range(-(-len(mine) // B))]
        pool = self._executor()
        if pool is None:
            results = (self._job(*j) for j in jobs)
        else:
            results = self._ordered(pool, jobs)
        for k, batch in enumerate(results):
            self.position = min(start + (k + 1) * step, self.epoch_size)
            yield self._finish(batch)
        if self.epoch == epoch:
            self.epoch, self.position = epoch + 1, 0

    def _ordered(self, pool: cf.Executor, jobs):
        """Results of ``jobs`` in job order with a bounded number in flight. A dead worker process
        breaks the pool; whether ``submit`` or ``result`` sees it first is a race, so both say TS1384."""
        try:
            yield from self._ordered_any(pool, jobs)
        except cfp.BrokenProcessPool as e:
            raise self._broken(e) from None

    def _ordered_any(self, pool: cf.Executor, jobs):
        if self._ring is not None:
            yield from self._ordered_shm(pool, jobs, self._ring)
            return
        fn = self._job if self.mode == "thread" else _run_in_worker
        window = self.workers * self.prefetch
        pending: collections.deque = collections.deque()
        it = iter(jobs)
        try:
            for j in it:
                pending.append(pool.submit(fn, *j))
                if len(pending) >= window:
                    break
            while pending:
                fut = pending.popleft()
                nxt = next(it, None)
                if nxt is not None:
                    pending.append(pool.submit(fn, *nxt))
                yield self._result(fut)
        finally:
            for f in pending:
                f.cancel()

    def _ordered_shm(self, pool: cf.Executor, jobs, ring: "_shm.Ring"):
        """``_ordered`` for process workers writing into shared memory slots. A slot belongs to its
        job until the job is done, then to the batch mapped from it, then back to the ring."""
        window, keep = self.workers * self.prefetch, self.workers * self.prefetch + 4
        pending: collections.deque = collections.deque()

        def submit(j):
            s = ring.acquire()
            try:
                fut = pool.submit(_run_in_worker_shm, *j, s.name if s else None, s.size if s else 0, keep)
            except BaseException:
                ring.release(s)
                raise
            pending.append((fut, s))

        it = iter(jobs)
        try:
            for j in it:
                submit(j)
                if len(pending) >= window:
                    break
            while pending:
                fut, s = pending.popleft()
                nxt = next(it, None)
                if nxt is not None:
                    submit(nxt)
                try:
                    out = self._result(fut)
                except BaseException:
                    ring.release(s)
                    raise
                if out[0] == "shm":
                    yield ring.view(s, out[1])
                else:
                    ring.release(s)
                    ring.grow(out[2])
                    yield out[1]
        finally:
            # a running job may still write its slot: the slot is freed only once the job is done
            for f, s in pending:
                f.cancel()
                f.add_done_callback(lambda _f, s=s: ring.release(s))

    def _result(self, fut):
        try:
            return fut.result()
        except cfp.BrokenProcessPool as e:
            raise self._broken(e) from None

    def _broken(self, e: BaseException) -> DataError:
        self.close()
        return DataError("TS1384", f"a worker process died while loading ({e}); the workers were stopped "
                                   "and the next iteration starts new ones")

    def batches(self, epoch: int) -> Iterator[Any]:
        """Every batch of epoch ``epoch`` on this rank, without touching the saved position.

        Args:
            epoch: epoch number (int).
        Returns:
            An iterator over the batches of that epoch on this rank; the loader's epoch and position are restored
            afterwards.
        """
        saved = (self.epoch, self.position)
        self.epoch, self.position = int(epoch), 0
        try:
            yield from self.__iter__()
        finally:
            self.epoch, self.position = saved

    def close(self) -> None:
        """Stop the workers and release the shared memory ring.

        Batches already returned stay readable. A later iteration starts new workers; calling it again does nothing.
        """
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._ring_closer is not None:
            self._ring_closer()     # unlinks every slot; arrays still held stay readable
            self._ring, self._ring_closer = None, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        # Never wait here. Garbage collection runs this finalizer on whatever thread allocates at that
        # moment, including inside threading's own bookkeeping: a new thread's bootstrap collects while
        # it holds threading's _shutdown_locks_lock, and joining a worker (close(), shutdown(wait=True))
        # needs that same lock, so the process hung for good (2026-12-08, tests/test_dataio.py on box L,
        # CPython 3.12). So the finalizer only lets the workers go: a thread pool is told to stop and to
        # drop its queued batches without joining (it takes only the pool's own lock, which no thread
        # holds unless it is inside this loader's own iteration, which keeps the loader alive); a
        # process pool is only let go, and its manager thread stops the processes once the pool is
        # collected (its shutdown lock is shared with that manager thread, which may be the thread
        # running this collection). The ring is released by its own weakref.finalize. close() and the
        # context manager still wait for every worker.
        pool, self._pool = getattr(self, "_pool", None), None
        if isinstance(pool, cf.ThreadPoolExecutor):
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:  # noqa: BLE001 (a finalizer must not raise)
                pass

    # ------------------------------------------------------------------ position
    def state_dict(self) -> Dict[str, Any]:
        """The position as plain JSON: settings, dataset identity, epoch and samples consumed."""
        return {"version": STATE_VERSION, "seed": self.seed, "batch_size": self.batch_size,
                "shuffle": self.shuffle, "drop_last": self.drop_last, "rank": self.rank, "world": self.world,
                "length": len(self.source), "fingerprint": fingerprint_of(self.source),
                "epoch": self.epoch, "position": self.position}

    def load_state_dict(self, state: Dict[str, Any], elastic: bool = False) -> None:
        """Continue from ``state``. The settings must match, so the resume serves exactly the batches the
        uninterrupted loader would have. ``elastic=True`` allows another ``world``/``rank`` (and so
        another per rank batching): the remaining samples of the epoch are then re sharded, still with
        no overlap and no drop, but the batches differ from the uninterrupted run.

        Args:
            state: a dict from ``state_dict``.
            elastic: allow another ``world`` or ``rank`` (default False).
        Raises:
            TS1382: when ``state`` is not a loader state or its settings differ from this loader's (an elastic resume
                with ``drop_last=True`` and another world size too).
            TS1383: when the dataset length or fingerprint changed.
        """
        if not isinstance(state, dict) or state.get("version") != STATE_VERSION:
            raise_("TS1382", f"not a loader state of version {STATE_VERSION}: {state!r:.120}")
        keys = ["seed", "batch_size", "shuffle", "drop_last"] + ([] if elastic else ["rank", "world"])
        mine = self.state_dict()
        bad = [f"{k} {state.get(k)!r} (saved) vs {mine[k]!r} (here)" for k in keys if state.get(k) != mine[k]]
        if bad:
            raise_("TS1382", "the saved loader position has other settings: " + "; ".join(bad))
        if state["length"] != mine["length"] or state["fingerprint"] != mine["fingerprint"]:
            raise_("TS1383", f"the dataset changed: saved length {state['length']} fingerprint "
                             f"{state['fingerprint'] or '-'}, here {mine['length']} {mine['fingerprint'] or '-'}")
        if elastic and state["world"] != self.world and self.drop_last:
            raise_("TS1382", "an elastic resume with drop_last=True and another world size would drop other "
                             "samples than the original run; resume with drop_last=False")
        self.epoch, self.position = int(state["epoch"]), int(state["position"])


def _is_array(x: Any) -> bool:
    if isinstance(x, np.ndarray):
        return True
    try:
        import torch

        return isinstance(x, torch.Tensor)
    except ImportError:  # pragma: no cover
        return False


__all__ = ["Loader", "STATE_VERSION"]
