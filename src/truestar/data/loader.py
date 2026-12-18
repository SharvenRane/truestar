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
import math
import weakref
from typing import Any, Callable, Dict, Iterator, Optional

import numpy as np

from .collate import collate as default_collate, in_slot, to_torch, usual_memory
from .errors import DataError, raise_
from .order import epoch_order, sample_keys, shard, usable
from . import shm as _shm
from .workers import WorkerPool
from .sources import ArraySource, fingerprint_of

STATE_VERSION = 1
MODES = ("thread", "process")
# integer fields ``device_scale`` converts: every value is exact in float32 and value x scale is exact
# in float64, so the float32 product has one rounding wherever it runs
SCALE_DTYPES = ("uint8", "int8", "int16")


def _scale_spec(device_scale: Any) -> Optional[Dict[Any, np.float32]]:
    """``device_scale`` checked: {field: float32 scale}; field None means the batch is one array."""
    if device_scale is None:
        return None
    if not isinstance(device_scale, dict) or not device_scale:
        raise_("TS1380", f"device_scale must be a non empty dict of field to scale, got {device_scale!r:.120}")
    out: Dict[Any, np.float32] = {}
    for k, s in device_scale.items():
        if isinstance(k, bool) or not (k is None or isinstance(k, (int, str))):
            raise_("TS1380", f"device_scale field {k!r} must be a tuple position (int), a dict key (str) or "
                             "None for a batch that is one array")
        try:
            f = float(s)
        except (TypeError, ValueError):
            raise_("TS1380", f"device_scale[{k!r}] must be a number, got {s!r:.60}")
        s32 = np.float32(f) if math.isfinite(f) and abs(f) <= float(np.finfo(np.float32).max) else None
        if s32 is None:
            raise_("TS1380", f"device_scale[{k!r}] = {s!r} is not a finite float32")
        out[k] = s32
    if None in out and len(out) > 1:
        raise_("TS1380", "device_scale field None (the whole batch) cannot be combined with other fields")
    return out


def _permute_spec(device_permute: Any) -> Optional[Dict[Any, tuple]]:
    """``device_permute`` checked: {field: axes}, axes a permutation of 0..n-1 of the batched array."""
    if device_permute is None:
        return None
    if not isinstance(device_permute, dict) or not device_permute:
        raise_("TS1380", f"device_permute must be a non empty dict of field to axes, got {device_permute!r:.120}")
    out: Dict[Any, tuple] = {}
    for k, p in device_permute.items():
        if isinstance(k, bool) or not (k is None or isinstance(k, (int, str))):
            raise_("TS1380", f"device_permute field {k!r} must be a tuple position (int), a dict key (str) or "
                             "None for a batch that is one array")
        try:
            axes = tuple(p)
        except TypeError:
            axes = None
        if axes is None or any(isinstance(a, bool) or not isinstance(a, (int, np.integer)) for a in axes) \
                or sorted(int(a) for a in axes) != list(range(len(axes))) or len(axes) < 2:
            raise_("TS1380", f"device_permute[{k!r}] must be a permutation of 0..n-1 (n >= 2) of the batched "
                             f"array's axes, got {p!r:.60}")
        out[k] = tuple(int(a) for a in axes)
    if None in out and len(out) > 1:
        raise_("TS1380", "device_permute field None (the whole batch) cannot be combined with other fields")
    return out


def _check_axes(ndim: int, axes: tuple, k: Any) -> None:
    if ndim != len(axes):
        raise_("TS1385", f"device_permute[{k!r}] has {len(axes)} axes but the batched field has {ndim} dimensions")


def _scaled_numpy(a: np.ndarray, s: np.float32, where: str) -> np.ndarray:
    if not isinstance(a, np.ndarray) or a.dtype.name not in SCALE_DTYPES:
        raise_("TS1385", f"device_scale field {where} must be an array of one of {SCALE_DTYPES}, got "
                         f"{getattr(a, 'dtype', type(a).__name__)}")
    return np.multiply(a, s, dtype=np.float32)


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
                if self.transform is None:
                    return self.source.get_batch(indices)       # gathered into the slot when filling
                if in_slot():
                    with usual_memory():                       # the read before the transform
                        batch = self.source.get_batch(indices)
                else:
                    batch = self.source.get_batch(indices)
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
    if _WORKER_JOB.collate is not None:     # a custom collate: nothing builds in place
        return _shm.put(_WORKER_JOB(epoch, number, indices), slot, size, keep)
    # the default collate, a whole batch read or a batch transform allocates the batch's arrays
    # inside the slot (collate._empty); put() then finds them in place and copies nothing
    with _shm.filling(slot, size, keep):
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
    copy, instead of pickling them through a pipe; the batches are the same bits either way. With
    ``pin_memory`` and ``device`` as well, the slots are page locked once when they are made and each
    batch is copied to the device straight from its slot; the slot goes back to the ring only after
    that copy has finished. ``device_scale={field: s}`` ships an integer field (uint8, int8, int16) as it is
    and turns it into float32 ``field * float32(s)`` where the batch lands (on ``device``, else on the
    CPU): the same bits as ``np.multiply(field, np.float32(s), dtype=np.float32)`` in the worker, with
    a quarter of the bytes on the way for uint8 images. ``device_permute={field: axes}`` reorders a
    field's batched axes where the batch lands, as one contiguous copy (``(0, 3, 1, 2)`` turns the
    workers' [N, H, W, C] images into [N, C, H, W], so the workers skip the transpose); with a
    ``device_scale`` on the same field both run as one pass, with the same bits as the scale and then
    the transpose. Process workers start the next epoch's first batches while the current epoch drains.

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
        device_scale: None (default), or {field: scale} with field a tuple position (int), a dict key
            (str), or None when a batch is one array; each such field (uint8, int8 or int16)
            becomes float32 ``field * float32(scale)`` after the move to ``device``.
        device_permute: None (default), or {field: axes} with field as for ``device_scale`` and axes a
            permutation of the batched field's axes; the field becomes the contiguous permuted array
            after the move to ``device``.
    Returns:
        The loader. Iterating it yields batches in the structure of a sample (a tensor, a tuple or a
        dict of tensors). ``len(loader)`` is the batches per epoch on this rank, ``epoch`` and
        ``position`` say where it is, ``state_dict()`` and ``load_state_dict(state)`` save and
        resume that position, ``batches(epoch)`` serves one epoch without moving it, and ``close()``
        (or ``with``) stops the workers.
    Raises:
        TS1380 (DataError): for a bad setting (``batch_size``, ``world``, ``rank``, ``mode``,
            ``workers``, ``prefetch``, ``device_scale`` or ``device_permute``).
        TS1381 (DataError): when the source is invalid, for example an array source read out of range.
        TS1384 (DataError): while iterating, when loading a batch raised or a worker process died;
            the message names the epoch, batch and samples.
        TS1385 (DataError): while iterating, when the default collate cannot stack the samples, or a
            ``device_scale`` field is missing or not a uint8, int8 or int16 array, or a
            ``device_permute`` field is missing or has another number of dimensions.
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
                 shared_memory: bool = True, device_scale: Optional[Dict[Any, float]] = None,
                 device_permute: Optional[Dict[Any, tuple]] = None):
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
        self.scale = _scale_spec(device_scale)
        if self.scale is not None and device is not None and not as_torch:
            raise_("TS1380", "device_scale with a device needs as_torch=True (numpy arrays stay on the CPU)")
        self.permute = _permute_spec(device_permute)
        if self.permute is not None and device is not None and not as_torch:
            raise_("TS1380", "device_permute with a device needs as_torch=True (numpy arrays stay on the CPU)")
        fields = set(self.scale or ()) | set(self.permute or ())
        if None in fields and len(fields) > 1:
            raise_("TS1380", "device_scale and device_permute must both name the whole batch (field None) or "
                             "both name fields")
        self._convert = sorted(fields, key=repr) if fields else None     # the fields converted where the batch lands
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
        # batches copied to the device straight from a page locked slot: (event, CPU batch) until the
        # copy is done, so the slot is not written again before the device has read it
        self._inflight: collections.deque = collections.deque()
        self._scale_dev: Dict[Any, Any] = {}       # (device, field) -> float32 scale tensor on the device
        # process workers: jobs of the next epoch already submitted, (key, [(future, slot), ...])
        self._carry: Optional[tuple] = None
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
                    pager = _page_locker() if self.pinned and self.device is not None and self.as_torch else None
                    if pager is not None:
                        self._ring.lock_pages(*pager)
                self._pool = WorkerPool(self.workers, _init_worker, (self._job,))
        return self._pool

    def _finish(self, batch, locked: bool = False):
        if not self.as_torch:
            return self._convert_host(batch) if self._convert is not None else batch
        if self.device is None:
            if self._convert is not None:
                batch = self._convert_host(batch)
            return to_torch(batch, self.pinned, None)
        if locked:
            out = self._move_from_slot(batch)
        else:
            out = to_torch(batch, self.pinned, self.device)
        return self._convert_on_device(out) if self._convert is not None else out

    def _fields(self, batch, fn):
        """``batch`` with ``fn(value, field)`` applied to every ``device_scale`` / ``device_permute`` field."""
        if None in self._convert:
            return fn(batch, None)
        if isinstance(batch, tuple):
            out = list(batch)
        elif isinstance(batch, dict):
            out = dict(batch)
        else:
            raise_("TS1385", f"device_scale / device_permute name fields {self._convert} but a batch is a "
                             f"{type(batch).__name__}, not a tuple or dict")
        for k in self._convert:
            try:
                v = out[k]
            except (IndexError, KeyError, TypeError):
                raise_("TS1385", f"device_scale / device_permute field {k!r} is not in the batch")
            out[k] = fn(v, k)
        return tuple(out) if isinstance(batch, tuple) else out

    def _convert_host(self, batch):
        def one(v, k):
            if self.scale is not None and k in self.scale:
                v = _scaled_numpy(v, self.scale[k], repr(k))
            if self.permute is not None and k in self.permute:
                v = np.asarray(v)
                _check_axes(v.ndim, self.permute[k], k)
                v = np.ascontiguousarray(v.transpose(self.permute[k]))
            return v
        return self._fields(batch, one)

    def _convert_on_device(self, batch):
        import torch

        def one(t, k):
            axes = self.permute.get(k) if self.permute is not None else None
            if axes is not None:
                if not isinstance(t, torch.Tensor):
                    raise_("TS1385", f"device_permute field {k!r} must be an array, got {type(t).__name__}")
                _check_axes(t.dim(), axes, k)
            if self.scale is None or k not in self.scale:
                return t.permute(axes).contiguous()          # a pure copy: the same values in the new order
            if not isinstance(t, torch.Tensor) or str(t.dtype).replace("torch.", "") not in SCALE_DTYPES:
                raise_("TS1385", f"device_scale field {k!r} must be an array of one of {SCALE_DTYPES}, got "
                                 f"{getattr(t, 'dtype', type(t).__name__)}")
            key = (t.device, k)
            s = self._scale_dev.get(key)
            if s is None:
                s = self._scale_dev[key] = torch.tensor(float(self.scale[k]), dtype=torch.float32, device=t.device)
            # uint8 x float32 tensor -> float32: each value converted exactly, one float32 product
            # rounded to nearest; the same bits as numpy's float32 multiply (tests/test_dataio_device.py)
            if axes is None:
                return torch.mul(t, s)
            # with a permutation: one elementwise pass that reads the permuted view and writes the
            # contiguous float32 result (the same product per element, only the order of the output changes)
            v = t.permute(axes)
            out = torch.empty(v.shape, dtype=torch.float32, device=t.device)
            return torch.mul(v, s, out=out)
        return self._fields(batch, one)

    def _move_from_slot(self, batch):
        """Copy a batch mapped from a page locked slot to the device with no host copy. The CPU views
        (and so the slot) stay referenced until an event recorded after the copies says they are done."""
        import torch

        cpu = to_torch(batch, False, None)
        dev = torch.device(self.device)
        out = _tree_map(cpu, lambda t: t.to(dev, non_blocking=True))
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(dev))
        self._inflight.append((ev, cpu))
        cap = self.workers * self.prefetch + 2
        while self._inflight and (len(self._inflight) > cap or self._inflight[0][0].query()):
            e, _cpu = self._inflight.popleft()
            e.synchronize()
        return out

    def _settle(self) -> None:
        """Wait for every copy still reading a slot, then let the slots go."""
        while self._inflight:
            e, _cpu = self._inflight.popleft()
            try:
                e.synchronize()
            except Exception:  # noqa: BLE001 (a finalizer path must not raise)
                pass

    def _jobs(self, epoch: int, start: int) -> list:
        mine = shard(self.order(epoch), self.rank, self.world, start, self.epoch_size)
        B = self.batch_size
        return [(epoch, k, mine[k * B:(k + 1) * B]) for k in range(-(-len(mine) // B))]

    def _key(self, epoch: int, start: int) -> tuple:
        """Everything the jobs of an iteration depend on besides the data itself."""
        return (epoch, start, self.rank, self.world, self.batch_size, self.seed, self.shuffle, self.drop_last,
                len(self.source))

    def __iter__(self) -> Iterator[Any]:
        epoch, start = self.epoch, self.position
        jobs = self._jobs(epoch, start)
        step = self.batch_size * self.world
        pool = self._executor()
        if pool is None:
            results = ((self._job(*j), False) for j in jobs)
        else:
            results = self._ordered(pool, jobs, epoch, start)
        for k, (batch, locked) in enumerate(results):
            self.position = min(start + (k + 1) * step, self.epoch_size)
            yield self._finish(batch, locked)
        if self.epoch == epoch:
            self.epoch, self.position = epoch + 1, 0

    def _ordered(self, pool: cf.Executor, jobs, epoch: int, start: int):
        """(batch, slot is page locked) for ``jobs`` in job order with a bounded number in flight. A dead
        worker process breaks the pool; whether ``submit`` or ``result`` sees it first is a race, so both
        say TS1384."""
        try:
            yield from self._ordered_any(pool, jobs, epoch, start)
        except cfp.BrokenProcessPool as e:
            raise self._broken(e) from None

    def _ordered_any(self, pool: cf.Executor, jobs, epoch: int, start: int):
        """With shared memory a slot belongs to its job until the job is done, then to the batch mapped
        from it, then back to the ring. Process workers go on with the first jobs of the next epoch
        (from position 0) once this epoch's jobs are all submitted; when the iteration ends normally
        those jobs are kept, and the next iteration uses them if it asks for exactly those jobs (same
        epoch, position and settings), else drops them. A batch is a pure function of its job and the
        data, and process workers hold their own copy of the source, so this changes no bits."""
        ring = self._ring
        window = self.workers * self.prefetch
        keep = window + 4
        fn = _run_in_worker_shm if ring is not None else self._job if self.mode == "thread" else _run_in_worker
        ahead = self.mode == "process"
        pending: collections.deque = collections.deque()    # (future, slot) in job order
        carry, self._carry = self._carry, None
        if carry is not None:
            if carry[0] == self._key(epoch, start) and carry[2] is ring:
                pending.extend(carry[1])
            else:
                _drop(carry[1], carry[2])
        it = iter(jobs[len(pending):])
        nxt: list = []          # [key, iterator] of the next epoch's jobs, made when this epoch's run out

        def submit(j):
            if ring is None:
                pending.append((pool.submit(fn, *j), None))
                return
            s = ring.acquire()
            try:
                fut = pool.submit(fn, *j, s.name if s else None, s.size if s else 0, keep)
            except BaseException:
                ring.release(s)
                raise
            pending.append((fut, s))

        def refill() -> bool:
            j = next(it, None)
            if j is None and ahead:
                if not nxt:
                    nxt.extend([self._key(epoch + 1, 0), iter(self._jobs(epoch + 1, 0))])
                j = next(nxt[1], None)
            if j is None:
                return False
            submit(j)
            return True

        try:
            while len(pending) < window and refill():
                pass
            for _ in range(len(jobs)):
                fut, s = pending.popleft()
                refill()
                try:
                    out = self._result(fut)
                except BaseException:
                    if ring is not None:
                        ring.release(s)
                    raise
                if ring is None:
                    yield out, False
                elif out[0] == "shm":
                    yield ring.view(s, out[1]), s.locked
                else:
                    ring.release(s)
                    ring.grow(out[2])
                    yield out[1], False
            if pending:
                self._carry = (nxt[0], list(pending), ring)
                pending.clear()
        finally:
            # a running job may still write its slot: the slot is freed only once the job is done
            _drop(pending, ring)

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
        carry, self._carry = self._carry, None
        if carry is not None:
            _drop(carry[1], carry[2])
        self._settle()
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
        # context manager still wait for every worker. Device copies still reading a page locked slot are
        # waited for (a CUDA event, no Python lock involved), so no slot is unlocked and unmapped under a
        # running copy; the ring's finalizer runs after this one.
        if getattr(self, "_inflight", None):
            self._settle()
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


def _drop(entries, ring) -> None:
    """Cancel submitted jobs; a slot goes back to its ring once its job is done (a running job may
    still write it)."""
    for f, s in entries:
        f.cancel()
        if s is not None and ring is not None:
            f.add_done_callback(lambda _f, s=s, r=ring: r.release(s))
    entries.clear()


def _tree_map(batch: Any, fn: Callable[[Any], Any]) -> Any:
    import torch

    if isinstance(batch, tuple):
        return tuple(_tree_map(b, fn) for b in batch)
    if isinstance(batch, dict):
        return {k: _tree_map(v, fn) for k, v in batch.items()}
    return fn(batch) if isinstance(batch, torch.Tensor) else batch


def _page_locker():
    """(lock(address, size) -> bool, unlock(address)) through the CUDA runtime, or None without CUDA.
    A page locked range is read by device copies directly (no staging copy, truly asynchronous)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        rt = torch.cuda.cudart()
        register, unregister = rt.cudaHostRegister, rt.cudaHostUnregister
    except Exception:  # noqa: BLE001 (no CUDA runtime binding: slots stay ordinary memory)
        return None

    def lock(addr: int, size: int) -> bool:
        return int(register(addr, size, 0)) == 0

    def unlock(addr: int) -> None:
        unregister(addr)

    return lock, unlock


def _is_array(x: Any) -> bool:
    if isinstance(x, np.ndarray):
        return True
    try:
        import torch

        return isinstance(x, torch.Tensor)
    except ImportError:  # pragma: no cover
        return False


__all__ = ["Loader", "STATE_VERSION"]
