"""Bucketed multi resolution batches: every batch comes from one bucket (a resolution, an aspect ratio,
a frame count), with the guarantees of ``Loader`` (docs/DATA.md, "Buckets").

The plan of epoch ``e`` is a pure function of (seed, e, world, the bucket of every item, the batch
sizes):

* Bucket ``b`` (buckets numbered in the sorted order of their keys) lists its items in index order,
  then, when shuffling, sorts them by ``mix(K_b ^ i)`` with ``K_b = rng.stream_key(seed,
  "truestar.data/bucket", [e, b])``.
* The list is cut into global batches of ``world * batch_size(b)`` items. The items after the last
  whole global batch are not served this epoch (a shuffled epoch leaves out other items each time),
  so every rank takes the same number of steps and every step of every rank is from one bucket.
* The global batches of all buckets are ordered by ``mix(K ^ g)`` with ``K = rng.stream_key(seed,
  "truestar.data/bucket_order", [e])`` and g the batch's place in the bucket major list (bucket
  major without shuffling).
* Rank ``r`` takes positions ``r, r + W, ...`` of each global batch, as ``Loader`` shards.

A transform gets the same per sample key as with ``Loader`` (``order.sample_key``). The position is
the number of global batches served this epoch; ``state_dict`` adds the bucket identity to the
loader's, and a resume serves exactly the batches the uninterrupted run would.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .. import rng
from .errors import raise_
from .loader import Loader
from .order import mix_array, shard

BUCKET_SITE = "truestar.data/bucket"
BUCKET_ORDER_SITE = "truestar.data/bucket_order"
BUCKET_STATE_VERSION = 1


def _key_order(keys: List[Any]) -> List[Any]:
    try:
        return sorted(keys)
    except TypeError:
        return sorted(keys, key=repr)


def _jsonable(k: Any) -> Any:
    if isinstance(k, (tuple, list)):
        return [_jsonable(x) for x in k]
    if isinstance(k, (np.integer,)):
        return int(k)
    return k


def bucket_plan(bucket_ids: np.ndarray, sizes: Sequence[int], seed: int, epoch: int, world: int,
                shuffle: bool = True) -> List[Tuple[int, np.ndarray]]:
    """The global batches of one epoch: a list of ``(bucket id, item indices)``, each of
    ``world * sizes[bucket id]`` items.

    Args:
        bucket_ids: int64 array, the bucket id of every item (ids index ``sizes``).
        sizes: per rank batch size of each bucket id.
        seed: the loader's seed (int).
        epoch: epoch number (int).
        world: number of data parallel ranks (int).
        shuffle: shuffle items within buckets and batches across buckets (default True).
    Returns:
        The list of global batches in the order they are served.
    Example:
        import numpy as np
        from truestar.data import bucket_plan

        bucket_ids = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)    # short and long items
        plan = bucket_plan(bucket_ids, sizes=[2, 1], seed=0, epoch=0, world=2)
        for bucket, items in plan:
            assert len(items) == 2 * [2, 1][bucket] and set(bucket_ids[items]) == {bucket}
        assert sorted(np.concatenate([items for _, items in plan]).tolist()) == list(range(8))
        print([(int(b), len(items)) for b, items in plan])
    """
    ids = np.asarray(bucket_ids, dtype=np.int64)
    batches: List[Tuple[int, np.ndarray]] = []
    for b, size in enumerate(sizes):
        members = np.flatnonzero(ids == b).astype(np.int64)
        if shuffle and len(members):
            K = np.uint64(rng.stream_key(int(seed), BUCKET_SITE, [int(epoch), b]))
            members = members[np.argsort(mix_array(members.astype(np.uint64) ^ K), kind="stable")]
        g = world * int(size)
        for j in range(len(members) // g):
            batches.append((b, members[j * g:(j + 1) * g]))
    if shuffle and batches:
        K = np.uint64(rng.stream_key(int(seed), BUCKET_ORDER_SITE, [int(epoch)]))
        order = np.argsort(mix_array(np.arange(len(batches), dtype=np.uint64) ^ K), kind="stable")
        batches = [batches[int(i)] for i in order]
    return batches


class BucketLoader(Loader):
    """Batches of ``source`` for one data parallel rank where every batch holds items of one bucket.

    ``buckets`` gives each item's bucket key: a sequence of ``len(source)`` keys (an int, a string or a
    tuple such as ``(frames, height, width)``) or a function ``key(i)`` called once per item at
    construction. ``batch_size`` is an int or a dict ``{key: per rank batch size}`` (larger batches
    for small resolutions keep the tokens per step near constant). Every rank serves the same number
    of batches per epoch, and step k of every rank comes from the same bucket. Workers, shared memory,
    pinned memory, transforms and the per sample keys are those of ``Loader``.

    Args:
        source: the data, as for ``Loader``.
        batch_size: per rank batch size, an int or a dict from bucket key to an int (every key needed).
        buckets: the bucket key of every item, a sequence or a function of the index.
        seed: keys the plan and every sample's transform key; default 0.
        shuffle: True (default) shuffles items within buckets and batches across buckets.
        rank: this data parallel rank, in [0, world); default 0.
        world: the number of data parallel ranks, at least 1; default 1.
        transform: ``transform(sample, key)``; default None.
        collate: ``collate(samples)``; default None.
        workers: worker threads or processes; default 0.
        mode: "thread" (default) or "process".
        prefetch: batches in flight per worker; default 2.
        pin_memory: False (default); True pins the tensors when CUDA is available.
        device: where to move each batch; default None.
        as_torch: True (default) gives torch tensors.
        shared_memory: True (default; process workers only) passes batches through shared memory.
    Returns:
        The loader. ``len(loader)`` is the batches per epoch (the same on every rank), ``keys`` the
        sorted bucket keys, ``batch_keys(epoch)`` the bucket key of every batch of an epoch,
        ``dropped(epoch)`` how many items an epoch leaves out, and ``state_dict`` / ``load_state_dict``
        save and resume the position (global batches served).
    Raises:
        TS1380 (DataError): for a bad setting, a bucket list of the wrong length, or a batch size dict
            missing a key.
        TS1382 (DataError): from ``load_state_dict``, when the saved position has other settings.
        TS1383 (DataError): from ``load_state_dict``, when the dataset or its buckets changed.
    Example:
        import numpy as np
        from truestar.data import ArraySource, BucketLoader

        x = np.arange(20, dtype=np.float32)
        keys = [(16, 16) if i % 2 else (8, 32) for i in range(20)]
        loader = BucketLoader(ArraySource(x), {(8, 32): 4, (16, 16): 2}, keys, seed=3, world=2, rank=0)
        assert len(loader) == 1 + 2                     # 10 items // (2 x 4) and 10 // (2 x 2): whole batches only
        epoch = list(loader)
        assert [len(b) for b in epoch] == [{(8, 32): 4, (16, 16): 2}[k] for k in loader.batch_keys(0)]
        for b, k in zip(epoch, loader.batch_keys(0)):  # one bucket per batch
            assert all((keys[int(i)] == k) for i in b.tolist())
        other = BucketLoader(ArraySource(x), {(8, 32): 4, (16, 16): 2}, keys, seed=3, world=2, rank=1)
        assert len(other) == len(loader)                # equal step counts on every rank
    """

    def __init__(self, source: Any, batch_size: Union[int, Dict[Any, int]], buckets: Union[Sequence[Any], Callable],
                 *, seed: int = 0, shuffle: bool = True, rank: int = 0, world: int = 1,
                 transform: Optional[Callable[[Any, int], Any]] = None, collate: Optional[Callable[[list], Any]] = None,
                 workers: int = 0, mode: str = "thread", prefetch: int = 2, pin_memory: bool = False,
                 device: Any = None, as_torch: bool = True, shared_memory: bool = True):
        base = batch_size if isinstance(batch_size, int) else 1
        super().__init__(source, base, seed=seed, shuffle=shuffle, drop_last=True, rank=rank, world=world,
                         transform=transform, collate=collate, workers=workers, mode=mode, prefetch=prefetch,
                         pin_memory=pin_memory, device=device, as_torch=as_torch, shared_memory=shared_memory)
        n = len(self.source)
        keys = [buckets(i) for i in range(n)] if callable(buckets) else list(buckets)
        if len(keys) != n:
            raise_("TS1380", f"buckets has {len(keys)} keys for a source of {n} items")
        keys = [tuple(k) if isinstance(k, list) else k for k in keys]
        self.keys: List[Any] = _key_order(list(set(keys)))
        index = {k: j for j, k in enumerate(self.keys)}
        self.bucket_ids = np.fromiter((index[k] for k in keys), dtype=np.int64, count=n)
        if isinstance(batch_size, dict):
            missing = [k for k in self.keys if k not in batch_size]
            if missing:
                raise_("TS1380", f"batch_size has no entry for the bucket keys {missing[:5]}")
            sizes = [batch_size[k] for k in self.keys]
        else:
            sizes = [batch_size] * len(self.keys)
        if not all(isinstance(s, int) and s >= 1 for s in sizes):
            raise_("TS1380", f"every bucket batch size must be an int of at least 1, got {sizes}")
        self.sizes = sizes
        self._plan_cache: Tuple[Optional[int], Any] = (None, None)

    # ------------------------------------------------------------------ plan and sizes
    def plan(self, epoch: Optional[int] = None) -> List[Tuple[int, np.ndarray]]:
        """The global batches of ``epoch`` (default: the current one), as ``(bucket id, item indices)``.

        Args:
            epoch: epoch number (int, default None, the current epoch).
        Returns:
            A list of ``(bucket id, int64 array of world * batch size indices)``.
        """
        e = self.epoch if epoch is None else int(epoch)
        if self._plan_cache[0] != e:
            self._plan_cache = (e, bucket_plan(self.bucket_ids, self.sizes, self.seed, e, self.world, self.shuffle))
        return self._plan_cache[1]

    def batch_keys(self, epoch: Optional[int] = None) -> List[Any]:
        """The bucket key of every batch of ``epoch``, in order (the same list on every rank).

        Args:
            epoch: epoch number (int, default None, the current epoch).
        Returns:
            A list of bucket keys.
        """
        return [self.keys[b] for b, _ in self.plan(epoch)]

    def dropped(self, epoch: Optional[int] = None) -> int:
        """How many items ``epoch`` does not serve (each bucket's rest after its last whole global batch).

        Args:
            epoch: epoch number (int, default None, the current epoch).
        Returns:
            An int.
        """
        return len(self.source) - self.epoch_size

    def __len__(self) -> int:
        """Batches per epoch, the same on every rank."""
        return sum(int(np.sum(self.bucket_ids == b)) // (self.world * s) for b, s in enumerate(self.sizes))

    @property
    def epoch_size(self) -> int:
        """Items served per epoch across all ranks."""
        return sum((int(np.sum(self.bucket_ids == b)) // (self.world * s)) * self.world * s
                   for b, s in enumerate(self.sizes))

    def _rank_batches(self, start: int) -> int:
        return len(self) - start

    # ------------------------------------------------------------------ iteration
    def _jobs(self, epoch: int, start: int) -> list:
        """The jobs from batch ``start`` on: one per planned batch, this rank's share of it."""
        plan = self.plan(epoch)
        return [(epoch, k, shard(idx, self.rank, self.world)) for k, (_, idx) in enumerate(plan) if k >= start]

    def _key(self, epoch: int, start: int) -> tuple:
        return super()._key(epoch, start) + (self.bucket_fingerprint(),)

    def __iter__(self) -> Iterator[Any]:
        epoch, start = self.epoch, self.position
        jobs = self._jobs(epoch, start)
        pool = self._executor()
        if pool is None:
            results = ((self._job(*j), False) for j in jobs)
        else:
            results = self._ordered(pool, jobs, epoch, start)
        for k, (batch, locked) in enumerate(results):
            self.position = start + k + 1
            yield self._finish(batch, locked)
        if self.epoch == epoch:
            self.epoch, self.position = epoch + 1, 0

    # ------------------------------------------------------------------ position
    def bucket_fingerprint(self) -> str:
        """sha256 over the bucket keys, the bucket of every item and the batch sizes (hex, 16 chars)."""
        h = hashlib.sha256(json.dumps([_jsonable(k) for k in self.keys]).encode())
        h.update(self.bucket_ids.tobytes())
        h.update(json.dumps(self.sizes).encode())
        return h.hexdigest()[:16]

    def state_dict(self) -> Dict[str, Any]:
        """The position as plain JSON: the loader's state plus the bucket identity."""
        s = super().state_dict()
        s.update(kind="bucket", bucket_version=BUCKET_STATE_VERSION, buckets=self.bucket_fingerprint())
        return s

    def load_state_dict(self, state: Dict[str, Any], elastic: bool = False) -> None:
        """Continue from ``state`` (from ``state_dict``): the next batch is the one the uninterrupted loader
        would serve. Another world size is refused (the plan depends on it).

        Args:
            state: a dict from ``state_dict``.
            elastic: must be False (default); a bucketed plan is not re sharded.
        Raises:
            TS1382: when ``state`` is not a bucket loader state or its settings differ.
            TS1383: when the dataset or its buckets changed.
        """
        if elastic:
            raise_("TS1382", "a bucketed loader resumes with the same world size and rank only (elastic=False)")
        if not isinstance(state, dict) or state.get("kind") != "bucket":
            raise_("TS1382", "not a bucket loader state (saved by a plain Loader?)")
        super().load_state_dict(state)
        if state.get("buckets") != self.bucket_fingerprint():
            raise_("TS1383", f"the buckets changed: saved {state.get('buckets')}, here {self.bucket_fingerprint()}")
        if not 0 <= self.position <= len(self):
            raise_("TS1382", f"saved position {self.position} is outside the {len(self)} batches of an epoch")


__all__ = ["BucketLoader", "bucket_plan"]
