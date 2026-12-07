"""Streaming over shard files: deterministic, sharded across ranks, resumable mid epoch (docs/DATA.md).

``StreamLoader`` serves datasets read as a stream of records (no length or random access needed),
split into shard files, the way large pretraining sets are stored. Every batch is a pure function
of the seed, the epoch, the rank, the world size and the records:

* **Shard order.** Epoch ``e`` orders the shard files with ``epoch_order(len(shards), K, e)`` for
  ``K = rng.stream_key(seed, "truestar.data/shards", [])`` (a key of its own, so the shard order is
  not the sample order of a ``Loader`` with the same seed). Rank ``r`` of ``W`` reads the shards at
  positions ``r, r + W, ...`` of that order, so the ranks never read the same shard.
* **Windows.** A rank's records, in shard order and file order, are cut into consecutive windows of
  ``window`` records (across shard ends). With ``shuffle`` each window is served in the order
  ``epoch_order(len(window), K_w, 0)`` with ``K_w = rng.stream_key(seed, "truestar.data/window",
  [e, r, w])`` for window number ``w``. Memory is one window, whatever the shard sizes.
* **Keys.** ``transform(record, key)`` gets ``key = rng.stream_key(seed, "truestar.data/record",
  [e, r, n])`` for the record's place ``n`` in the rank's unshuffled stream.
* **Position.** ``state_dict()`` holds the settings, the shard list's fingerprint (names and sizes),
  the epoch, the records handed out on this rank in whole batches, and where the current window
  starts (shard and record). A resume opens that shard, skips to that record (by index when the
  reader returns a sequence, else by reading), and goes on with exactly the batches the
  uninterrupted run would have served.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np

from .. import rng
from .collate import collate as default_collate
from .collate import to_torch
from .errors import raise_
from .order import epoch_order

STATE_VERSION = 1
SHARD_SITE = "truestar.data/shards"
WINDOW_SITE = "truestar.data/window"
RECORD_SITE = "truestar.data/record"


def json_lines(path: str) -> Iterator[Any]:
    """The records of a JSON lines file, one parsed object per non empty line (UTF-8).

    Args:
        path: file to read (str, UTF-8).
    Returns:
        An iterator of parsed JSON objects, one per non empty line.
    Example:
        import os
        import tempfile

        from truestar.data import json_lines

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rows.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"x": 1}\\n\\n{"x": 2}\\n')
            rows = list(json_lines(path))
        assert rows == [{"x": 1}, {"x": 2}]                 # the empty line is skipped
        print(rows)
    """
    with open(path, "r", encoding="utf-8", newline=None) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def npy_rows(path: str) -> np.ndarray:
    """The rows of a ``.npy`` file as a read only memory map (a sequence, so a resume seeks).

    Args:
        path: a ``.npy`` file.
    Returns:
        A read only memory mapped numpy array.
    Example:
        import os
        import tempfile

        import numpy as np
        from truestar.data import npy_rows

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.npy")
            np.save(path, np.arange(6, dtype=np.int64).reshape(3, 2))
            rows = npy_rows(path)
            assert rows.shape == (3, 2) and not rows.flags.writeable
            assert rows[2].tolist() == [4, 5]
            del rows
        print("read only rows")
    """
    return np.load(path, mmap_mode="r")


def record_key(seed: int, epoch: int, rank: int, n: int) -> int:
    """The key ``transform`` gets for record ``n`` of rank ``rank``'s stream in epoch ``epoch`` (int64 form).

    Args:
        seed: the loader's seed (int).
        epoch: epoch number (int).
        rank: rank of the stream (int).
        n: index of the record within that rank's stream (int).
    Returns:
        The int64 key.
    Example:
        from truestar.data import record_key

        k = record_key(seed=0, epoch=0, rank=0, n=5)
        assert k == record_key(0, 0, 0, 5)
        assert k != record_key(0, 1, 0, 5) and k != record_key(0, 0, 1, 5)
        print(-2**63 <= k < 2**63)
    """
    return rng.as_i64(rng.stream_key(int(seed), RECORD_SITE, [int(epoch), int(rank), int(n)]))


class StreamLoader:
    """Batches from a stream of records in shard files, the same on every machine and resumable.

    Args:
        shards: the shard file paths (at least ``world`` of them); their order in this list is the
            unshuffled order.
        reader: ``reader(path)`` gives the records of one shard: an iterable, or a sequence (with
            ``len`` and ``[i]``) so a resume seeks instead of reading. Default ``json_lines``.
        batch_size: records per batch.
        seed: the seed of every order and key.
        shuffle: shuffle the shard order and each window; default True.
        window: records per shuffle window (memory held); default 4096.
        rank, world: this rank and the number of ranks; default 0 of 1.
        transform: optional ``transform(record, key) -> sample``.
        collate: turns a list of samples into a batch; default ``truestar.data.collate``.
        drop_last: drop a last batch shorter than ``batch_size``; default False.
        as_torch, device: hand out torch tensors (on ``device``) instead of numpy arrays.
    Returns:
        an iterable: ``for batch in loader`` serves one epoch from the current position.
    Raises:
        TS1703 (DataError): for a bad setting (fewer shards than ranks, a missing shard file, a
            window or batch size below 1).
        TS1704 (DataError): from ``load_state_dict``, when the saved position has other settings or
            other shards.
    Example:
        import json, os, tempfile
        from truestar.data import StreamLoader

        d = tempfile.mkdtemp()
        paths = []
        for s in range(4):
            p = os.path.join(d, f"part{s}.jsonl")
            with open(p, "w") as f:
                f.writelines(json.dumps({"x": 10 * s + i}) + "\\n" for i in range(5))
            paths.append(p)
        a = StreamLoader(paths, 3, seed=1, window=4, rank=0, world=2)
        first = next(iter(a))
        state = a.state_dict()
        rest = [b["x"].tolist() for b in a]
        b = StreamLoader(paths, 3, seed=1, window=4, rank=0, world=2)
        b.load_state_dict(state)
        assert [x["x"].tolist() for x in b] == rest
    """

    def __init__(self, shards: Sequence[str], batch_size: int, *, reader: Callable[[str], Iterable] = json_lines,
                 seed: int = 0, shuffle: bool = True, window: int = 4096, rank: int = 0, world: int = 1,
                 transform: Optional[Callable[[Any, int], Any]] = None,
                 collate: Optional[Callable[[list], Any]] = None, drop_last: bool = False,
                 as_torch: bool = True, device: Any = None):
        shards = [os.fspath(p) for p in shards]
        if not isinstance(batch_size, int) or batch_size < 1:
            raise_("TS1703", f"batch_size must be an int of at least 1, got {batch_size!r}")
        if not isinstance(window, int) or window < 1:
            raise_("TS1703", f"window must be an int of at least 1, got {window!r}")
        if not isinstance(world, int) or world < 1 or not isinstance(rank, int) or not 0 <= rank < world:
            raise_("TS1703", f"rank must be in [0, world) with world at least 1, got rank {rank!r} world {world!r}")
        if len(shards) < world:
            raise_("TS1703", f"{len(shards)} shard files for {world} ranks: every rank needs at least one shard "
                             "(split the data into more files)")
        lost = [p for p in shards if not os.path.isfile(p)]
        if lost:
            raise_("TS1703", f"{len(lost)} shard files do not exist: {lost[:3]}")
        self.shards, self.reader, self.batch_size = shards, reader, batch_size
        self.seed, self.shuffle, self.window = int(seed), bool(shuffle), window
        self.rank, self.world, self.drop_last = rank, world, bool(drop_last)
        self.transform, self.collate = transform, collate or default_collate
        self.as_torch, self.device = as_torch, device
        self.epoch = 0
        self.position = 0             # records of this epoch handed out on this rank, in whole batches
        # (shard number in this rank's list, record in it) where the window holding the position starts
        self._window_start = [0, 0]

    # ------------------------------------------------------------------ order
    def rank_shards(self, epoch: Optional[int] = None) -> List[str]:
        """The shard files this rank reads in ``epoch`` (default: the current one), in reading order.

        Args:
            epoch: epoch number (int, default None, the current epoch).
        Returns:
            The list of shard files this rank reads in that epoch, in reading order.
        """
        e = self.epoch if epoch is None else int(epoch)
        key = rng.stream_key(self.seed, SHARD_SITE, [])
        order = epoch_order(len(self.shards), key, e, self.shuffle)
        return [self.shards[i] for i in order[self.rank::self.world]]

    def _window_order(self, epoch: int, w: int, n: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(n, dtype=np.int64)
        k = rng.stream_key(self.seed, WINDOW_SITE, [epoch, self.rank, w])
        return epoch_order(n, k, 0, True)

    def fingerprint(self) -> str:
        """Names and sizes of the shard files (cheap; contents changed in place are not seen)."""
        return json.dumps([[os.path.basename(p), os.path.getsize(p)] for p in self.shards])

    # ------------------------------------------------------------------ reading
    def _records(self, files: List[str], k0: int, skip: int) -> Iterator[tuple]:
        """(shard number, record number in it, record) from shard ``k0`` record ``skip`` on."""
        for k in range(k0, len(files)):
            recs = self.reader(files[k])
            first = skip if k == k0 else 0
            if hasattr(recs, "__len__") and hasattr(recs, "__getitem__"):
                for j in range(first, len(recs)):
                    yield k, j, recs[j]
            else:
                for j, r in enumerate(recs):
                    if j >= first:
                        yield k, j, r

    def __iter__(self) -> Iterator[Any]:
        epoch, W = self.epoch, self.window
        files = self.rank_shards(epoch)
        handed = self.position
        w = handed // W                          # windows are whole except the last of the stream
        n0 = w * W                               # stream number of window w's first record
        skip = handed - n0                       # its records already handed out
        stream = self._records(files, *self._window_start)
        pending: List[Any] = []
        while True:
            buf = []
            for _ in range(W):
                nxt = next(stream, None)
                if nxt is None:
                    break
                buf.append(nxt)
            if not buf:
                break
            here = [buf[0][0], buf[0][1]]
            after = next(stream, None)
            there = [after[0], after[1]] if after is not None else [len(files), 0]
            if after is not None:
                stream = _chain_one(after, stream)
            for j in self._window_order(epoch, w, len(buf))[skip:]:
                rec = buf[int(j)][2]
                pending.append(rec if self.transform is None else
                               self.transform(rec, record_key(self.seed, epoch, self.rank, n0 + int(j))))
                if len(pending) == self.batch_size:
                    batch, pending = pending, []
                    handed += self.batch_size
                    self.position = handed
                    self._window_start = there if handed == n0 + len(buf) else here
                    yield self._finish(batch)
            skip, w, n0 = 0, w + 1, n0 + len(buf)
        if pending and not self.drop_last:
            # the stream is read to its end: a resume from here serves nothing more of this epoch
            self.position, self._window_start = handed + len(pending), [len(files), 0]
            yield self._finish(pending)
        if self.epoch == epoch:
            self.set_epoch(epoch + 1)

    def _finish(self, batch: list) -> Any:
        out = self.collate(batch)
        return to_torch(out, False, self.device) if self.as_torch else out

    def set_epoch(self, epoch: int) -> None:
        """Start epoch ``epoch`` from its beginning.

        Args:
            epoch: epoch number (int); the position within it is reset to 0.
        """
        self.epoch, self.position = int(epoch), 0
        self._window_start = [0, 0]

    # ------------------------------------------------------------------ position
    def state_dict(self) -> Dict[str, Any]:
        """The position as plain JSON: settings, shard fingerprint, epoch, records handed out, window start."""
        return {"version": STATE_VERSION, "kind": "stream", "seed": self.seed, "batch_size": self.batch_size,
                "shuffle": self.shuffle, "window": self.window, "rank": self.rank, "world": self.world,
                "drop_last": self.drop_last, "shards": self.fingerprint(), "epoch": self.epoch,
                "position": self.position, "window_start": list(self._window_start)}

    def load_state_dict(self, state: Dict[str, Any], elastic: bool = False) -> None:
        """Continue from ``state``; every setting and the shard list must match (``elastic`` is not
        supported for streams: another world size reads other shards).

        Args:
            state: a dict from ``state_dict``.
            elastic: accepted for the same call shape as ``Loader``; streams do not support it (default False).
        Raises:
            TS1704: when ``state`` is not a stream loader state, or its settings or shard list differ from this
                loader's.
        """
        if not isinstance(state, dict) or state.get("version") != STATE_VERSION or state.get("kind") != "stream":
            raise_("TS1704", f"not a stream loader state of version {STATE_VERSION}: {state!r:.120}")
        mine = self.state_dict()
        keys = ["seed", "batch_size", "shuffle", "window", "rank", "world", "drop_last", "shards"]
        bad = [f"{k} {state.get(k)!r:.80} (saved) vs {mine[k]!r:.80} (here)" for k in keys if state.get(k) != mine[k]]
        if bad:
            raise_("TS1704", "the saved stream position has other settings or shards: " + "; ".join(bad))
        self.epoch, self.position = int(state["epoch"]), int(state["position"])
        self._window_start = [int(v) for v in state["window_start"]]


def _chain_one(first, rest):
    yield first
    yield from rest


__all__ = ["StreamLoader", "json_lines", "npy_rows", "record_key"]
