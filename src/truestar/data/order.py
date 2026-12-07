"""The sample order of an epoch, the shard of a rank, and the key of a sample.

Every quantity here is a pure function of integers, computed with 64 bit unsigned integer
arithmetic that numpy performs identically on every machine and OS:

* The order of epoch ``e`` sorts the indices ``0 .. n-1`` by ``h_i = mix(K ^ i)`` with
  ``K = rng.stream_key(seed, "truestar.data/order", [e])``, the element bits of the keyed RNG
  (docs/RANDOM.md), ties broken by the index (a stable sort). Without shuffling the order is the
  identity.
* Rank ``r`` of ``W`` takes the positions ``r, r + W, r + 2W, ...`` of the order (after the
  ``start`` positions already consumed), so the ranks never overlap and together cover every
  sample. ``drop_last`` keeps only as many positions as fill whole batches on every rank.
* The key a transform receives for sample ``i`` in epoch ``e`` is
  ``rng.stream_key(seed, "truestar.data/sample", [e, i])``: it depends on the sample and the
  epoch only, never on the worker, the rank or the batch.
"""

from __future__ import annotations

import numpy as np

from .. import rng
from .errors import raise_

ORDER_SITE = "truestar.data/order"
SAMPLE_SITE = "truestar.data/sample"

_G = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31 = np.uint64(30), np.uint64(27), np.uint64(31)


def mix_array(z: np.ndarray) -> np.ndarray:
    """SplitMix64 on a uint64 array (wrapping arithmetic), equal to ``rng.mix`` element by element.

    Args:
        z: array convertible to uint64.
    Returns:
        A uint64 numpy array of the same shape.
    Example:
        import numpy as np
        from truestar import rng
        from truestar.data import mix_array

        z = np.array([0, 1, 2], dtype=np.uint64)
        out = mix_array(z)
        assert out.dtype == np.uint64
        assert [int(v) for v in out] == [rng.mix(i) for i in range(3)]
        print(out)
    """
    z = np.asarray(z, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = z + _G
        z = (z ^ (z >> _S30)) * _M1
        z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


def epoch_order(n: int, seed: int, epoch: int, shuffle: bool = True) -> np.ndarray:
    """The sample indices of epoch ``epoch`` in the order they are served (int64, length n).

    Args:
        n: dataset length (int, at least 0).
        seed: seed (int).
        epoch: epoch number (int).
        shuffle: whether the order is shuffled (default True); False gives 0 to n - 1.
    Returns:
        An int64 numpy array of length ``n``.
    Raises:
        TS1381: when ``n`` is negative.
    Example:
        from truestar.data import epoch_order

        a = epoch_order(6, seed=0, epoch=0)
        assert sorted(a.tolist()) == list(range(6))
        assert a.tolist() == epoch_order(6, 0, 0).tolist()           # the same seed and epoch, the same order
        assert epoch_order(6, 0, 0, shuffle=False).tolist() == list(range(6))
        print(a, epoch_order(6, 0, 1))
    """
    if n < 0:
        raise_("TS1381", f"a dataset has a length of at least 0, got {n}")
    if not shuffle:
        return np.arange(n, dtype=np.int64)
    K = np.uint64(rng.stream_key(int(seed), ORDER_SITE, [int(epoch)]))
    h = mix_array(np.arange(n, dtype=np.uint64) ^ K)
    return np.argsort(h, kind="stable").astype(np.int64, copy=False)


def usable(n: int, world: int, batch_size: int, drop_last: bool) -> int:
    """How many positions of an epoch are served in total across the ranks."""
    if not drop_last:
        return n
    per = world * batch_size
    return (n // per) * per


def shard(order: np.ndarray, rank: int, world: int, start: int = 0, stop: int = None) -> np.ndarray:
    """Rank ``rank``'s positions of ``order[start:stop]``: every ``world``-th one, starting at its rank.

    Args:
        order: array of indices.
        rank: this rank (int).
        world: number of ranks (int).
        start: first position taken from ``order`` (int, default 0).
        stop: end position, exclusive (int, default None, the end of ``order``).
    Returns:
        The positions of ``order[start:stop]`` that belong to this rank, as an array.
    Example:
        import numpy as np
        from truestar.data import shard

        order = np.array([7, 3, 5, 1, 0, 6])
        assert shard(order, rank=0, world=2).tolist() == [7, 5, 0]
        assert shard(order, rank=1, world=2).tolist() == [3, 1, 6]
        print(shard(order, 1, 3, start=1))
    """
    stop = len(order) if stop is None else stop
    return order[start:stop][rank::world]


def sample_key(seed: int, epoch: int, index: int) -> int:
    """The key a transform receives for dataset index ``index`` in epoch ``epoch`` (signed int64 form).

    Args:
        seed: the loader's seed (int).
        epoch: epoch number (int).
        index: dataset index of the sample (int).
    Returns:
        The signed int64 key.
    Example:
        import numpy as np
        from truestar.data import sample_key, sample_keys

        k = sample_key(seed=0, epoch=0, index=3)
        assert k == sample_key(0, 0, 3) and k != sample_key(0, 1, 3)
        assert sample_keys(0, 0, np.array([3]))[0] == k
        print(k)
    """
    return rng.as_i64(rng.stream_key(int(seed), SAMPLE_SITE, [int(epoch), int(index)]))


def sample_keys(seed: int, epoch: int, indices: np.ndarray) -> np.ndarray:
    """``sample_key`` for many indices at once (int64 array): ``mix(mix(K_e) ^ i)`` with
    ``K_e = rng.stream_key(seed, SAMPLE_SITE, [epoch])``, since folding an int is ``mix(mix(k) ^ i)``.

    Args:
        seed: the loader's seed (int).
        epoch: epoch number (int).
        indices: dataset indices (numpy int array).
    Returns:
        An int64 numpy array of keys, one per index.
    Example:
        import numpy as np
        from truestar.data import sample_key, sample_keys

        keys = sample_keys(seed=0, epoch=2, indices=np.arange(4))
        assert keys.dtype == np.int64
        assert keys.tolist() == [sample_key(0, 2, i) for i in range(4)]
        print(keys)
    """
    pre = np.uint64(rng.mix(rng.stream_key(int(seed), SAMPLE_SITE, [int(epoch)])))
    return mix_array(np.asarray(indices, dtype=np.int64).astype(np.uint64) ^ pre).view(np.int64)
