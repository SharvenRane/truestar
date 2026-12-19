"""Collate: a list of samples into one batch, and the batch into torch tensors.

``collate`` works on numpy so it runs the same in a thread or a worker process; ``to_torch`` runs in
the consuming process and wraps the arrays without a copy. Python ints become int64, floats float64
and bools bool on every OS (numpy's default int is 32 bits on Windows with numpy 1.x).
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Callable, List, Optional

import numpy as np

from .errors import DataError, raise_


try:
    import torch as _torch
except ImportError:  # pragma: no cover
    _torch = None

# On Windows, batches at least this large are stacked into memory from torch's CPU allocator, which
# hands a freed block back for the next batch; a fresh numpy block of that size is new pages from
# the OS there (every page faulted in again, about 4x slower than the copy itself). On Linux numpy's
# malloc already reuses the block and torch's large allocations were measured 1.5x slower (huge
# page advice), so it stays numpy there. Same bits either way.
_TORCH_ALLOC_MIN = 1 << 16
_TORCH_ALLOC = os.name == "nt"

# Set by a process worker that writes its batch into a shared memory slot (``shm.filling``): a
# function (shape, dtype) -> array in the slot, or None when it does not fit. Leaves are allocated in
# the order ``shm.plan`` lays them out, so the batch is built in place and never copied again.
_ALLOC: Optional[Callable[[tuple, np.dtype], Optional[np.ndarray]]] = None


def set_allocator(alloc: Optional[Callable[[tuple, np.dtype], Optional[np.ndarray]]]) -> None:
    """Where the default collate allocates its numeric arrays (None: the usual memory)."""
    global _ALLOC
    _ALLOC = alloc


def in_slot() -> bool:
    """Whether numeric arrays are being allocated in a slot (a process worker filling a batch)."""
    return _ALLOC is not None


@contextlib.contextmanager
def usual_memory():
    """Inside: numeric arrays go to the usual memory, not to a slot (for intermediate arrays built
    before the arrays that make up the batch)."""
    global _ALLOC
    saved, _ALLOC = _ALLOC, None
    try:
        yield
    finally:
        _ALLOC = saved


_SCALARS = {bool: np.bool_, int: np.int64, float: np.float64}


def _leaf(x: Any, where: str) -> Any:
    if isinstance(x, bool):
        return np.bool_(x)
    if isinstance(x, int):
        return np.int64(x)
    if isinstance(x, float):
        return np.float64(x)
    if _torch is not None and isinstance(x, _torch.Tensor):
        return x.detach().cpu().numpy()
    return x


def _empty(shape: tuple, dtype: np.dtype) -> np.ndarray:
    if _ALLOC is not None and dtype.kind in "biufc":
        out = _ALLOC(shape, dtype)
        if out is not None:
            return out
    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if _TORCH_ALLOC and _torch is not None and nbytes >= _TORCH_ALLOC_MIN and dtype.kind in "biufc":
        return _torch.empty(nbytes, dtype=_torch.uint8).numpy().view(dtype).reshape(shape)
    return np.empty(shape, dtype)


def _stack(leaves: List[Any], where: str) -> np.ndarray:
    """``np.stack(leaves)`` for leaves of one shape and dtype, copied once into one new array."""
    first = np.asarray(leaves[0])
    shape, dtype = first.shape, first.dtype
    arrays = [first]
    for x in leaves[1:]:
        a = x if type(x) is np.ndarray else np.asarray(x)
        if a.shape != shape or a.dtype != dtype:
            shapes = {np.shape(v) for v in leaves}
            dtypes = {np.asarray(v).dtype for v in leaves}
            raise_("TS1385", f"{where}: samples have shapes {sorted(shapes)} and dtypes "
                             f"{sorted(str(d) for d in dtypes)}; a batch needs one shape and one dtype "
                             "(pad or pass collate=)")
        arrays.append(a)
    if dtype.kind not in "biufc":
        return np.stack(arrays)
    out = _empty((len(arrays),) + shape, dtype)
    for j, a in enumerate(arrays):
        out[j] = a
    return out


def collate(samples: List[Any], where: str = "batch") -> Any:
    """Stack a list of samples: tuples and lists field by field, dicts key by key, arrays and numbers
    with ``np.stack``; strings, bytes and other objects stay a list.

    Args:
        samples: a non empty list of samples of the same structure.
        where: label used in error messages (str, default "batch").
    Returns:
        The batch: a tuple for tuple or list samples, a dict for dict samples, numpy arrays stacked on a new first dim
        for arrays and numbers, a list for strings and other objects.
    Raises:
        TS1385: when the list is empty or the samples differ in structure or keys.
    Example:
        import numpy as np
        from truestar.data import collate

        batch = collate([(np.array([1, 2]), 0, "a"), (np.array([3, 4]), 1, "b")])
        x, y, names = batch
        assert x.tolist() == [[1, 2], [3, 4]] and y.tolist() == [0, 1] and names == ["a", "b"]
        print(collate([{"v": 1.0}, {"v": 2.0}]))
    """
    if not samples:
        raise_("TS1385", f"{where}: no samples to collate")
    first = samples[0]
    if isinstance(first, (tuple, list)):
        n = len(first)
        for s in samples:
            if not isinstance(s, (tuple, list)) or len(s) != n:
                raise_("TS1385", f"{where}: samples have different structures ({_desc(first)} and {_desc(s)})")
        return tuple(collate([s[k] for s in samples], f"{where}[{k}]") for k in range(n))
    if isinstance(first, dict):
        keys = list(first)
        for s in samples:
            if not isinstance(s, dict) or list(s) != keys:
                raise_("TS1385", f"{where}: samples have different keys ({keys} and "
                                 f"{list(s) if isinstance(s, dict) else _desc(s)})")
        return {k: collate([s[k] for s in samples], f"{where}[{k!r}]") for k in keys}
    kind = type(first)
    if kind in _SCALARS and all(type(s) is kind for s in samples):
        if _ALLOC is None:
            return np.array(samples, dtype=_SCALARS[kind])    # the same as stacking the _leaf values
        out = _empty((len(samples),), np.dtype(_SCALARS[kind]))
        out[...] = samples
        return out
    leaves = [_leaf(s, where) for s in samples]
    if isinstance(leaves[0], (np.ndarray, np.generic)):
        return _stack(leaves, where)
    return list(samples)


def _desc(x: Any) -> str:
    if isinstance(x, (tuple, list)):
        return f"{type(x).__name__} of {len(x)}"
    return type(x).__name__


def to_torch(batch: Any, pin: bool = False, device: Any = None) -> Any:
    """numpy arrays in ``batch`` as torch tensors (zero copy when the array is writable), optionally
    in pinned memory and moved to ``device`` without blocking.

    Args:
        batch: a numpy array or a tuple or dict of them.
        pin: whether to place the tensors in pinned memory (default False).
        device: device to move the tensors to without blocking (default None, they stay where they are).
    Returns:
        The same structure with torch tensors for numeric arrays; other entries are returned unchanged.
    Example:
        import numpy as np
        import torch
        from truestar.data import to_torch

        batch = to_torch((np.ones((2, 3), dtype=np.float32), np.array([0, 1])))
        assert isinstance(batch[0], torch.Tensor) and batch[0].shape == (2, 3)
        assert batch[1].dtype == torch.int64
        print(batch[1])
    """
    import torch

    if isinstance(batch, tuple):
        return tuple(to_torch(b, pin, device) for b in batch)
    if isinstance(batch, dict):
        return {k: to_torch(v, pin, device) for k, v in batch.items()}
    if isinstance(batch, (np.ndarray, np.generic)):
        a = np.asarray(batch)
        if a.dtype.kind in "biufc":
            if not a.flags.writeable or not a.flags.c_contiguous:
                a = np.ascontiguousarray(a).copy()
            t = torch.from_numpy(a)
            if pin:
                t = t.pin_memory()
            if device is not None:
                t = t.to(device, non_blocking=pin)
            return t
        return a
    return batch


__all__ = ["collate", "to_torch", "DataError"]
