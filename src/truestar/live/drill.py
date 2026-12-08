"""Fault drills for the live check: flip one bit of an output on chosen calls (docs/LIVE.md).

Author: Sharven Rane, 2026-12-06.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from .bits import _INT_OF_SIZE, _is_torch, leaves


def flip_bit(x, index: int = 0, bit: int = 0):
    """A copy of a tensor or array with one bit of one element flipped.

    Args:
        x: a torch tensor or NumPy array (not changed).
        index: row major index of the element.
        bit: bit position inside the element, 0 is the lowest.
    Returns:
        the copy, same dtype, shape and device.
    Example:
        import numpy as np
        from truestar.live import flip_bit

        print(flip_bit(np.float32([1.0, 1.0]), index=1, bit=31))
    """
    if _is_torch(x):
        import torch

        y = x.detach().clone().contiguous()
        n = y.element_size()
        v = y.view(torch.uint8 if y.dtype == torch.bool else getattr(torch, _INT_OF_SIZE[n])).reshape(-1)
        mask = 1 << bit
        if bit == 8 * n - 1:
            mask = -(1 << bit)
        v[index] ^= mask
        return y
    a = np.array(x, copy=True)
    n = a.dtype.itemsize
    v = a.reshape(-1).view(f"u{n}")
    v[index] ^= np.array(1 << bit, dtype=f"u{n}")
    return a


def with_bit_flip(fn: Callable, calls: Iterable[int], leaf: int = 0, index: int = 0, bit: int = 0) -> Callable:
    """Wrap a callable so that on the chosen calls one bit of one output leaf comes back flipped.

    Use it as the twin (or the primary) of a :class:`LiveGuard` to measure detection: the guard
    must refuse or alarm on exactly those calls.

    Args:
        fn: the callable.
        calls: the call indices (0 based, counted by the wrapper) that get the flip.
        leaf: which output leaf, in :func:`leaves` order.
        index: element of that leaf.
        bit: bit of that element.
    Returns:
        the wrapping callable; its ``calls`` attribute counts the calls made.
    Example:
        import numpy as np
        from truestar.live import with_bit_flip

        f = with_bit_flip(lambda x: x + np.float32(1), calls=[1])
        print(f(np.float32([0])), f(np.float32([0])))
    """
    picked = set(int(c) for c in calls)

    def run(*a, **k):
        i = run.calls
        run.calls += 1
        out = fn(*a, **k)
        if i not in picked:
            return out
        target = [p for p, _ in leaves(out)][leaf]
        return _replace(out, "", target, lambda x: flip_bit(x, index, bit))

    run.calls = 0
    run.__name__ = getattr(fn, "__name__", "fn") + "_with_bit_flip"
    return run


def _replace(tree, path, target, f):
    if path == target:
        return f(tree)
    if isinstance(tree, dict):
        return type(tree)((k, _replace(v, f"{path}/{k}", target, f)) for k, v in tree.items())
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*[_replace(v, f"{path}[{i}]", target, f) for i, v in enumerate(tree)])
    if isinstance(tree, (list, tuple)):
        return type(tree)(_replace(v, f"{path}[{i}]", target, f) for i, v in enumerate(tree))
    return tree
