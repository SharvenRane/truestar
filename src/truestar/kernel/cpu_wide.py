"""The product of the CPU contraction contract (docs/BACKENDS.md, "The CPU executor's own speed").

Every sum the CPU backend accumulates in float64 takes a top level product ``a * b`` as
``wide(a) * wide(b)``: a float32 operand is widened to float64 first, so the product of two
float32 values (24 bit significands, at most 48 bits) is exact and the only rounding is the add to
the float64 accumulator. A fused multiply add on the widened operands therefore gives the same
bits as the multiply then add, which is what lets the register tiles of kernel/cpu_shared.py use
one. Any other operand is left as it is: a float64 value is already wide, and an integer keeps
numba's integer arithmetic (an int64 is not rounded to float64 before the multiply).

PRODUCT_VERSION (kept in kernel/cpu_backend.py, which imports no numba) is in the cache key of every
numba kernel (kernel/compiler._key_text).
"""

from __future__ import annotations

import numpy as np
from numba import types as _nt
from numba.extending import overload

from .cpu_backend import PRODUCT_VERSION  # noqa: F401  (defined there: importing it needs no numba)


def wide(x):
    """float32 x as float64 (exact); any other value unchanged."""
    return np.float64(x) if isinstance(x, np.float32) else x


@overload(wide, inline="always")
def _wide_impl(x):
    if x == _nt.float32:
        return lambda x: np.float64(x)
    return lambda x: x
