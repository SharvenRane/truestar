"""The CPU device of the torch free runtime: NumPy backed memory (docs/RUNTIME_NATIVE.md, design 2.7).

Every buffer the runtime allocates on the CPU starts on a 64 byte boundary (an over allocated
NumPy uint8 array, sliced to the first aligned byte), so the alignment rule of the GPU arena holds
here too. The CPU "stream" is synchronous: its work is done when the call returns, so it records
no events.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .tensor import CPU, Buffer, Tensor, dtype, empty, from_numpy, zeros  # noqa: F401 (re-exports)

ALIGN = 64


def aligned_bytes(nbytes: int, align: int = ALIGN) -> np.ndarray:
    """A uint8 array of nbytes whose first byte is ``align`` aligned."""
    nbytes = int(nbytes)
    raw = np.empty(nbytes + align, np.uint8)
    off = (-raw.ctypes.data) % align
    return raw[off:off + nbytes]


class CpuMemory:
    """Raw memory provider for pools and arenas on the CPU: alloc returns an address; the
    array behind it is held until free."""

    device = CPU

    def __init__(self, align: int = ALIGN):
        self.align = align
        self._live: Dict[int, np.ndarray] = {}

    def alloc(self, nbytes: int) -> int:
        """Allocate an aligned host buffer and keep it alive until ``free``.

        Args:
            nbytes: the size (at least 1 byte is allocated).

        Returns:
            The address.
        """
        a = aligned_bytes(max(int(nbytes), 1), self.align)
        self._live[a.ctypes.data] = a
        return a.ctypes.data

    def free(self, addr: int) -> None:
        """Release the buffer at ``addr``.

        Args:
            addr: the address ``alloc`` returned.
        """
        del self._live[addr]

    def array(self, addr: int) -> np.ndarray:
        """The byte array behind an address.

        Args:
            addr: the address ``alloc`` returned.

        Returns:
            The array.
        """
        return self._live[addr]

    @property
    def live_count(self) -> int:
        """The number of buffers not freed yet."""
        return len(self._live)


class CpuStream:
    """Stands in for a stream on the CPU: everything already ran."""

    device = CPU
    handle = 0

    def synchronize(self) -> None:
        """Nothing to do on the CPU, where every operation completes when it returns."""
        pass

    def query(self) -> bool:
        """True: CPU work is always complete."""
        return True

    def record(self, event=None):
        """Nothing to do on the CPU, where every operation completes when it returns.

        Args:
            event: ignored.

        Returns:
            None.
        """
        return None

    def wait(self, event) -> None:
        """Nothing to do on the CPU, where every operation completes when it returns.

        Args:
            event: ignored.
        """
        pass


STREAM = CpuStream()
