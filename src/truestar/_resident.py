"""Truestar's own resident device tensors: constant tables and scratch that a cache keeps for the life
of the process (the half precision function and expression tables of kernel/halftable.py, one per
device and table; the split K ticket buffer of kernel/triton_backend.py, 1 MiB per device).

They are part of the memory a process holds, but nothing a user can free or change, so the OOM
report of diag/memory.py ranks them as one grouped entry instead of letting a few 256 KiB tables push
the model's own parameters out of its top tensors. A cache calls ``register`` when it allocates
one; ``storages`` gives the storage addresses of the ones still alive. Only weak references are kept,
so a cache that drops a tensor drops it from here too, and a freed address that a later user tensor
reuses is never mistaken for a table.
"""

from __future__ import annotations

import threading
import weakref
from typing import Dict, List

_lock = threading.Lock()
_held: List[weakref.ref] = []


def register(t) -> None:
    """Record ``t`` (a device tensor a Truestar cache keeps) as Truestar's own resident tensor."""
    with _lock:
        _held[:] = [r for r in _held if r() is not None]
        _held.append(weakref.ref(t))


def storages() -> Dict[int, int]:
    """Storage data address to storage bytes of every registered tensor still alive."""
    out: Dict[int, int] = {}
    with _lock:
        live = [r() for r in _held]
    for t in live:
        if t is None:
            continue
        try:
            st = t.untyped_storage()
            out[st.data_ptr()] = st.nbytes()
        except Exception:
            continue
    return out
