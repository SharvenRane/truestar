"""The cyclic garbage collector is paused while a CUDA graph is recorded (m192, 2026-12-01).

torch 2.11's ``torch.cuda.graph`` no longer collects garbage before a recording (only with
``torch.compiler.config.force_cudagraph_gc``), so Python's cyclic collector can run in the middle
of one, triggered by any allocation of any thread. If it frees an unreachable ``CUDAGraph`` left by
earlier work, that graph's ``reset()`` destroys a CUDA graph, a call a stream capture forbids: the
recording is invalidated (cudaErrorStreamCaptureInvalidated, and "operation not permitted when
stream is capturing (function reset)" on stderr). ``collector_paused()`` disables the automatic
collector for the recording; whatever became garbage meanwhile is collected at the next automatic
pass after it. Reference counting is untouched (an exact count some plans read stays the same).
Nested and concurrent recordings share one count: the collector is enabled again only when the
last of them ends, and only if it was enabled when the first began. Torch free.
"""

from __future__ import annotations

import contextlib
import gc
import threading

_LOCK = threading.Lock()
_DEPTH = 0
_WAS_ENABLED = False


@contextlib.contextmanager
def collector_paused():
    """Pause the automatic cyclic garbage collector for the block (module docstring); nests and
    is shared across threads.
    """
    global _DEPTH, _WAS_ENABLED
    with _LOCK:
        if _DEPTH == 0:
            _WAS_ENABLED = gc.isenabled()
            gc.disable()
        _DEPTH += 1
    try:
        yield
    finally:
        with _LOCK:
            _DEPTH -= 1
            if _DEPTH == 0 and _WAS_ENABLED:
                gc.enable()
