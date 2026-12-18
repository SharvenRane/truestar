"""Compiled CPU kernels called from several Python threads at once: the numba threading layer.

Every compiled CPU kernel is a numba function with a parallel outer loop (prange), and numba runs
those loops on one of three threading layers: TBB, OpenMP or its own "workqueue". TBB and OpenMP
accept parallel launches from several Python threads at the same time. workqueue does not: a launch
that starts while another one runs ABORTS THE PROCESS (SIGABRT, numba's "Nested parallel kernel
launch detected"), which is what a server or a data loader calling one compiled program from two
threads would hit. numba falls back to workqueue when neither TBB nor OpenMP loads, which happens
on some pip installs (no TBB wheel, no OpenMP runtime; often macOS).

So, once per process and before the first parallel launch (``ensure``):

1. When the user set neither NUMBA_THREADING_LAYER nor NUMBA_THREADING_LAYER_PRIORITY, Truestar
   asks numba for its "threadsafe" layer: TBB, then OpenMP. When neither loads, numba's own
   default order picks the layer (that is workqueue).
2. When the layer numba loaded is workqueue (nothing else loads, or the user asked for it), every
   parallel launch made from Python takes one process wide lock (``LOCK``): calls from several
   threads run their kernels one at a time, each kernel still on all of numba's threads. Warning
   ``CpuThreadingNote`` (code TS1835, severity info) says so once per process. The lock is an RLock,
   so a launch made while the same thread already holds it (a program step inside a tape replay)
   does not wait on itself.

Bits do not depend on the layer, the thread count or the lock: each prange iteration writes its own
outputs and every reduction runs inside one iteration in a fixed order (kernel/cpu_backend.py), so
the layer only decides which thread runs an iteration. tests/test_cpu_threads.py runs the same
programs under every layer that loads (workqueue, omp, tbb) and compares the output bytes.

``LAUNCH_LOCK = True`` takes the lock on any layer (to compare); ``False`` never takes it, which is
only safe when a single thread calls compiled CPU programs. Set it before the first compiled CPU call.
"""

from __future__ import annotations

import os
import threading
import warnings

LOCK = threading.RLock()
LAUNCH_LOCK = None    # None: the lock on numba's workqueue layer only; True or False forces it (measurements)
# None: not decided yet (call ensure()); True: every parallel launch takes LOCK; False: no lock
SERIAL = [None]
_INIT = threading.Lock()
LAYER = [None]          # the threading layer numba loaded ("tbb", "omp" or "workqueue")
CHOSEN = [None]         # how it was chosen: "threadsafe", "numba default" or "user"


class CpuThreadingNote(UserWarning):
    """TS1835 (info): numba's workqueue threading layer is in use, so compiled CPU kernels called
    from several threads at once run one at a time (each still parallel inside)."""


def _user_set() -> bool:
    return bool(os.environ.get("NUMBA_THREADING_LAYER") or os.environ.get("NUMBA_THREADING_LAYER_PRIORITY"))


def _launch() -> None:
    """Start numba's threading layer (its own lazy start, made now so the layer is known)."""
    import numba
    from numba.np.ufunc import parallel as P
    if not P._is_initialized and not _user_set() and str(numba.config.THREADING_LAYER).lower() == "default":
        numba.config.THREADING_LAYER = "threadsafe"
        try:
            P._launch_threads()
            CHOSEN[0] = "threadsafe"
        except ValueError:          # neither TBB nor OpenMP loads: numba's default order decides
            numba.config.THREADING_LAYER = "default"
    if not P._is_initialized:
        P._launch_threads()
    if CHOSEN[0] is None:
        CHOSEN[0] = "user" if _user_set() else "numba default"
    LAYER[0] = numba.threading_layer()


def ensure() -> bool:
    """Choose the threading layer (once) and whether parallel launches take LOCK; that choice."""
    s = SERIAL[0]
    if s is not None:
        return s
    with _INIT:
        if SERIAL[0] is not None:
            return SERIAL[0]
        _launch()
        serial = LAYER[0] == "workqueue" if LAUNCH_LOCK is None else bool(LAUNCH_LOCK)
        if serial and LAYER[0] == "workqueue":
            warnings.warn(
                "[TS1835] numba runs on its workqueue threading layer (TBB and OpenMP did not load"
                + (", or NUMBA_THREADING_LAYER asked for it" if CHOSEN[0] == "user" else "")
                + "), which aborts the process when two threads launch parallel kernels at once: "
                "compiled CPU kernels called from several threads now run one at a time (each still "
                "parallel inside), with the same bits. `pip install tbb` (or an OpenMP runtime) lets "
                "them run together.", CpuThreadingNote, stacklevel=3)
        SERIAL[0] = serial
        return serial


def state() -> dict:
    """The layer numba loaded, how it was chosen and whether launches are serialized (after ensure)."""
    ensure()
    return {"layer": LAYER[0], "chosen": CHOSEN[0], "serial": SERIAL[0]}


def locked(fn):
    """``fn`` (a parallel numba kernel called from Python) taking LOCK around each call when
    launches are serialized, else ``fn`` itself (no wrapper, no cost)."""
    if not ensure():
        return fn

    def call(*args):
        with LOCK:
            return fn(*args)
    call.ts_unlocked = fn      # (not __wrapped__: a numba dispatcher has its own, the Python function)
    return call
