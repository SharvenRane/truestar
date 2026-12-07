"""TRUESTAR_L2_PERSIST=1: a persisting L2 window over a graphed program's constants (opt in).

A graphed decode step reads every weight once per call, so at batch 1 to 8 the call is bound by
DRAM. Ampere and later GPUs can set part of L2 aside for accesses that persist (CUDA programming
guide, "L2 Cache Control"). With the switch on, ``GraphedProgram`` (compiler/graphs.py):

* records each graph on a capture stream whose access policy window covers the program's
  constants (the densest span of ``plan.template`` that fits ``accessPolicyMaxWindowSize``), hit
  property persisting, miss property streaming, hit ratio set so the persisting bytes fit the
  set aside; the window is captured into the graph's kernel nodes;
* around each replay only, sets the device's persisting L2 limit (``cudaLimitPersistingL2CacheSize``)
  to the window's persisting bytes, waits for the replay, then puts back the limit the process had
  before and resets persisting lines to normal (``cudaCtxResetPersistingL2Cache``), so code outside
  Truestar's replays never runs with a set aside it did not ask for.

Restoring the limit after every call ends persistence with the call, so weights are not reused
from one decode step to the next. The scoped form keeps the set aside for a whole loop instead:

    with truestar.l2_persist(graphed):       # a GraphedProgram (cp.graphed()) or a compiled program
        for step in range(n):
            y = graphed([x])                 # no per call limit changes inside the block

On entry it sets the persisting limit once (the previous limit is read first); graphs recorded
inside the block carry the window, and their replays skip the per call set and restore; on exit,
normal or by an exception, it waits for the device, puts the previous limit back and resets
persisting lines. Graphs recorded before the block keep running, without a window. Scopes nest:
only the outermost one touches the limit.

A cache policy is a hint: the kernels, their order and their bits are the same with and without
it (tests/test_l2persist.py checks the bits and the restored limit). Off by default; where the
runtime library, the device (no persisting L2, MIG, MPS) or a call refuses, the switch does
nothing and ``status`` says why.
"""

from __future__ import annotations

import ctypes
import glob
import os
import threading
from typing import Optional, Sequence, Tuple

LIMIT_PERSISTING_L2 = 0x06          # cudaLimitPersistingL2CacheSize
ATTR_L2_SIZE = 89                   # cudaDevAttrL2CacheSize
ATTR_MAX_PERSISTING = 108           # cudaDevAttrMaxPersistingL2CacheSize
ATTR_MAX_WINDOW = 109               # cudaDevAttrMaxAccessPolicyWindowSize
STREAM_ATTR_WINDOW = 1              # cudaStreamAttributeAccessPolicyWindow
PROP_STREAMING, PROP_PERSISTING = 1, 2

_lock = threading.RLock()        # l2_persist.__exit__ calls runtime() while holding it
_rt = None
status = "not loaded"


def enabled() -> bool:
    """True when ``TRUESTAR_L2_PERSIST`` is 1 (off by default)."""
    return os.environ.get("TRUESTAR_L2_PERSIST", "0") == "1"


class _Window(ctypes.Structure):
    _fields_ = [("base_ptr", ctypes.c_void_p), ("num_bytes", ctypes.c_size_t), ("hitRatio", ctypes.c_float),
                ("hitProp", ctypes.c_int), ("missProp", ctypes.c_int)]


class _AttrValue(ctypes.Union):
    _fields_ = [("accessPolicyWindow", _Window), ("pad", ctypes.c_char * 64)]


# Linux wheels keep cudart in a package of its own: nvidia/cuda_runtime/lib up to CUDA 12, and
# nvidia/cu13/lib (libcudart.so.13) in the CUDA 13 wheels, which put every CUDA library there
_RUNTIME_PACKAGES = ("nvidia.cuda_runtime", "nvidia.cu13")


def _runtime_dirs():
    """The directories searched for the CUDA runtime library: torch's lib, then the wheels'."""
    import importlib

    import torch
    dirs = [os.path.join(os.path.dirname(torch.__file__), "lib")]
    for pkg in _RUNTIME_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
        except Exception:
            continue
        dirs += [os.path.join(p, "lib") for p in getattr(mod, "__path__", [])]
    return dirs


def runtime():
    """The CUDA runtime library torch loaded (ctypes), or None (``status`` says why)."""
    global _rt, status
    with _lock:
        if _rt is not None or status != "not loaded":
            return _rt
        names = []
        for d in _runtime_dirs():
            names += sorted(glob.glob(os.path.join(d, "cudart64_*.dll"))) + sorted(glob.glob(os.path.join(d, "libcudart.so*")))
        for n in names:
            try:
                _rt = ctypes.CDLL(n)
                status = f"loaded {os.path.basename(n)}"
                return _rt
            except OSError:
                continue
        status = "no CUDA runtime library next to torch"
        return None


def _attr(rt, which: int, device: int) -> int:
    v = ctypes.c_int()
    if rt.cudaDeviceGetAttribute(ctypes.byref(v), which, device) != 0:
        return 0
    return v.value


def get_limit(rt) -> Optional[int]:
    """The persisting L2 cache limit of the current device.

    Args:
        rt: the CUDA runtime library.

    Returns:
        The bytes, or None when the query fails.
    """
    v = ctypes.c_size_t()
    if rt.cudaDeviceGetLimit(ctypes.byref(v), LIMIT_PERSISTING_L2) != 0:
        return None
    return v.value


def densest_span(spans: Sequence[Tuple[int, int]], width: int, budget: Optional[int] = None) -> Tuple[int, int, int]:
    """(base, num_bytes, covered): of the [ptr, ptr + nbytes) spans, the window of at most
    ``width`` bytes from a span's start to a span's end that covers the most span bytes; with a
    ``budget`` (the persisting bytes) the most span bytes expected to persist, covered *
    min(1, budget / num_bytes), so a few scattered constants do not stretch the window over the heap."""
    spans = sorted((p, n) for p, n in set(spans) if n > 0)
    best, best_score = (0, 0, 0), 0.0
    for i, (p, _) in enumerate(spans):
        covered, end = 0, p
        for q, n in spans[i:]:
            if q >= p + width:
                break
            lo, hi = max(q, end), min(q + n, p + width)     # overlapping spans count once
            if hi <= lo:
                continue
            covered += hi - lo
            end = hi
            score = covered * (1.0 if budget is None else min(1.0, budget / (end - p)))
            if score > best_score:
                best, best_score = (p, end - p, covered), score
    return best


class Window:
    """The window and set aside of one graphed program on one device, or ``None`` from ``plan``."""

    def __init__(self, base: int, num_bytes: int, hit_ratio: float, persist_bytes: int, device: int):
        self.base, self.num_bytes, self.hit_ratio = base, num_bytes, hit_ratio
        self.persist_bytes, self.device = persist_bytes, device

    def set_on(self, stream) -> bool:
        """The access policy window on a CUDA stream (before a capture on it)."""
        rt = runtime()
        v = _AttrValue()
        v.accessPolicyWindow = _Window(self.base, self.num_bytes, self.hit_ratio, PROP_PERSISTING, PROP_STREAMING)
        return rt.cudaStreamSetAttribute(ctypes.c_void_p(stream.cuda_stream), STREAM_ATTR_WINDOW, ctypes.byref(v)) == 0

    def around(self):
        """A context around one replay: the persisting limit set, the previous one restored after."""
        return _Around(self)


def plan(tensors, device: int) -> Optional[Window]:
    """A Window over the CUDA tensors among ``tensors`` (a program's constants), or None."""
    global status
    rt = runtime()
    if rt is None:
        return None
    maxp, maxw = _attr(rt, ATTR_MAX_PERSISTING, device), _attr(rt, ATTR_MAX_WINDOW, device)
    if maxp <= 0 or maxw <= 0:
        status = "the device has no persisting L2"
        return None
    spans = {(t.data_ptr(), t.numel() * t.element_size())
             for t in tensors if hasattr(t, "is_cuda") and t.is_cuda and t.numel()}
    base, num, covered = densest_span(spans, maxw, maxp)
    if num <= 0:
        status = "no constants on the GPU"
        return None
    persist = min(maxp, num)
    w = Window(base, num, min(1.0, persist / num), persist, device)
    w.covered = covered
    return w


class _Around:
    """Context around one replay: the persisting limit set, the previous one put back after."""

    def __init__(self, w: Window):
        self.w, self.prev = w, None

    def __enter__(self):
        rt = runtime()
        self.prev = get_limit(rt)
        if self.prev is not None and rt.cudaDeviceSetLimit(LIMIT_PERSISTING_L2, ctypes.c_size_t(self.w.persist_bytes)) != 0:
            self.prev = None
        return self

    def __exit__(self, *exc):
        if self.prev is None:
            return False
        import torch
        rt = runtime()
        torch.cuda.current_stream(self.w.device).synchronize()     # the replay is done before the set aside goes
        rt.cudaDeviceSetLimit(LIMIT_PERSISTING_L2, ctypes.c_size_t(self.prev))
        rt.cudaCtxResetPersistingL2Cache()
        return False


# ---------------------------------------------------------------------- scoped form

_scope_depth = 0
_scope_prev: Optional[int] = None
_scope_dev = 0


def scoped() -> bool:
    """Whether a ``l2_persist`` block is open (replays then leave the limit alone)."""
    return _scope_depth > 0


class l2_persist:
    """``with l2_persist(program):`` keeps a persisting L2 set aside over ``program``'s constants
    for the whole block (module docstring, scoped form) and restores the previous device limit on
    exit, also when the block raises.

    Args:
        program: a ``GraphedProgram`` (``cp.graphed()``) or a compiled program (``compile_program``);
            graphs it records inside the block carry the access policy window.

    Example:
        >>> with l2_persist(graphed):                       # doctest: +SKIP
        ...     for _ in range(steps):
        ...         y = graphed([x])
    """

    def __init__(self, program):
        self.program = program
        self.window: Optional[Window] = None
        self._entered = False

    def __enter__(self):
        global _scope_depth, _scope_prev, _scope_dev
        import torch
        g = self.program
        cp = getattr(g, "cp", g)
        dev = torch.cuda.current_device()
        rt = runtime()
        if rt is not None and hasattr(cp, "plan"):
            self.window = plan([t for t in cp.plan.template if isinstance(t, torch.Tensor)], dev)
        if self.window is not None and hasattr(g, "_l2_scope"):
            g._l2_scope.append(self.window)
        with _lock:
            if _scope_depth == 0 and self.window is not None:
                prev = get_limit(rt)
                if prev is not None and rt.cudaDeviceSetLimit(LIMIT_PERSISTING_L2,
                                                              ctypes.c_size_t(self.window.persist_bytes)) == 0:
                    _scope_prev, _scope_dev = prev, dev
            _scope_depth += 1
        self._entered = True
        return self

    def __exit__(self, *exc):
        global _scope_depth, _scope_prev
        if not self._entered:
            return False
        g = self.program
        if self.window is not None and hasattr(g, "_l2_scope") and self.window in g._l2_scope:
            g._l2_scope.remove(self.window)
        with _lock:
            _scope_depth -= 1
            if _scope_depth == 0 and _scope_prev is not None:
                import torch
                rt = runtime()
                torch.cuda.synchronize(_scope_dev)          # the block's work is done before the set aside goes
                rt.cudaDeviceSetLimit(LIMIT_PERSISTING_L2, ctypes.c_size_t(_scope_prev))
                rt.cudaCtxResetPersistingL2Cache()
                _scope_prev = None
        return False
