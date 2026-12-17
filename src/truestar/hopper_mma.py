"""Hopper (sm_90): every Truestar Triton kernel takes ``mma.sync``, never ``wgmma``.

Measured problem (H100 box K, 2026-12-05): Triton lowers a ``tl.dot`` to the warp group
instruction ``wgmma`` on compute capability 9.0 whenever its tile allows it (4 or 8 warps, 64 or
128 rows, columns a multiple of 16) and to ``mma.sync`` otherwise; every other NVIDIA GPU Truestar
runs on (sm_75 to sm_89, sm_120) has ``mma.sync`` only. The two instructions sum their products in
other groups, so on the H100 the same kernel gave one set of bits at 64 query rows and another at
16 or 32 rows (tests/test_t4_refusals.py, the float32 head dim 128 forward: the sm_90 cubins held 60
``wgmma`` and no ``mma.sync`` at 64 x 32), and the policy invariant attention tile
(triton_backend.POLICY_ATTENTION, 64 rows, 4 warps) gave other bits than on every other NVIDIA GPU.
Every rule that a smaller config keeps the bits (triton_backend.same_bits_shrinks, the T4 tiles,
the shared memory fits) assumes one instruction family per GPU.

Fix: Triton's own switch ``DISABLE_MMA_V3`` (read by its AccelerateMatmul pass when it picks the
instruction, and one of its cache invalidating environment variables, so a binary built with it
never shares a cache entry with one built without it) is set while a Truestar kernel compiles for
sm_90, and only then:

* ``install`` wraps ``JITFunction._do_compile`` once (fpstrict.install calls it when Triton is
  imported, so no module that builds its own kernels needs a call): a compile of a JITFunction
  defined in a Truestar module (``PREFIXES``) for a cc 9.0 target runs inside ``held()``, so
  Triton's cache key, Truestar's index key (triton_index) and the shipped library's key (aotlib)
  all see the variable, as the AccelerateMatmul pass does. Kernels of other modules (the user's, torch.compile's) and
  every other GPU compile exactly as before, so no other architecture's binary changes.
* ``held()`` sets the variable for the duration of the compile, counted across threads, and puts
  the previous value back when the last Truestar compile ends.
* ``env_vars_for`` gives the cache invalidating variables a compile for a target sees (the worker
  processes of triton_procs and the ahead of time builds of nvaot apply them before they compile).

Cost: the H100 gives up ``wgmma`` throughput in Truestar's Triton kernels (Lumen's PTX GEMMs never
used it). Limit: a Triton kernel of another module compiled by another thread of the same process
while a Truestar sm_90 compile runs also sees the variable (its binary is then keyed with it, so it
is a consistent mma.sync binary, never a mixed one). ``TRUESTAR_HOPPER_WGMMA=1`` turns this off
(the H100 then gives its own bits, as before).
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Dict

ENV = "DISABLE_MMA_V3"
CC = 90
# Modules whose Triton kernels are Truestar's: the package, and the modules it generates and loads
# from its cache (kernel/compiler.py truestar_kernel_*, kernel/ozaki2.py ts_ozaki2_*,
# parallel/tree_kernel.py ts_tree_*, serve/logprob_kernel.py truestar_row_stats_*).
PREFIXES = ("truestar", "ts_")

_lock = threading.Lock()
_depth = 0
_prev = None
_installed = False


def enabled() -> bool:
    """False when TRUESTAR_HOPPER_WGMMA is 1, on, true or yes (sm_90 keeps Triton's choice)."""
    return os.environ.get("TRUESTAR_HOPPER_WGMMA", "0").strip().lower() not in ("1", "on", "true", "yes")


def wants(target) -> bool:
    """True for a CUDA compile target of compute capability 9.0 (a Triton GPUTarget, or an int)."""
    if not enabled():
        return False
    if isinstance(target, int):
        return target == CC
    backend = getattr(target, "backend", None)
    arch = getattr(target, "arch", None)
    return backend == "cuda" and arch == CC


def ours(fn) -> bool:
    """True for a JITFunction defined in a Truestar module (fixed or generated)."""
    mod = getattr(getattr(fn, "fn", None), "__module__", "") or ""
    return mod.startswith(PREFIXES)


@contextmanager
def held():
    """DISABLE_MMA_V3 set while the block runs (nested and concurrent uses share one setting)."""
    global _depth, _prev
    with _lock:
        if _depth == 0:
            _prev = os.environ.get(ENV)
            os.environ[ENV] = "1"
        _depth += 1
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0:
                if _prev is None:
                    os.environ.pop(ENV, None)
                else:
                    os.environ[ENV] = _prev


def env_vars_for(target) -> Dict[str, str]:
    """Triton's cache invalidating environment variables as a compile for ``target`` sees them."""
    from triton.compiler.compiler import get_cache_invalidating_env_vars
    if wants(target):
        with held():
            return dict(get_cache_invalidating_env_vars())
    return dict(get_cache_invalidating_env_vars())


def apply_env_vars(env_vars) -> None:
    """In a compile worker (one compile at a time): make the process environment say what
    ``env_vars`` (the caller's cache key) says about DISABLE_MMA_V3, so the binary matches its key."""
    v = dict(env_vars or {}).get(ENV)
    if v is None:
        os.environ.pop(ENV, None)
    else:
        os.environ[ENV] = str(v)


def _target_of(fn, args, kwargs):
    """The compile target of a JITFunction._do_compile call: the device's entry of fn.device_caches
    (Triton 3.6 to 3.9: kernel cache, key cache, target, backend, binder), else the active one."""
    device = kwargs.get("device", args[2] if len(args) > 2 else None)
    try:
        entry = fn.device_caches[device]
        for x in entry:
            if hasattr(x, "arch") and hasattr(x, "backend"):
                return x
    except Exception:  # noqa: BLE001
        pass
    from triton.runtime import driver
    return driver.active.get_current_target()


def wrap(orig):
    """``orig`` (JITFunction._do_compile) with Truestar's sm_90 compiles inside ``held()``."""
    if getattr(orig, "_truestar_hopper", False):
        return orig

    def _do_compile(self, *args, **kwargs):
        if ours(self):
            try:
                hop = wants(_target_of(self, args, kwargs))
            except Exception:  # noqa: BLE001 (no driver: Triton's own path)
                hop = False
            if hop:
                with held():
                    return orig(self, *args, **kwargs)
        return orig(self, *args, **kwargs)

    _do_compile._truestar_hopper = True
    _do_compile.__wrapped__ = orig
    return _do_compile


def install() -> bool:
    """Wrap JITFunction._do_compile once (Triton imported). True when the wrapper is in place."""
    global _installed
    if _installed:
        return True
    try:
        from triton.runtime.jit import JITFunction
    except Exception:  # noqa: BLE001 (no Triton: nothing compiles)
        return False
    with _lock:
        if not _installed:
            JITFunction._do_compile = wrap(JITFunction._do_compile)
            _installed = True
    return True
