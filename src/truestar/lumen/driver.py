"""A minimal CUDA driver binding (ctypes): load PTX with cuModuleLoadDataEx, launch with
cuLaunchKernel. Local to Lumen until the phase D driver layer (truestar.runtime.cuda) lands; the
surface is kept to what that layer will provide so the two can be unified.

The context is the device's primary context, the one the CUDA runtime (and so torch) uses:
pointers from torch tensors are valid in it and launches go on torch's current stream.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from typing import Dict, List, Optional, Sequence, Tuple

from .errors import DriverError

_lock = threading.Lock()
_lib = None
_ctx: Dict[int, ctypes.c_void_p] = {}

CU_JIT_INFO_LOG_BUFFER = 3
CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4
CU_JIT_ERROR_LOG_BUFFER = 5
CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
CU_JIT_OPTIMIZATION_LEVEL = 7
CU_FUNC_ATTRIBUTE_NUM_REGS = 4
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


def _load():
    global _lib
    if _lib is not None:
        return _lib
    names = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
    last = None
    for n in names:
        try:
            _lib = ctypes.WinDLL(n) if sys.platform == "win32" else ctypes.CDLL(n)
            break
        except OSError as e:
            last = e
    if _lib is None:
        raise DriverError("TS1604", f"CUDA driver library not found ({last})")
    L = _lib
    vp, i, u = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
    L.cuInit.argtypes = [u]
    L.cuDeviceGet.argtypes = [ctypes.POINTER(i), i]
    L.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(i), i, i]
    L.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(vp), i]
    L.cuCtxGetCurrent.argtypes = [ctypes.POINTER(vp)]
    L.cuCtxSetCurrent.argtypes = [vp]
    L.cuModuleLoadDataEx.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p, u,
                                     ctypes.POINTER(i), ctypes.POINTER(vp)]
    L.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
    L.cuModuleUnload.argtypes = [vp]
    L.cuFuncGetAttribute.argtypes = [ctypes.POINTER(i), i, vp]
    L.cuFuncSetAttribute.argtypes = [vp, i, i]
    L.cuLaunchKernel.argtypes = [vp, u, u, u, u, u, u, u, vp, ctypes.POINTER(vp), ctypes.POINTER(vp)]
    L.cuGetErrorString.argtypes = [i, ctypes.POINTER(ctypes.c_char_p)]
    _check(L.cuInit(0), "cuInit")
    return L


def _check(rc: int, what: str):
    if rc != 0:
        msg = ctypes.c_char_p()
        try:
            _lib.cuGetErrorString(rc, ctypes.byref(msg))
            text = msg.value.decode() if msg.value else ""
        except Exception:
            text = ""
        raise DriverError("TS1604", f"{what} failed: CUDA error {rc} {text}")


def available() -> bool:
    """True when the CUDA driver library loads."""
    try:
        _load()
        return True
    except Exception:
        return False


def ensure_context(device: int = 0) -> ctypes.c_void_p:
    """Make the device's primary context current on this thread (the runtime's context)."""
    L = _load()
    cur = ctypes.c_void_p()
    _check(L.cuCtxGetCurrent(ctypes.byref(cur)), "cuCtxGetCurrent")
    ctx = _ctx.get(device)
    if ctx is None:
        with _lock:
            ctx = _ctx.get(device)
            if ctx is None:
                dev = ctypes.c_int()
                _check(L.cuDeviceGet(ctypes.byref(dev), device), "cuDeviceGet")
                ctx = ctypes.c_void_p()
                _check(L.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
                _ctx[device] = ctx
    if cur.value != ctx.value:
        _check(L.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    return ctx


def device_attr(attr: int, device: int = 0) -> int:
    """A CUDA device attribute.

    Args:
        attr: the ``CU_DEVICE_ATTRIBUTE_*`` number.
        device: the device ordinal.

    Returns:
        The value.

    Raises:
        DriverError: TS1604 when the driver call fails.
    """
    L = _load()
    v = ctypes.c_int()
    _check(L.cuDeviceGetAttribute(ctypes.byref(v), attr, device), "cuDeviceGetAttribute")
    return v.value


# A device's compute capability and SM count never change while the process runs: read once per
# device (two driver queries per GEMM call were a fifth of its host time, 2026-12-04).
_arch: Dict[int, str] = {}
_sms: Dict[int, int] = {}


def arch(device: int = 0) -> str:
    """The device's arch, such as ``"sm_89"``, read once per device.

    Args:
        device: the device ordinal.

    Returns:
        The arch.
    """
    a = _arch.get(device)
    if a is None:
        a = f"sm_{device_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device)}" \
            f"{device_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device)}"
        _arch[device] = a
    return a


def sm_count(device: int = 0) -> int:
    """The device's multiprocessor count, read once per device.

    Args:
        device: the device ordinal.

    Returns:
        The count.
    """
    n = _sms.get(device)
    if n is None:
        n = _sms[device] = device_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device)
    return n


class Module:
    """A PTX module JIT compiled by the driver, and its functions."""

    def __init__(self, ptx, device: int = 0):
        """ptx: PTX text (JIT compiled by the driver) or bytes of a cubin image (loaded as is)."""
        L = _load()
        ensure_context(device)
        self.device = device
        self.handle = ctypes.c_void_p()
        log_size = 1 << 15
        err = ctypes.create_string_buffer(log_size)
        info = ctypes.create_string_buffer(log_size)
        opts = (ctypes.c_int * 4)(CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
                                  CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES)
        vals = (ctypes.c_void_p * 4)(ctypes.cast(err, ctypes.c_void_p), log_size,
                                     ctypes.cast(info, ctypes.c_void_p), log_size)
        data = ptx if isinstance(ptx, (bytes, bytearray)) else ptx.encode() + b"\0"
        rc = L.cuModuleLoadDataEx(ctypes.byref(self.handle), data, 4, opts, vals)
        if rc != 0:
            raise DriverError("TS1605", f"cuModuleLoadDataEx failed (CUDA error {rc}): "
                                        f"{err.value.decode(errors='replace').strip()}")
        self.info_log = info.value.decode(errors="replace")
        self._fns: Dict[str, ctypes.c_void_p] = {}

    def function(self, name: str) -> "Function":
        """A kernel function of this module, looked up once per name.

        Args:
            name: the kernel's entry name.

        Returns:
            The ``Function``.

        Raises:
            DriverError: TS1604 when there is no such function.
        """
        fn = self._fns.get(name)
        if fn is None:
            fn = ctypes.c_void_p()
            _check(_lib.cuModuleGetFunction(ctypes.byref(fn), self.handle, name.encode()),
                   f"cuModuleGetFunction({name})")
            self._fns[name] = fn
        return Function(fn, name)


class Function:
    """A CUDA kernel function handle with its name.

    Args:
        handle: the ``CUfunction``.
        name: the entry name.
    """
    def __init__(self, handle: ctypes.c_void_p, name: str):
        self.handle = handle
        self.name = name

    def attr(self, a: int) -> int:
        """A function attribute.

        Args:
            a: the ``CU_FUNC_ATTRIBUTE_*`` number.

        Returns:
            The value.

        Raises:
            DriverError: TS1604 when the driver call fails.
        """
        v = ctypes.c_int()
        _check(_lib.cuFuncGetAttribute(ctypes.byref(v), a, self.handle), "cuFuncGetAttribute")
        return v.value

    @property
    def num_regs(self) -> int:
        """Registers per thread the kernel uses."""
        return self.attr(CU_FUNC_ATTRIBUTE_NUM_REGS)

    @property
    def local_bytes(self) -> int:
        """Local (spill) memory per thread, in bytes."""
        return self.attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)

    def set_max_dynamic_smem(self, nbytes: int):
        """Allow the kernel up to ``nbytes`` of dynamic shared memory.

        Args:
            nbytes: the bytes.

        Raises:
            DriverError: TS1604 when the driver refuses.
        """
        _check(_lib.cuFuncSetAttribute(self.handle, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                       nbytes), "cuFuncSetAttribute")


class Launcher:
    """A prepared launch: parameter storage built once per signature (types), values updated per
    call. kinds: 'p' pointer (u64), 'i' s32."""

    def __init__(self, fn: Function, kinds: Sequence[str]):
        self.fn = fn
        self.slots = [ctypes.c_uint64(0) if k == "p" else ctypes.c_int32(0) for k in kinds]
        self.params = (ctypes.c_void_p * max(1, len(kinds)))(
            *[ctypes.cast(ctypes.byref(s), ctypes.c_void_p) for s in self.slots])

    def __call__(self, grid: Tuple[int, int, int], block: Tuple[int, int, int], values,
                 stream: int = 0, smem: int = 0):
        for s, v in zip(self.slots, values):
            s.value = v
        rc = _lib.cuLaunchKernel(self.fn.handle, grid[0], grid[1], grid[2], block[0], block[1],
                                 block[2], smem, stream or None, self.params, None)
        if rc != 0:
            _check(rc, f"cuLaunchKernel({self.fn.name})")
