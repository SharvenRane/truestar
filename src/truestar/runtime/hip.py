"""AMD HIP binding of the torch free runtime: UNVERIFIED (owner decision 3, PHASE_D_DESIGN section 8).

Written alongside the CUDA binding and never run on an AMD GPU: no AMD machine or credit exists yet.
Every entry point name and argument list below follows the HIP runtime's driver style API
(``amdhip64.dll`` on Windows, ``libamdhip64.so`` on Linux), which mirrors the CUDA driver API one to
one for what Truestar uses; the enum values (out of memory 2, not ready 600, non blocking stream 1,
event without timing 2, portable pinned memory 1) are taken to equal CUDA's. Until a test on real
hardware passes, ``hip.device()`` warns (HipUnverifiedWarning) and nothing else in Truestar calls
this module. Device attributes (SM count, shared memory) are not mapped: their HIP enum values differ
from CUDA's and were not checked, so ``sm_count`` and ``capability`` stay None.

The device, stream, event, pinned memory and module classes are cuda.py's, driven by this table.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import warnings
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_uint64, c_void_p
from typing import Dict, Optional

from . import cuda as _cu
from .errors import DriverError, DriverUnavailable

_P = POINTER
_h = c_void_p


class HipUnverifiedWarning(UserWarning):
    """Warned when the HIP binding is used: it is written but not verified on AMD hardware."""
    pass


# canonical (CUDA) name -> (HIP symbol, argtypes)
_HIP_TABLE: Dict[str, tuple] = {
    "cuInit": ("hipInit", (c_uint,)),
    "cuDriverGetVersion": ("hipDriverGetVersion", (_P(c_int),)),
    "cuDeviceGetCount": ("hipGetDeviceCount", (_P(c_int),)),
    "cuDeviceGet": ("hipDeviceGet", (_P(c_int), c_int)),
    "cuDeviceGetName": ("hipDeviceGetName", (c_char_p, c_int, c_int)),
    "cuDeviceTotalMem_v2": ("hipDeviceTotalMem", (_P(c_size_t), c_int)),
    "cuDevicePrimaryCtxRetain": ("hipDevicePrimaryCtxRetain", (_P(_h), c_int)),
    "cuCtxSetCurrent": ("hipCtxSetCurrent", (_h,)),
    "cuCtxSynchronize": ("hipDeviceSynchronize", ()),
    "cuMemGetInfo_v2": ("hipMemGetInfo", (_P(c_size_t), _P(c_size_t))),
    "cuMemAlloc_v2": ("hipMalloc", (_P(c_uint64), c_size_t)),
    "cuMemFree_v2": ("hipFree", (c_uint64,)),
    "cuMemAllocAsync": ("hipMallocAsync", (_P(c_uint64), c_size_t, _h)),
    "cuMemFreeAsync": ("hipFreeAsync", (c_uint64, _h)),
    "cuMemHostAlloc": ("hipHostMalloc", (_P(c_void_p), c_size_t, c_uint)),
    "cuMemFreeHost": ("hipHostFree", (c_void_p,)),
    "cuMemcpyHtoDAsync_v2": ("hipMemcpyHtoDAsync", (c_uint64, c_void_p, c_size_t, _h)),
    "cuMemcpyDtoHAsync_v2": ("hipMemcpyDtoHAsync", (c_void_p, c_uint64, c_size_t, _h)),
    "cuMemcpyDtoDAsync_v2": ("hipMemcpyDtoDAsync", (c_uint64, c_uint64, c_size_t, _h)),
    "cuMemsetD8Async": ("hipMemsetD8Async", (c_uint64, ctypes.c_ubyte, c_size_t, _h)),
    "cuStreamCreate": ("hipStreamCreateWithFlags", (_P(_h), c_uint)),
    "cuStreamDestroy_v2": ("hipStreamDestroy", (_h,)),
    "cuStreamSynchronize": ("hipStreamSynchronize", (_h,)),
    "cuStreamQuery": ("hipStreamQuery", (_h,)),
    "cuStreamWaitEvent": ("hipStreamWaitEvent", (_h, _h, c_uint)),
    "cuEventCreate": ("hipEventCreateWithFlags", (_P(_h), c_uint)),
    "cuEventDestroy_v2": ("hipEventDestroy", (_h,)),
    "cuEventRecord": ("hipEventRecord", (_h, _h)),
    "cuEventSynchronize": ("hipEventSynchronize", (_h,)),
    "cuEventQuery": ("hipEventQuery", (_h,)),
    "cuEventElapsedTime": ("hipEventElapsedTime", (_P(c_float), _h, _h)),
    "cuModuleLoadData": ("hipModuleLoadData", (_P(_h), c_void_p)),
    "cuModuleUnload": ("hipModuleUnload", (_h,)),
    "cuModuleGetFunction": ("hipModuleGetFunction", (_P(_h), _h, c_char_p)),
    "cuLaunchKernel": ("hipModuleLaunchKernel", (_h, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, _h,
                                                 _P(c_void_p), _P(c_void_p))),
}

_HIP_LIBS = {"win32": ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"],
             "linux": ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"]}


class HipDriver(_cu.Driver):
    """The driver binding over the HIP runtime, with the CUDA driver's call names mapped to HIP."""
    def error_name(self, status: int) -> str:
        """The HIP name of a status code, or ``status <n>`` when the runtime has no name for it.

        Args:
            status: the status code.
        """
        f = getattr(self.lib, "hipGetErrorName", None)
        if f is not None:
            f.restype, f.argtypes = c_char_p, [c_int]
            s = f(status)
            if s:
                return s.decode()
        return f"status {status}"


_lock = threading.RLock()
_driver: Optional[HipDriver] = None
_devices: Dict[int, "HipDevice"] = {}


def driver() -> HipDriver:
    """The HIP driver, loaded and initialized once (``TRUESTAR_HIP_LIBRARY`` names the library).

    Returns:
        The ``HipDriver``.

    Raises:
        DriverUnavailable: TS1590 when the library is missing or lacks a needed symbol.
    """
    global _driver
    if _driver is not None:
        return _driver
    with _lock:
        if _driver is None:
            names = _HIP_LIBS.get(sys.platform, ["libamdhip64.so"])
            if os.environ.get("TRUESTAR_HIP_LIBRARY"):
                names = [os.environ["TRUESTAR_HIP_LIBRARY"]]
            lib, last = None, None
            for n in names:
                try:
                    lib = ctypes.CDLL(n)
                    break
                except OSError as e:
                    last = e
            if lib is None:
                raise DriverUnavailable("TS1590", f"the HIP runtime ({', '.join(names)}) was not found: {last}")
            drv = HipDriver("HIP", lib, _HIP_TABLE, oom_status=2, not_ready_status=600)
            if drv.missing:
                raise DriverUnavailable("TS1590", f"the HIP runtime lacks {', '.join(drv.missing)}")
            drv.call("cuInit", 0)
            v = c_int()
            drv.call("cuDriverGetVersion", byref(v))
            drv.version = v.value
            _driver = drv
    return _driver


class HipDevice(_cu.CudaDevice):
    """A HIP device: its name and total memory, read once.

    Args:
        index: the device ordinal.
        drv: the driver.
    """
    kind = "hip"

    def __init__(self, index: int, drv: HipDriver):    # noqa: D401 (no attribute queries: unverified)
        self.index = index
        self.drv = drv
        h = c_int()
        drv.call("cuDeviceGet", byref(h), index)
        self.handle = h.value
        buf = ctypes.create_string_buffer(256)
        drv.call("cuDeviceGetName", buf, 256, self.handle)
        self.name = buf.value.decode(errors="replace")
        tm = c_size_t()
        drv.call("cuDeviceTotalMem_v2", byref(tm), self.handle)
        self.total_memory = tm.value
        self.capability = None
        self.sm_count = None
        self.warp_size = None
        self.max_threads_per_block = None
        self.shared_per_block = None
        self.shared_per_block_optin = None
        ctx = c_void_p()
        drv.call("cuDevicePrimaryCtxRetain", byref(ctx), self.handle)
        self.context = ctx.value
        self._compute = None
        self._copy = None
        self._stream_lock = threading.Lock()

    def attribute(self, attr: int) -> int:
        """Refused: HIP device attributes are not mapped.

        Args:
            attr: the attribute number.

        Raises:
            DriverError: TS1591 always.
        """
        raise DriverError("TS1591", "HIP device attributes are not mapped (unverified binding)")


def device(index: int = 0) -> HipDevice:
    """The HIP device ``index``, created once; warns ``HipUnverifiedWarning``.

    Args:
        index: the device ordinal.

    Returns:
        The ``HipDevice``.

    Raises:
        DriverUnavailable: TS1590 when the HIP runtime is missing.
        DriverError: TS1591 when there is no such device.
    """
    warnings.warn("the HIP binding is written but unverified on AMD hardware (docs/RUNTIME_NATIVE.md)",
                  HipUnverifiedWarning, stacklevel=2)
    d = _devices.get(index)
    if d is None:
        drv = driver()
        with _lock:
            d = _devices.get(index)
            if d is None:
                n = c_int()
                drv.call("cuDeviceGetCount", byref(n))
                if not 0 <= index < n.value:
                    raise DriverError("TS1591", f"HIP device {index} does not exist ({n.value} visible)")
                d = HipDevice(index, drv)
                _devices[index] = d
    return d


def is_available() -> bool:
    """True when the HIP runtime loads and sees at least one device."""
    try:
        drv = driver()
        n = c_int()
        return drv.raw("cuDeviceGetCount", byref(n)) == 0 and n.value > 0
    except DriverUnavailable:
        return False
