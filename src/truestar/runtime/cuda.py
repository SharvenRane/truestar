"""Truestar's own binding to the CUDA driver API, through ctypes (no torch, no toolkit, no
cuda-python). docs/RUNTIME_NATIVE.md.

Only the driver library is needed: ``nvcuda.dll`` on Windows, ``libcuda.so.1`` on Linux, which
every NVIDIA driver installs. The floor is a driver for CUDA 12.0 or later (owner decision,
PHASE_D_DESIGN section 8); an older driver raises DriverUnavailable (TS1590).

Truestar uses the device's primary context, the same context Triton and any other library in the
process use, so pointers and streams are shared without translation.

    from truestar.runtime import cuda
    dev = cuda.device(0)
    ptr = dev.alloc(1 << 20)                 # raw device pointer (int)
    s = dev.stream()                         # Truestar's compute stream for this device
    cuda.copy_htod(ptr, host_array, s); s.synchronize()
    dev.free(ptr)

The table-driven ``Driver`` class is shared with the HIP binding in ``hip.py``.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_uint64, c_void_p
from typing import Dict, List, Optional, Sequence, Tuple

from .errors import DeviceOutOfMemory, DriverError, DriverUnavailable

MIN_DRIVER_VERSION = 12000          # CUDA 12.0

# driver enum values used here (CUDA driver API reference, cuda.h)
ATTR_MAX_THREADS_PER_BLOCK = 1
ATTR_MAX_SHARED_MEMORY_PER_BLOCK = 8
ATTR_WARP_SIZE = 10
ATTR_MULTIPROCESSOR_COUNT = 16
ATTR_COMPUTE_CAPABILITY_MAJOR = 75
ATTR_COMPUTE_CAPABILITY_MINOR = 76
ATTR_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
ATTR_MEMORY_POOLS_SUPPORTED = 115
STREAM_NON_BLOCKING = 1
EVENT_DISABLE_TIMING = 2
MEMHOSTALLOC_PORTABLE = 1
POINTER_ATTRIBUTE_MEMORY_TYPE = 2
MEMORYTYPE_HOST, MEMORYTYPE_DEVICE = 1, 2
FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
SUCCESS = 0
ERROR_OUT_OF_MEMORY = 2
ERROR_NOT_READY = 600

_P = POINTER
CUptr = c_uint64
_h = c_void_p   # opaque handles: contexts, streams, events, modules, functions

# name: (argtypes). Every entry returns a status code. "_v2" names are the current ABI.
_CUDA_TABLE: Dict[str, tuple] = {
    "cuInit": (c_uint,),
    "cuDriverGetVersion": (_P(c_int),),
    "cuDeviceGetCount": (_P(c_int),),
    "cuDeviceGet": (_P(c_int), c_int),
    "cuDeviceGetName": (c_char_p, c_int, c_int),
    "cuDeviceTotalMem_v2": (_P(c_size_t), c_int),
    "cuDeviceGetAttribute": (_P(c_int), c_int, c_int),
    "cuDevicePrimaryCtxRetain": (_P(_h), c_int),
    "cuDevicePrimaryCtxRelease_v2": (c_int,),
    "cuCtxSetCurrent": (_h,),
    "cuCtxGetCurrent": (_P(_h),),
    "cuCtxSynchronize": (),
    "cuMemGetInfo_v2": (_P(c_size_t), _P(c_size_t)),
    "cuMemAlloc_v2": (_P(CUptr), c_size_t),
    "cuMemFree_v2": (CUptr,),
    "cuMemAllocAsync": (_P(CUptr), c_size_t, _h),
    "cuMemFreeAsync": (CUptr, _h),
    "cuMemHostAlloc": (_P(c_void_p), c_size_t, c_uint),
    "cuMemFreeHost": (c_void_p,),
    "cuMemcpyHtoDAsync_v2": (CUptr, c_void_p, c_size_t, _h),
    "cuMemcpyDtoHAsync_v2": (c_void_p, CUptr, c_size_t, _h),
    "cuMemcpyDtoDAsync_v2": (CUptr, CUptr, c_size_t, _h),
    "cuMemsetD8Async": (CUptr, ctypes.c_ubyte, c_size_t, _h),
    "cuStreamCreate": (_P(_h), c_uint),
    "cuStreamDestroy_v2": (_h,),
    "cuStreamSynchronize": (_h,),
    "cuStreamQuery": (_h,),
    "cuStreamWaitEvent": (_h, _h, c_uint),
    "cuEventCreate": (_P(_h), c_uint),
    "cuEventDestroy_v2": (_h,),
    "cuEventRecord": (_h, _h),
    "cuEventSynchronize": (_h,),
    "cuEventQuery": (_h,),
    "cuEventElapsedTime": (_P(c_float), _h, _h),
    "cuModuleLoadData": (_P(_h), c_void_p),
    "cuModuleUnload": (_h,),
    "cuModuleGetFunction": (_P(_h), _h, c_char_p),
    "cuFuncSetAttribute": (_h, c_int, c_int),
    "cuLaunchKernel": (_h, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, _h,
                       _P(c_void_p), _P(c_void_p)),
    "cuPointerGetAttribute": (c_void_p, c_int, CUptr),
    "cuGetErrorName": (c_int, _P(c_char_p)),
}

_CUDA_LIBS = {"win32": ["nvcuda.dll"], "linux": ["libcuda.so.1", "libcuda.so"]}


class Driver:
    """A driver library loaded through ctypes. ``table`` maps our canonical names (the CUDA ones)
    to (library symbol, argtypes); calls go through ``call(name, *args)``, which raises
    DriverError (TS1591) or DeviceOutOfMemory (TS1592) on a non zero status."""

    def __init__(self, kind: str, lib, table: Dict[str, Tuple[str, tuple]], oom_status: int,
                 not_ready_status: int):
        self.kind = kind
        self.lib = lib
        self.oom_status = oom_status
        self.not_ready_status = not_ready_status
        self._fn = {}
        self.missing: List[str] = []
        for canon, (sym, argtypes) in table.items():
            try:
                f = getattr(lib, sym)
            except AttributeError:
                self.missing.append(canon)
                continue
            f.restype = c_int
            f.argtypes = list(argtypes)
            self._fn[canon] = f

    def has(self, name: str) -> bool:
        """True when the library exports the entry point of canonical name ``name``.

        Args:
            name: a canonical (CUDA) entry point name from the table.
        """
        return name in self._fn

    def raw(self, name: str, *args) -> int:
        """Call an entry point and return its status code without checking it.

        Args:
            name: a canonical (CUDA) entry point name from the table.
            *args: the ctypes arguments of the entry point.

        Returns:
            The driver status code.

        Raises:
            DriverUnavailable: TS1590 when the library lacks the entry point.
        """
        f = self._fn.get(name)
        if f is None:
            raise DriverUnavailable("TS1590", f"{self.kind} driver has no entry point for {name}")
        return f(*args)

    def call(self, name: str, *args) -> None:
        """Call an entry point and raise through ``fail`` on a non zero status.

        Args:
            name: a canonical (CUDA) entry point name from the table.
            *args: the ctypes arguments of the entry point.

        Raises:
            DriverUnavailable: TS1590 when the library lacks the entry point.
            DeviceOutOfMemory: TS1592 when the status is the out of memory status.
            DriverError: TS1591 for any other non zero status.
        """
        st = self.raw(name, *args)
        if st != SUCCESS:
            self.fail(name, st)

    def error_name(self, status: int) -> str:
        """The driver's name for a status (cuGetErrorName), or "status N" when unavailable.

        Args:
            status: a driver status code.
        """
        if self.has("cuGetErrorName"):
            p = c_char_p()
            if self.raw("cuGetErrorName", status, byref(p)) == SUCCESS and p.value:
                return p.value.decode()
        return f"status {status}"

    def fail(self, name: str, status: int):
        """Raise the exception for a failed call; never returns.

        Args:
            name: the entry point that failed, used in the message.
            status: the non zero status it returned.

        Raises:
            DeviceOutOfMemory: TS1592 when ``status`` is ``oom_status``.
            DriverError: TS1591 otherwise, carrying the status and its name.
        """
        nm = self.error_name(status)
        if status == self.oom_status:
            raise DeviceOutOfMemory("TS1592", f"{name}: {nm} (device out of memory)")
        raise DriverError("TS1591", f"{name} failed: {nm}", status=status, name=nm)


_lock = threading.RLock()
_driver: Optional[Driver] = None
_driver_error: Optional[Exception] = None


def _load_cuda() -> Driver:
    names = _CUDA_LIBS.get(sys.platform, ["libcuda.so.1"])
    if os.environ.get("TRUESTAR_CUDA_LIBRARY"):
        names = [os.environ["TRUESTAR_CUDA_LIBRARY"]]
    lib, last = None, None
    for n in names:
        try:
            lib = ctypes.CDLL(n)
            break
        except OSError as e:
            last = e
    if lib is None:
        raise DriverUnavailable("TS1590", f"the CUDA driver library ({', '.join(names)}) was not found: {last}")
    table = {k: (k, v) for k, v in _CUDA_TABLE.items()}
    drv = Driver("CUDA", lib, table, ERROR_OUT_OF_MEMORY, ERROR_NOT_READY)
    needed = [n for n in _CUDA_TABLE if n not in ("cuMemAllocAsync", "cuMemFreeAsync", "cuFuncSetAttribute")]
    lacking = [n for n in needed if not drv.has(n)]
    if lacking:
        raise DriverUnavailable("TS1590", f"the CUDA driver lacks {', '.join(lacking)}; a driver for CUDA "
                                          f"{MIN_DRIVER_VERSION // 1000}.0 or later is required")
    drv.call("cuInit", 0)
    v = c_int()
    drv.call("cuDriverGetVersion", byref(v))
    if v.value < MIN_DRIVER_VERSION:
        raise DriverUnavailable("TS1590", f"the CUDA driver supports CUDA {v.value // 1000}.{v.value % 1000 // 10}; "
                                          f"Truestar needs {MIN_DRIVER_VERSION // 1000}.0 or later")
    drv.version = v.value
    return drv


def driver() -> Driver:
    """The loaded and initialized CUDA driver (raises DriverUnavailable, TS1590)."""
    global _driver, _driver_error
    if _driver is not None:
        return _driver
    with _lock:
        if _driver is None:
            if _driver_error is not None:
                raise _driver_error
            try:
                _driver = _load_cuda()
            except DriverUnavailable as e:
                _driver_error = e
                raise
            except DriverError as e:     # cuInit failed: no device, or a broken install
                _driver_error = DriverUnavailable("TS1590", f"the CUDA driver did not initialize: {e}")
                raise _driver_error from None
    return _driver


def is_available() -> bool:
    """True when the driver loads and reports at least 1 device; False on DriverUnavailable."""
    try:
        return device_count() > 0
    except DriverUnavailable:
        return False


def device_count() -> int:
    """The number of CUDA devices the driver reports (raises DriverUnavailable, TS1590)."""
    d = driver()
    n = c_int()
    d.call("cuDeviceGetCount", byref(n))
    return n.value


def driver_version() -> Tuple[int, int]:
    """The CUDA version the driver supports as (major, minor), for example (12, 4)."""
    v = driver().version
    return v // 1000, v % 1000 // 10


# ------------------------------------------------------------------------------------- devices

_devices: Dict[int, "CudaDevice"] = {}
_tls = threading.local()


class CudaDevice:
    """One GPU and its primary context. Holds Truestar's compute and copy streams."""

    kind = "cuda"

    def __init__(self, index: int, drv: Driver):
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
        self.capability = (self.attribute(ATTR_COMPUTE_CAPABILITY_MAJOR),
                           self.attribute(ATTR_COMPUTE_CAPABILITY_MINOR))
        self.sm_count = self.attribute(ATTR_MULTIPROCESSOR_COUNT)
        self.warp_size = self.attribute(ATTR_WARP_SIZE)
        self.max_threads_per_block = self.attribute(ATTR_MAX_THREADS_PER_BLOCK)
        self.shared_per_block = self.attribute(ATTR_MAX_SHARED_MEMORY_PER_BLOCK)
        self.shared_per_block_optin = self.attribute(ATTR_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
        ctx = c_void_p()
        drv.call("cuDevicePrimaryCtxRetain", byref(ctx), self.handle)
        self.context = ctx.value
        self._compute: Optional[Stream] = None
        self._copy: Optional[Stream] = None
        self._stream_lock = threading.Lock()

    def __repr__(self):
        return f"CudaDevice({self.index}, {self.name!r}, sm_{self.capability[0]}{self.capability[1]})"

    def attribute(self, attr: int) -> int:
        """A device attribute (cuDeviceGetAttribute).

        Args:
            attr: the CUdevice_attribute value, one of the ATTR_ constants.

        Returns:
            The attribute's value.
        """
        v = c_int()
        self.drv.call("cuDeviceGetAttribute", byref(v), attr, self.handle)
        return v.value

    def activate(self) -> None:
        """Make this device's primary context current on the calling thread (cheap when it is)."""
        if getattr(_tls, "ctx", None) == self.context:
            return
        self.drv.call("cuCtxSetCurrent", c_void_p(self.context))
        _tls.ctx = self.context

    # memory
    def alloc(self, nbytes: int) -> int:
        """Raw device memory (cuMemAlloc, 256 byte aligned by the driver). Free with free()."""
        self.activate()
        p = CUptr()
        self.drv.call("cuMemAlloc_v2", byref(p), max(int(nbytes), 1))
        return p.value

    def free(self, ptr: int) -> None:
        """Free memory from ``alloc`` (cuMemFree).

        Args:
            ptr: the device pointer returned by ``alloc``.
        """
        self.activate()
        self.drv.call("cuMemFree_v2", CUptr(ptr))

    def alloc_async(self, nbytes: int, stream: "Stream") -> int:
        """Stream ordered device memory (cuMemAllocAsync); at least 1 byte is asked for.

        Args:
            nbytes: bytes to allocate.
            stream: the stream the allocation is ordered on.

        Returns:
            The device pointer as an int.

        Raises:
            DriverUnavailable: TS1590 when the driver lacks cuMemAllocAsync.
        """
        self.activate()
        p = CUptr()
        self.drv.call("cuMemAllocAsync", byref(p), max(int(nbytes), 1), c_void_p(stream.handle))
        return p.value

    def free_async(self, ptr: int, stream: "Stream") -> None:
        """Stream ordered free (cuMemFreeAsync).

        Args:
            ptr: the device pointer to free.
            stream: the stream the free is ordered on.

        Raises:
            DriverUnavailable: TS1590 when the driver lacks cuMemFreeAsync.
        """
        self.activate()
        self.drv.call("cuMemFreeAsync", CUptr(ptr), c_void_p(stream.handle))

    def mem_info(self) -> Tuple[int, int]:
        """(free bytes, total bytes) as the driver sees them now."""
        self.activate()
        f, t = c_size_t(), c_size_t()
        self.drv.call("cuMemGetInfo_v2", byref(f), byref(t))
        return f.value, t.value

    def synchronize(self) -> None:
        """Block the host until all work in this device's primary context has completed."""
        self.activate()
        self.drv.call("cuCtxSynchronize")

    # streams
    def stream(self) -> "Stream":
        """Truestar's compute stream for this device (non blocking, created once)."""
        if self._compute is None:
            with self._stream_lock:
                if self._compute is None:
                    self._compute = Stream(self)
        return self._compute

    def copy_stream(self) -> "Stream":
        """Truestar's copy stream for this device (non blocking, created once)."""
        if self._copy is None:
            with self._stream_lock:
                if self._copy is None:
                    self._copy = Stream(self)
        return self._copy

    def new_stream(self) -> "Stream":
        """A new non blocking stream owned by the caller (destroyed when collected)."""
        return Stream(self)

    def event(self, timing: bool = False) -> "Event":
        """A new event on this device.

        Args:
            timing: True to create the event with timing, so ``elapsed_ms`` works.

        Returns:
            The Event.
        """
        return Event(self, timing=timing)

    def load_module(self, image: bytes) -> "Module":
        """Load a PTX (NUL terminated text) or cubin image into this device's context."""
        return Module(self, image)


def device(index: int = 0) -> CudaDevice:
    """The CudaDevice of ``index``, created once per process and cached.

    Args:
        index: the device ordinal, 0 by default.

    Returns:
        The cached CudaDevice.

    Raises:
        DriverUnavailable: TS1590 when the driver cannot be loaded.
        DriverError: TS1591 when ``index`` is outside [0, device_count()).
    """
    d = _devices.get(index)
    if d is None:
        drv = driver()
        with _lock:
            d = _devices.get(index)
            if d is None:
                n = device_count()
                if not 0 <= index < n:
                    raise DriverError("TS1591", f"CUDA device {index} does not exist ({n} visible)")
                d = CudaDevice(index, drv)
                _devices[index] = d
    return d


def _alive() -> bool:
    return not sys.is_finalizing()


class Stream:
    """A non blocking CUDA stream. ``handle`` is the CUstream as an int (what Triton's launcher
    takes)."""

    def __init__(self, dev: CudaDevice, handle: Optional[int] = None):
        self.device = dev
        self.owned = handle is None
        if handle is None:
            dev.activate()
            h = c_void_p()
            dev.drv.call("cuStreamCreate", byref(h), STREAM_NON_BLOCKING)
            handle = h.value
        self.handle = int(handle or 0)

    def __repr__(self):
        return f"Stream(cuda:{self.device.index}, 0x{self.handle:x})"

    def synchronize(self) -> None:
        """Block the host until all work on this stream has completed."""
        self.device.activate()
        self.device.drv.call("cuStreamSynchronize", c_void_p(self.handle))

    def query(self) -> bool:
        """True when all work on the stream has completed."""
        self.device.activate()
        st = self.device.drv.raw("cuStreamQuery", c_void_p(self.handle))
        if st == SUCCESS:
            return True
        if st == ERROR_NOT_READY:
            return False
        self.device.drv.fail("cuStreamQuery", st)

    def wait(self, event: "Event") -> None:
        """Work submitted to this stream after this call waits for ``event``."""
        self.device.activate()
        self.device.drv.call("cuStreamWaitEvent", c_void_p(self.handle), c_void_p(event.handle), 0)

    def record(self, event: Optional["Event"] = None) -> "Event":
        """Record an event at the current end of this stream.

        Args:
            event: the event to record; None creates a new one without timing.

        Returns:
            The recorded Event.
        """
        ev = event or Event(self.device)
        ev.record(self)
        return ev

    def __del__(self):
        try:      # at interpreter exit module globals may already be gone: never raise here
            if self.owned and self.handle and _alive():
                self.device.activate()
                self.device.drv.raw("cuStreamDestroy_v2", c_void_p(self.handle))
        except Exception:
            pass


class Event:
    """A CUDA event. Created without timing unless asked (cheaper record and wait)."""

    def __init__(self, dev: CudaDevice, timing: bool = False):
        self.device = dev
        dev.activate()
        h = c_void_p()
        dev.drv.call("cuEventCreate", byref(h), 0 if timing else EVENT_DISABLE_TIMING)
        self.handle = h.value
        self.timing = timing
        self.recorded = False

    def record(self, stream: Stream) -> "Event":
        """Record this event on ``stream`` and set ``recorded``.

        Args:
            stream: the stream whose current work the event marks.

        Returns:
            This event.
        """
        self.device.activate()
        self.device.drv.call("cuEventRecord", c_void_p(self.handle), c_void_p(stream.handle))
        self.recorded = True
        return self

    def synchronize(self) -> None:
        """Block the host until the work this event marks has completed (also named ``wait``)."""
        self.device.activate()
        self.device.drv.call("cuEventSynchronize", c_void_p(self.handle))

    wait = synchronize

    def query(self) -> bool:
        """True when the work this event marks has completed, False when it is still running.

        Raises:
            DriverError: TS1591 when the driver returns any other status.
        """
        self.device.activate()
        st = self.device.drv.raw("cuEventQuery", c_void_p(self.handle))
        if st == SUCCESS:
            return True
        if st == ERROR_NOT_READY:
            return False
        self.device.drv.fail("cuEventQuery", st)

    def elapsed_ms(self, end: "Event") -> float:
        """Milliseconds from this event to ``end`` (cuEventElapsedTime); both need timing.

        Args:
            end: the later event.

        Returns:
            The elapsed time in milliseconds.
        """
        ms = c_float()
        self.device.drv.call("cuEventElapsedTime", byref(ms), c_void_p(self.handle), c_void_p(end.handle))
        return ms.value

    def __del__(self):
        try:
            if self.handle and _alive():
                self.device.activate()
                self.device.drv.raw("cuEventDestroy_v2", c_void_p(self.handle))
        except Exception:
            pass


# ----------------------------------------------------------------------------- transfers

def _host_ptr(arr) -> int:
    """Address of a C contiguous NumPy array (or a bytes like object with a buffer)."""
    import numpy as np
    a = arr if isinstance(arr, np.ndarray) else np.frombuffer(arr, dtype=np.uint8)
    if not a.flags.c_contiguous:
        raise ValueError("[TS1593] host buffer must be C contiguous")
    return a.ctypes.data


def copy_htod(dst: int, src, stream: Stream, nbytes: Optional[int] = None) -> None:
    """Host to device, enqueued on ``stream``. ``src`` must stay alive and unchanged until the
    stream reaches the copy (pageable memory is copied by the driver before the call returns for
    small sizes only; callers that reuse the host buffer synchronize first)."""
    import numpy as np
    a = src if isinstance(src, np.ndarray) else np.frombuffer(src, dtype=np.uint8)
    n = a.nbytes if nbytes is None else int(nbytes)
    stream.device.activate()
    stream.device.drv.call("cuMemcpyHtoDAsync_v2", CUptr(dst), c_void_p(_host_ptr(a)), n, c_void_p(stream.handle))


def copy_dtoh(dst, src: int, stream: Stream, nbytes: Optional[int] = None) -> None:
    """Device to host, enqueued on ``stream``; the host bytes are valid only after the stream (or
    an event recorded after this call) completes."""
    n = dst.nbytes if nbytes is None else int(nbytes)
    stream.device.activate()
    stream.device.drv.call("cuMemcpyDtoHAsync_v2", c_void_p(_host_ptr(dst)), CUptr(src), n, c_void_p(stream.handle))


def copy_dtod(dst: int, src: int, nbytes: int, stream: Stream) -> None:
    """Device to device copy, enqueued on ``stream``.

    Args:
        dst: the destination device pointer.
        src: the source device pointer.
        nbytes: bytes to copy.
        stream: the stream the copy is enqueued on.
    """
    stream.device.activate()
    stream.device.drv.call("cuMemcpyDtoDAsync_v2", CUptr(dst), CUptr(src), int(nbytes), c_void_p(stream.handle))


def memset8(dst: int, value: int, nbytes: int, stream: Stream) -> None:
    """Set ``nbytes`` bytes at ``dst`` to a byte value, enqueued on ``stream``.

    Args:
        dst: the destination device pointer.
        value: the byte value; its low 8 bits are used.
        nbytes: bytes to set.
        stream: the stream the memset is enqueued on.
    """
    stream.device.activate()
    stream.device.drv.call("cuMemsetD8Async", CUptr(dst), ctypes.c_ubyte(value & 0xFF), int(nbytes),
                           c_void_p(stream.handle))


def pointer_is_device(ptr: int) -> bool:
    """True when the driver knows ``ptr`` as device memory (what Triton's launcher checks)."""
    d = driver()
    v = c_uint()
    st = d.raw("cuPointerGetAttribute", byref(v), POINTER_ATTRIBUTE_MEMORY_TYPE, CUptr(ptr))
    return st == SUCCESS and v.value == MEMORYTYPE_DEVICE


class PinnedBuffer:
    """Page locked host memory (cuMemHostAlloc), viewable as a NumPy uint8 array."""

    def __init__(self, dev: CudaDevice, nbytes: int):
        import numpy as np
        dev.activate()
        p = c_void_p()
        dev.drv.call("cuMemHostAlloc", byref(p), max(int(nbytes), 1), MEMHOSTALLOC_PORTABLE)
        self.device = dev
        self.ptr = p.value
        self.nbytes = int(nbytes)
        self.array = np.ctypeslib.as_array((ctypes.c_uint8 * max(self.nbytes, 1)).from_address(self.ptr))[:self.nbytes]

    def __del__(self):
        try:
            if self.ptr and _alive():
                self.device.drv.raw("cuMemFreeHost", c_void_p(self.ptr))
        except Exception:
            pass


# ------------------------------------------------------------------------------- modules

class Module:
    """A PTX or cubin image loaded into a device's context (cuModuleLoadData), unloaded when
    collected. PTX text without a trailing NUL gets one appended."""

    def __init__(self, dev: CudaDevice, image: bytes):
        if isinstance(image, str):
            image = image.encode()
        if not image.endswith(b"\0") and image[:4] != b"\x7fELF":
            image = image + b"\0"        # PTX text must be NUL terminated
        self.device = dev
        self._image = ctypes.create_string_buffer(image, len(image))
        dev.activate()
        h = c_void_p()
        dev.drv.call("cuModuleLoadData", byref(h), ctypes.cast(self._image, c_void_p))
        self.handle = h.value
        self._funcs: Dict[str, Function] = {}

    def function(self, name: str) -> "Function":
        """The kernel ``name`` in this module (cuModuleGetFunction), cached per name.

        Args:
            name: the kernel's symbol name.

        Returns:
            The Function.

        Raises:
            DriverError: TS1591 when the module has no such kernel.
        """
        f = self._funcs.get(name)
        if f is None:
            self.device.activate()
            h = c_void_p()
            self.device.drv.call("cuModuleGetFunction", byref(h), c_void_p(self.handle), name.encode())
            f = Function(self, name, h.value)
            self._funcs[name] = f
        return f

    def __del__(self):
        try:
            if self.handle and _alive():
                self.device.activate()
                self.device.drv.raw("cuModuleUnload", c_void_p(self.handle))
        except Exception:
            pass


_ARG_TYPES = {"ptr": c_uint64, "u64": c_uint64, "i64": ctypes.c_int64, "i32": c_int, "u32": c_uint,
              "f32": c_float, "f64": ctypes.c_double}


class Function:
    """A kernel of a Module: its name and CUfunction handle, launched with ``launch``."""

    def __init__(self, module: Module, name: str, handle: int):
        self.module = module
        self.name = name
        self.handle = handle

    def launch(self, grid: Sequence[int], block: Sequence[int], args: Sequence[Tuple[str, object]],
               stream: Stream, shared: int = 0) -> None:
        """Launch with ``args`` as (type, value) pairs, type one of ptr u64 i64 i32 u32 f32 f64.
        A pointer may be an int or any object with data_ptr()."""
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        vals = []
        for ty, v in args:
            if ty == "ptr" and not isinstance(v, int):
                v = v.data_ptr()
            vals.append(_ARG_TYPES[ty](v))
        params = (c_void_p * max(len(vals), 1))(*[ctypes.cast(byref(v), c_void_p) for v in vals])
        dev = self.module.device
        dev.activate()
        if shared > 48 * 1024 and dev.drv.has("cuFuncSetAttribute"):
            dev.drv.call("cuFuncSetAttribute", c_void_p(self.handle), FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                         int(shared))
        dev.drv.call("cuLaunchKernel", c_void_p(self.handle), g[0], g[1], g[2], b[0], b[1], b[2], int(shared),
                     c_void_p(stream.handle), params, None)
