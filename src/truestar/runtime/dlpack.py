"""DLPack exchange for runtime Tensors, both ways, zero copy, written on ctypes (no torch).
docs/RUNTIME_NATIVE.md, design 2.9.

Export: ``Tensor.__dlpack__(stream=, max_version=, dl_device=, copy=)`` returns a capsule holding a
``DLManagedTensorVersioned`` when the consumer asks for version 1 or later, else a legacy
``DLManagedTensor``. The capsule keeps the Tensor (and so its memory) alive until the consumer
calls the deleter. On CUDA the consumer's stream is made to wait for the tensor's ``ready`` event;
with no stream the producing work is waited for on the host.

Import: ``from_dlpack(x)`` accepts any object with ``__dlpack__`` (NumPy, PyTorch, CuPy, JAX, ...)
or a raw capsule and returns a Tensor that borrows the producer's memory (pointer equality, no
copy). The capsule is renamed "used_..." as the protocol asks, and the producer's deleter runs when
the Tensor's buffer is released. Refused with DLPackExchangeError (TS1594): lanes other than 1,
dtypes without a runtime DType, negative strides, devices other than CPU, CUDA host or CUDA.

Layouts follow dlpack.h 1.3: DLDevice (int32 type, int32 id), DLDataType (uint8 code, uint8 bits,
uint16 lanes), DLTensor (data, device, ndim, dtype, shape, strides, byte_offset), the legacy
managed tensor (dl_tensor, manager_ctx, deleter) and the versioned one (version, manager_ctx,
deleter, flags, dl_tensor).
"""

from __future__ import annotations

import ctypes
import threading
from ctypes import POINTER, Structure, c_char_p, c_int, c_int32, c_int64, c_uint8, c_uint16, c_uint32, c_uint64, c_void_p
from typing import Dict, Optional, Tuple

import numpy as np

from .errors import DLPackExchangeError
from .tensor import Buffer, Device, Tensor, contiguous_strides, from_dlpack_dtype

KDL_CPU, KDL_CUDA, KDL_CUDA_HOST, KDL_ROCM = 1, 2, 3, 10
FLAG_READ_ONLY = 1 << 0
FLAG_IS_COPIED = 1 << 1
VERSION = (1, 0)          # what this module produces and fully understands


class DLDevice(Structure):
    """The DLPack ``DLDevice`` struct: device type and id."""
    _fields_ = [("device_type", c_int32), ("device_id", c_int32)]


class DLDataType(Structure):
    """The DLPack ``DLDataType`` struct: type code, bits and lanes."""
    _fields_ = [("code", c_uint8), ("bits", c_uint8), ("lanes", c_uint16)]


class DLTensor(Structure):
    """The DLPack ``DLTensor`` struct: data pointer, device, dims, dtype, shape, strides and byte offset."""
    _fields_ = [("data", c_void_p), ("device", DLDevice), ("ndim", c_int32), ("dtype", DLDataType),
                ("shape", POINTER(c_int64)), ("strides", POINTER(c_int64)), ("byte_offset", c_uint64)]


class DLManagedTensor(Structure):
    """The legacy DLPack ``DLManagedTensor`` struct: a tensor, its manager context and deleter."""
    pass


DELETER = ctypes.CFUNCTYPE(None, c_void_p)
DLManagedTensor._fields_ = [("dl_tensor", DLTensor), ("manager_ctx", c_void_p), ("deleter", DELETER)]


class DLPackVersion(Structure):
    """The DLPack version struct: major and minor."""
    _fields_ = [("major", c_uint32), ("minor", c_uint32)]


class DLManagedTensorVersioned(Structure):
    """The versioned DLPack ``DLManagedTensorVersioned`` struct: version, manager context, deleter,
    flags and tensor.
    """
    _fields_ = [("version", DLPackVersion), ("manager_ctx", c_void_p), ("deleter", DELETER),
                ("flags", c_uint64), ("dl_tensor", DLTensor)]


# capsule API, raw pointer forms (safe inside a capsule destructor: no new references)
_api = ctypes.pythonapi
_CAP_DESTRUCTOR = ctypes.CFUNCTYPE(None, c_void_p)
_PyCapsule_New = ctypes.PYFUNCTYPE(ctypes.py_object, c_void_p, c_char_p, _CAP_DESTRUCTOR)(("PyCapsule_New", _api))
_PyCapsule_IsValid = ctypes.PYFUNCTYPE(c_int, ctypes.py_object, c_char_p)(("PyCapsule_IsValid", _api))
_PyCapsule_IsValid_raw = ctypes.PYFUNCTYPE(c_int, c_void_p, c_char_p)(("PyCapsule_IsValid", _api))
_PyCapsule_GetPointer = ctypes.PYFUNCTYPE(c_void_p, ctypes.py_object, c_char_p)(("PyCapsule_GetPointer", _api))
_PyCapsule_GetPointer_raw = ctypes.PYFUNCTYPE(c_void_p, c_void_p, c_char_p)(("PyCapsule_GetPointer", _api))
_PyCapsule_SetName = ctypes.PYFUNCTYPE(c_int, ctypes.py_object, c_char_p)(("PyCapsule_SetName", _api))

NAME_LEGACY = b"dltensor"
NAME_VERSIONED = b"dltensor_versioned"
USED_LEGACY = b"used_dltensor"
USED_VERSIONED = b"used_dltensor_versioned"


def device_tuple(dev: Device) -> Tuple[int, int]:
    """The DLPack (device type, id) of a device: CPU, CUDA, or ROCm for anything else.

    Args:
        dev: the device.

    Returns:
        The pair.
    """
    if dev.type == "cpu":
        return (KDL_CPU, 0)
    if dev.type == "cuda":
        return (KDL_CUDA, dev.index)
    return (KDL_ROCM, dev.index)


# ------------------------------------------------------------------------------------ export

_exports: Dict[int, "_Export"] = {}     # manager_ctx -> holder, alive until the deleter runs
_lock = threading.Lock()
_next = [1]


class _Export:
    def __init__(self, t: Tensor, versioned: bool, readonly: bool):
        self.tensor = t
        n = t.ndim
        self.shape = (c_int64 * max(n, 1))(*t.shape)
        self.strides = (c_int64 * max(n, 1))(*t.strides)
        dl = DLTensor()
        dl.data = c_void_p(t.buffer.addr)      # base address; the view offset goes to byte_offset
        dl.byte_offset = t.offset
        dl.device = DLDevice(*device_tuple(t.device))
        dl.ndim = n
        dl.dtype = DLDataType(t.dtype.dl[0], t.dtype.dl[1], 1)
        dl.shape = ctypes.cast(self.shape, POINTER(c_int64))
        dl.strides = ctypes.cast(self.strides, POINTER(c_int64))
        with _lock:
            self.key = _next[0]
            _next[0] += 1
            _exports[self.key] = self
        if versioned:
            m = DLManagedTensorVersioned()
            m.version = DLPackVersion(*VERSION)
            m.flags = FLAG_READ_ONLY if readonly else 0
        else:
            m = DLManagedTensor()
        m.dl_tensor = dl
        m.manager_ctx = c_void_p(self.key)
        m.deleter = _DELETER_V if versioned else _DELETER_L
        self.managed = m
        self.versioned = versioned


def _release_export(ptr, cls):
    if not ptr:
        return
    m = cls.from_address(ptr)
    with _lock:
        _exports.pop(m.manager_ctx or 0, None)


@DELETER
def _DELETER_L(ptr):
    _release_export(ptr, DLManagedTensor)


@DELETER
def _DELETER_V(ptr):
    _release_export(ptr, DLManagedTensorVersioned)


@_CAP_DESTRUCTOR
def _capsule_destructor(cap):
    # an unconsumed capsule still carries its original name: run the deleter
    for name, cls in ((NAME_VERSIONED, DLManagedTensorVersioned), (NAME_LEGACY, DLManagedTensor)):
        if _PyCapsule_IsValid_raw(cap, name):
            p = _PyCapsule_GetPointer_raw(cap, name)
            if p:
                m = cls.from_address(p)
                if m.deleter:
                    m.deleter(p)
            return


def export_capsule(t: Tensor, stream=None, max_version=None, dl_device=None, copy=None, readonly: bool = False):
    """Export a tensor as a DLPack capsule (``__dlpack__``).

    When a stream is given, it waits for the tensor's pending work; with none, the host waits.

    Args:
        t: the tensor.
        stream: the consumer's stream handle, or None.
        max_version: the highest DLPack version the consumer takes; a major of 1 or more gives a
            versioned capsule.
        dl_device: the device the consumer wants; it must be the tensor's own.
        copy: export a copy.
        readonly: mark the versioned capsule read only.

    Returns:
        The capsule.

    Raises:
        BufferError: TS1594 when ``dl_device`` is another device.
    """
    if dl_device is not None and tuple(dl_device) != device_tuple(t.device):
        raise BufferError(f"[TS1594] cannot export a {t.device} tensor to DLPack device {tuple(dl_device)} "
                          f"(no implicit device move)")
    if copy:
        from .tensor import empty
        c = empty(t.shape, t.dtype, t.device)
        c.copy_(t)
        t = c
    t.buffer.check()
    _order_for_consumer(t, stream)
    versioned = max_version is not None and int(tuple(max_version)[0]) >= 1
    ex = _Export(t, versioned, readonly)
    name = NAME_VERSIONED if versioned else NAME_LEGACY
    return _PyCapsule_New(ctypes.addressof(ex.managed), name, _capsule_destructor)


def _order_for_consumer(t: Tensor, stream) -> None:
    if t.ready is None or t.device.type != "cuda":
        return
    if stream is None or stream == -1:
        t.wait()          # no stream given: the host waits, so any consumer sees finished data
        return
    from . import cuda
    s = cuda.Stream(cuda.device(t.device.index), handle=int(stream))    # borrowed: 1 legacy, 2 per thread
    s.wait(t.ready)


def live_exports() -> int:
    """Capsules exported and not yet released by their consumer (for leak tests)."""
    return len(_exports)


# ------------------------------------------------------------------------------------ import

class _Import:
    """Holds a consumed capsule's managed tensor; calls the producer's deleter on release."""

    def __init__(self, ptr: int, versioned: bool, keep):
        self.ptr = ptr
        self.versioned = versioned
        self.keep = keep
        self.done = False

    def release(self):
        if self.done:
            return
        self.done = True
        cls = DLManagedTensorVersioned if self.versioned else DLManagedTensor
        m = cls.from_address(self.ptr)
        if m.deleter:
            m.deleter(self.ptr)
        self.keep = None


def _capsule_of(obj, stream):
    if type(obj).__name__ == "PyCapsule":
        return obj
    if not hasattr(obj, "__dlpack__"):
        raise DLPackExchangeError("TS1594", f"{type(obj).__name__} does not implement __dlpack__")
    kw = {}
    if stream is not None:
        kw["stream"] = stream
    try:
        return obj.__dlpack__(max_version=VERSION, **kw)
    except TypeError:     # an older producer without max_version
        return obj.__dlpack__(**kw)


def from_dlpack(obj, stream=None) -> Tensor:
    """A Tensor borrowing ``obj``'s memory (zero copy). For a CUDA producer, ``stream`` is the
    consumer stream handle (default: Truestar's compute stream of the producer's device); the
    producer orders its pending work before it."""
    if stream is None and hasattr(obj, "__dlpack_device__"):
        dt, di = obj.__dlpack_device__()
        if int(dt) == KDL_CUDA:
            from . import cuda
            stream = cuda.device(int(di)).stream().handle
    cap = _capsule_of(obj, stream)
    if _PyCapsule_IsValid(cap, NAME_VERSIONED):
        ptr = _PyCapsule_GetPointer(cap, NAME_VERSIONED)
        m = DLManagedTensorVersioned.from_address(ptr)
        if m.version.major > VERSION[0]:
            raise DLPackExchangeError("TS1594", f"DLPack version {m.version.major}.{m.version.minor} is newer "
                                                f"than {VERSION[0]}.x")
        dl, flags, versioned = m.dl_tensor, int(m.flags), True
        _PyCapsule_SetName(cap, USED_VERSIONED)
    elif _PyCapsule_IsValid(cap, NAME_LEGACY):
        ptr = _PyCapsule_GetPointer(cap, NAME_LEGACY)
        dl, flags, versioned = DLManagedTensor.from_address(ptr).dl_tensor, 0, False
        _PyCapsule_SetName(cap, USED_LEGACY)
    else:
        raise DLPackExchangeError("TS1594", "not an unconsumed DLPack capsule")
    holder = _Import(ptr, versioned, obj)
    try:
        return _tensor_of(dl, flags, holder)
    except Exception:
        holder.release()
        raise


def _tensor_of(dl: DLTensor, flags: int, holder: _Import) -> Tensor:
    if dl.dtype.lanes != 1:
        raise DLPackExchangeError("TS1594", f"DLPack lanes {dl.dtype.lanes} are not supported")
    dt = from_dlpack_dtype(dl.dtype.code, dl.dtype.bits, dl.dtype.lanes)
    kind = dl.device.device_type
    if kind in (KDL_CPU, KDL_CUDA_HOST):
        dev = Device("cpu")
    elif kind == KDL_CUDA:
        dev = Device("cuda", dl.device.device_id)
    else:
        raise DLPackExchangeError("TS1594", f"DLPack device type {kind} is not supported by this runtime")
    n = dl.ndim
    shape = tuple(dl.shape[i] for i in range(n))
    strides = tuple(dl.strides[i] for i in range(n)) if n and dl.strides else contiguous_strides(shape)
    if any(s < 0 for s in strides):
        raise DLPackExchangeError("TS1594", f"negative strides {strides} are refused (copy at the producer)")
    if dt.dl[1] % 8:
        raise DLPackExchangeError("TS1594", "sub byte dtypes are not supported")
    base = (dl.data or 0) + int(dl.byte_offset)
    if any(s == 0 for s in shape):
        span = 0
    else:
        span = (sum((s - 1) * st for s, st in zip(shape, strides)) + 1) * dt.itemsize
    host = None
    if dev.type == "cpu" and span:
        host = np.ctypeslib.as_array((ctypes.c_uint8 * span).from_address(base))
    buf = Buffer(dev, base, span, release=holder.release, keep=None, host=host)
    buf.readonly = bool(flags & FLAG_READ_ONLY)
    return Tensor(buf, 0, shape, strides, dt)
