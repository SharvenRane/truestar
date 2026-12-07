"""Copies between host and device for runtime Tensors (docs/RUNTIME_NATIVE.md, design 2.5).

Rules: pageable host memory is never handed to an async copy: it is staged through page locked
(pinned) buffers. A device to host read always waits for the copy to complete before the host bytes
are returned. A copy never changes dtype and never moves devices implicitly. Each copy is ordered
after the source's producing work (its ``ready`` event) and records the destination's ``ready``.
"""

from __future__ import annotations

import threading
from typing import List, Optional, Tuple

import numpy as np

from .errors import TensorError
from .tensor import CPU, Tensor, as_device, from_numpy

_pending: List[Tuple[object, object]] = []   # (event, pinned staging buffer) still in flight
_plock = threading.Lock()


def _cuda_dev(t: Tensor):
    if t.device.type != "cuda":
        raise TensorError("TS1593", f"device {t.device} has no transfer path in this runtime yet "
                                    f"(HIP is written but unverified, docs/RUNTIME_NATIVE.md)")
    from . import cuda
    return cuda.device(t.device.index)


def _stream(dev, stream):
    return stream if stream is not None else dev.stream()


def _reap():
    with _plock:
        keep = [(ev, buf) for ev, buf in _pending if not ev.query()]
        _pending[:] = keep


def htod_bytes(t: Tensor, host_u8: np.ndarray, stream=None) -> None:
    """Copy contiguous host bytes into the contiguous device tensor ``t``; records t.ready."""
    from . import cuda
    if not t.is_contiguous():
        raise TensorError("TS1593", "host to device copies need a contiguous destination")
    n = host_u8.nbytes
    if n > t.nbytes:
        raise TensorError("TS1593", f"{n} host bytes do not fit a tensor of {t.nbytes} bytes")
    dev = _cuda_dev(t)
    s = _stream(dev, stream)
    if t.ready is not None:
        t.wait_on(s)
    if n:
        _reap()
        pin = cuda.PinnedBuffer(dev, n)
        np.copyto(pin.array, host_u8.reshape(-1))
        cuda.copy_htod(t.data_ptr(), pin.array, s, n)
        ev = s.record()
        with _plock:
            _pending.append((ev, pin))
        t.ready = ev
    else:
        t.ready = s.record()


def dtoh_bytes(t: Tensor, host_u8: np.ndarray, stream=None) -> None:
    """Copy the bytes of t's span (from data_ptr()) into host_u8 and wait for them."""
    from . import cuda
    dev = _cuda_dev(t)
    s = _stream(dev, stream)
    t.wait_on(s)
    n = host_u8.nbytes
    pin = cuda.PinnedBuffer(dev, n)
    cuda.copy_dtoh(pin.array, t.data_ptr(), s, n)
    s.record().synchronize()
    np.copyto(host_u8.reshape(-1), pin.array)


def fill_bytes(t: Tensor, value: int, stream=None) -> None:
    """Set every byte of a contiguous tensor to ``value``.

    Args:
        t: the tensor.
        value: the byte (only the low 8 bits are used).
        stream: the CUDA stream; None uses the device's default.

    Raises:
        TensorError: TS1593 for a tensor that is not contiguous.
    """
    if not t.is_contiguous():
        raise TensorError("TS1593", "byte fills need a contiguous tensor")
    if t.device.type == "cpu":
        t.numpy().view(np.uint8).reshape(-1)[...] = value & 0xFF if t.nbytes else 0
        return
    from . import cuda
    dev = _cuda_dev(t)
    s = _stream(dev, stream)
    t.wait_on(s)
    if t.nbytes:
        cuda.memset8(t.data_ptr(), value, t.nbytes, s)
    t.ready = s.record()


def copy_to(t: Tensor, device, stream=None) -> Tensor:
    """A contiguous copy of t on ``device`` (same dtype)."""
    device = as_device(device)
    host = np.ascontiguousarray(t.numpy())
    if device.type == "cpu":
        out = from_numpy(host.copy() if t.device.type == "cpu" else host, CPU, dt=t.dtype)
        return out
    return from_numpy(host, device, dt=t.dtype, stream=stream)


def copy_into(dst: Tensor, src: Tensor, stream=None) -> None:
    """Copy ``src`` into ``dst`` between any two of host and device; same shape and dtype, no cast.

    Args:
        dst: the destination.
        src: the source.
        stream: the CUDA stream; None uses the device's default.

    Raises:
        TensorError: TS1593 when shapes or dtypes differ, or a device to device copy is not between
            contiguous tensors on one device.
    """
    if dst.shape != src.shape:
        raise TensorError("TS1593", f"copy_ shapes differ: {dst.shape} and {src.shape}")
    if dst.dtype is not src.dtype:
        raise TensorError("TS1593", f"copy_ dtypes differ: {dst.dtype} and {src.dtype} (no implicit cast)")
    if dst.device.type == "cpu" and src.device.type == "cpu":
        np.copyto(dst.numpy(), src.numpy())
        return
    if dst.device.type == "cpu":
        np.copyto(dst.numpy(), src.numpy())
        return
    if src.device.type == "cpu":
        htod_bytes(dst, np.ascontiguousarray(src.numpy()).view(np.uint8).reshape(-1), stream)
        return
    if dst.device != src.device or not (dst.is_contiguous() and src.is_contiguous()):
        raise TensorError("TS1593", "device to device copies need contiguous tensors on one device "
                                    "(strided copy kernels arrive in phase D4)")
    from . import cuda
    dev = _cuda_dev(dst)
    s = _stream(dev, stream)
    src.wait_on(s)
    dst.wait_on(s)
    if dst.nbytes:
        cuda.copy_dtod(dst.data_ptr(), src.data_ptr(), dst.nbytes, s)
    dst.ready = s.record()
