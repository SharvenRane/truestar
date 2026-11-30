"""Errors of the torch free tensor runtime (docs/RUNTIME_NATIVE.md). Each carries a stable code.

TS1590  the GPU driver library (nvcuda / libcuda, amdhip64 / libamdhip64) is missing or too old
TS1591  a driver call returned an error status
TS1592  a device memory request could not be met (out of memory, or a pool limit)
TS1593  a tensor operation was refused: device mismatch, dtype mismatch, negative or bad strides,
        a view outside its buffer
TS1594  a DLPack exchange was refused (unsupported dtype, device, version or flags)
TS1595  an arena plan failed its check (overlap, alignment, size) or a request is not in the plan
TS1596  a buffer was used after it was freed, or freed twice
TS1597  Triton could not be driven without torch (no usable launcher path)
"""

from __future__ import annotations


class RuntimeNativeError(RuntimeError):
    """Base class; ``code`` is the TS code named in the message."""

    code = "TS1591"

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"[{code}] {message}")


class DriverUnavailable(RuntimeNativeError):
    pass


class DriverError(RuntimeNativeError):
    def __init__(self, code: str, message: str, status: int = 0, name: str = ""):
        self.status = status
        self.name = name
        super().__init__(code, message)


class DeviceOutOfMemory(RuntimeNativeError):
    pass


class TensorError(RuntimeNativeError, ValueError):
    pass


class DLPackExchangeError(RuntimeNativeError, ValueError):
    pass


class PlanError(RuntimeNativeError, ValueError):
    pass


class UseAfterFree(RuntimeNativeError):
    pass


class TritonLaunchError(RuntimeNativeError):
    pass
