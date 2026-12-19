"""Load and launch Kiln code objects through the HIP module API with ctypes (06-05 device bring up).

No compiler and no torch: the HIP runtime library alone (``amdhip64`` on Windows, ``libamdhip64``
on Linux) loads a raw code object (``hipModuleLoadData`` takes a single code object or a fat
binary), finds the kernel (``hipModuleGetFunction``) and launches it with a kernel parameter array
(``hipModuleLaunchKernel``), so the runtime lays the arguments out from the code object's own
metadata and adds the hidden arguments itself. Buffers are plain device allocations filled from and
read back into numpy arrays of bit patterns.

The library is looked up in this order: ``TRUESTAR_HIP_LIB`` (a full path), the platform names
(``amdhip64_7``, ``amdhip64_6``, ``amdhip64``; ``libamdhip64.so.7``, ``.so.6``, ``.so``), then the
``lib`` folder of an installed ROCm torch (its wheel ships the runtime on Windows).

Errors: TS1613 when the runtime is missing or a HIP call fails (the message names the call and the
runtime's error text).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..errors import LumenError

H2D, D2H = 1, 2       # hipMemcpyHostToDevice, hipMemcpyDeviceToHost

_WIN_NAMES = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"]
_LINUX_NAMES = ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"]


def _candidates() -> List[str]:
    out = []
    env = os.environ.get("TRUESTAR_HIP_LIB")
    if env:
        out.append(env)
    names = _WIN_NAMES if sys.platform == "win32" else _LINUX_NAMES
    out += names
    found = ctypes.util.find_library("amdhip64")
    if found:
        out.append(found)
    try:                                 # a ROCm torch wheel carries the runtime in torch/lib
        import importlib.util
        spec = importlib.util.find_spec("torch")
        if spec and spec.origin:
            lib = os.path.join(os.path.dirname(spec.origin), "lib")
            out += [os.path.join(lib, n) for n in names]
    except Exception:
        pass
    return out


def load_library(path: Optional[str] = None):
    """The HIP runtime as a ctypes library.

    Raises:
        LumenError: TS1613 when no candidate loads (the message lists what was tried).
    """
    tried = []
    for c in ([path] if path else _candidates()):
        try:
            if sys.platform == "win32" and os.path.isabs(c) and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(os.path.dirname(c))
            return ctypes.CDLL(c)
        except OSError as e:
            tried.append(f"{c} ({e})")
    raise LumenError("TS1613", "no HIP runtime found; set TRUESTAR_HIP_LIB to amdhip64. Tried: " + "; ".join(tried))


class Hip:
    """The few HIP calls a Kiln launch needs, on one device.

    Args:
        lib: a loaded runtime (``load_library()``) or any object with the same functions (tests).
        device: the device index.
    """

    def __init__(self, lib=None, device: int = 0):
        self.lib = lib if lib is not None else load_library()
        self._typed = isinstance(self.lib, ctypes.CDLL)
        if self._typed:
            L = self.lib
            vp, sz = ctypes.c_void_p, ctypes.c_size_t
            L.hipModuleLaunchKernel.argtypes = [vp, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, vp,
                                                ctypes.POINTER(vp), ctypes.POINTER(vp)]
            L.hipMemcpy.argtypes = [vp, vp, sz, ctypes.c_int]
            L.hipMalloc.argtypes = [ctypes.POINTER(vp), sz]
            L.hipFree.argtypes = [vp]
            L.hipModuleLoadData.argtypes = [ctypes.POINTER(vp), vp]
            L.hipModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
            L.hipModuleUnload.argtypes = [vp]
            L.hipEventCreate.argtypes = [ctypes.POINTER(vp)]
            L.hipEventRecord.argtypes = [vp, vp]
            L.hipEventSynchronize.argtypes = [vp]
            L.hipEventDestroy.argtypes = [vp]
            L.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), vp, vp]
            L.hipGetErrorString.restype = ctypes.c_char_p
            L.hipGetErrorString.argtypes = [ctypes.c_int]
        self.call("hipInit", 0)
        self.call("hipSetDevice", device)
        self.device = device

    def call(self, fn: str, *args) -> None:
        """Call one HIP function; a non zero status raises TS1613 with the runtime's error text."""
        rc = getattr(self.lib, fn)(*args)
        if rc:
            try:
                msg = self.lib.hipGetErrorString(rc)
                msg = msg.decode() if isinstance(msg, bytes) else str(msg)
            except Exception:
                msg = "?"
            raise LumenError("TS1613", f"{fn} failed with HIP status {rc}: {msg}")

    def arch(self) -> str:
        """The device's gcnArchName (``gfx1103``, ``gfx942:sramecc+:xnack-``), read from
        hipGetDeviceProperties; the struct layout changes across ROCm versions, so the name is found
        by its ``gfx`` prefix in the returned bytes."""
        buf = ctypes.create_string_buffer(1 << 14)
        for fn in ("hipGetDevicePropertiesR0600", "hipGetDeviceProperties"):
            if hasattr(self.lib, fn):
                self.call(fn, buf, self.device)
                raw = buf.raw
                i = raw.find(b"gfx")
                if i >= 0:
                    return raw[i:raw.index(b"\0", i)].decode()
        raise LumenError("TS1613", "the device's gcnArchName was not found in hipGetDeviceProperties")

    def _time(self, launch, reps: int, warmup: int) -> float:
        """Mean microseconds per launch of ``reps`` launches, between two HIP events."""
        vp = ctypes.c_void_p
        for _ in range(warmup):
            launch()
        e0, e1 = vp(), vp()
        self.call("hipEventCreate", ctypes.byref(e0))
        self.call("hipEventCreate", ctypes.byref(e1))
        try:
            self.call("hipEventRecord", e0, None)
            for _ in range(reps):
                launch()
            self.call("hipEventRecord", e1, None)
            self.call("hipEventSynchronize", e1)
            ms = ctypes.c_float()
            self.call("hipEventElapsedTime", ctypes.byref(ms), e0, e1)
            return float(ms.value) * 1000.0 / reps
        finally:
            self.lib.hipEventDestroy(e0)
            self.lib.hipEventDestroy(e1)

    def run(self, code: bytes, kernel: str, args: Sequence, buffers: Dict[str, np.ndarray],
            grid: Sequence[int], threads: int, reps: int = 0, warmup: int = 3) -> Dict[str, np.ndarray]:
        """Launch ``kernel`` of a code object once and read every buffer back; with ``reps`` > 0, also time
        ``reps`` back to back launches after ``warmup`` untimed ones (HIP events on the null stream) and
        return the mean microseconds per launch under the key ``"__us__"`` (the buffers then hold the
        bits of the last launch, which a kernel that writes only its outputs leaves unchanged).

        Args:
            code: the code object bytes (a raw ELF code object, as ``ld.lld -shared`` writes it).
            kernel: the kernel symbol (``lumen_kern``).
            args: [[name, "ptr" | "i32", value]] in the kernel's parameter order; a ptr arg names a
                buffer of ``buffers``.
            buffers: {name: numpy array of bit patterns}; copied to the device before the launch.
            grid: work group counts (x, y).
            threads: work items per group (x only).
            reps: timed launches (0: no timing).
            warmup: untimed launches before the timed ones.
        Returns:
            {name: numpy array, the buffer's bits after the launch}.
        """
        vp = ctypes.c_void_p
        mod, fn = vp(), vp()
        image = ctypes.create_string_buffer(bytes(code), len(code))
        self.call("hipModuleLoadData", ctypes.byref(mod), ctypes.cast(image, vp))
        dev: Dict[str, ctypes.c_void_p] = {}
        try:
            self.call("hipModuleGetFunction", ctypes.byref(fn), mod, kernel.encode())
            host = {k: np.ascontiguousarray(v) for k, v in buffers.items()}
            for k, v in host.items():
                p = vp()
                self.call("hipMalloc", ctypes.byref(p), max(int(v.nbytes), 4))
                dev[k] = p
                self.call("hipMemcpy", p, v.ctypes.data_as(vp), int(v.nbytes), H2D)
            store = []
            for name, ty, value in args:
                if ty == "ptr":
                    store.append(vp(dev[name].value))
                elif ty == "i32":
                    store.append(ctypes.c_int32(int(value)))
                else:
                    raise LumenError("TS1613", f"kernel argument {name}: type {ty} is not supported")
            params = (vp * len(store))(*[ctypes.cast(ctypes.pointer(s), vp) for s in store])
            gx, gy = int(grid[0]), int(grid[1]) if len(grid) > 1 else 1

            def launch():
                self.call("hipModuleLaunchKernel", fn, gx, gy, 1, int(threads), 1, 1, 0, None, params, None)
            launch()
            self.call("hipDeviceSynchronize")
            out = {}
            if reps > 0:
                out["__us__"] = self._time(launch, int(reps), int(warmup))
            for k, v in host.items():
                r = np.empty_like(v)
                self.call("hipMemcpy", r.ctypes.data_as(vp), dev[k], int(v.nbytes), D2H)
                out[k] = r
            return out
        finally:
            for p in dev.values():
                self.lib.hipFree(p)
            self.lib.hipModuleUnload(mod)


def run_kernel(code: bytes, kernel: str, args, buffers, grid, threads, _hip: List = []):
    """``Hip().run`` with one runtime per process (the signature ``corpus.check`` takes)."""
    if not _hip:
        _hip.append(Hip())
    return _hip[0].run(code, kernel, args, buffers, grid, threads)
