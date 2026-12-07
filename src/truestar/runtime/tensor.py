"""Truestar's own tensor: a typed, strided view of device or host memory, with no torch.
docs/RUNTIME_NATIVE.md (PHASE_D_DESIGN section 2.1 and 2.2).

    from truestar.runtime import tensor as T
    x = T.from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3), device="cuda")
    y = x.permute(1, 0)            # metadata only
    y.numpy()                      # waits for x's producing work, then copies to the host

A Tensor is (buffer, offset in bytes, shape, strides in elements, dtype, ready event). Views never
copy. There is no implicit device move and no implicit dtype cast: a mismatch raises TensorError
(TS1593). Negative strides are refused (TS1593). ``data_ptr()`` is buffer address plus offset, so
Triton's launcher accepts a Tensor wherever it takes a pointer argument, and ``str(t.dtype)`` is the
dtype's name ("float32"), which Triton's specializer maps to its own type.

bfloat16 and the float8 formats have no NumPy type: their host views are the raw bits (uint16,
uint8), never a converted copy (owner decision: no ml_dtypes).
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Optional, Sequence, Tuple, Union

import numpy as np

from .errors import TensorError, UseAfterFree, ZeroDimLenError


# --------------------------------------------------------------------------------- dtypes

class DType:
    """A storage type. ``host`` is the NumPy dtype used for host views (bit views for bfloat16
    and float8); ``dl`` is the DLPack (type code, bits) pair."""

    __slots__ = ("name", "itemsize", "host", "dl", "is_float", "exact_host")

    def __init__(self, name: str, itemsize: int, host: str, dl: Tuple[int, int], is_float: bool,
                 exact_host: bool = True):
        self.name = name
        self.itemsize = itemsize
        self.host = np.dtype(host)
        self.dl = dl
        self.is_float = is_float
        self.exact_host = exact_host    # False: the host view holds the bits, not the values

    def __str__(self):
        return self.name

    def __repr__(self):
        return f"truestar.{self.name}"

    def __reduce__(self):
        return (dtype, (self.name,))


# DLPack type codes (dlpack.h 1.3): Int 0, UInt 1, Float 2, Bfloat 4, Bool 6, float8 7 to 14
_DT = [
    ("float64", 8, "float64", (2, 64), True),
    ("float32", 4, "float32", (2, 32), True),
    ("float16", 2, "float16", (2, 16), True),
    ("bfloat16", 2, "uint16", (4, 16), True, False),
    ("float8_e4m3fn", 1, "uint8", (10, 8), True, False),
    ("float8_e5m2", 1, "uint8", (12, 8), True, False),
    ("float8_e8m0fnu", 1, "uint8", (14, 8), True, False),
    ("int64", 8, "int64", (0, 64), False),
    ("int32", 4, "int32", (0, 32), False),
    ("int16", 2, "int16", (0, 16), False),
    ("int8", 1, "int8", (0, 8), False),
    ("uint8", 1, "uint8", (1, 8), False),
    ("uint16", 2, "uint16", (1, 16), False),
    ("uint32", 4, "uint32", (1, 32), False),
    ("uint64", 8, "uint64", (1, 64), False),
    ("bool", 1, "bool", (6, 8), False),
]
DTYPES = {row[0]: DType(*row) for row in _DT}
float64 = DTYPES["float64"]
float32 = DTYPES["float32"]
float16 = DTYPES["float16"]
bfloat16 = DTYPES["bfloat16"]
int64 = DTYPES["int64"]
int32 = DTYPES["int32"]
int16 = DTYPES["int16"]
int8 = DTYPES["int8"]
uint16 = DTYPES["uint16"]
uint32 = DTYPES["uint32"]
uint64 = DTYPES["uint64"]
float8_e4m3fn = DTYPES["float8_e4m3fn"]
float8_e5m2 = DTYPES["float8_e5m2"]
uint8 = DTYPES["uint8"]
bool_ = DTYPES["bool"]
_BY_DL = {d.dl: d for d in DTYPES.values()}
_BY_NP = {np.dtype(n): DTYPES[n] for n in ("float64", "float32", "float16", "int64", "int32", "int16", "int8",
                                           "uint8", "uint16", "uint32", "uint64", "bool")}


def dtype(x) -> DType:
    """A DType from a DType, a name ("float32", "torch.float32"), or a NumPy dtype."""
    if isinstance(x, DType):
        return x
    if isinstance(x, str):
        name = x.split(".")[-1]
        if name in DTYPES:
            return DTYPES[name]
        raise TensorError("TS1593", f"unknown dtype {x!r}")
    try:
        return _BY_NP[np.dtype(x)]
    except (TypeError, KeyError):
        pass
    s = str(x)       # a dtype object of another library (torch.float32 prints as "torch.float32")
    if s.split(".")[-1] in DTYPES:
        return DTYPES[s.split(".")[-1]]
    raise TensorError("TS1593", f"unsupported dtype {x!r}")


def from_dlpack_dtype(code: int, bits: int, lanes: int = 1) -> DType:
    """The DType of a DLPack (type code, bits, lanes) triple.

    Args:
        code: the DLPack type code.
        bits: the bits per lane.
        lanes: the lane count; any value other than 1 is refused.

    Returns:
        The matching DType.

    Raises:
        DLPackExchangeError: TS1594 when lanes is not 1 or (code, bits) has no DType.
    """
    if lanes != 1 or (code, bits) not in _BY_DL:
        from .errors import DLPackExchangeError
        raise DLPackExchangeError("TS1594", f"DLPack dtype (code {code}, bits {bits}, lanes {lanes}) is not supported")
    return _BY_DL[(code, bits)]


# --------------------------------------------------------------------------------- devices

class Device:
    """("cpu"), ("cuda", i) or ("hip", i)."""

    __slots__ = ("type", "index")

    def __init__(self, type: str, index: Optional[int] = None):
        if ":" in type and index is None:
            type, idx = type.split(":")
            index = int(idx)
        if type not in ("cpu", "cuda", "hip"):
            raise TensorError("TS1593", f"unknown device type {type!r}")
        self.type = type
        self.index = 0 if index is None and type != "cpu" else (index if type != "cpu" else None)

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"

    __repr__ = __str__

    def __eq__(self, other):
        if isinstance(other, str):
            other = Device(other)
        return isinstance(other, Device) and (self.type, self.index) == (other.type, other.index)

    def __hash__(self):
        return hash((self.type, self.index))


def as_device(d) -> Device:
    """A Device from a Device (returned as is), None (the CPU) or a string such as "cuda:0".

    Args:
        d: the device spec; anything else is passed through str().

    Raises:
        TensorError: TS1593 when the device type is not cpu, cuda or hip.
    """
    if d is None:
        return Device("cpu")
    if isinstance(d, Device):
        return d
    return Device(str(d))


CPU = Device("cpu")


# --------------------------------------------------------------------------------- buffers

class Buffer:
    """A span of memory: (device, address, nbytes) plus whoever owns it. ``release`` is called
    once, when the last reference goes (or explicitly), to give the memory back to its owner (a
    pool block, an arena, a DLPack producer). ``keep`` holds objects that must outlive the memory
    use (a NumPy array, a producer capsule). ``uses`` lists the streams other than the
    allocation stream that used the memory (``record_stream``); a pool waits for all of them
    before it hands the memory out again."""

    __slots__ = ("device", "addr", "nbytes", "_release", "keep", "freed", "host", "readonly", "uses",
                 "__weakref__")

    def __init__(self, device: Device, addr: int, nbytes: int, release: Optional[Callable[[], None]] = None,
                 keep=None, host: Optional[np.ndarray] = None, uses: Optional[list] = None):
        self.device = device
        self.addr = int(addr)
        self.nbytes = int(nbytes)
        self._release = release
        self.keep = keep
        self.freed = False
        self.host = host       # CPU buffers: the uint8 NumPy array over the memory
        self.readonly = False  # set for DLPack imports the producer marked read only
        self.uses = uses if uses is not None else []

    def record_stream(self, stream) -> None:
        """Note that work on ``stream`` uses this memory. A pool block records an event on every
        such stream when it is freed and reuse waits for those events, so memory used by a launch
        on a side stream is not handed to another stream while that launch may still run."""
        if stream is None:
            return
        if not any(s is stream for s in self.uses):
            self.uses.append(stream)

    def release(self) -> None:
        """Mark the buffer freed, drop ``keep`` and call the owner's release callback once; later
        calls do nothing."""
        if self.freed:
            return
        self.freed = True
        r, self._release = self._release, None
        self.keep = None
        if r is not None:
            r()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    def check(self) -> None:
        """Raise UseAfterFree (TS1596) when the buffer was freed."""
        if self.freed:
            raise UseAfterFree("TS1596", f"buffer at 0x{self.addr:x} on {self.device} was used after it was freed")


class _HostOwner:
    """The base object of a CPU Tensor's NumPy view: exposes ``nbytes`` at ``addr`` through the
    array interface and holds the Buffer, so the memory outlives every view of it."""

    __slots__ = ("buffer", "__array_interface__")

    def __init__(self, buffer: Buffer, addr: int, nbytes: int):
        self.buffer = buffer
        self.__array_interface__ = {"shape": (int(nbytes),), "typestr": "|u1", "data": (int(addr), False),
                                    "strides": None, "version": 3}


# ---------------------------------------------------------------------------------- tensor

def contiguous_strides(shape: Sequence[int]) -> Tuple[int, ...]:
    """Row major strides in elements for ``shape``; a size 0 axis counts as size 1.

    Args:
        shape: the sizes per axis.

    Returns:
        One stride per axis, the last one 1.
    """
    st, acc = [], 1
    for s in reversed(shape):
        st.append(acc)
        acc *= max(int(s), 1)
    return tuple(reversed(st))


class Tensor:
    """A strided view of a Buffer: byte offset, shape, strides in elements, dtype and the ready
    event of the work that produces it. Raises TensorError (TS1593) when strides and shape differ
    in rank, a size or stride is negative, the offset is not a multiple of the item size, or the
    view reaches outside the buffer."""

    __slots__ = ("buffer", "offset", "shape", "strides", "dtype", "ready", "__weakref__")

    def __init__(self, buffer: Buffer, offset: int, shape: Sequence[int], strides: Optional[Sequence[int]],
                 dt, ready=None):
        dt = dtype(dt)
        shape = tuple(int(s) for s in shape)
        strides = contiguous_strides(shape) if strides is None else tuple(int(s) for s in strides)
        if len(strides) != len(shape):
            raise TensorError("TS1593", f"shape {shape} and strides {strides} differ in rank")
        if any(s < 0 for s in shape):
            raise TensorError("TS1593", f"negative size in shape {shape}")
        if any(s < 0 for s in strides):
            raise TensorError("TS1593", f"negative strides {strides} are refused (copy the view first)")
        if offset % dt.itemsize:
            raise TensorError("TS1593", f"byte offset {offset} is not a multiple of {dt.name}'s size {dt.itemsize}")
        lo, hi = _span(shape, strides, dt.itemsize)
        if hi and (offset < 0 or offset + hi > buffer.nbytes):
            raise TensorError("TS1593", f"view [{offset}, {offset + hi}) is outside its buffer of {buffer.nbytes} bytes")
        self.buffer = buffer
        self.offset = int(offset)
        self.shape = shape
        self.strides = strides
        self.dtype = dt
        self.ready = ready

    # --- basic facts
    @property
    def device(self) -> Device:
        """The device of the underlying buffer."""
        return self.buffer.device

    @property
    def ndim(self) -> int:
        """The number of axes."""
        return len(self.shape)

    def numel(self) -> int:
        """The number of elements (1 for a 0-d tensor)."""
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Elements times item size; for a non contiguous view this differs from ``span_bytes``."""
        return self.numel() * self.dtype.itemsize

    def data_ptr(self) -> int:
        """Buffer address plus byte offset; raises UseAfterFree (TS1596) when the buffer was freed."""
        self.buffer.check()
        return self.buffer.addr + self.offset

    def stride(self, dim: Optional[int] = None):
        """The strides in elements, or the stride of one axis.

        Args:
            dim: the axis; None returns the whole strides tuple.
        """
        return self.strides if dim is None else self.strides[dim]

    def size(self, dim: Optional[int] = None):
        """The shape, or the size of one axis.

        Args:
            dim: the axis; None returns the whole shape tuple.
        """
        return self.shape if dim is None else self.shape[dim]

    def is_contiguous(self) -> bool:
        """True when the strides are row major, ignoring the stride of every size 1 axis."""
        exp = 1
        for s, st in zip(reversed(self.shape), reversed(self.strides)):
            if s != 1 and st != exp:
                return False
            exp *= s
        return True

    def span_bytes(self) -> int:
        """Bytes from data_ptr() to one past the last element the view can reach."""
        return _span(self.shape, self.strides, self.dtype.itemsize)[1]

    def __repr__(self):
        return f"Tensor(shape={self.shape}, dtype={self.dtype.name}, device={self.device}, strides={self.strides})"

    def __len__(self):
        if not self.shape:
            raise ZeroDimLenError("len() of a 0-d tensor")
        return self.shape[0]

    # --- views (metadata only)
    def _view(self, offset, shape, strides) -> "Tensor":
        return Tensor(self.buffer, offset, shape, strides, self.dtype, self.ready)

    def reshape(self, *shape) -> "Tensor":
        """A contiguous view with a new shape (also named ``view``); never copies.

        Args:
            *shape: the new sizes, or one tuple or list of them; one entry may be -1 to infer it.

        Returns:
            The view at the same offset.

        Raises:
            TensorError: TS1593 when the element count differs or the tensor is not contiguous.
        """
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        n = self.numel()
        if -1 in shape:
            known = math.prod(s for s in shape if s != -1)
            shape = tuple(n // known if s == -1 else s for s in shape)
        if math.prod(shape) != n:
            raise TensorError("TS1593", f"cannot reshape {self.shape} to {shape}")
        if not self.is_contiguous():
            raise TensorError("TS1593", "reshape of a non contiguous view needs a copy; copies on device "
                                        "arrive with the copy kernels (phase D4)")
        return self._view(self.offset, shape, None)

    view = reshape

    def permute(self, *dims) -> "Tensor":
        """A view with the axes reordered.

        Args:
            *dims: the new axis order, or one tuple or list of it; negative axes are not accepted.

        Returns:
            The view with shape and strides permuted.

        Raises:
            TensorError: TS1593 when ``dims`` is not a permutation of range(ndim).
        """
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        if sorted(dims) != list(range(self.ndim)):
            raise TensorError("TS1593", f"permute dims {dims} are not a permutation of {self.ndim} axes")
        return self._view(self.offset, [self.shape[d] for d in dims], [self.strides[d] for d in dims])

    def transpose(self, a: int, b: int) -> "Tensor":
        """A view with axes ``a`` and ``b`` swapped.

        Args:
            a: one axis.
            b: the other axis.

        Returns:
            The permuted view.
        """
        d = list(range(self.ndim))
        d[a], d[b] = d[b], d[a]
        return self.permute(d)

    @property
    def T(self) -> "Tensor":
        """A view with all axes reversed."""
        return self.permute(tuple(reversed(range(self.ndim))))

    def expand(self, *shape) -> "Tensor":
        """A broadcast view: new leading axes and size 1 axes get stride 0.

        Args:
            *shape: the target sizes, or one tuple or list of them; -1 keeps an axis's size.

        Returns:
            The expanded view; no memory is copied.

        Raises:
            TensorError: TS1593 when ``shape`` has fewer axes or a size other than 1 would change.
        """
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if len(shape) < self.ndim:
            raise TensorError("TS1593", f"expand to {shape} has fewer axes than {self.shape}")
        pad = len(shape) - self.ndim
        old_s = (1,) * pad + self.shape
        old_t = (0,) * pad + self.strides
        new_t = []
        for s, os_, ot in zip(shape, old_s, old_t):
            if s == -1 or s == os_:
                new_t.append(ot)
            elif os_ == 1:
                new_t.append(0)
            else:
                raise TensorError("TS1593", f"cannot expand {self.shape} to {shape}")
        return self._view(self.offset, [o if s == -1 else s for s, o in zip(shape, old_s)], new_t)

    def __getitem__(self, idx) -> "Tensor":
        if not isinstance(idx, tuple):
            idx = (idx,)
        if any(i is Ellipsis for i in idx):
            k = idx.index(Ellipsis)
            fill = self.ndim - (len(idx) - 1)
            idx = idx[:k] + (slice(None),) * fill + idx[k + 1:]
        if len(idx) > self.ndim:
            raise TensorError("TS1593", f"too many indices for a {self.ndim}-d tensor")
        off = self.offset
        shape, strides = [], []
        for d, (n, st) in enumerate(zip(self.shape, self.strides)):
            i = idx[d] if d < len(idx) else slice(None)
            if isinstance(i, slice):
                a, b, step = i.indices(n)
                if step <= 0:
                    raise TensorError("TS1593", "slices with a non positive step are refused")
                cnt = max(0, (b - a + step - 1) // step)
                off += a * st * self.dtype.itemsize if cnt else 0
                shape.append(cnt)
                strides.append(st * step)
            else:
                i = int(i)
                if i < 0:
                    i += n
                if not 0 <= i < n:
                    raise TensorError("TS1593", f"index {idx[d]} out of range for axis {d} of size {n}")
                off += i * st * self.dtype.itemsize
        return self._view(off, shape, strides)

    # --- completion
    def record(self, stream) -> "Tensor":
        """Mark this tensor as produced by the work enqueued on ``stream`` so far."""
        if self.device.type != "cpu":
            self.ready = stream.record()
        return self

    def record_stream(self, stream) -> "Tensor":
        """Mark the memory as used by work on ``stream`` (see Buffer.record_stream)."""
        self.buffer.record_stream(stream)
        return self

    def wait(self) -> "Tensor":
        """Block the host until the producing work has completed."""
        if self.ready is not None:
            self.ready.synchronize()
        return self

    def wait_on(self, stream) -> None:
        """Make ``stream`` wait (on the device) for the producing work."""
        if self.ready is not None:
            stream.wait(self.ready)

    # --- host access and transfers
    def numpy(self) -> np.ndarray:
        """A host array of the values (bit views for bfloat16 and float8). CPU: a zero copy view
        when the strides allow it. CUDA: waits for ``ready``, then copies."""
        self.buffer.check()
        hd = self.dtype.host
        byte_strides = tuple(s * self.dtype.itemsize for s in self.strides)
        if self.device.type == "cpu":
            if self.numel() == 0:
                return np.empty(self.shape, hd)
            # the view's base is an owner holding the Buffer: while the view lives, the pool block,
            # the DLPack producer or the source array behind the Buffer cannot be released
            span = self.span_bytes()
            base = np.asarray(_HostOwner(self.buffer, self.buffer.addr + self.offset, span))
            return np.lib.stride_tricks.as_strided(base.view(hd), self.shape, byte_strides)
        self.wait()
        span = self.span_bytes()
        host = np.empty(max(span, 1), np.uint8)
        if span:
            from . import transfer
            transfer.dtoh_bytes(self, host[:span])
        if self.numel() == 0:
            return np.empty(self.shape, hd)
        return np.lib.stride_tricks.as_strided(host.view(hd) if span % hd.itemsize == 0 else
                                               host[:span - span % hd.itemsize].view(hd),
                                               self.shape, byte_strides).copy()

    def tolist(self):
        """The values as nested Python lists, through ``numpy()`` (raw bits for bfloat16 and float8)."""
        return self.numpy().tolist()

    def item(self):
        """The value of a 1 element tensor as a Python scalar; raises TensorError (TS1593) otherwise."""
        if self.numel() != 1:
            raise TensorError("TS1593", f"item() of a tensor with {self.numel()} elements")
        return self.numpy().reshape(()).item()

    def to(self, device, stream=None) -> "Tensor":
        """An explicit copy to ``device`` (a contiguous tensor), or self when already there."""
        device = as_device(device)
        if device == self.device:
            return self
        from . import transfer
        return transfer.copy_to(self, device, stream)

    def cpu(self) -> "Tensor":
        """``to("cpu")``: self on the CPU, else a copy to the CPU."""
        return self.to(CPU)

    def copy_(self, src: "Tensor", stream=None) -> "Tensor":
        """Copy the values of ``src`` into this tensor (``transfer.copy_into``).

        Args:
            src: the source tensor.
            stream: the stream for the copy; None lets ``transfer.copy_into`` choose.

        Returns:
            This tensor.
        """
        from . import transfer
        transfer.copy_into(self, src, stream)
        return self

    # --- DLPack
    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        from . import dlpack
        return dlpack.export_capsule(self, stream=stream, max_version=max_version, dl_device=dl_device, copy=copy)

    def __dlpack_device__(self):
        from . import dlpack
        return dlpack.device_tuple(self.device)


def _span(shape, strides, itemsize) -> Tuple[int, int]:
    if any(s == 0 for s in shape):
        return 0, 0
    hi = sum((s - 1) * st for s, st in zip(shape, strides))
    return 0, (hi + 1) * itemsize


# ------------------------------------------------------------------------------ factories

def empty(shape, dt="float32", device="cpu", allocator=None, stream=None) -> Tensor:
    """An uninitialized contiguous tensor. ``allocator``: a pool or arena with ``buffer(nbytes)``;
    default the device's caching pool (alloc.default_pool). ``stream``: the stream that uses the
    memory (a pool records its free there; default the device's compute stream)."""
    if isinstance(shape, int):
        shape = (shape,)
    dt = dtype(dt)
    device = as_device(device)
    nbytes = math.prod(shape) * dt.itemsize
    if allocator is None:
        from . import alloc
        allocator = alloc.default_pool(device)
    buf = allocator.buffer(nbytes) if stream is None else allocator.buffer(nbytes, stream=stream)
    return Tensor(buf, 0, shape, None, dt)


def zeros(shape, dt="float32", device="cpu", allocator=None) -> Tensor:
    """A contiguous tensor from ``empty`` with every byte set to 0.

    Args:
        shape: the sizes, or an int for 1 axis.
        dt: the dtype, float32 by default.
        device: the device, the CPU by default.
        allocator: a pool or arena with ``buffer(nbytes)``; None uses the device's caching pool.

    Returns:
        The zero filled Tensor.
    """
    t = empty(shape, dt, device, allocator)
    from . import transfer
    transfer.fill_bytes(t, 0)
    return t


def from_numpy(arr, device="cpu", dt=None, stream=None) -> Tensor:
    """CPU: a zero copy Tensor over ``arr`` (kept alive by the Tensor). Another device: a copy.
    ``dt`` reinterprets the bits (for example a uint16 array as bfloat16); it is never a cast."""
    arr = np.asarray(arr)
    d = dtype(arr.dtype) if dt is None else dtype(dt)
    if d.itemsize != arr.dtype.itemsize:
        raise TensorError("TS1593", f"{arr.dtype} cannot be reinterpreted as {d.name} (sizes differ)")
    device = as_device(device)
    if device.type == "cpu":
        if arr.size and any(st < 0 or st % arr.itemsize for st in arr.strides):
            arr = np.ascontiguousarray(arr)       # negative or unaligned strides: one copy
        el = [st // arr.itemsize for st in arr.strides]
        buf = Buffer(CPU, arr.ctypes.data, _span(arr.shape, el, arr.itemsize)[1], keep=arr)
        return Tensor(buf, 0, arr.shape, el, d)
    host = np.ascontiguousarray(arr)
    t = empty(host.shape, d, device)
    from . import transfer
    transfer.htod_bytes(t, host.view(np.uint8).reshape(-1), stream)
    return t
