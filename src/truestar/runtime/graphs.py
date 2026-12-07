"""CUDA graph capture for any executor: record a sequence of kernel launches once, replay it with
one launch.

An executor is any callable that runs a program on CUDA tensors: a kernel layer
`CompiledKernel` or `CompiledGraph`, the compiled executor of `truestar.compiler` when it lands,
or plain PyTorch code. `capture(fn, example_args)` returns a `CapturedFunction` that

* keeps static input buffers, copies each call's inputs into them, replays the graph and returns
  the static outputs (cloned by default, so a returned tensor never changes behind the caller);
* captures one graph per shape bucket when a dim is declared dynamic, lazily on first use;
* checks at capture time that the replay is bitwise equal to the eager run on the same inputs;
* refuses loudly (an exception naming the cause) for host syncs, inputs that are not CUDA
  tensors, functions that write to their inputs, and shapes outside the declared buckets.

See docs/RUNTIME.md for the measurements behind this layer and its memory cost.
"""

from __future__ import annotations

import bisect
import contextlib
import threading
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

Executor = Callable[..., Any]
"""Anything callable with CUDA tensors (positionally, or by name when example_args is a dict)
that returns a tensor, or a tuple, list or dict of tensors."""



@contextlib.contextmanager
def capturing(g, pool=None, stream=None, capture_error_mode: str = "thread_local"):
    """``torch.cuda.graph(g, pool=pool, stream=stream)`` that leaves CUDA usable when the capture fails.
    A host read inside a capture invalidates it. torch's exit then raises from ``capture_end`` and never
    leaves the capture stream, and the next device to host read raises the capture error once more
    (cudaErrorStreamCaptureInvalidated: the call after a refused recording failed, 2026-12-01; measured
    on the RTX 5070 Ti, torch 2.11: a synchronize does not clear it, one read does, and work after that
    read runs). The CUDA generators also stay in capture mode (every later CUDA draw fails). Here a failed
    capture is ended, the stream is left, the generators get their states from before the capture back,
    and one throwaway read takes the deferred error; then the failure is raised.

    Python's garbage collector is off while the graph records (and back on after, with one
    collection then): a collection that runs inside the recording calls finalizers on this thread,
    and a finalizer that calls a CUDA API a capture refuses (torch's statically launched Triton
    kernels unload their module when collected, cuModuleUnload) invalidates the recording, which
    thread_local mode does not prevent since it is the capturing thread. Measured on the A10G with
    torch 2.14.1: compute-sanitizer named that unload ("API call conflicts with a stream capture
    sequence initiated from the calling thread", static_triton_launcher.py close) as the cause of
    torch.compile's own capture failing (a float16 encoder layer step, 2 of 100 runs without Truestar
    in the process, 6 of 800 with it, tel float16 only)."""
    import gc
    was = gc.isenabled()
    gc.disable()
    try:
        yield from _capturing(g, pool, stream, capture_error_mode)
    finally:
        if was:
            gc.enable()
            gc.collect()


def _capturing(g, pool, stream, capture_error_mode):
    kw = {} if pool is None else {"pool": pool}
    # thread_local: another thread's host read while this one records neither fails nor breaks the
    # capture (global, torch's default, made it raise "operation not permitted when stream is
    # capturing" there and could invalidate this recording); this thread's own reads
    # still fail the capture, which is what the warm up screen and the drain below handle
    ctx = torch.cuda.graph(g, stream=stream, capture_error_mode=capture_error_mode, **kw)
    # the CUDA generators as they were: a failed capture_end never runs their capture epilogue, so they
    # stay in capture mode and every later CUDA draw in the process fails ("Offset increment outside
    # graph capture", m244 tip check). A failed capture puts these states back.
    rng = [(gen, gen.clone_state()) for gen in torch.cuda.default_generators]
    ctx.__enter__()
    try:
        yield
    except BaseException:
        _end_failed_capture(ctx, rng)
        raise
    try:
        ctx.cuda_graph.capture_end()
    except BaseException:
        _end_failed_capture(ctx, rng, ended=True)
        raise
    ctx.stream_ctx.__exit__(None, None, None)


def _end_failed_capture(ctx, rng, ended: bool = False) -> None:
    """After a capture failed: end it (unless capture_end already ran and raised), leave the capture
    stream, put the CUDA generators' states back and take the deferred capture error. Every step runs
    even when an earlier one raises."""
    try:
        if not ended:
            try:
                ctx.cuda_graph.capture_end()
            except BaseException:  # noqa: BLE001 - the caller's error is the one to report
                pass
    finally:
        try:
            ctx.stream_ctx.__exit__(None, None, None)
        finally:
            for gen, state in rng:
                try:
                    gen.graphsafe_set_state(state)
                except RuntimeError:
                    pass
            _drain_capture_error()


def _drain_capture_error() -> None:
    """One throwaway device to host read after a failed capture: it raises the capture's deferred error
    (taken here) or nothing. Any other error is raised."""
    try:
        torch.zeros(1, device=torch.cuda.current_device()).item()
    except RuntimeError as err:
        if "captur" not in str(err).lower():
            raise


# ATen ops that read CUDA data on the host: a scalar (item, bool, int), a comparison returned as a Python
# bool, or a result whose size depends on the data. A copy to the CPU is judged in _HostReadScreen.
_HOST_READ_OPS = frozenset(["_local_scalar_dense", "is_nonzero", "equal", "nonzero", "masked_select", "unique",
                            "_unique", "_unique2", "unique_consecutive", "unique_dim"])


def _host_read_screen_class():
    from torch.utils._python_dispatch import TorchDispatchMode

    class _HostReadScreen(TorchDispatchMode):
        """Raises HostSyncError on an op that reads a CUDA value on the host. A dispatch mode is per
        thread (PyTorch keeps the mode stack in thread local state), so only the thread that runs the
        warm up is screened: another thread's ``.item()`` meanwhile runs as usual (
        the process wide sync debug mode made it raise)."""

        def __init__(self, what):
            super().__init__()
            self.what = what
            self.in_flight = []     # (first byte, end byte) of pinned memory an async copy_ in this block writes

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func._schema.name.split("::")[-1]
            cuda_in = any(isinstance(a, torch.Tensor) and a.is_cuda for a in list(args) + list(kwargs.values()))
            if cuda_in and (name in _HOST_READ_OPS or (name in ("_to_copy", "copy_", "to") and _to_host(args, kwargs))):
                raise HostSyncError(f"[TS800] graphed(): {self.what} syncs with the host and cannot be recorded in a "
                                    f"CUDA graph (aten.{name} reads a CUDA value on the host); it runs as ordinary "
                                    "calls")
            if not cuda_in and self.in_flight:
                hit = _reads_in_flight(func, name, args, kwargs, self.in_flight)
                if hit:
                    raise HostSyncError(f"[TS800] graphed(): {self.what} reads pinned host memory that an asynchronous "
                                        f"copy from the GPU in the same step writes (aten.{name}); the host has not "
                                        "waited for that copy, and in a CUDA graph the read would see the recording's "
                                        "value, not the replay's; it runs as ordinary calls")
            out = func(*args, **kwargs)
            if cuda_in and name == "copy_" and isinstance(args[0], torch.Tensor) and args[0].device.type == "cpu":
                self.in_flight.append(_byte_range(args[0]))     # the one host copy _to_host let through
            return out

    return _HostReadScreen


# ops that take a tensor without reading its values: metadata, and the new tensors shaped like it
_NO_DATA_READ_OPS = frozenset(["is_pinned", "is_same_size", "empty_like", "new_empty", "new_empty_strided",
                               "new_zeros", "new_ones", "new_full", "zeros_like", "ones_like", "full_like"])
# ops whose first argument is only written (its old values are never read)
_PURE_WRITE_OPS = frozenset(["copy_", "fill_", "zero_"])


def _byte_range(t: "torch.Tensor") -> Tuple[int, int]:
    """[first byte, end byte) of the memory a strided tensor covers."""
    if t.numel() == 0:
        return (t.data_ptr(), t.data_ptr())
    span = 1 + sum((s - 1) * abs(st) for s, st in zip(t.shape, t.stride()))
    return (t.data_ptr(), t.data_ptr() + span * t.element_size())


def _reads_in_flight(func, name, args, kwargs, in_flight) -> bool:
    """True when a host op reads the values of pinned memory an async device to host copy_ in this
    no_host_sync block writes: its result would be whatever the copy has written so
    far, and inside a capture the value of the recording. Views of that memory (slicing it to copy into
    again), pure writes into it (copy_, fill_, zero_ as the destination) and metadata are not reads.
    Reads that never reach the dispatcher (``tolist()``, ``numpy()``, ``numpy.asarray``) are checked by
    _check_host_view."""
    if name in _NO_DATA_READ_OPS:
        return False
    if any(r.alias_info is not None and not r.alias_info.is_write for r in func._schema.returns):
        return False                                    # a view: it reads nothing yet
    cands = list(args) + list(kwargs.values())
    for i, a in enumerate(cands):
        if not isinstance(a, torch.Tensor) or a.device.type != "cpu" or a.numel() == 0:
            continue
        if i == 0 and name in _PURE_WRITE_OPS:
            continue
        lo, hi = _byte_range(a)
        if any(lo < e and s < hi for s, e in in_flight):
            return True
    return False


def _to_host(args, kwargs) -> bool:
    """A copy whose destination is the CPU and that the host waits for (``_to_copy``/``to`` with device
    cpu, a blocking ``copy_`` into a CPU tensor). ``copy_(dst, src, non_blocking=True)`` into PINNED host
    memory is not a host read: it is an asynchronous device to host memcpy that the host never waits
    for and a CUDA graph records (the compiled program's sentinel flag buffer is written that way,
    checks._fold_triggers; the event of the call is what the host later waits on). Into pageable
    memory the same call is staged through the host and cannot be recorded, so it stays a read."""
    dev = kwargs.get("device")
    if dev is not None:
        return torch.device(dev).type == "cpu"
    if args and isinstance(args[0], torch.Tensor) and len(args) > 1 and isinstance(args[1], torch.Tensor):
        dst = args[0]
        if dst.device.type != "cpu":                  # copy_(dst, src): a CUDA src into a CPU dst
            return False
        non_blocking = kwargs.get("non_blocking", args[2] if len(args) > 2 else False)
        return not (bool(non_blocking) and dst.is_pinned())
    for a in args[1:]:
        if isinstance(a, (torch.device, str)):
            try:
                return torch.device(a).type == "cpu"
            except (RuntimeError, TypeError):
                continue
    return False


_SCREEN = []


@contextlib.contextmanager
def no_host_sync(what: str):
    """Run the block under a screen of host reads, in this thread only: an op that reads a CUDA value on
    the host (``.item()``, ``bool()``, ``torch.equal``, a copy to the CPU, a data dependent size) raises
    HostSyncError (TS800) here, outside any capture. A warm up run under it finds the reads a recording of
    the same steps would meet, before the capture starts: a read inside a capture invalidates it and leaves
    a capture error pending for later calls. Other threads are not affected (it is a dispatch mode, not
    torch's process wide sync debug mode)."""
    if not _SCREEN:
        _SCREEN.append(_host_read_screen_class())
    screen = _SCREEN[0](what)
    stack = _ACTIVE.__dict__.setdefault("stack", [])
    _enter_host_views()
    try:
        with screen:
            stack.append(screen)
            try:
                yield
            finally:
                stack.remove(screen)
    finally:
        _leave_host_views()


# The screens active on each thread (no_host_sync): Tensor.tolist, Tensor.numpy and Tensor.__array__
# read host memory without reaching the dispatcher, so they ask the innermost one directly.
_ACTIVE = threading.local()


def _check_host_view(t, how: str) -> None:
    """Raise HostSyncError (TS800) when ``t`` covers pinned bytes that an async copy from the GPU inside
    an active no_host_sync block of this thread writes.

    Not seen: a numpy array made before the block on the same memory (``fnp = flags.numpy()``, as
    compiler/graphs keeps for its flag buffer) reads those bytes with no torch call at all, so no screen
    can refuse it. Every such read in Truestar waits for the copy's stream first."""
    stack = getattr(_ACTIVE, "stack", None)
    if not stack or not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.numel() == 0:
        return
    screen = stack[-1]
    if not screen.in_flight:
        return
    lo, hi = _byte_range(t)
    if any(lo < e and s < hi for s, e in screen.in_flight):
        raise HostSyncError(f"[TS800] graphed(): {screen.what} reads pinned host memory that an asynchronous copy "
                            f"from the GPU in the same step writes (Tensor.{how}); the host has not waited for "
                            "that copy, and in a CUDA graph the read would see the recording's value, not the "
                            "replay's; it runs as ordinary calls")


_HOST_VIEWS = ("tolist", "numpy", "__array__")
_MISSING = object()
_VIEWS_LOCK = threading.Lock()
_VIEWS = {"blocks": 0, "saved": {}}     # open no_host_sync blocks on all threads; torch.Tensor's own entries


def _enter_host_views() -> None:
    """Put the reviewed check in front of Tensor.tolist, Tensor.numpy and Tensor.__array__ (numpy.asarray)
    when the first no_host_sync block on any thread opens; _leave_host_views gives torch its own methods
    back when the last one closes, so torch.Tensor is changed only while a screen is open. A thread with
    no active screen pays one attribute read per call meanwhile."""
    import functools

    def make(orig, name):
        @functools.wraps(orig)
        def wrapper(self, *args, **kwargs):
            if getattr(_ACTIVE, "stack", None):
                _check_host_view(self, name)
            return orig(self, *args, **kwargs)
        wrapper._truestar_host_view = True
        return wrapper

    with _VIEWS_LOCK:
        _VIEWS["blocks"] += 1
        if _VIEWS["blocks"] > 1:
            return
        for name in _HOST_VIEWS:
            if getattr(getattr(torch.Tensor, name), "_truestar_host_view", False):
                continue
            _VIEWS["saved"][name] = torch.Tensor.__dict__.get(name, _MISSING)
            setattr(torch.Tensor, name, make(getattr(torch.Tensor, name), name))


def _leave_host_views() -> None:
    """Close one block; the last open block restores torch.Tensor's entries. An entry someone replaced
    while the block ran (their wrapper around ours) is left as it is: removing ours from under it would
    drop theirs, and ours does nothing outside a block."""
    with _VIEWS_LOCK:
        _VIEWS["blocks"] -= 1
        if _VIEWS["blocks"] > 0:
            return
        saved, _VIEWS["saved"] = _VIEWS["saved"], {}
        for name, orig in saved.items():
            if not getattr(torch.Tensor.__dict__.get(name), "_truestar_host_view", False):
                continue
            if orig is _MISSING:
                delattr(torch.Tensor, name)
            else:
                setattr(torch.Tensor, name, orig)


class CaptureError(RuntimeError):
    """TS2175: the function cannot be recorded into a CUDA graph, or a call does not fit the capture.

    Args:
        message: what went wrong, a str.
        code: the TS code, keyword only, default None (the class's: TS2175, TS2174 for BucketError,
            TS801 for CaptureMismatchError; ``graphed()`` of a compiled program passes TS800).
    """

    code = "TS2175"

    def __init__(self, *args, code: Optional[str] = None):
        super().__init__(*args)
        if code:
            self.code = code


class HostSyncError(CaptureError):
    """The function waits for the GPU on the host (.item(), .cpu(), data dependent shapes...).

    Args:
        message: what went wrong, a str.
    """


class InputMutationError(CaptureError):
    """The function writes to its inputs; a replay would write to the static copies instead.

    Args:
        message: what went wrong, a str.
    """


class BucketError(CaptureError, ValueError):
    """A call's shapes, dtypes or devices are outside what was captured.

    Args:
        message: what went wrong, a str.
    """

    code = "TS2174"


class CaptureMismatchError(CaptureError, AssertionError):
    """A replay is not bitwise equal to the eager run on the same inputs.

    Args:
        message: what went wrong, a str.
    """

    code = "TS801"


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Same shape, dtype and bytes (NaN equals NaN with the same payload, -0.0 differs from 0.0).

    Args:
        a: a tensor.
        b: a tensor to compare with a.
    Returns:
        True when shape, dtype and bytes are the same, a bool.
    Example:
        import torch
        from truestar.runtime import bitwise_equal

        assert bitwise_equal(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]))
        assert not bitwise_equal(torch.tensor([0.0]), torch.tensor([-0.0]))              # signed zero differs
        assert bitwise_equal(torch.tensor([float("nan")]), torch.tensor([float("nan")]))  # the same NaN
        assert not bitwise_equal(torch.ones(2), torch.ones(2, dtype=torch.float64))
        print("ok")
    """
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.numel() == 0:
        return True
    return torch.equal(a.detach().reshape(-1).view(torch.uint8),
                       b.detach().reshape(-1).view(torch.uint8))


# ----------------------------------------------------------------------------- output trees


def _flatten(out) -> Tuple[List[torch.Tensor], tuple]:
    if isinstance(out, torch.Tensor):
        return [out], ("tensor",)
    if isinstance(out, (tuple, list)):
        _check_leaves(out)
        return list(out), ("seq", type(out), len(out))
    if isinstance(out, dict):
        _check_leaves(out.values())
        keys = list(out)
        return [out[k] for k in keys], ("dict", keys)
    raise CaptureError(f"the function returned {type(out).__name__}; a captured function must "
                       f"return a tensor, or a tuple, list or dict of tensors")


def _check_leaves(xs):
    for x in xs:
        if not isinstance(x, torch.Tensor):
            raise CaptureError(f"the function returned a {type(x).__name__} inside its outputs; "
                               f"only tensors can be static graph outputs (nested containers and "
                               f"Python numbers are not supported)")


def _unflatten(spec: tuple, flat: List[torch.Tensor]):
    if spec[0] == "tensor":
        return flat[0]
    if spec[0] == "seq":
        return spec[1](flat)
    return dict(zip(spec[1], flat))


# ----------------------------------------------------------------------------- capture


@dataclass
class _Entry:
    """One captured graph: its static buffers and what it cost."""
    size: Optional[int]                 # bucket size of the dynamic dim, None when fully static
    graph: torch.cuda.CUDAGraph
    static_in: List[torch.Tensor]
    static_out: List[torch.Tensor]
    out_spec: tuple
    out_slice: List[bool]               # pad mode: output is sliced along out_dim to the call size
    allocated_bytes: int                # live bytes held by this graph (static inputs and outputs)
    reserved_bytes: int                 # growth of the caching allocator's reservation
    checked_sizes: set = field(default_factory=set)
    last_size: Optional[int] = None


class CapturedFunction:
    """Result of `capture`. Call it like the original function.

    Args:
        fn: the executor, a callable of tensors, to record.
        example_args: a tensor, a tuple or list of tensors, or a dict of tensors passed by name; all CUDA tensors on one device.
        dynamic: a dict from input position or name to the dim whose size changes between calls, default None; needs buckets.
        buckets: sizes of the dynamic dims, default None.
        pad: round the dynamic size up to the next bucket and slice the outputs, default False.
        out_dim: the dim sliced when pad is set, an int, default 0.
        outputs: "copy" (default) or "static".
        warmup: eager runs before the capture, an int of at least 2, default 2.
        check: compare the first replay of each size with the eager run bitwise, default True.
        share_pool: buckets share one memory pool, default True.
        static: positions or names of inputs bound by address, default none.
        Use capture, which builds it.
    Raises:
        CaptureError: no CUDA device is available.
        ValueError: outputs is not "copy" or "static", or warmup is below 2.
    """

    def __init__(self, fn: Executor, example_args, dynamic: Optional[Dict] = None,
                 buckets: Optional[Sequence[int]] = None, pad: bool = False, out_dim: int = 0,
                 outputs: str = "copy", warmup: int = 2, check: bool = True,
                 share_pool: bool = True, static: Sequence[Union[int, str]] = ()):
        if not torch.cuda.is_available():
            raise CaptureError("CUDA graphs need a CUDA device; none is available")
        if outputs not in ("copy", "static"):
            raise ValueError("[TS2174] outputs must be 'copy' (fresh tensors) or 'static' (graph buffers, "
                             "overwritten by the next call)")
        if warmup < 2:
            raise ValueError("[TS2174] warmup must be at least 2: the first run may compile and verify on "
                             "the host, the second is checked for host syncs")
        self.fn = fn
        self.outputs = outputs
        self.warmup = warmup
        self.check = check
        self.pad = pad
        self.out_dim = out_dim

        if isinstance(example_args, dict):
            self.names: Optional[List[str]] = list(example_args)
            ex = list(example_args.values())
        elif isinstance(example_args, torch.Tensor):
            self.names, ex = None, [example_args]
        else:
            self.names, ex = None, list(example_args)
        if not ex:
            raise CaptureError("capture needs at least one example input tensor")
        for i, t in enumerate(ex):
            label = self._label(i)
            if not isinstance(t, torch.Tensor):
                raise CaptureError(f"input {label} is a {type(t).__name__}; only tensors can be "
                                   f"graph inputs. Bake constants into the function "
                                   f"(functools.partial or a closure) before capturing")
            if t.device.type != "cuda":
                raise CaptureError(f"input {label} is on {t.device}; a CUDA graph records GPU work "
                                   f"only. Move it to cuda first")
            if t.requires_grad:
                raise CaptureError(f"input {label} requires grad; capture records inference "
                                   f"launches only. Pass a detached tensor")
        devs = {t.device for t in ex}
        if len(devs) > 1:
            raise CaptureError(f"inputs are on several devices ({', '.join(map(str, devs))})")
        self.device = ex[0].device
        self._example = [(tuple(t.shape), t.stride(), t.dtype) for t in ex]

        # dynamic dims: {position: dim}, all sharing one size (batch or tokens)
        self.dyn: Dict[int, int] = {}
        if dynamic:
            for k, d in dynamic.items():
                p = self._position(k)
                nd = len(self._example[p][0])
                if not -nd <= d < nd:
                    raise ValueError(f"[TS2174] dynamic dim {d} is out of range for input {self._label(p)} "
                                     f"with {nd} dims")
                self.dyn[p] = d % nd
            sizes = {self._example[p][0][d] for p, d in self.dyn.items()}
            if len(sizes) > 1:
                raise ValueError(f"[TS2174] dynamic dims must share one size in the example, got {sizes}")
            if not buckets:
                raise ValueError("[TS2174] dynamic dims need buckets: the sizes to capture one graph each")
            self.buckets = sorted(set(int(b) for b in buckets))
            if self.buckets[0] < 1:
                raise ValueError("[TS2174] bucket sizes must be positive")
        else:
            if buckets:
                raise ValueError("[TS2174] buckets given without dynamic dims; say which dims vary with "
                                 "dynamic={input: dim}")
            if pad:
                raise ValueError("[TS2174] pad=True needs dynamic dims and buckets")
            self.buckets = []
        self.bound = set()
        for k in static:
            p = self._position(k)
            if p in self.dyn:
                raise ValueError(f"[TS2174] input {self._label(p)} cannot be both dynamic and static")
            self.bound.add(p)
        self._bound_tensors = {p: ex[p] for p in self.bound}
        self._dyn_items = list(self.dyn.items())
        self._first_dyn = self._dyn_items[0] if self._dyn_items else None
        self._pool = torch.cuda.graph_pool_handle() if share_pool else None
        self._entries: Dict[Optional[int], _Entry] = {}
        self._n_in = len(ex)
        # the example inputs are used for the first capture, so a bad function fails here
        self._entry_for(ex)

    # ------------------------------------------------------------------ helpers

    def _label(self, i: int) -> str:
        return repr(self.names[i]) if self.names else f"#{i}"

    def _position(self, k) -> int:
        if isinstance(k, str):
            if not self.names or k not in self.names:
                raise ValueError(f"[TS2174] dynamic names input {k!r}, which is not an input name")
            return self.names.index(k)
        if not 0 <= k < len(self._example):
            raise ValueError(f"[TS2174] dynamic names input #{k}; there are {len(self._example)} inputs")
        return k

    def _run(self, vals: List[torch.Tensor]):
        if self.names is not None:
            return self.fn(**dict(zip(self.names, vals)))
        return self.fn(*vals)

    def _collect(self, args, kwargs) -> List[torch.Tensor]:
        if self.names is None:
            if kwargs or len(args) != self._n_in:
                raise TypeError(f"[TS2174] captured function takes {self._n_in} positional tensors")
            return list(args)
        if args:
            if len(args) > self._n_in:
                raise TypeError(f"[TS2174] captured function takes {self._n_in} inputs")
            got = dict(zip(self.names, args))
            got.update(kwargs)
        else:
            got = kwargs
        try:
            return [got[n] for n in self.names]
        except KeyError as e:
            raise TypeError(f"[TS2174] captured function is missing input {e.args[0]!r}") from None

    def _call_size(self, vals) -> Optional[int]:
        if self._first_dyn is None:
            return None
        p0, d0 = self._first_dyn
        n = vals[p0].shape[d0]
        for p, d in self._dyn_items:
            if vals[p].shape[d] != n:
                raise BucketError(f"dynamic dims disagree: input {self._label(p0)} dim {d0} is "
                                  f"{n}, input {self._label(p)} dim {d} is {vals[p].shape[d]}")
        return n

    def _bucket(self, n: Optional[int]) -> Optional[int]:
        if n is None:
            return None
        if self.pad:
            i = bisect.bisect_left(self.buckets, n)
            if i == len(self.buckets) or n < 1:
                raise BucketError(f"dynamic size {n} is outside the buckets {self.buckets}; the "
                                  f"largest bucket is {self.buckets[-1]}. Add a bucket or run the "
                                  f"function eagerly")
            return self.buckets[i]
        if n not in self.buckets:
            raise BucketError(f"dynamic size {n} is not one of the captured buckets "
                              f"{self.buckets}. Add it, or use pad=True to round up to the next "
                              f"bucket")
        return n

    def _static_shape(self, i: int, size: Optional[int]) -> tuple:
        shape = list(self._example[i][0])
        if i in self.dyn:
            shape[self.dyn[i]] = size
        return tuple(shape)

    # ------------------------------------------------------------------ capture one bucket

    def _entry_for(self, vals) -> _Entry:
        n = self._call_size(vals)
        size = self._bucket(n)
        e = self._entries.get(size)
        if e is None:
            e = self._capture(size, vals, n)
            self._entries[size] = e
        return e

    def _capture(self, size: Optional[int], vals, n: Optional[int]) -> _Entry:
        dev = self.device
        torch.cuda.synchronize(dev)
        alloc0 = torch.cuda.memory_allocated(dev)
        res0 = torch.cuda.memory_reserved(dev)
        static_in = []
        for i, (shape, stride, dtype) in enumerate(self._example):
            if i in self.bound:
                s = self._bound_tensors[i]
            elif size is None:
                s = torch.empty_strided(shape, stride, dtype=dtype, device=dev)
            else:
                s = torch.zeros(self._static_shape(i, size), dtype=dtype, device=dev)
            static_in.append(s)
        e = _Entry(size, None, static_in, [], (), [], 0, 0)
        self._validate(e, vals, n)
        self._load(e, vals, n)

        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            self._first_run_checked(static_in)  # may compile and verify, may sync
            prev = torch.cuda.get_sync_debug_mode()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # "prototype feature" notice
                torch.cuda.set_sync_debug_mode("error")
            try:
                for _ in range(self.warmup - 1):
                    out = self._run(static_in)
            except RuntimeError as err:
                if "synchroniz" in str(err).lower():
                    raise HostSyncError(
                        f"the function synchronizes with the GPU on the host ({err}). Graph "
                        f"replay cannot run host code: remove .item(), .cpu(), printing of CUDA "
                        f"values and data dependent shapes (nonzero, boolean masks). With "
                        f"Truestar kernels, TRUESTAR_VERIFY=all also checks every call on the "
                        f"host; use the default 'first'") from err
                raise
            finally:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    torch.cuda.set_sync_debug_mode(prev)
        torch.cuda.current_stream(dev).wait_stream(side)
        eager_flat, _ = _flatten(out)
        for t in eager_flat:
            if t.device != dev:
                raise CaptureError(f"the function returned a tensor on {t.device}; graph outputs "
                                   f"must stay on {dev}")

        g = torch.cuda.CUDAGraph()
        try:
            from .recording import collector_paused
            with collector_paused(), capturing(g, pool=self._pool):
                gout = self._run(static_in)
        except Exception as err:
            raise CaptureError(f"recording the function into a CUDA graph failed: {err}. Common "
                               f"causes: host syncs, CPU tensors created inside the function, "
                               f"calls into libraries that do not support capture") from err
        static_out, spec = _flatten(gout)
        e.graph, e.static_out, e.out_spec = g, static_out, spec
        if self.pad:
            e.out_slice = [len(t.shape) > self.out_dim and t.shape[self.out_dim] == size
                           for t in static_out]
        else:
            e.out_slice = [False] * len(static_out)
        g.replay()
        for k, (a, b) in enumerate(zip(static_out, eager_flat)):
            if not bitwise_equal(a, b):
                raise CaptureMismatchError(
                    f"output {k} of the replay differs from the eager run on the same inputs. The "
                    f"function's result depends on something the graph froze (host state, "
                    f"Python randomness, a pointer kept from a previous call)")
        if n is not None and self.pad:
            e.checked_sizes.add(size)  # the capture itself checked the padded size
        del out, eager_flat
        torch.cuda.synchronize(dev)
        e.allocated_bytes = torch.cuda.memory_allocated(dev) - alloc0
        e.reserved_bytes = torch.cuda.memory_reserved(dev) - res0
        return e

    def _first_run_checked(self, static_in):
        """First eager run; refuse functions that write to their inputs."""
        before = [s.clone() for s in static_in]
        self._run(static_in)
        for i, (s, b) in enumerate(zip(static_in, before)):
            if not bitwise_equal(s, b):
                raise InputMutationError(
                    f"the function writes to input {self._label(i)}. A replay would write to "
                    f"the graph's static copy, not to the caller's tensor. Return the new "
                    f"value as an output instead")

    # ------------------------------------------------------------------ replay

    def _validate(self, e: _Entry, vals, n):
        for i, (v, s) in enumerate(zip(vals, e.static_in)):
            if not isinstance(v, torch.Tensor):
                raise BucketError(f"input {self._label(i)} is a {type(v).__name__}, not a tensor")
            if v.dtype != s.dtype or v.device != s.device:
                raise BucketError(f"input {self._label(i)} is {v.dtype} on {v.device}; the graph "
                                  f"was captured for {s.dtype} on {s.device}")
            if i in self.bound:
                if v.data_ptr() != s.data_ptr() or v.shape != s.shape or v.stride() != s.stride():
                    raise BucketError(f"input {self._label(i)} is bound by address (static=...), "
                                      f"but the call passed a different tensor. Pass the same "
                                      f"tensor and update it in place, or capture without static")
                continue
            if v.shape != s.shape:
                want = list(s.shape)
                if self.pad and i in self.dyn:
                    d = self.dyn[i]
                    want_n = list(want)
                    want_n[d] = n
                    if list(v.shape) == want_n:
                        continue
                    want = want_n
                raise BucketError(f"input {self._label(i)} has shape {list(v.shape)}; the graph "
                                  f"was captured for {want}. Only the declared dynamic dims may "
                                  f"change")

    def _load(self, e: _Entry, vals, n):
        """Copy the call's inputs into the static buffers, all in one launch when there are
        several. Skipped for the static buffers themselves and for inputs bound by address."""
        dst, src = [], []
        padded = self.pad and n != e.size
        for i, (v, s) in enumerate(zip(vals, e.static_in)):
            if v is s or i in self.bound:
                continue
            if padded and i in self.dyn:
                d = self.dyn[i]
                if e.last_size != n:
                    s.narrow(d, n, e.size - n).zero_()
                s = s.narrow(d, 0, n)
            dst.append(s)
            src.append(v)
        if len(dst) == 1:
            dst[0].copy_(src[0])
        elif dst:
            torch._foreach_copy_(dst, src)
        e.last_size = n

    def __call__(self, *args, **kwargs):
        vals = self._collect(args, kwargs)
        n = self._call_size(vals)
        e = self._entries.get(self._bucket(n))
        if e is None:
            e = self._entry_for(vals)
        self._validate(e, vals, n)
        self._load(e, vals, n)
        e.graph.replay()
        outs = e.static_out
        if self.pad and n != e.size:
            d = self.out_dim
            outs = [t.narrow(d, 0, n) if sl else t for t, sl in zip(outs, e.out_slice)]
        if self.outputs == "copy":
            if len(outs) == 1:
                outs = [outs[0].clone()]
            else:
                fresh = [torch.empty_like(t) for t in outs]
                torch._foreach_copy_(fresh, outs)
                outs = fresh
        if self.pad and self.check and n not in e.checked_sizes:
            self._check_padded(e, vals, n, outs)
        return _unflatten(e.out_spec, outs)

    def _check_padded(self, e: _Entry, vals, n, outs):
        """First call at a padded size: compare with the eager run on the unpadded inputs."""
        ref, _ = _flatten(self._run(list(vals)))
        for k, (a, b) in enumerate(zip(outs, ref)):
            if not bitwise_equal(a, b):
                raise CaptureMismatchError(
                    f"output {k} at dynamic size {n}, padded to bucket {e.size}, differs from the "
                    f"eager run at size {n}. The function is not independent along the padded "
                    f"dim (a reduction or normalization over it, or a block size that depends on "
                    f"it). Use pad=False with exact buckets")
        e.checked_sizes.add(n)

    # ------------------------------------------------------------------ introspection

    def capture_all(self):
        """Capture every bucket now, largest first, instead of lazily on first use."""
        if not self.buckets:
            return self
        for size in reversed(self.buckets):
            if size in self._entries:
                continue
            vals = [self._bound_tensors[i] if i in self.bound else
                    torch.zeros(self._static_shape(i, size), dtype=dt, device=self.device)
                    for i, (_, _, dt) in enumerate(self._example)]
            self._entries[size] = self._capture(size, vals, size)
        return self

    @property
    def num_graphs(self) -> int:
        """Number of CUDA graphs captured so far, one per bucket (one without dynamic dims)."""
        return len(self._entries)

    def static_inputs(self, size: Optional[int] = None) -> List[torch.Tensor]:
        """The static input buffers of a bucket. Writing new values into them and passing them
        back skips the input copies.

        Args:
            size: the bucket size, an int; default None (the single graph of a capture without buckets).
        Returns:
            the list of static input tensors of that bucket.
        """
        return self._entries[size].static_in

    def memory(self) -> Dict[Optional[int], Dict[str, int]]:
        """Per bucket: bytes held by static buffers and growth of the allocator reservation."""
        return {k: {"allocated": e.allocated_bytes, "reserved": e.reserved_bytes}
                for k, e in self._entries.items()}

    def describe(self) -> str:
        """One line per captured graph.

        Returns:
            str: for each bucket (or "static"), its input and output counts and the MiB held and reserved.
        """
        lines = []
        for k, e in sorted(self._entries.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)):
            lines.append(f"bucket {k if k is not None else 'static'}: {len(e.static_in)} inputs, "
                         f"{len(e.static_out)} outputs, {e.allocated_bytes / 2**20:.2f} MiB held, "
                         f"{e.reserved_bytes / 2**20:.2f} MiB reserved")
        return "\n".join(lines)


def capture(fn: Executor, example_args, *, dynamic: Optional[Dict[Union[int, str], int]] = None,
            buckets: Optional[Sequence[int]] = None, pad: bool = False, out_dim: int = 0,
            outputs: str = "copy", warmup: int = 2, check: bool = True,
            share_pool: bool = True, static: Sequence[Union[int, str]] = ()
            ) -> CapturedFunction:
    """Record fn's kernel launches into CUDA graphs and return a function that replays them.

    example_args: a tensor, a tuple or list of tensors (passed positionally), or a dict of
        tensors (passed by name). All must be CUDA tensors on one device.
    dynamic: {input position or name: dim} for dims whose size changes between calls. All of
        them share one size per call (batch or tokens). Needs buckets.
    buckets: sizes of the dynamic dims. One graph is captured per bucket on first use (or all
        at once with `.capture_all()`). A call at a size that is not a bucket is refused, unless
        pad=True.
    pad: round the dynamic size up to the next bucket, zero fill the rest and slice outputs along
        out_dim. Only valid when rows along that dim are computed independently; the first call at
        each new size is compared bitwise with the eager run and refused if it differs (check).
    outputs: 'copy' returns fresh tensors (one copy kernel per output); 'static' returns the
        graph's own buffers, which the next call of this function (any bucket) overwrites.
    share_pool: buckets share one memory pool for intermediates (sequential use on one stream).
    static: inputs bound by address (weights, caches): never copied; every call must pass the
        same tensor, whose values may change in place between calls.

    Raises HostSyncError, InputMutationError, CaptureError or CaptureMismatchError when fn cannot
    be captured faithfully, and BucketError when a later call does not fit what was captured.

    Args:
        fn: the executor, a callable of tensors, to record.
        example_args: a tensor, a tuple or list of tensors, or a dict of tensors passed by name; all CUDA tensors on one device.
        dynamic: a dict from input position or name to the dim whose size changes between calls, default None; needs buckets.
        buckets: sizes of the dynamic dims, default None; one graph per bucket.
        pad: round the dynamic size up to the next bucket and slice the outputs, default False.
        out_dim: the dim sliced when pad is set, an int, default 0.
        outputs: "copy" (default, fresh tensors) or "static" (the graph's own buffers).
        warmup: eager runs before the capture, an int of at least 2, default 2.
        check: compare the first replay of each size with the eager run bitwise, default True.
        share_pool: buckets share one memory pool, default True.
        static: positions or names of inputs bound by address, default none.
    Returns:
        a CapturedFunction.
    Raises:
        HostSyncError: fn waits for the GPU on the host.
        InputMutationError: fn writes to its inputs.
        CaptureError: no CUDA device, or fn cannot be recorded.
        CaptureMismatchError: a replay is not bitwise equal to the eager run.
        BucketError: a later call does not fit what was captured.
        ValueError: outputs is not "copy" or "static", or warmup is below 2.
    """
    return CapturedFunction(fn, example_args, dynamic=dynamic, buckets=buckets, pad=pad,
                            out_dim=out_dim, outputs=outputs, warmup=warmup, check=check,
                            share_pool=share_pool, static=static)
