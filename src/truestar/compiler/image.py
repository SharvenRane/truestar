"""Program images: the launch list of a verified call, mapped from one file (docs/COMPILER.md, Program images).

A warm process spends most of its first result rebuilding what the cold process already had: the
plan (lowering, kernel source generation, module loads), the Triton kernel objects and launchers,
and the per launch binding. A program image keeps the end product instead. After a call whose check
was stored or reused, the plan is run once more with a recorder listening (truestar._launchrec):
every launch is noted with its binary, entry name, grid, block, shared memory and parameter bytes,
and every pointer parameter is named by the buffer it points into (an input, a buffer that held its
value before the call, such as a weight, or scratch memory the call allocated). The image file
holds that launch list, the kernel binaries, the bytes of the buffers that existed before the call,
the scratch layout and the outputs' places, keyed by the program record key (compile_cache), in a
directory keyed by the program, its options and the stack.

A later process whose compile finds the directory defers the plan build. Its first call loads the
image only when the program record's check receipt stands (compile_cache.receipt_refusal) and the
image launches exactly the receipt's binaries (by sha256 of the bytes it loads) and the record's
kernels; it then replays the launch list instead of the plan and accepts the call only when it
reproduces the recorded bits (the canary's for a signature keyed record), as the plan replay of a
receipt does. Anything else (no image, another signature, a refused receipt, other bits) builds the
plan and takes the ordinary path, which checks or replays as before.

Recording is refused (no image, nothing else changes) when a launch cannot be described (a
launcher with scratch memory, a cooperative or cluster launch, a pointer outside
every known buffer, a launch on another stream) or when the recording's own check fails: the image
is replayed on copies of the call's inputs with its scratch memory filled with two patterns and must
give the plan's bits each time, and the bytes of the buffers that held values before the call must
not change. A launch the recorder did not see (a torch kernel inside a step) leaves its result out
of the replay, and the patterned scratch makes that replay differ.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import json
import mmap
import os
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .. import _launchrec

MAGIC = b"TSIMAGE1"
IMAGE_VERSION = 1
ALIGN = 512                  # buffer placement: the CUDA caching allocator's block alignment
FILE_ALIGN = 4096
POISON = (0xFF, 0x5A)        # scratch fill patterns of the recording's check


def enabled() -> bool:
    """False when TRUESTAR_IMAGES is 0, off, false or no (any case); True otherwise."""
    return os.environ.get("TRUESTAR_IMAGES", "1").strip().lower() not in ("0", "off", "false", "no")


def record_at_exit() -> bool:
    """True (the default) when images are recorded as the process ends; ``TRUESTAR_IMAGE_RECORD=now``
    records right after the call that stored or reused the check."""
    return os.environ.get("TRUESTAR_IMAGE_RECORD", "exit").strip().lower() != "now"


_PENDING: List[tuple] = []


_PENDING_MAX = 4
_hooked = [False]


def defer_record(cp, args, upd, rt, key, kernels, binaries, keyed) -> None:
    """Queue one recording for process exit (the first queued registers the exit hook). A queued
    program stays alive until it is recorded, so at most 4 wait: a fifth records the oldest now."""
    if not _hooked[0]:
        import atexit
        atexit.register(flush_pending)
        _hooked[0] = True
    while len(_PENDING) >= _PENDING_MAX:
        flush_pending(1)
    _PENDING.append((cp, args, upd, rt, key, kernels, binaries, keyed))


def flush_pending(n: Optional[int] = None) -> List[Optional[str]]:
    """Record the queued images now (the oldest ``n``, all when None); returns each one's refusal
    reason (None when written). Never raises."""
    got = []
    while _PENDING and (n is None or len(got) < n):
        cp, args, upd, rt, key, kernels, binaries, keyed = _PENDING.pop(0)
        try:
            pk = program_key(cp, cp.opts)
            if pk is None or path_for(pk, key).exists():
                got.append("exists")
                continue
            got.append(record(cp, args, upd, rt, key, kernels, binaries, keyed))
        except Exception as e:  # noqa: BLE001 (an image is only ever an optimization)
            got.append(f"{type(e).__name__}: {e}")
    return got


def images_dir():
    """The directory under the compile cache root that holds program images."""
    from .. import compile_cache as CC
    return CC.root() / "images"


def program_key(cp, opts) -> Optional[str]:
    """The image directory key of a compiled program: the program digest (structure and weights), its
    options, the stack and GPU (compile_cache.environment), the keyed switches and the verify mode.
    None when the program may not be cached at all."""
    from .. import compile_cache as CC
    from .runtime import verify_mode
    if not CC.enabled() or opts.hidden or opts.checks or opts.device != "cuda":
        return None
    text = json.dumps({"image": IMAGE_VERSION, "env": CC.environment(opts.device),
                       "program": CC.program_hash(cp.program), "opts": repr(opts),
                       "fallback": bool(cp.allow_fallback), "flags": CC._flags(),
                       "verify": verify_mode(cp.verify)}, sort_keys=True, default=repr)
    return hashlib.sha256(text.encode()).hexdigest()[:40]


def _align(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


# ----------------------------------------------------------------------------- CUDA driver


class _Cu:
    """The few CUDA driver calls an image needs (ctypes), on the device's primary context, the one
    torch uses."""

    def __init__(self):
        name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        L = ctypes.WinDLL(name) if sys.platform == "win32" else ctypes.CDLL(name)
        vp, i, u, sz = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_size_t
        L.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
        L.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
        L.cuFuncGetAttribute.argtypes = [ctypes.POINTER(i), i, vp]
        L.cuFuncSetAttribute.argtypes = [vp, i, i]
        L.cuLaunchKernel.argtypes = [vp, u, u, u, u, u, u, u, vp, vp, vp]
        L.cuCtxGetCurrent.argtypes = [ctypes.POINTER(vp)]
        L.cuMemcpyDtoH_v2.argtypes = [vp, ctypes.c_uint64, sz]
        self.param_info = getattr(L, "cuFuncGetParamInfo", None)
        if self.param_info is not None:
            self.param_info.argtypes = [vp, sz, ctypes.POINTER(sz), ctypes.POINTER(sz)]
        self.L = L
        self.launch = L.cuLaunchKernel

    def check(self, rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"[TS1358] program image: {what} failed (CUDA error {rc})")

    def params_of(self, fn: int) -> Optional[List[Tuple[int, int]]]:
        """(offset, size) of every parameter of a kernel function (cuFuncGetParamInfo), or None
        when the driver cannot say."""
        if self.param_info is None:
            return None
        out = []
        off, size = ctypes.c_size_t(), ctypes.c_size_t()
        while len(out) < 4096:
            if self.param_info(ctypes.c_void_p(fn), len(out), ctypes.byref(off), ctypes.byref(size)) != 0:
                break
            out.append((int(off.value), int(size.value)))
        return out

    def read(self, addr: int, n: int) -> bytes:
        buf = ctypes.create_string_buffer(n)
        self.check(self.L.cuMemcpyDtoH_v2(ctypes.cast(buf, ctypes.c_void_p), addr, n), "cuMemcpyDtoH")
        return buf.raw


_CU: List[_Cu] = []


def cu() -> _Cu:
    """The process wide CUDA driver handle the image loader uses (made on first use)."""
    if not _CU:
        _CU.append(_Cu())
    return _CU[0]


CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97

# loaded modules of this process by binary digest: (module handle, {entry name: function handle})
_MODULES: Dict[str, Tuple[ctypes.c_void_p, Dict[str, int]]] = {}


def _function(digest: str, data, name: str, smem: int, device: int) -> int:
    got = _MODULES.get(digest)
    L = cu().L
    if got is None:
        h = ctypes.c_void_p()
        cu().check(L.cuModuleLoadData(ctypes.byref(h), bytes(data)), f"cuModuleLoadData({name})")
        got = _MODULES[digest] = (h, {})
    fn = got[1].get(name)
    if fn is None:
        f = ctypes.c_void_p()
        cu().check(L.cuModuleGetFunction(ctypes.byref(f), got[0], name.encode()), f"cuModuleGetFunction({name})")
        fn = got[1][name] = int(f.value)
    if smem > 49152:
        # what Triton's and Lumen's loaders do for a kernel past 48 KiB of shared memory (resources only)
        optin = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
        st = ctypes.c_int()
        cu().check(L.cuFuncGetAttribute(ctypes.byref(st), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, ctypes.c_void_p(fn)),
                   "cuFuncGetAttribute")
        cu().check(L.cuFuncSetAttribute(ctypes.c_void_p(fn), CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                        int(optin) - int(st.value)), "cuFuncSetAttribute")
    return fn


# ----------------------------------------------------------------------------- recording


class Recorder:
    """Collects the launches of one program call (truestar._launchrec)."""

    def __init__(self, stream: int):
        self.stream = stream
        self.launches: List[Dict[str, Any]] = []
        self.binaries: Dict[str, Any] = {}       # digest -> image bytes
        self.bad: Optional[str] = None
        self._params: Dict[int, Optional[List[Tuple[int, int]]]] = {}
        self._expect: Optional[int] = None     # the function the lean path just described (its own launch follows)
        self._open: List[Tuple[int, Any, Tuple[int, int, int], int, tuple, bool]] = []   # launches through Triton's launcher
        self.covered: set = set()    # binaries launched inside a kernel step's check collection (the receipt's)

    def refuse(self, why: str) -> None:
        """Mark the recording as unusable for an image, keeping the first reason."""
        if self.bad is None:
            self.bad = why

    def _info(self, fn: int):
        got = self._params.get(fn, False)
        if got is False:
            got = self._params[fn] = cu().params_of(fn)
        return got

    def triton(self, k, grid, stream, vals, tail, ptr_pos) -> None:
        """A Triton launch of the lean path: compiled kernel ``k``, grid, stream, the positional
        arguments with pointers as ints (``ptr_pos``) and the constexpr tail."""
        if self.bad is not None:
            return
        self._expect = int(k.function)
        try:
            self._triton(k, grid, stream, vals, tail, ptr_pos, _sink_on())
        except Exception as e:  # noqa: BLE001 (anything unreadable refuses the image, never the call)
            self.refuse(f"a Triton launch could not be described ({type(e).__name__}: {e})")

    def generic(self, launcher, gx, gy, gz, stream, function, args) -> None:
        """A launch through Triton's own launcher (``fn[grid](...)``): described once the JIT call that
        made it returns its compiled kernel (``complete``). The lean path's launch through the same
        launcher was described already (``triton``)."""
        if self.bad is not None:
            return
        f = int(function)
        if f == self._expect:
            self._expect = None
            return
        self._open.append((f, launcher, (int(gx), int(gy), int(gz)), int(stream), tuple(args), _sink_on()))

    def complete(self, k) -> None:
        """The compiled kernel a JIT call returned: describe its launches still open."""
        if self.bad is not None or not self._open or k is None:
            return
        f = int(getattr(k, "function", 0) or 0)
        keep = []
        for o in self._open:
            if o[0] != f:
                keep.append(o)
                continue
            _, launcher, grid, stream, args, covered = o
            if launcher is not k.run:
                self.refuse("a Triton launch through another launcher than its kernel's")
                return
            vals, pos = [], []
            for i, a in enumerate(args):
                if isinstance(a, torch.Tensor):
                    if not a.is_cuda:
                        return self.refuse("a Triton launch with a host tensor argument")
                    vals.append(a.data_ptr())
                    pos.append(i)
                elif hasattr(a, "data_ptr") and not isinstance(a, (int, float, bool)):
                    return self.refuse(f"a Triton argument of type {type(a).__name__}")
                else:
                    vals.append(a)
            try:
                self._triton(k, grid, stream, vals, (), pos, covered)
            except Exception as e:  # noqa: BLE001
                return self.refuse(f"a Triton launch could not be described ({type(e).__name__}: {e})")
        self._open = keep

    def close(self) -> None:
        """End the recording; a launch still open (its kernel never named) refuses the image."""
        if self._open:
            self.refuse("a Triton launch whose kernel was never named")

    def _triton(self, k, grid, stream, vals, tail, ptr_pos, covered: bool) -> None:
        from .. import _binsink
        run = k.run
        md = k.metadata
        if type(run).__name__ != "CudaLauncher" or run.global_scratch_size or run.profile_scratch_size \
                or getattr(run, "gsan_enabled", False) or run.launch_cooperative_grid or run.launch_pdl \
                or getattr(md, "num_ctas", 1) != 1:
            return self.refuse("a Triton launch needs scratch memory, a cooperative grid, PDL or clusters")
        if int(stream) != self.stream:
            return self.refuse("a launch on another stream")
        args = (*vals, *tail)
        kinds = _arg_kinds(k)
        if kinds is None:
            return self.refuse("a Triton launch whose argument kinds could not be read")
        if len(kinds) != len(args):
            return self.refuse("a Triton launch whose arguments do not match its annotations")
        kargs = []
        for i, (a, kind) in enumerate(zip(args, kinds)):
            if kind == "kernel":
                kargs.append((i, a))
            elif kind != "constexpr":
                return self.refuse("a Triton launch with a tuple argument")
        info = self._info(int(k.function))
        if info is None or len(info) != len(kargs) + 2 or any(s != 8 for _, s in info[len(kargs):]):
            return self.refuse("a Triton kernel's parameters could not be read")
        d = _binsink.triton_digest(k)
        if d is None:
            return self.refuse("a Triton kernel without its binary")
        self.binaries.setdefault(d, k.kernel)
        if covered:
            self.covered.add(d)
        ptr = set(ptr_pos)
        values = []
        for (i, a), (off, size) in zip(kargs, info):
            if i in ptr:
                values.append(("p", off, size, int(a)))
            elif isinstance(a, bool) or isinstance(a, int):
                values.append(("i", off, size, int(a)))
            elif isinstance(a, float):
                if size not in (4, 8):
                    return self.refuse(f"a {size} byte float parameter")
                values.append(("f", off, size, float(a)))
            elif a is None:
                values.append(("i", off, size, 0))
            else:
                return self.refuse(f"a Triton parameter of type {type(a).__name__}")
        for off, size in info[len(kargs):]:
            values.append(("i", off, size, 0))          # the global and profile scratch: none
        g = tuple(int(x) for x in grid)
        self.launches.append({"bin": d, "name": k.metadata.name, "grid": g, "block": (32 * int(md.num_warps), 1, 1),
                              "smem": int(md.shared), "values": values,
                              "psize": max((o + s for _, o, s, _ in values), default=0)})

    def lumen(self, fn, gx, gy, gz, bx, by, bz, smem, stream, params) -> None:
        """A launch through the driver library's cuLaunchKernel (Lumen)."""
        if self.bad is not None:
            return
        try:
            from ..lumen import launch_digests
            h = int(getattr(fn, "value", fn) or 0)
            got = launch_digests.FUNCS.get(h)
            if got is None or not got[0]:
                return self.refuse("a driver launch of a function with no known image")
            digest, mod, name = got
            s = int(getattr(stream, "value", stream) or 0)
            if s != self.stream:
                return self.refuse("a launch on another stream")
            info = self._info(h)
            if info is None:
                return self.refuse("a Lumen kernel's parameters could not be read")
            values = []
            for i, (off, size) in enumerate(info):
                addr = params[i]
                raw = ctypes.string_at(addr, size)
                if size == 8:
                    values.append(("q", off, size, int.from_bytes(raw, "little")))   # pointer or 64 bit integer
                else:
                    values.append(("b", off, size, raw.hex()))
            img = getattr(mod, "ts_image", None)
            if img is None:
                return self.refuse("a Lumen module without its image")
            self.binaries.setdefault(digest, img.encode() + b"\0" if isinstance(img, str) else bytes(img))
            if _sink_on():
                self.covered.add(digest)
            self.launches.append({"bin": digest, "name": name, "grid": (int(gx), int(gy), int(gz)),
                                  "block": (int(bx), int(by), int(bz)), "smem": int(smem), "values": values,
                                  "psize": max((o + s_ for _, o, s_, _ in values), default=0)})
        except Exception as e:  # noqa: BLE001
            self.refuse(f"a Lumen launch could not be described ({type(e).__name__}: {e})")


def _arg_kinds(k) -> Optional[List[str]]:
    """Each launcher argument of compiled Triton kernel ``k`` as "kernel" (passed to the kernel),
    "constexpr" (dropped by the launcher) or "tuple", in the launcher's order; None when unknown.

    Read from the kernel's own signature, the one its launcher annotated (Triton 3.9's annotation
    objects keep their kind in C and expose no field). A kernel with tensor descriptors, whose
    launcher expands them into several parameters, is never described (None)."""
    src = getattr(k, "src", None)
    sig = getattr(src, "signature", None)
    if not isinstance(sig, dict):
        return None
    if getattr(k.metadata, "tensordesc_meta", None):
        return None
    out = []
    for v in sig.values():
        if isinstance(v, tuple):
            out.append("tuple")
        elif not isinstance(v, str) or v.startswith("tensordesc"):
            return None
        else:
            out.append("constexpr" if v == "constexpr" else "kernel")
    run = getattr(k, "run", None)
    ann = getattr(run, "arg_annotations", None)
    if ann is not None and len(ann) != len(out):
        return None
    return out


def _sink_on() -> bool:
    """True while a kernel step's check collection notes the binaries it launches (truestar._binsink)."""
    from .. import _binsink
    return _binsink.SINK[0] is not None


class _DriverHook:
    """Wraps the Lumen driver library's cuLaunchKernel for the length of a recording."""

    def __init__(self, rec: Recorder):
        self.rec = rec
        self.lib = None
        self.orig = None

    def __enter__(self):
        mod = sys.modules.get("truestar.lumen.driver")
        lib = getattr(mod, "_lib", None) if mod is not None else None
        if lib is not None:
            orig = lib.cuLaunchKernel
            rec = self.rec

            def hooked(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
                rec.lumen(fn, gx, gy, gz, bx, by, bz, smem, stream, params)
                if extra is not None:
                    rec.refuse("a driver launch with extra launch options")
                return orig(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra)
            lib.cuLaunchKernel = hooked
            self.lib, self.orig = lib, orig
        self.patched = []
        try:
            from triton.backends.nvidia.driver import CudaLauncher
            from triton.runtime.jit import JITFunction
        except ImportError:
            CudaLauncher = JITFunction = None
        if CudaLauncher is not None:
            rec = self.rec
            call, run = CudaLauncher.__call__, JITFunction.run

            def launcher_call(launcher, gx, gy, gz, stream, function, kernel_metadata, launch_metadata, enter, exit_,
                              *args):
                rec.generic(launcher, gx, gy, gz, stream, function, args)
                return call(launcher, gx, gy, gz, stream, function, kernel_metadata, launch_metadata, enter, exit_,
                            *args)

            def jit_run(fn, *args, **kwargs):
                k = run(fn, *args, **kwargs)
                rec.complete(k)
                return k
            CudaLauncher.__call__ = launcher_call
            JITFunction.run = jit_run
            self.patched = [(CudaLauncher, "__call__", call), (JITFunction, "run", run)]
        _launchrec.REC[0] = self.rec
        return self

    def __exit__(self, *exc):
        _launchrec.REC[0] = None
        for cls, name, orig in self.patched:
            setattr(cls, name, orig)
        if self.lib is not None:
            self.lib.cuLaunchKernel = self.orig
        self.rec.close()


def _active_blocks(dev: int) -> List[Tuple[int, int]]:
    """(address, size) of every allocated block of the caching allocator on ``dev``."""
    out = []
    for seg in torch.cuda.memory._snapshot()["segments"]:
        if seg.get("device") != dev:
            continue
        a = int(seg["address"])
        for b in seg.get("blocks", ()):
            if str(b.get("state", "")).startswith("active"):
                out.append((int(b.get("address", a)), int(b["size"])))
            a += int(b["size"])
    return out


def _merge(spans: Sequence[Tuple[int, int]]) -> List[List[int]]:
    """Overlapping or touching [lo, hi) spans merged, sorted."""
    out: List[List[int]] = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def _find(spans, p: int) -> int:
    import bisect
    i = bisect.bisect_right([s[0] for s in spans], p) - 1
    if i >= 0 and spans[i][0] <= p < spans[i][1]:
        return i
    return -1


DTYPES = {str(d): d for d in (torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int64, torch.int32,
                               torch.int16, torch.int8, torch.uint8, torch.bool)}


_NO_LAUNCH = {"empty", "empty_strided", "new_empty", "new_empty_strided", "empty_like", "detach", "alias",
              "lift_fresh", "sym_size", "sym_stride", "sym_numel", "sym_storage_offset", "is_same_size",
              "record_stream", "set_", "resize_", "_unsafe_view", "_reshape_alias", "as_strided_", "t_",
              "squeeze_", "unsqueeze_", "transpose_"}


def _unseen_torch_ops():
    """A dispatch mode that lists the torch operators of a recording that may launch a CUDA kernel of
    their own (any aten operator but allocations, views and metadata). The recorder only sees Triton and
    Lumen launches, so such an operator's result is missing from an image replay; its scratch then
    holds the replay's fill pattern, and a pattern read as indices (a gather or a KV cache write)
    addresses memory far outside every buffer: an illegal address that poisons the CUDA context
    (test_kvquant_decode on an L40S, 2026-12-17). The recording is refused before any replay instead."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class _Seen(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops: List[str] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            name = getattr(func, "_schema", None)
            name = name.name if name is not None else str(func)
            if name.startswith("aten::") and not getattr(func, "is_view", False):
                base = name[6:]
                if base not in _NO_LAUNCH and _on_cuda(args, kwargs, out):
                    self.ops.append(base)
            return out

    return _Seen()


def _on_cuda(args, kwargs, out) -> bool:
    from torch.utils._pytree import tree_leaves
    return any(isinstance(t, torch.Tensor) and t.is_cuda for t in tree_leaves((args, kwargs or {}, out)))


def record(cp, args, upd: Dict[int, int], rt, key: str, kernels: List[str], binaries: Sequence[str],
           keyed: str) -> Optional[str]:
    """Record the image of this call (``args`` on the device, after its check was stored or reused) and
    write it; None when written, else why not. Never raises for a refusal; the caller's call and
    outputs are not touched (the recording runs on copies of the inputs)."""
    from .runtime import host_reads, update_targets, RandomStep, HostStep, CondStep, LoopStep
    from ..kernel import compiler as K
    plan = cp.plan
    if host_reads(plan, cp.opts):
        return "a step reads the host"
    for _, st in plan.all_steps():
        if isinstance(st, (RandomStep, HostStep, CondStep, LoopStep)):
            return f"a {type(st).__name__} (random keys, host work or control flow on every call)"
    if not all(isinstance(a, torch.Tensor) and a.is_cuda for a in args):
        return "an input is not a CUDA tensor"
    dev = args[0].device
    if any(a.device != dev for a in args):
        return "inputs on several devices"
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev).cuda_stream
    torch.cuda.synchronize(dev)
    base = [a.detach().clone() for a in args]
    args_r = [b.clone() for b in base]
    torch.cuda.synchronize(dev)
    before = _active_blocks(di)
    rec = Recorder(int(stream))
    saved = (rt.mode, rt.update, rt.on_output)
    rt.flag_arena = None        # index check verdicts of this call land in memory the call allocates
    torch.cuda.memory._record_memory_history(enabled="all", context=None, stacks="python", max_entries=1 << 20)
    try:
        rt.mode, rt.update, rt.on_output = "off", update_targets(plan, upd), None
        seen = _unseen_torch_ops()
        with _DriverHook(rec), K.collect_checks(defer=True) as col, seen:
            outs = plan.run(list(args_r), rt)
        pending = list(rt.pending)
        rt.raise_pending()      # (the verified call's indices: the recorded run's raise as the plan's would)
        torch.cuda.synchronize(dev)
        snap = torch.cuda.memory._snapshot()
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)
        rt.mode, rt.update, rt.on_output = saved
    if rec.bad:
        return rec.bad
    if seen.ops:
        return f"a torch operator outside the recorded launches ({', '.join(sorted(set(seen.ops))[:4])})"
    if sorted(col.seen) != list(kernels):
        return "the recorded run checked other kernels than the record"
    # the binaries the kernel steps launched are exactly the receipt's; launches outside a kernel step
    # (a native index_copy, as the plan replay of a receipt runs them too) ride along, by digest
    if rec.covered != set(binaries):
        return "the recorded run launched other binaries than the receipt"
    if not all(isinstance(o, torch.Tensor) and o.device == dev for o in outs):
        return "an output is not a tensor on the device"
    traces = snap.get("device_traces") or []
    events = traces[di] if di < len(traces) else []
    allocs = [(int(e["addr"]), int(e["addr"]) + int(e["size"])) for e in events if e.get("action") == "alloc"]
    scratch = _merge(allocs)
    ins = [(a.data_ptr(), a.data_ptr() + a.untyped_storage().nbytes() - a.storage_offset() * a.element_size())
           for a in args_r]
    pre = sorted((a, a + s) for a, s in before)

    consts: Dict[int, int] = {}          # pre-existing block index -> const region index
    const_spans: List[Tuple[int, int]] = []

    def place(p: int):
        if p == 0:
            return None
        for i, (lo, hi) in enumerate(ins):
            if lo <= p < hi:
                return ("in", i, p - lo)
        # a block that holds the address comes before the end of an input: the allocator places
        # blocks back to back, so one past an input's end is often the start of the next block
        j = _find(scratch, p)
        if j >= 0:
            return ("s", j, p - (scratch[j][0] // ALIGN * ALIGN))
        j = _find(pre, p)
        for i, (lo, hi) in enumerate(ins):
            if p == hi and hi > lo and (j < 0 or _find(pre, lo) == j):
                return ("in", i, p - lo)        # one past the end, inside the input's own block
        if j >= 0:
            if j not in consts:
                consts[j] = len(const_spans)
                const_spans.append(pre[j])
            return ("c", consts[j], p - pre[j][0])
        return False

    launches = []
    for L in rec.launches:
        ptrs, blob = [], bytearray(L["psize"])
        for kind, off, size, v in L["values"]:
            if kind == "p" or (kind == "q" and v != 0 and v >= 1 << 32):
                where = place(v)
                if where is False:
                    return "a pointer parameter outside every known buffer"
                if where is None:
                    continue
                ptrs.append([off, where[0], where[1], where[2]])
            elif kind == "f":
                struct.pack_into("<f" if size == 4 else "<d", blob, off, v)
            elif kind == "b":
                blob[off:off + size] = bytes.fromhex(v)
            else:
                blob[off:off + size] = (int(v) & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
        launches.append({"b": L["bin"], "n": L["name"], "g": list(L["grid"]), "k": list(L["block"]),
                         "m": L["smem"], "p": blob.hex(), "q": ptrs, "o": [off for _, off, _, _ in L["values"]]})
    out_desc = []
    for o in outs:
        where = place(o.data_ptr()) if o.numel() else ("s", 0, 0)
        if where in (False, None) or where[0] == "c":
            return "an output that is not in memory the call wrote"
        out_desc.append({"at": list(where), "dtype": str(o.dtype), "shape": list(o.shape), "stride": list(o.stride())})
    if not launches:
        return "the call launched no kernel"
    checks = []
    for flag, msg, op, node, index, size, unique in pending:
        # each index check's verdict: one byte the call's own kernels wrote, read after the replay
        if not isinstance(flag, torch.Tensor) or not flag.is_cuda or flag.numel() != 1 or flag.element_size() != 1:
            return "an index check whose verdict is not one device byte"
        where = place(flag.data_ptr())
        if where in (False, None) or where[0] != "s":
            return "an index check whose verdict is not in memory the call wrote"
        pos = next((i for i, a in enumerate(args_r) if index is a), None)
        checks.append({"at": list(where), "op": op, "node": node.output.name if node is not None else None,
                       "size": int(size), "unique": bool(unique), "index": pos})
    # the image as data
    s_starts, off = [], 0
    for lo, hi in scratch:
        b = lo // ALIGN * ALIGN
        s_starts.append([off, hi - b])
        off += _align(hi - b)
    s_total = off
    c_starts, off = [], 0
    for lo, hi in const_spans:
        c_starts.append([off, hi - lo])
        off += _align(hi - lo)
    c_total = off
    cbuf = bytearray(c_total)
    for (lo, hi), (o, n) in zip(const_spans, c_starts):
        cbuf[o:o + n] = cu().read(lo, n)
    bins = sorted(rec.binaries)
    header = {"version": IMAGE_VERSION, "key": key, "keyed": keyed, "kernels": list(kernels), "created": time.time(),
              "inputs": [{"dtype": str(a.dtype), "shape": list(a.shape), "stride": list(a.stride()),
                          "align": ins[i][0] % ALIGN} for i, a in enumerate(args_r)],
              "update": sorted([int(i), int(j)] for i, j in upd.items()),
              "outputs": out_desc, "alias_out": [bool(x) for x in plan.alias_out],
              "scratch": s_starts, "scratch_total": s_total, "consts": c_starts, "const_total": c_total,
              "launches": launches, "checks": checks, "covered": sorted(rec.covered),
              "step_errors": cp._step_errors()}
    img = Image(header, {d: rec.binaries[d] for d in bins}, bytes(cbuf))
    # the recording's own check: replays on copies of the inputs, scratch filled with each pattern
    for pat in POISON:
        try:
            a_v = [b.clone() for b in base]
            got = img.run(a_v, dev, poison=pat)
            torch.cuda.synchronize(dev)
        except IndexCheckFailed:
            return "an index check of the image replay on patterned scratch fired"
        except Exception as e:  # noqa: BLE001
            return f"the image replay failed ({type(e).__name__}: {e})"
        for x, y in zip(got, outs):
            if x.shape != y.shape or x.dtype != y.dtype or x.stride() != y.stride() or not torch.equal(_bits(x), _bits(y)):
                return "the image replay on patterned scratch gave other bits"
        for i in upd:
            if not torch.equal(_bits(a_v[i]), _bits(args_r[i])):
                return "the image replay updated an input to other bits"
        if img.const_bytes() != bytes(cbuf):
            return "a buffer that held a value before the call was written"
    try:
        img.save(path_for(program_key(cp, cp.opts), key))
    except OSError as e:
        return f"the image could not be written ({e})"
    return None


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def path_for(pkey: Optional[str], key: str):
    """The image file of program record ``key`` under the program directory ``pkey``."""
    return images_dir() / str(pkey) / f"{key}.tsimage"


# ----------------------------------------------------------------------------- the image


def _seal(data: bytes) -> Optional[str]:
    from .. import compile_cache as CC
    k = CC._seal_key()
    return None if k is None else hmac.new(k, data, hashlib.sha256).hexdigest()


class IndexCheckFailed(RuntimeError):
    """An index check of an image replay fired (``check``: its header entry); TS504, the out of range
    index refusal of the plan path."""

    code = "TS504"

    def __init__(self, check: Dict[str, Any]):
        super().__init__(f"[TS504] {check.get('op')}: an index is out of range")
        self.check = check


class Image:
    """A recorded launch list with its binaries and the bytes of the buffers that held values before
    the call (``consts``)."""

    def __init__(self, header: Dict[str, Any], binaries: Dict[str, Any], consts, mapped=None):
        self.h = header
        self.binaries = binaries
        self._consts = consts
        self._mapped = mapped
        self._const_dev = None
        self._fns = None
        self._prep = None

    # ---- file
    def save(self, path) -> None:
        """Write the image (launch list, kernel binaries, buffer bytes, scratch layout) to ``path``."""
        bins = sorted(self.binaries)
        offs, pos = {}, 0
        for d in bins:
            offs[d] = [pos, len(self.binaries[d])]
            pos += _align(len(self.binaries[d]), 16)
        h = dict(self.h, binaries=offs)
        hb = json.dumps(h, sort_keys=True).encode()
        seal = _seal(hb) or ""
        head = MAGIC + struct.pack("<QQ", len(hb), len(seal)) + hb + seal.encode()
        data_off = _align(len(head), FILE_ALIGN)
        const_off = _align(data_off + pos, FILE_ALIGN)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            f.write(head)
            f.write(b"\0" * (data_off - len(head)))
            for d in bins:
                b = bytes(self.binaries[d])
                f.write(b)
                f.write(b"\0" * (_align(len(b), 16) - len(b)))
            f.write(b"\0" * (const_off - data_off - pos))
            f.write(self._consts)
        from .. import compile_cache as CC
        CC.replace(tmp, path)

    @classmethod
    def load(cls, path) -> Optional["Image"]:
        """The image at ``path``, or None (missing, unreadable, another version, or a seal that does
        not hold)."""
        try:
            f = open(path, "rb")
        except OSError:
            return None
        with f:
            try:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
                return None
        try:
            if mm[:8] != MAGIC:
                return None
            nh, ns = struct.unpack_from("<QQ", mm, 8)
            hb = bytes(mm[24:24 + nh])
            seal = bytes(mm[24 + nh:24 + nh + ns]).decode()
            want = _seal(hb)
            if not seal or want is None or not hmac.compare_digest(seal, want):
                return None
            h = json.loads(hb)
            if h.get("version") != IMAGE_VERSION:
                return None
            data_off = _align(24 + nh + ns, FILE_ALIGN)
            mv = memoryview(mm)
            bins = {d: mv[data_off + o:data_off + o + n] for d, (o, n) in h["binaries"].items()}
            end = data_off + max((_align(o + n, 16) for o, n in h["binaries"].values()), default=0)
            const_off = _align(end, FILE_ALIGN)
            consts = mv[const_off:const_off + int(h["const_total"])]
            if len(consts) != int(h["const_total"]):
                return None
        except (ValueError, KeyError, struct.error, UnicodeDecodeError):
            return None
        return cls(h, bins, consts, mapped=mm)

    def digests_hold(self) -> bool:
        """True when the sha256 of every binary's bytes is the digest it is stored under."""
        from .. import _binsink
        for d, data in self.binaries.items():
            kind = d.split(":", 1)[0]
            if f"{kind}:{_binsink.digest_of(data)}" != d:
                return False
        return True

    def const_bytes(self) -> bytes:
        """The constant parameter bytes of the image, read back from the device copy when one exists."""
        if self._const_dev is None:
            return bytes(self._consts)
        return self._const_dev.cpu().numpy().tobytes()[:len(self._consts)]

    # ---- replay
    def fits(self, args) -> bool:
        """True when ``args`` have the recorded dtypes, shapes, strides and pointer alignment."""
        ins = self.h["inputs"]
        if len(args) != len(ins):
            return False
        for a, d in zip(args, ins):
            if not isinstance(a, torch.Tensor) or not a.is_cuda or str(a.dtype) != d["dtype"] \
                    or list(a.shape) != d["shape"] or list(a.stride()) != d["stride"] or a.data_ptr() % 16 != d["align"] % 16:
                return False
        return True

    def _prepare(self, device: torch.device) -> None:
        di = device.index if device.index is not None else torch.cuda.current_device()
        fns = {}
        prep = []
        for L in self.h["launches"]:
            k = (L["b"], L["n"])
            fn = fns.get(k)
            if fn is None:
                fn = fns[k] = _function(L["b"], self.binaries[L["b"]], L["n"], int(L["m"]), di)
            raw = bytes.fromhex(L["p"])
            buf = ctypes.create_string_buffer(raw, max(1, len(raw)))
            base = ctypes.addressof(buf)
            offs = L["o"]
            # every parameter's address in the launch's buffer (cuLaunchKernel's kernelParams)
            params = (ctypes.c_void_p * max(1, len(offs)))(*[base + o for o in offs])
            prep.append((fn, tuple(L["g"]), tuple(L["k"]), int(L["m"]), buf, [tuple(q) for q in L["q"]], params))
        self._fns = fns
        self._prep = prep

    def run(self, args, device: Optional[torch.device] = None, poison: Optional[int] = None) -> List[torch.Tensor]:
        """Replay the launch list on ``args`` (CUDA tensors laid out as recorded); returns the outputs."""
        device = device or args[0].device
        if self._prep is None:
            self._prepare(device)
        if self._const_dev is None:
            n = int(self.h["const_total"])
            c = torch.empty(max(n, 1), dtype=torch.uint8, device=device)
            if n:
                import warnings
                with warnings.catch_warnings():     # a read only mapping: torch only reads it here
                    warnings.simplefilter("ignore")
                    src = torch.frombuffer(self._consts, dtype=torch.uint8)
                c[:n].copy_(src)
            self._const_dev = c
        total = int(self.h["scratch_total"])
        arena = torch.empty(max(total, 1), dtype=torch.uint8, device=device)
        if poison is not None:
            arena.fill_(poison)
        sp = arena.data_ptr()
        cp_ = self._const_dev.data_ptr()
        sbase = [sp + s for s, _ in self.h["scratch"]]
        cbase = [cp_ + s for s, _ in self.h["consts"]]
        ibase = [a.data_ptr() for a in args]
        bases = {"s": sbase, "c": cbase, "in": ibase}
        stream = torch.cuda.current_stream(device).cuda_stream
        launch = cu().launch
        pack = struct.pack_into
        vp = ctypes.c_void_p
        for fn, g, k, m, buf, ptrs, params in self._prep:
            for off, kind, idx, o in ptrs:
                pack("<Q", buf, off, bases[kind][idx] + o)
            if g[0] * g[1] * g[2] == 0:
                continue
            rc = launch(vp(fn), g[0], g[1], g[2], k[0], k[1], k[2], m, vp(stream), params, None)
            if rc != 0:
                cu().check(rc, "cuLaunchKernel")
        checks = self.h.get("checks") or ()
        if checks:
            # one wait, then each verdict byte (the plan reads its index checks once per call too)
            torch.cuda.current_stream(device).synchronize()
            for c in checks:
                kind, idx, o = c["at"]
                if cu().read(bases[kind][idx] + o, 1) != b"\0":
                    raise IndexCheckFailed(c)
        outs = []
        for d in self.h["outputs"]:
            kind, idx, o = d["at"]
            dt = DTYPES[d["dtype"]]
            if kind == "s":
                src, start = arena, self.h["scratch"][idx][0] + o
            else:
                a = args[idx]
                src = a.view(-1).view(torch.uint8) if a.is_contiguous() else None
                start = o
                if src is None:
                    raise RuntimeError("[TS1358] program image: an output in a strided input")
            es = torch.empty((), dtype=dt).element_size()
            if start % es:
                raise RuntimeError("[TS1358] program image: a misaligned output")
            span = (sum((n - 1) * s for n, s in zip(d["shape"], d["stride"])) + 1) * es if all(d["shape"]) else 0
            typed = src[start:start + max(span, 0)].view(dt) if span else src[start:start].view(dt)
            outs.append(typed.as_strided(d["shape"], d["stride"]) if span else torch.empty(d["shape"], dtype=dt, device=device))
        return outs
