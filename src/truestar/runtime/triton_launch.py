"""Launch Triton kernels on runtime Tensors without torch (docs/RUNTIME_NATIVE.md, design 2.6).

Triton's NVIDIA launcher takes a pointer argument as a Python int or as any object with a
``data_ptr()`` method, so it never needs a torch tensor. What needs torch in the pinned Triton
(3.7.1, also the triton-windows 3.7.1 build) is the driver object: ``GPUDriver.__init__`` imports
torch for the current device, the current stream and the device capability. This module is the
"two function shim" of owner decision 4: ``TruestarCudaDriver`` subclasses Triton's ``CudaDriver``,
skips that constructor and answers those questions from Truestar's own CUDA binding (cuda.py).

Stream rule: inside ``with use_stream(s):`` kernels launch on ``s``. Outside it, when torch is
already loaded in the process, the driver answers exactly as Triton's own does (torch's current
stream and device), so existing torch based Truestar code launches as before; without torch it
answers Truestar's compute stream of the device, never the legacy default stream.

Two launch forms:

* ``launch(fn, grid, *args, **meta)``: a ``@triton.jit`` function called with runtime Tensors (or
  ints for scalars), specialized and cached by Triton as usual.
* ``PreparedKernel``: compiled once from example Tensors, then launched with plain int pointers and
  a prepacked argument list (no specialization and no method call per argument).

``run_kernel_ir(compiled, inputs)`` runs a Truestar kernel IR kernel (``truestar.kernel.compile(...,
"cuda", tune=False)``) on runtime Tensors through the same generated Triton source the torch path
uses.
"""

from __future__ import annotations

import contextlib
import sys
import threading
from typing import Dict, List, Optional, Sequence

from .errors import TritonLaunchError
from .tensor import Device, Tensor, contiguous_strides

_tls = threading.local()
_installed = None
_lock = threading.Lock()


def _override():
    return getattr(_tls, "stream", None)


_blocks = [0]       # use_stream blocks open in any thread of the process


@contextlib.contextmanager
def use_stream(stream):
    """Kernels launched through Triton in this block go to ``stream`` (a cuda.Stream)."""
    drv = install_driver()
    with _lock:
        _blocks[0] += 1
        drv.__dict__.pop("get_current_stream", None)     # every thread asks the thread aware methods
        drv.__dict__.pop("get_current_device", None)
    prev = getattr(_tls, "stream", None)
    _tls.stream = stream
    try:
        yield stream
    finally:
        _tls.stream = prev
        with _lock:
            _blocks[0] -= 1


def _torch_answers(drv, t) -> None:
    """With torch loaded, its CUDA initialized and no use_stream block open in the process, make the
    driver answer the current stream and device with the very callables Triton's own driver takes
    (GPUDriver.__init__: torch's raw current stream getter, torch.cuda.current_device). The methods
    give the same answers with a stream override check, a torch check and torch's Python stream
    object around them: Python calls on every launch that Triton's driver does not make, kept for the
    rest of a process once a torch free launch had installed the driver (A10G suite, Triton 3.8.0: a
    plain f32 AdamW step after tests/test_runtime_native.py made 702 Python calls for 24 plan steps
    against a bar of 576, 27 each of get_current_stream and _override, 54 of is_initialized). A
    use_stream block takes them back first (use_stream)."""
    raw = getattr(t._C, "_cuda_getCurrentRawStream", None)
    if raw is None:
        return
    with _lock:
        if _blocks[0] == 0 and _installed is drv:
            drv.__dict__["get_current_stream"] = raw
            drv.__dict__["get_current_device"] = t.cuda.current_device


def _make_driver_class():
    try:
        from triton.backends.nvidia.driver import CudaDriver, CudaLauncher, CudaUtils
    except Exception as e:      # noqa: BLE001 (any import failure means no usable launcher)
        raise TritonLaunchError("TS1597", f"Triton's NVIDIA backend could not be imported: {e}") from None

    from . import cuda

    class TruestarCudaDriver(CudaDriver):
        """Triton's CUDA driver with the torch questions answered by Truestar's binding."""

        truestar = True

        def __init__(self):      # deliberately not GPUDriver.__init__ (it imports torch)
            self.utils = CudaUtils()
            self.launcher_cls = CudaLauncher

        @staticmethod
        def _torch():
            return sys.modules.get("torch")

        def get_current_device(self):
            s = _override()
            if s is not None:
                return s.device.index
            t = self._torch()
            if t is not None and t.cuda.is_initialized():
                _torch_answers(self, t)
                return t.cuda.current_device()
            return getattr(_tls, "device", 0)

        def set_current_device(self, index):
            t = self._torch()
            if t is not None and t.cuda.is_initialized():
                t.cuda.set_device(index)
            _tls.device = int(index)
            cuda.device(int(index)).activate()

        def get_current_stream(self, index=None):
            s = _override()
            if s is not None:
                return s.handle
            index = self.get_current_device() if index is None else index
            t = self._torch()
            if t is not None and t.cuda.is_initialized():
                _torch_answers(self, t)
                return t.cuda.current_stream(index).cuda_stream
            return cuda.device(int(index)).stream().handle

        def get_device_capability(self, index=None):
            index = self.get_current_device() if index is None else index
            return cuda.device(int(index)).capability

        # The driver is process wide once installed, so with torch loaded every torch question
        # takes Triton's own answer: do_bench and the autotuner of torch based code (the compiler's
        # tuner, triton.testing) keep working in a process that also ran a torch free launch.
        # Without torch they are refused with TS1597, never a silent torch import.

        def get_active_torch_device(self):
            t = self._torch()
            if t is None:
                raise TritonLaunchError("TS1597", "no torch in this process: Triton's torch device is not available")
            return t.device("cuda", self.get_current_device())

        def get_device_interface(self):
            t = self._torch()
            if t is None:
                raise TritonLaunchError("TS1597", "triton.testing needs torch; time with runtime events instead")
            return t.cuda

        def get_benchmarker(self):
            if self._torch() is None:
                raise TritonLaunchError("TS1597", "Triton's do_bench needs torch; time with runtime events instead")
            return CudaDriver.get_benchmarker(self)

        def get_empty_cache_for_benchmark(self):
            if self._torch() is None:
                raise TritonLaunchError("TS1597", "Triton's benchmark cache buffer needs torch")
            return CudaDriver.get_empty_cache_for_benchmark(self)

    return TruestarCudaDriver


def install_driver():
    """Make Triton's active driver the torch free one (idempotent). Returns it."""
    global _installed
    if _installed is not None:
        return _installed
    with _lock:
        if _installed is None:
            from triton.runtime import driver as tdriver
            cls = _make_driver_class()
            from . import cuda
            cuda.device(0).activate()       # the primary context is current before Triton loads modules
            drv = cls()
            tdriver.set_active(drv)
            _installed = drv
    return _installed


def _device_of(args) -> Optional[Device]:
    for a in args:
        if isinstance(a, Tensor):
            if a.device.type != "cuda":
                raise TritonLaunchError("TS1597", f"Triton kernels take CUDA tensors, got {a.device}")
            return a.device
    return None


def launch(fn, grid, *args, stream=None, **meta):
    """Launch a @triton.jit function on runtime Tensors. Inputs' ready events are waited for on
    the launch stream; Tensor arguments are recorded as produced by this launch afterwards."""
    from . import cuda
    install_driver()
    dev = _device_of(args)
    d = cuda.device(dev.index if dev is not None else 0)
    s = stream if stream is not None else d.stream()
    for a in args:
        if isinstance(a, Tensor):
            a.wait_on(s)
    meta = dict(meta, enable_fp_fusion=False)
    with use_stream(s):
        d.activate()
        fn[grid](*args, **meta)
    ev = s.record()
    for a in args:
        if isinstance(a, Tensor):
            a.ready = ev
    return ev


class PreparedKernel:
    """A Triton kernel compiled once for one argument specialization, launched with ints.

    ``PreparedKernel(fn, grid, example_args, meta)`` compiles (Triton warmup) with the example
    arguments; ``__call__(*args)`` takes the same positional arguments where every pointer may be
    an int (or a Tensor) and enqueues one launch on the given stream."""

    def __init__(self, fn, grid, example_args: Sequence, meta: Dict, device: int = 0):
        from triton import knobs
        from . import cuda
        install_driver()
        self.device = cuda.device(device)
        self.device.activate()
        self.fn = fn
        self.grid = tuple(grid) + (1,) * (3 - len(tuple(grid)))
        self.meta = dict(meta)
        with use_stream(self.device.stream()):
            self.compiled = fn.warmup(*example_args, grid=self.grid, **self.meta)
        self.compiled._init_handles()
        names = list(fn.arg_names)
        n_pos = len(example_args)
        self._slots: List[object] = []          # per jit parameter: position index or a fixed value
        for k, nm in enumerate(names):
            if k < n_pos:
                self._slots.append(k)
            elif nm in self.meta:
                self._slots.append(("const", self.meta[nm]))
            else:
                p = fn.params[k]
                if p.has_default:
                    self._slots.append(("const", p.default))
                else:
                    raise TritonLaunchError("TS1597", f"kernel {fn.__name__}: no value for parameter {nm!r}")
        self._knobs = knobs

    @property
    def binary_hash(self) -> str:
        """The compiled kernel's hash."""
        return self.compiled.hash

    def pack(self, *args) -> list:
        """The launch arguments in parameter order: data pointers for tensors, defaults for constants.

        Args:
            *args: the kernel's arguments.

        Returns:
            The list.
        """
        out = []
        for sl in self._slots:
            if isinstance(sl, int):
                a = args[sl]
                out.append(a.data_ptr() if isinstance(a, Tensor) else a)
            else:
                out.append(sl[1])
        return out

    def __call__(self, *args, stream=None, packed: Optional[list] = None):
        s = stream if stream is not None else self.device.stream()
        vals = packed if packed is not None else self.pack(*args)
        k = self.compiled
        kn = self._knobs.runtime
        self.device.activate()
        lm = k.launch_metadata(self.grid, s.handle, *vals) if kn.launch_enter_hook is not None else None
        k.run(self.grid[0], self.grid[1], self.grid[2], s.handle, k.function, k.packed_metadata, lm,
              kn.launch_enter_hook, kn.launch_exit_hook, *vals)


# ---------------------------------------------------------------------- Truestar kernel IR

def _limits(dev):
    smem = dev.shared_per_block_optin or dev.shared_per_block
    return dev.sm_count, smem, dev.total_memory


def _cc(dev):
    """The device's compute capability: a T4 (7, 5) plans the sm_75 attention blocks."""
    return tuple(dev.capability)


class _IRLaunch:
    """Everything about one input signature of a kernel IR kernel: argument order, output specs,
    the int arguments, and the prepared Triton kernels (built on first use)."""

    __slots__ = ("in_order", "out_specs", "ints", "fn", "grid", "meta", "post", "has_ws", "ws_numel", "pk", "ppk")


_ir_cache: "weakref.WeakKeyDictionary" = None


def _ir_launch(ck, inputs, dev, config) -> _IRLaunch:
    from ..kernel import ir, reference
    from ..kernel import triton_backend as tb

    shapes = {n: tuple(v.shape) for n, v in inputs.items()}
    env_user = reference.bind_sizes(ck.kernel, shapes)
    env = {}
    for b in ck.kernel.inputs:
        cb = next(x for x in ck.ck.inputs if x.name == ck.in_map[b.name])
        for su, sc in zip(b.shape, cb.shape):
            if isinstance(sc, ir.Sym):
                env[sc.name] = env_user[su.name]
    L = _IRLaunch()
    L.out_specs = []
    for o, co in zip(ck.kernel.outputs, ck.ck.outputs):
        shape = tuple(a.size if isinstance(a.size, int) else env[a.size.name] for a in co.axes)
        L.out_specs.append((o.name, shape, o.dtype))
    canon_to_user = {c: u for u, c in ck.in_map.items()}
    L.in_order = [canon_to_user[b.name] for b in sorted(ck.ck.inputs, key=lambda b: b.name)]
    sym_vals = [env[sy.name] for sy in sorted(ck.ck.symbols(), key=lambda sy: sy.name)]
    strides = []
    for n in L.in_order:
        strides += list(inputs[n].strides)
    for _, shape, _ in L.out_specs:
        strides += list(contiguous_strides(shape))
    # tensors past 2**31 elements run the wide form of the same program (64 bit offsets, same bits)
    reach = [tb.extent(tuple(inputs[n].shape), tuple(inputs[n].strides)) for n in L.in_order]
    for _, shape, _ in L.out_specs:
        reach.append(tb.extent(shape, contiguous_strides(shape)))
    module = ck.wide_art().module if tb.needs_wide(reach) else ck.art.module
    # the runtime's devices are NVIDIA GPUs (runtime.cuda): plan their tiles as the torch path does
    with tb.target_limits(*_limits(dev), nvidia=True, cc=_cc(dev)):
        # no fused split KV merge here: its tickets are a torch tensor (two launches, same bits)
        L.fn, L.grid, extra, L.meta = tb.prepare(module, ck.ck, ck.art.plan, env, config=config,
                                                 tickets=False)
        cfg = tb.default_config(ck.art.plan, env) if config is None else config
        L.post = tb.split_k_epilogue(module, ck.art.plan, env, cfg)
        L.ws_numel = tb.launch_workspace_elems(ck.art.plan, env, cfg) if L.post is not None else 0
    L.ints = list(strides) + list(sym_vals) + list(extra)
    L.has_ws = ck.art.plan.kind in ("contraction", "attention")
    L.pk = L.ppk = None
    return L


def run_kernel_ir(ck, inputs: Dict[str, Tensor], config: Optional[dict] = None, stream=None,
                  raw: bool = True) -> Dict[str, Tensor]:
    """Run the Truestar kernel ``ck`` (a kernel layer CompiledKernel for "cuda") on runtime
    Tensors: same generated Triton source, same launch plan as the torch path's default config
    (``tune=False``), outputs allocated from the device pool. raw=True launches through
    PreparedKernel with int pointers (prepared once per input signature: shapes, strides, dtypes
    and 16 byte pointer alignment); raw=False through the JIT with Tensors."""
    global _ir_cache
    import weakref
    from . import alloc, cuda
    from .tensor import empty

    if ck.art.backend != "triton":
        raise TritonLaunchError("TS1597", f"kernel {ck.name} was compiled for {ck.art.backend}, not CUDA Triton")
    if ck.checks:
        raise TritonLaunchError("TS1597", f"kernel {ck.name}: compiled in checks are not run by the native launcher yet")
    dev_t = None
    for b in ck.kernel.inputs:
        t = inputs[b.name]
        if not isinstance(t, Tensor) or t.device.type != "cuda":
            raise TritonLaunchError("TS1597", f"kernel {ck.name}: input {b.name} must be a CUDA runtime Tensor")
        if t.dtype.name != b.dtype:
            raise TritonLaunchError("TS1597", f"kernel {ck.name}: input {b.name} is {t.dtype}, built for {b.dtype}")
        dev_t = dev_t or t.device
    dev = cuda.device(dev_t.index if dev_t is not None else 0)
    s = stream if stream is not None else dev.stream()
    if _ir_cache is None:
        _ir_cache = weakref.WeakKeyDictionary()
    per = _ir_cache.setdefault(ck, {})
    sig = (dev.index, None if config is None else tuple(sorted(config.items())),
           tuple((n, t.shape, t.strides, t.dtype.name, t.data_ptr() % 16 == 0) for n, t in sorted(inputs.items())))
    L = per.get(sig)
    if L is None:
        L = per[sig] = _ir_launch(ck, inputs, dev, config)
    cdev = Device("cuda", dev.index)
    pool = alloc.default_pool(cdev)
    outs = [empty(shape, dt, cdev, pool, stream=s) for _, shape, dt in L.out_specs]
    ins = [inputs[n] for n in L.in_order]
    ws = None
    if L.has_ws:
        ws = outs[0] if L.post is None else empty((max(L.ws_numel, 1),), "float32", cdev, pool, stream=s)
    args = ins + outs + L.ints + ([ws] if L.has_ws else [])
    for t in ins:
        t.wait_on(s)
        t.record_stream(s)    # an input freed later is not reused before this launch is done
    if raw:
        if L.pk is None:
            L.pk = PreparedKernel(L.fn, L.grid, args, L.meta, dev.index)
            if L.post is not None:
                pfn, pgrid, pmeta = L.post
                L.ppk = PreparedKernel(pfn, pgrid, args, pmeta, dev.index)
        L.pk(*args, stream=s)
        if L.ppk is not None:
            L.ppk(*args, stream=s)
    else:
        with use_stream(s):
            dev.activate()
            L.fn[L.grid](*args, **L.meta)
            if L.post is not None:
                pfn, pgrid, pmeta = L.post
                pfn[pgrid](*args, **pmeta)
    ev = s.record()
    for t in outs:
        t.ready = ev
    if ws is not None and ws is not outs[0]:
        ws.ready = ev         # its block was taken for s: the free records on s, reuse waits for it
    return {name: t for (name, _, _), t in zip(L.out_specs, outs)}
