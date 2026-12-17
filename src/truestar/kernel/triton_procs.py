"""Triton compiles of generated kernels in worker processes.

A cold first call compiles several Triton binaries at once in the prefetch threads
(kernel/compiler.py, ``_submit_prefetch``). Triton's front end (the Python AST walk that builds
the TTIR) holds the GIL, and so does the calling process's own work beside it (lowering, the Lumen
GEMM timing loop, the float64 reference), so those threads take turns: encoder cold first result,
L40S, 2026-12-06: its attention kernel compiled in 1.57 s alone and in 2.35 s beside the program's
other two compiles and the calling thread. Here each compile that misses the cache runs in a worker
process instead (no torch, no CUDA context: ``triton.compile`` for an explicit target writes its
binary into the same TRITON_CACHE_DIR), and the calling thread then takes Triton's own compile()
path, which finds that binary in the cache. A binary is the same whichever process compiles it
(the same source, signature, constants, attributes, options, target and Triton install), so no
result changes. Anything unexpected (no worker, a worker that fails or dies, a job that cannot be
pickled) leaves the compile to the calling thread, as before.

``TRUESTAR_TRITON_PROCS=0`` compiles in the calling process (threads), as before this module.

The pool starts with ``FIRST`` workers and grows to tune._workers() once ``GROW_AT`` kernels whose
first call compiles a Triton binary were compiled (``need``). Each worker's start imports Triton,
about 0.4 s of CPU: on the 8 vCPU L40S box (4 cores) seven of them at once cost the decode cold
first result 0.26 s (4.53 s with two, 4.79 s with seven) and the encoder 0.19 s, while resnet18's 74
compiles want the full pool (13.65 s with two workers only, 8.66 s grown). Which process compiles a
binary changes no bit of it.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

stats = {"started": 0, "routed": 0, "failed": 0}


def enabled() -> bool:
    """False when TRUESTAR_TRITON_PROCS is 0, off, false or no (Triton compiles in this process)."""
    return os.environ.get("TRUESTAR_TRITON_PROCS", "1").strip().lower() not in ("0", "off", "false", "no")


class _Worker:
    def __init__(self, proc):
        self.proc = proc
        self.lock = threading.Lock()


class _Pool:
    """Worker processes (``_child``), started once per process and kept. Each worker serves one
    job at a time; a caller takes a free worker (or waits for one), so at most ``n`` compiles run
    at once, the size of the prefetch thread pool."""

    def __init__(self, n: int):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   TRUESTAR_TRITON_PROCS="0")
        env["PYTHONPATH"] = os.pathsep.join([root] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        self.env = env
        self.free = []
        self.all = []
        self.cv = threading.Condition()
        self.add(n)

    def add(self, n: int) -> None:
        """Start ``n`` more workers."""
        import subprocess
        import sys
        for _ in range(n):
            try:
                p = subprocess.Popen([sys.executable, "-c", "from truestar.kernel.triton_procs import _child; _child()"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     env=self.env, bufsize=0)
            except OSError:
                break
            w = _Worker(p)
            with self.cv:
                self.free.append(w)
                self.all.append(w)
                self.cv.notify()
            stats["started"] += 1

    def take(self) -> Optional[_Worker]:
        with self.cv:
            while not self.free:
                if not self.all:
                    return None
                self.cv.wait()
            return self.free.pop()

    def give(self, w: _Worker, alive: bool) -> None:
        with self.cv:
            if alive:
                self.free.append(w)
            else:
                if w in self.all:
                    self.all.remove(w)
                try:
                    w.proc.kill()
                    w.proc.wait()
                except OSError:
                    pass
            self.cv.notify()

    def close(self) -> None:
        with self.cv:
            for w in self.all:
                try:
                    w.proc.stdin.close()
                except OSError:
                    pass
            for w in self.all:
                try:
                    w.proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    w.proc.kill()
                    w.proc.wait()
            self.all, self.free = [], []
            self.cv.notify_all()


_pool: Optional[_Pool] = None
_pool_lock = threading.Lock()


FIRST = 2       # workers started with Triton's driver
GROW_AT = 16    # Triton binaries the process's programs will compile before the pool grows to full size


def start(n: Optional[int] = None) -> None:
    """Start the first workers (once per process; they import Triton while the program lowers):
    ``FIRST`` of them, or ``n``. ``need`` grows the pool to its full size when enough binaries are
    coming to pay for the workers' start (each imports Triton: about 0.4 s of CPU)."""
    global _pool
    if not enabled():
        return
    with _pool_lock:
        if _pool is not None:
            return
        import atexit
        from . import tune
        _pool = _Pool(min(n or FIRST, tune._workers()))
        atexit.register(close)


_needed = 0


def need() -> None:
    """One more kernel whose first call compiles a Triton binary. At ``GROW_AT`` of them the pool
    grows to tune._workers() (once): a program with a few compiles keeps ``FIRST`` workers."""
    global _needed
    _needed += 1
    if _needed != GROW_AT or not enabled():
        return
    with _pool_lock:
        pool = _pool
    if pool is None:
        return
    from . import tune
    more = tune._workers() - len(pool.all)
    if more > 0:
        threading.Thread(target=pool.add, args=(more,), daemon=True, name="truestar-triton-procs").start()


def close() -> None:
    """Stop the workers (at exit; tests)."""
    global _pool, _needed
    _needed = 0
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None


def compile_in_worker(src, target, options, env_vars, triton_dir: str) -> bool:
    """Compile ``src`` (a Triton ASTSource of a generated kernel module) in a worker into
    ``triton_dir``. True when the worker wrote the binary; False leaves the compile to the caller."""
    import pickle
    import struct
    pool = _pool
    if pool is None or not enabled():
        return False
    try:
        fn = src.fn
        mod = fn.fn.__module__
        if not mod.startswith("truestar_kernel_triton_"):    # a fixed module (wrap_static): here
            return False
        import sys
        path = getattr(sys.modules.get(mod), "__file__", None)
        if not path:
            return False
        parts = (path, mod, fn.fn.__name__, dict(src.signature), dict(src.constants),
                 dict(src.attrs or {}), target, dict(options or {}), dict(env_vars), triton_dir)
        job = pickle.dumps(parts)
        ident = repr((parts[:3], sorted(parts[3].items()), sorted((repr(k), repr(v)) for k, v in parts[4].items()),
                      sorted((repr(k), repr(v)) for k, v in parts[5].items()), repr(target),
                      sorted((str(k), repr(v)) for k, v in parts[7].items()), sorted(parts[8].items()), triton_dir))
    except Exception:  # noqa: BLE001 (not picklable: the caller compiles)
        return False
    with _inflight_lock:            # the same request already sent (compile_early): wait for it
        ev = _inflight.get(ident)
        mine = ev is None
        if mine:
            ev = _inflight[ident] = [threading.Event(), False]
    if not mine:
        ev[0].wait()
        return ev[1]
    try:
        ev[1] = _send(pool, job, src)
    finally:
        ev[0].set()
    return ev[1]


_inflight: dict = {}
_inflight_lock = threading.Lock()


def _send(pool, job, src) -> bool:
    import struct
    w = pool.take()
    if w is None:
        return False
    ok, alive = False, True
    try:
        with w.lock:
            w.proc.stdin.write(struct.pack("<I", len(job)) + job)
            w.proc.stdin.flush()
            launcher_ahead(src)
            r = w.proc.stdout.read(1)
        if r == b"\x01":
            ok = True
        elif r != b"\x00":
            alive = False       # the worker died
    except (OSError, ValueError):     # a broken or closed pipe: the caller compiles
        alive = False
    finally:
        pool.give(w, alive)
    stats["routed" if ok else "failed"] += 1
    return ok


early_stats = {"sent": 0, "skipped": 0}

_RUN_KEYS_HOOK: list = []


def _run_keys_hook(jit_function) -> bool:
    """True when the installed Triton's JITFunction.run adds the stages inspection hook's field to a
    request (Triton 3.9 does; Triton 3.6 has the hook, which its compiler calls, but run adds no
    field). compile_early forms its request the way run does: with the field on Triton 3.6 the two
    requests differed and the worker compiled the cold first call's binary twice
    (tests/test_triton_procs.py on torch 2.11). Read once from run's source; unreadable source
    keeps the field (the newer layout)."""
    if not _RUN_KEYS_HOOK:
        try:
            import inspect
            _RUN_KEYS_HOOK.append("custom_pipeline" in inspect.getsource(jit_function.run))
        except (OSError, TypeError):
            _RUN_KEYS_HOOK.append(True)
    return _RUN_KEYS_HOOK[0]


def compile_early(fn, args, meta, capability) -> None:
    """Send a prefetch's compile to a worker before Triton's driver exists (in a cold cache the
    driver's C utilities take a 0.3 s host compile, and every warmup waits for them: encoder cold
    first result, its attention kernel's compile started 0.35 s after the dry run asked for it).

    The request is formed as JITFunction.run forms it for a warmup (the binder of the kernel's
    signature over the same arguments, then _pack_args), with the target the driver would report
    (``cuda``, the device's capability, warp size 32), and compiled in a thread of its own here. The
    warmup that follows forms its request again; compile_in_worker matches it to this one and waits
    for it, so nothing is compiled twice. A request formed differently is only a compile that no one
    reads: the warmup's own request compiles as before."""
    pool = _pool
    if pool is None or not enabled():
        early_stats["skipped"] += 1
        return
    try:
        from triton import knobs
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import ASTSource, get_cache_invalidating_env_vars, make_backend
        from triton.runtime.jit import JITFunction, MockTensor, create_function_from_signature
        if not isinstance(fn, JITFunction):
            early_stats["skipped"] += 1
            return
        target = GPUTarget("cuda", capability[0] * 10 + capability[1], 32)
        backend = make_backend(target)
        binder = create_function_from_signature(fn.signature, fn.params, backend)
        kwargs = dict(meta)
        kwargs["debug"] = kwargs.get("debug", fn.debug) or knobs.runtime.debug
        kwargs["instrumentation_mode"] = knobs.compilation.instrumentation_mode
        if hasattr(knobs.compilation, "fpsan_homomorphic_casts"):      # Triton 3.9.0's run sets it too
            kwargs["fpsan_homomorphic_casts"] = knobs.compilation.fpsan_homomorphic_casts
        bound_args, specialization, options = binder(*map(MockTensor.wrap_dtype, args), **kwargs)
        # JITFunction.run adds a cache field for a stage inspection hook (Truestar's own fpstrict
        # hook is one, installed in every process): without it this request had one attribute
        # fewer than the warmup's, so compile_in_worker took them for two binaries and the worker
        # compiled each first call binary twice (tests/test_triton_procs.py, the cold first call)
        hook = getattr(knobs.runtime, "add_stages_inspection_hook", None)
        if hook is not None and _run_keys_hook(JITFunction):
            specialization.append(f'("custom_pipeline", {hook()[1]})')
        options, signature, constexprs, attrs = fn._pack_args(backend, kwargs, bound_args, specialization, options)
        src = ASTSource(fn, signature, constexprs, attrs)
        from .. import hopper_mma
        if hopper_mma.wants(target) and hopper_mma.ours(fn):   # the key the warmup will form there
            env_vars = hopper_mma.env_vars_for(target)
        else:
            env_vars = get_cache_invalidating_env_vars()
        tdir = os.environ.get("TRITON_CACHE_DIR")
        from . import aotlib
        if not tdir or aotlib.contains(src, target, options.__dict__, env_vars):   # nothing to compile
            early_stats["skipped"] += 1
            return
    except Exception:  # noqa: BLE001 (another Triton layout: the warmup compiles as before)
        early_stats["skipped"] += 1
        return
    early_stats["sent"] += 1
    threading.Thread(target=compile_in_worker, args=(src, target, options.__dict__, env_vars, tdir),
                     daemon=True, name="truestar-triton-early").start()


launcher_stats = {"built": 0, "failed": 0}


def launcher_ahead(src) -> None:
    """Build the C launcher of ``src``'s binary into Triton's cache while the worker compiles it.

    Triton builds a launcher (a host C compile, 0.2 to 0.3 s) at a binary's first load, and the
    prefetch built it right after the compile (compiler._prebuild_launcher), on the first call's
    critical path: encoder cold first result, the attention kernel's launcher ended 0.25 s after
    its compile. The launcher's C source depends only on the kernel's signature, its constants and
    its tensor descriptors (none in a generated Truestar kernel), all known before the compile, so
    it is built here with the very arguments Triton's CudaLauncher passes; the later load finds it
    under the same key. A different source (another Triton layout, descriptors after all) only means
    the load builds its own, as before.

    Triton 3.7 and later build no launcher per kernel: CudaLauncher takes the one C launch of the
    driver's utilities (driver.py: ``launcher = triton.runtime.driver.active.utils.launch``), and the
    module has no ``make_launcher``. There is nothing to build ahead then, so nothing is built or
    counted (it counted a failure per compile before)."""
    try:
        from triton.backends.nvidia import driver as nd
        if not hasattr(nd, "make_launcher"):
            return
        constants = dict(getattr(src, "constants", {}) or {})
        arg_idx = lambda x: (src.fn.arg_names.index(x), ) if isinstance(x, str) else x  # noqa: E731
        constants = {arg_idx(i): v for i, v in constants.items()}
        signature = dict(src.signature)
        text = nd.make_launcher(constants, signature, [])
        nd.compile_module_from_src(src=text, name="__triton_launcher", library_dirs=nd.library_dirs(),
                                   include_dirs=nd.include_dirs, libraries=nd.libraries)
        launcher_stats["built"] += 1
    except Exception:  # noqa: BLE001 (the load builds it and raises what it raises)
        launcher_stats["failed"] += 1


def _child() -> None:
    """A worker: length prefixed pickled jobs on stdin, one byte back per job (1 compiled, 0 the
    compile raised: the caller compiles it and raises what it raises)."""
    import importlib.util
    import pickle
    import struct
    import sys
    inp = sys.stdin.buffer
    out = os.fdopen(os.dup(1), "wb", 0)     # the reply channel; anything printed goes to stderr
    os.dup2(2, 1)
    import triton
    from triton.compiler.compiler import ASTSource

    from .. import hopper_mma
    mods = {}
    while True:
        head = inp.read(4)
        if len(head) < 4:
            return
        try:
            path, modname, fname, sig, consts, attrs, target, options, env_vars, tdir = \
                pickle.loads(inp.read(struct.unpack("<I", head)[0]))
            os.environ["TRITON_CACHE_DIR"] = tdir
            hopper_mma.apply_env_vars(env_vars)    # sm_90: DISABLE_MMA_V3 as the key says
            m = mods.get((path, modname))
            if m is None:
                spec = importlib.util.spec_from_file_location(modname, path)
                m = importlib.util.module_from_spec(spec)
                sys.modules[modname] = m
                spec.loader.exec_module(m)
                mods[(path, modname)] = m
            fn = getattr(m, fname)
            triton.compile(ASTSource(fn, sig, consts, attrs), target=target, options=options, _env_vars=env_vars)
            out.write(b"\x01")
        except Exception:  # noqa: BLE001
            out.write(b"\x00")
