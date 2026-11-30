"""Compile a kernel for a backend, with a cache keyed on the kernel's canonical IR and verification.

Cache layers, fastest first:

1. In process: canonical IR hash -> loaded module. A second compile of the same kernel, or of a
   kernel that differs only in names, costs one hash.
2. On disk: the generated module is written to `<cache>/<backend>/<hash>.py`. Triton and numba
   key their own binary caches on that source, so a new process that compiles the same kernel
   skips code generation and the backend compiler.

The cache key covers the canonical IR, the backend, compile options and CODEGEN_VERSION, so an
edit to one layer of a model recompiles only the kernels whose IR changed.

GPU launch configs (block sizes, warps, stages) are autotuned per shape bucket and stored next to
the generated modules; see tune.py.
"""

from __future__ import annotations

import contextvars
import hashlib
import importlib.util
import os
import re
import sys
import threading
import warnings
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from . import checks as checks_mod
from . import ir, reference, tune, verify

CODEGEN_VERSION = "16"  # 3: contraction tiles and split K (main); 4: strided loads, conv and window shapes; 5: sentinels in the conv and window shapes; 6: batch axes folded into contraction rows; 7: deterministic K chunks (det_k_chunk); 8: deterministic attention spells out its fused multiply adds; 9: deterministic contractions start their K sum from an opaque zero (triton_backend._acc_zero); 10: every contraction and implicit GEMM convolution does, in the default mode too, and Metal sources turn FP contraction off; 11: the sprint 1 merge (round32 for fused CPU float32 values, rnd_bfloat16 and rnd_float16 inline roundings, twin contractions and row statistic prologues, the frozen K walk buckets, folded grouped query decode, attention log sum exp output, 512 element pointwise tiles, unrolled short reductions); 12: one split KV chunk rule for every mode (decode_kv_chunk) and the chunk merge kernel of the decode attention (wt/decattn); 13: strided loads compute in the kernel's math dtype (float64 islands read through a concatenation); 14: every contraction takes the deterministic K walk (batch invariant rows in the default mode); 15: contraction kernels with several outputs of one product (the optimizer update in the weight gradient epilogue, wt/trainstep2) and the programmatic dependent launch header (TRUESTAR_PDL); 16: cross vendor exact kernels (portable tensor cores on AMD integer matrix instructions, round once attention, wt/xvendor)

_BACKENDS = {"cuda": "triton", "gpu": "triton", "triton": "triton", "rocm": "triton", "hip": "triton",
             "cpu": "numba", "numba": "numba", "metal": "metal"}
_DEVICE_OF = {"triton": "cuda", "numba": "cpu", "metal": "metal"}
_NUMBA_PURPOSE = "The kernel layer's 'cpu' backend"


def cache_dir() -> Path:
    d = os.environ.get("TRUESTAR_CACHE_DIR")
    return Path(d) if d else Path.home() / ".cache" / "truestar" / "kernels"


@dataclass
class CacheStats:
    memory_hits: int = 0
    disk_hits: int = 0
    misses: int = 0

    def reset(self):
        self.memory_hits = self.disk_hits = self.misses = 0


stats = CacheStats()
_memory: Dict[str, "_Artifact"] = {}
_verified: set = set()  # (artifact key, input signature) already checked against the reference
# A verification group (compiler/dynamic.py, shape buckets): while one is set, a kernel is checked
# once per (group, binary) instead of once per shape signature. The binary is everything Triton
# compiles a variant for (function, constexpr meta, launch config, the 1 and divisible by 16
# specialization of strides and the 16 byte alignment of pointers), so a shape that runs another
# binary in the same group is still checked on its own. None (the default) keeps per shape checks.
verify_group: contextvars.ContextVar = contextvars.ContextVar("truestar_verify_group", default=None)
group_skips = [0]   # checks skipped because the group had verified the same binary (for reports)


def _spec_bits(v) -> tuple:
    """What Triton specializes an argument on by default: pointers on 16 byte alignment, ints on
    being 1 and on divisibility by 16."""
    if hasattr(v, "data_ptr"):
        return ("p", v.data_ptr() % 16 == 0)
    if isinstance(v, (bool, float)) or v is None:
        return ("c",)
    return ("i", v == 1, v % 16 == 0)


def _binary_id(L, got, backend: str) -> tuple:
    """Identity of the compiled binary one launch runs (see verify_group)."""
    if backend != "triton":         # numba and Metal compile once per dtype signature, never per size
        return (backend,)
    params = getattr(L.fn, "params", None)
    if params is None:          # not a JIT function (a library call): nothing to specialize
        return ("lib", L.lib is not None)
    plain = [q.name for q in params if not q.is_constexpr]
    end = len(plain) - (1 if L.has_ws else 0)
    int_names = plain[end - len(L.int_args):end]
    skip = set(getattr(L.fn, "do_not_specialize", ()) or ())
    ints = tuple(("u",) if n in skip else _spec_bits(v) for n, v in zip(int_names, L.int_args))
    ptrs = tuple(_spec_bits(got[n]) for n in L.in_order)
    post = None if L.post is None else (getattr(L.post[0], "__name__", ""), tuple(sorted(L.post[2].items())))
    return (getattr(L.fn, "__name__", ""), tuple(sorted(L.meta.items())), ptrs, ints, post,
            L.lib is not None)


def _vsig(L, got, backend: str):
    g = verify_group.get()
    return L.shape_sig if g is None else ("group", g, _binary_id(L, got, backend))


_lock = threading.Lock()


@dataclass
class _Artifact:
    key: str
    backend: str
    module: object
    plan: object
    path: Path
    source: str


def _vkey(key: str, L, sig, got, backend: str) -> tuple:
    """What one first call check covers: the kernel, the shapes (or, inside a verification group,
    the group and the binary) and dtypes and the launch config (a different config is a different
    binary)."""
    cfg = tuple(sorted(L.config.items())) if L.config else ()
    return (key, _vsig(L, got, backend), tuple(str(x[2]) for x in sig), cfg)


def _vkey_text(vkey: tuple) -> str:
    return repr(vkey)


_tls = threading.local()


class collect_checks:
    """Within the block, record every kernel launch's check key (seen, as text). With
    defer=True the first call checks are not run but listed in pending: the caller
    (compile_cache, through CompiledProgram) either accepts them with accept() or leaves them
    for the next verified call."""

    def __init__(self, defer: bool = False):
        self.defer = defer
        self.seen: set = set()
        self.pending: list = []

    def __enter__(self):
        self._prev = getattr(_tls, "collect", None)
        _tls.collect = self
        return self

    def __exit__(self, *exc):
        _tls.collect = self._prev

    def accept(self) -> None:
        for vkey, L in self.pending:
            _verified.add(vkey)
            L.verified = True
        self.pending = []


def clear_memory_cache():
    """Forget loaded kernels in this process (the disk cache stays), and which program records this
    process has verified (compile_cache.checked_here): what a new process starts from."""
    _memory.clear()
    _verified.clear()
    from .. import compile_cache
    compile_cache.forget_process()


def _opts_text(opts: Dict) -> str:
    parts = []
    for k in sorted(opts):
        v = opts[k]
        if k == "_break":  # test hook: deliberately broken codegen rules
            v = {op: f("x") if op in ir.UNARY_OPS else f("x", "y") for op, f in sorted(v.items())}
        parts.append(f"{k}={v!r}")
    return ";".join(parts)


UNROLL_VERSION = "1"        # 1: short row reductions written out term by term (triton_backend.unrolled)
UNROLL_KEY_MAX = 8          # triton_backend.UNROLL_MAX (tests check they match)
MULTI_OUTPUT_VERSION = "1"  # 1: a Triton tile program computes every output's block before any store


def _key_text(ck: ir.Kernel, be: str, opts: Dict) -> str:
    """The text a kernel's cache key hashes: codegen version, backend, options and the canonical
    kernel (its text lists every output with its dtype, axes and expression, so kernels that differ
    in any output never share a key). A Triton kernel with several outputs also carries
    MULTI_OUTPUT_VERSION: its generated program differs from the one made before that rule
    existed (stores interleaved with the next output's loads), so neither its source, its tuned
    configs nor a verification recorded for the old program is reused. One output kernels keep
    their keys."""
    text = f"v{CODEGEN_VERSION}\n{be}\n{_opts_text(opts)}\n{ck.to_text()}"
    if be == "triton" and len(ck.outputs) > 1:
        text += f"\nmulti_output=v{MULTI_OUTPUT_VERSION}"
    if be == "triton" and any(isinstance(r.axis.size, int) and r.axis.size <= UNROLL_KEY_MAX for r in ck.reduces()):
        # a short reduction may be written out term by term (triton_backend.unrolled): another
        # program and another summation order than the block reduction generated before
        text += f"\nunroll=v{UNROLL_VERSION}"
    if be == "numba":
        from . import cpu_backend
        if cpu_backend.tile_enabled():
            # tiled contractions (cpu_backend.emit_tiled): another program, the same bits; with
            # TRUESTAR_CPU_TILE=0 the key and the loop nests are the ones from before
            text += f"\ncpu_tile=v{cpu_backend.TILE_VERSION}"
    return text


def kernel_key(k: ir.Kernel, backend: str, opts: Optional[Dict] = None) -> str:
    ck, _, _ = ir.canonicalize(k)
    text = _key_text(ck, _BACKENDS[backend], opts or {})
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def _same_text(path: Path, src: str, tries: int = 20) -> bool:
    """The file holds exactly ``src``. On Windows a read races with another process replacing
    the file (PermissionError for that moment): retried."""
    for i in range(tries):
        try:
            return path.read_text(encoding="utf-8") == src
        except FileNotFoundError:
            return False
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.005 * (i + 1))
    return False


def _load_module(path: Path, name: str, tries: int = 20):
    for i in range(tries):
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
            return mod
        except PermissionError:   # Windows: another process is replacing the file this moment
            sys.modules.pop(name, None)
            if i == tries - 1:
                raise
            time.sleep(0.005 * (i + 1))


def _publish(tmp, path, src: str) -> None:
    """Move a freshly written kernel source into the cache. Several ranks of one job compile the same
    kernel at the same moment; on Windows the rename is refused (WinError 5) while another process
    holds the target open or has just renamed its own copy there. The file name is the hash of the
    source, so a target that already holds `src` is the result wanted: keep it and drop the copy."""
    import time

    for attempt in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            try:
                if path.exists() and path.read_text(encoding="utf-8") == src:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    return
            except OSError:
                pass
            time.sleep(0.05 * (attempt + 1))
    os.replace(tmp, path)


def _build(ck: ir.Kernel, backend: str, opts: Dict, key: str) -> _Artifact:
    if backend == "triton":
        from . import triton_backend as tb
        src, plan = tb.generate(ck, opts)
    elif backend == "metal":
        from . import metal_backend as mb
        src, plan = mb.generate(ck, opts)
    else:
        from . import cpu_backend as cb
        src, plan = cb.generate(ck, opts), None
    d = cache_dir() / backend
    d.mkdir(parents=True, exist_ok=True)
    path = d / (f"k_{key}.metal" if backend == "metal" else f"k_{key}.py")
    if backend == "triton":
        from .. import compile_cache
        compile_cache.install_triton_dir()   # Triton's binaries under the Truestar cache
    if _same_text(path, src):
        stats.disk_hits += 1
        try:
            os.utime(path)                   # least recently used order (compile_cache.trim)
        except OSError:
            pass
    else:
        stats.misses += 1
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(src, encoding="utf-8")
        _publish(tmp, path, src)
    if backend == "metal":   # the library compiled by torch.mps.compile_shader, and its kernel
        from . import metal_backend as mb
        return _Artifact(key, backend, mb.load(src, ck.name, str(path)), plan, path, src)
    try:
        mod = _load_module(path, f"truestar_kernel_{backend}_{key}")
    except ModuleNotFoundError as e:
        if backend == "numba" and e.name == "numba":  # a generated file imports numba first
            from ..deps import MissingDependencyError
            raise MissingDependencyError("numba", _NUMBA_PURPOSE) from None
        raise
    if backend == "triton":
        from . import triton_index
        triton_index.wrap_module(mod, src)   # a known compile request loads its binary directly
    return _Artifact(key, backend, mod, plan, path, src)


class CompiledKernel:
    """A kernel compiled for one backend. Call it with the input tensors (by name or position)."""

    def __init__(self, k: ir.Kernel, backend: str, art: _Artifact, ck: ir.Kernel,
                 in_map: Dict[str, str], out_map: Dict[str, str], opts: Dict,
                 tune_mode: Optional[bool] = None, force_config: Optional[dict] = None,
                 library: bool = False):
        self.kernel = k
        self.name = k.name
        self.backend = backend
        self.art = art
        self.ck = ck
        self.in_map = in_map
        self.out_map = out_map
        self.opts = opts
        self.verify_seconds = 0.0
        self.streamed_checks = 0       # first call checks made a reference block at a time (G19)
        self.tune_seconds = 0.0
        self._tuned: Dict[str, dict] = {}   # tune key -> config chosen in this process
        self.tune_mode = tune_mode
        self.force_config = force_config
        self.library = bool(library)   # may run in the library slot, Lumen's GEMM, when measured faster (library.py)
        self._fast: Dict[tuple, _Launch] = {}
        self._prefetched: Dict[tuple, list] = {}   # input signature -> compile futures (prefetch)

    @property
    def key(self) -> str:
        return self.art.key

    @property
    def source(self) -> str:
        return self.art.source

    @property
    def plan_kind(self) -> str:
        return "loops" if self.art.plan is None else self.art.plan.kind

    @property
    def tune_base_key(self) -> str:
        """Key of the kernel's structure for the tuning cache: the cache key with every float
        constant blanked, so editing a scale or an epsilon reuses the tuned launch configs (the
        new binary is still verified on its first call)."""
        text = _FLOAT_RE.sub("C", self.ck.to_text())
        # compiled in checks add flag stores, not another loop shape: they share tuned configs
        opts = {k: v for k, v in self.opts.items() if k not in ("checks", "check_loads")}
        text = f"v{CODEGEN_VERSION}\n{self.art.backend}\n{_opts_text(opts)}\n{text}"
        return hashlib.sha256(text.encode()).hexdigest()[:32]

    def launch_configs(self) -> list:
        """[(shape signature, launch config, source)] for every input signature seen so far;
        source is 'default', 'tuned' (searched in this process), 'order tuned' (deterministic and
        its bits follow its config: searched or read over the parameters that keep the summation
        order only, triton_backend.ORDER_FREE), 'cache' (read from disk),
        'shape cache' (tuned for another kernel with the same operands and sizes), 'reused' (a
        config this kernel already compiled for another size, see _reuse), 'pinned' (the default,
        because the kernel is compiled deterministic and its bits depend on the config, see
        triton_backend.bits_follow_config) or 'forced' (the _config test hook)."""
        return [(L.shape_sig, L.config, L.config_source) for L in self._fast.values()
                if L.config is not None]

    def _gather(self, args, kwargs) -> Dict[str, object]:
        names = self._in_names
        if not kwargs and len(args) == len(names):
            return dict(zip(names, args))
        if len(args) > len(names):
            raise TypeError(f"kernel {self.name} takes {len(names)} inputs ({', '.join(names)}), "
                            f"got {len(args)}")
        got = dict(zip(names, args))
        for kname, v in kwargs.items():
            if kname not in names:
                raise TypeError(f"kernel {self.name} has no input {kname!r}; inputs: "
                                f"{', '.join(names)}")
            got[kname] = v
        missing = [n for n in names if n not in got]
        if missing:
            raise TypeError(f"kernel {self.name} is missing inputs: {', '.join(missing)}")
        return got

    @property
    def _in_names(self) -> list:
        n = self.__dict__.get("_in_names_cached")
        if n is None:
            n = self.__dict__["_in_names_cached"] = [b.name for b in self.kernel.inputs]
        return n

    def _signature(self, got) -> tuple:
        T = _torch_tensor()
        sig = []
        for name in self._in_names:
            v = got[name]
            if T is not None and type(v) is T:
                sig.append((tuple(v.shape), v.stride(), v.dtype, v.device))
            elif hasattr(v, "stride") and callable(v.stride):
                sig.append((tuple(v.shape), v.stride(), v.dtype, v.device))
            else:
                sig.append((np.shape(v), getattr(v, "strides", None), getattr(v, "dtype", None)))
        return tuple(sig)

    def _bind(self, got) -> "_Launch":
        """The sizes, output shapes and argument order of a launch on these inputs."""
        shapes = {n: tuple(v.shape) for n, v in got.items()}
        env_user = reference.bind_sizes(self.kernel, shapes)
        env = {}  # canonical symbol name -> size
        for b in self.kernel.inputs:
            cb = next(x for x in self.ck.inputs if x.name == self.in_map[b.name])
            for su, sc in zip(b.shape, cb.shape):
                if isinstance(sc, ir.Sym):
                    env[sc.name] = env_user[su.name]
        out_specs = []
        for o, co in zip(self.kernel.outputs, self.ck.outputs):
            shape = tuple(a.size if isinstance(a.size, int) else env[a.size.name] for a in co.axes)
            out_specs.append((o.name, co.name, shape, o.dtype))
        canon_to_user = {c: u for u, c in self.in_map.items()}
        in_order = [canon_to_user[b.name] for b in sorted(self.ck.inputs, key=lambda b: b.name)]
        sym_vals = [env[s.name] for s in sorted(self.ck.symbols(), key=lambda s: s.name)]
        return _Launch(env_user=env_user, env=env, out_specs=out_specs, in_order=in_order,
                       sym_vals=sym_vals, shape_sig=tuple((n, shapes[n]) for n in sorted(shapes)))

    def _prepare(self, got, sig) -> "_Launch":
        """First call with a new input signature: bind sizes, check inputs, plan the launch."""
        import torch
        pending = self._prefetched.pop(sig, None)
        if pending:     # compiles a prefetch started (compiler/runtime.py): wait, never compile twice
            prefetch_wait(pending)
        L = self._bind(got)
        env, out_specs, in_order, sym_vals = L.env, L.out_specs, L.in_order, L.sym_vals
        shapes = {n: tuple(v.shape) for n, v in got.items()}
        if self.art.backend == "triton":
            from . import triton_backend as tb
            dev = None
            for b in self.kernel.inputs:
                t = got[b.name]
                if not isinstance(t, torch.Tensor) or t.device.type != "cuda":
                    raise TypeError(f"kernel {self.name} on cuda: input {b.name} must be a CUDA "
                                    f"tensor")
                if str(t.dtype).replace("torch.", "") != b.dtype:
                    raise TypeError(f"kernel {self.name}: input {b.name} is {t.dtype}, the kernel "
                                    f"was built for {b.dtype}")
                if dev is not None and t.device != dev:
                    raise TypeError(f"kernel {self.name}: inputs are on different devices")
                dev = t.device
            # a kernel with no tensor input (its value folds constants: sqrt(1.0)) runs on the
            # current CUDA device; before, its launch had no device and failed at the first call
            L.device = dev if dev is not None else torch.device("cuda", torch.cuda.current_device())
            strides = []
            for n in in_order:
                strides += list(got[n].stride())
            for _, _, shape, _ in out_specs:
                strides += _contiguous_strides(shape)
            L.torch_dtypes = [getattr(torch, dt) for *_, dt in out_specs]
            # default configs follow the SM count and memory of the device the inputs are on
            with torch.cuda.device(dev):
                cfg, L.config_source = self._choose_config(got, L, strides + sym_vals, sig)
                if cfg is not None and cfg.get("LIB"):
                    if self._lib_form is None:
                        raise ValueError(f"kernel {self.name}: launch config {{'LIB': 1}} needs a contraction "
                                         f"the library slot can compute (library.py)")
                    L.config, L.lib = dict(cfg), self._lib_form
                    L.lib_names = sorted(b.name for b in self.ck.inputs)
                    self._fast[sig] = L
                    return L
            # a default config that spills walks a relief ladder on an AMD GPU (kernel/rocm.py) and on
            # an NVIDIA one (kernel/nvaot.py); a tuned, forced or library choice is left alone
            relieve = L.config_source == "default" and ("amd_arch" in self.opts or (
                self.art.plan.kind in ("contraction", "conv", "attention") and self._nv_ladder(L.device)))
            try:
                kernels = self._set_launch(got, L, env, cfg, strides + sym_vals)
            except tb.ConfigResourceError:
                if not relieve:
                    raise
                kernels = None
            if relieve and (kernels is None or _spills(kernels)):
                self._relieve(got, L, env, strides + sym_vals, None if kernels is None else _spills(kernels))
        elif self.art.backend == "metal":
            self._prepare_metal(got, L, shapes)
        self._fast[sig] = L
        return L

    def prefetch(self, args):
        """Dry run of a first call (Plan.prefetch in compiler/runtime.py): start compiling, in the
        background, the Triton binaries a first call on inputs like these will need, and return
        zero filled outputs of the shapes it would return. None: not prefetched (another backend,
        an AMD GPU, inputs the call would refuse), and the dry run stops there.

        Nothing is launched, timed, verified or written to a cache. The configs are the one the
        first call will use when that is known without timing (forced, default, a tuned config in
        memory or on disk), else every candidate of its search. The first call waits for these
        compiles before it plans its launch (no binary is compiled twice) and finds them in Triton's
        cache, so the compiles of all kernels of a program overlap instead of running one kernel
        after the other. A binary is the same whoever compiles it, so results do not change."""
        import torch
        if self.art.backend != "triton" or self.art.plan is None or "amd_arch" in self.opts:
            return None
        from . import triton_backend as tb
        got = self._gather(args, {})
        for b in self.kernel.inputs:
            t = got[b.name]
            if not isinstance(t, torch.Tensor) or t.device.type != "cuda" or \
                    str(t.dtype).replace("torch.", "") != b.dtype:
                return None
        sig = self._signature(got)
        L = self._bind(got)
        dev = next((got[b.name].device for b in self.kernel.inputs), None) or \
            torch.device("cuda", torch.cuda.current_device())
        L.device = dev
        dts = [getattr(torch, dt) for *_, dt in L.out_specs]
        outs = [torch.zeros(shape, dtype=dt, device=dev) for (_, _, shape, _), dt in zip(L.out_specs, dts)]
        res = outs[0] if len(outs) == 1 else {spec[0]: t for spec, t in zip(L.out_specs, outs)}
        if sig in self._fast or sig in self._prefetched:
            return res
        p, env = self.art.plan, L.env
        ints = []
        for n in L.in_order:
            ints += list(got[n].stride())
        for _, _, shape, _ in L.out_specs:
            ints += _contiguous_strides(shape)
        ints += L.sym_vals
        ins = [got[n] for n in L.in_order]
        ptrs = list(outs)
        if self.checks:
            ptrs.append(torch.zeros(checks_mod.WORDS, dtype=torch.int32, device=dev))
        tail = [ptrs[0]] if p.kind in ("contraction", "attention") else []
        futs = []
        with torch.cuda.device(dev):
            for c in self._planned_configs(L, sig):
                try:
                    cc = tb.default_config(p, env) if c is None else c
                    fn, grid, extra, meta = tb.prepare(self.art.module, self.ck, p, env, config=cc)
                    post = tb.split_k_epilogue(self.art.module, p, env, cc, meta)
                except Exception:  # noqa: BLE001 (the first call raises it where it belongs)
                    continue
                # the fused split KV decode reads a float32 workspace
                tail_c = [torch.empty(1, dtype=torch.float32, device=dev)] if meta.get("FUSE") else tail
                # pointer stand ins (dtype and address, all Triton specializes on): the compile holds
                # no tensor, so the dry run's zeros are freed while the call runs
                a = tuple(_PtrArg(x) if isinstance(x, torch.Tensor) else x for x in (*ins, *ptrs, *ints, *extra, *tail_c))
                ident = (self.key, _sig_text(sig), repr(sorted(cc.items())))
                futs.append(_submit_prefetch(ident, fn, grid, meta, post, a, dev))
        self._prefetched[sig] = futs
        return res

    def _planned_configs(self, L: "_Launch", sig) -> list:
        """The launch configs (None for the default) the first call at this signature compiles:
        _choose_triton_config's decision when it needs no timing, else its search's candidates.
        Read only: no statistics, warnings or writes."""
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        if self.force_config is not None:
            return [dict(self.force_config)]
        ordered = bool(self.opts.get("deterministic") or _row_invariant(p)) and tb.bits_follow_config(p, env)
        if ordered and len(tb.order_candidates(p, env)) < 2:
            return [None]
        m = tune.mode(self.tune_mode)
        if m == "off":
            return [None]
        batch, coarse = tb.batch_symbols(p), tb.coarse_symbols(p)
        worth = m != "auto" or tb.worth_tuning(p, env)
        if not worth and not batch and not coarse:
            return [None]
        dev_name = torch.cuda.get_device_name(L.device)
        dtypes = [str(x[2]) for x in sig]
        key = tune.tune_key(self.tune_base_key, env, dtypes, dev_name, ignore=batch, coarse=coarse)
        okey = tb.order_key(p, env, tb.default_config(p, env)) if ordered else None

        def check(c):
            why = tb.check_config(p, env, c)
            if why is None and ordered and tb.order_key(p, env, c) != okey:
                why = "changes the summation order of a deterministic kernel"
            return why
        c = self._tuned.get(key)
        if c is not None and check(c) is None:
            return [c]
        for k in (key, self.tune_shape_key(env, dtypes, dev_name, batch, coarse)):
            c = tune.peek(k, check) if k is not None else None
            if c is not None:
                return [c]
        if not worth:
            return [None]
        return tb.order_candidates(p, env) if ordered else tb.candidates(p, env)

    @property
    def _lib_form(self):
        """library.LibForm of this kernel (the library slot can compute it), or None."""
        if not hasattr(self, "_lib_cache"):
            from . import library
            p = self.art.plan
            self._lib_cache = None
            if self.art.backend == "triton" and p is not None and p.kind == "contraction" \
                    and not self.checks:
                self._lib_cache = library.library_form(self.ck, p)
        return self._lib_cache

    def _prepare_metal(self, got, L: "_Launch", shapes):
        import torch
        from . import metal_backend as mb
        for b in self.kernel.inputs:
            t = got[b.name]
            if not isinstance(t, torch.Tensor) or t.device.type != "mps":
                raise TypeError(f"kernel {self.name} on metal: input {b.name} must be an MPS tensor")
            if str(t.dtype).replace("torch.", "") != b.dtype:
                raise TypeError(f"kernel {self.name}: input {b.name} is {t.dtype}, the kernel "
                                f"was built for {b.dtype}")
        L.device = torch.device("mps")
        L.torch_dtypes = [getattr(torch, dt) for *_, dt in L.out_specs]
        p = self.art.plan
        cin = {self.in_map[n]: s for n, s in shapes.items()}
        cout = {cname: shape for _, cname, shape, _ in L.out_specs}
        vals = mb.params(self.ck, L.env, cin, cout)
        threads, group, work = mb.grid(p, self.ck, L.env)
        L.config = p.config()
        L.config_source = "default"
        L.fn = self.art.module[1]
        L.grid = (threads, group)
        L.int_args = vals
        L.meta = {"work": work, "params": torch.tensor(vals, dtype=torch.int32, device="mps")}

    def _set_launch(self, got, L: "_Launch", env, cfg, ints) -> list:
        """Plan the launch for cfg (None: the default), compile it and check its resources.
        Returns the compiled Triton kernels."""
        import torch
        from . import triton_backend as tb
        with torch.cuda.device(L.device):
            fn, grid, extra, meta = tb.prepare(self.art.module, self.ck, self.art.plan, env, config=cfg)
            L.config = tb.default_config(self.art.plan, env) if cfg is None else cfg
            if "amd_arch" in self.opts:
                from . import rocm
                meta = dict(meta, **rocm.launch_options(rocm.current_target(L.device), self.art.plan.kind))
        L.fn, L.grid, L.meta = fn, grid, meta
        L.int_args = list(ints) + extra
        L.has_ws = self.art.plan.kind in ("contraction", "attention")
        L.ws_numel = 0
        L.post = tb.split_k_epilogue(self.art.module, self.art.plan, env, L.config, meta)
        if L.post is not None or meta.get("FUSE"):     # FUSE: split KV merged in the main kernel
            L.ws_numel = tb.launch_workspace_elems(self.art.plan, env, L.config)
        if L.reserved:                  # a library slot step the duel gave to Triton: the step's
            L.ws_numel = max(L.ws_numel, L.reserve)      # reservation (memory plan, library.reserve_elems)
        if L.post is not None:
            return self._build_split(got, L)
        return self._build_one(got, L)

    @staticmethod
    def _nv_ladder(device) -> bool:
        """The NVIDIA relief ladder runs on the data center targets it was proved for (nvaot.TARGETS:
        sm_80, sm_90) and nowhere else: an sm_120 GPU keeps its defaults, and so its bits."""
        import torch
        if getattr(torch.version, "hip", None):
            return False
        from . import nvaot
        return nvaot.ladder_applies(torch.cuda.get_device_capability(device))

    def _relieve(self, got, L: "_Launch", env, ints, spilled=None):
        """The default config spilled registers (or was refused for it), so walk
        rocm.relief_ladder (AMD) or nvaot.relief_ladder (NVIDIA) and keep the first config that
        compiles without spills, else the one that spills least (the default too, when it compiled: ``spilled`` is its spill). Every config
        is still verified at its first call."""
        from . import rocm
        from . import triton_backend as tb
        start = dict(L.config)
        best = None if spilled is None else (spilled, start)
        if "amd_arch" in self.opts:
            ladder = rocm.relief_ladder(self.art.plan, env, start, rocm.current_target(L.device))
        else:
            from . import nvaot
            ladder = nvaot.relief_ladder(self.art.plan, env, start)
        for c in ladder:
            try:
                ks = self._set_launch(got, L, env, c, ints)
            except tb.ConfigResourceError:
                continue
            n = _spills(ks)
            if n == 0:
                L.config_source = "default, spill relief"
                return
            if best is None or n < best[0]:
                best = (n, c)
        if best is None:
            raise tb.ConfigResourceError(f"[TS700] kernel {self.name}: the default config {start} and every "
                                         f"config of its relief ladder need more scratch than this GPU allows")
        self._set_launch(got, L, env, best[1], ints)
        L.config_source = "default, spill relief (still spills)"

    def planned_workspace_elems(self, got) -> Optional[int]:
        """float32 elements of the workspace (split K partials, split KV chunks) a launch on inputs
        shaped like ``got`` (meta tensors are fine) allocates and frees inside its call, for the
        memory planner (compiler/memory.py), without launching anything. The launch of that shape
        if it exists, else the config the first launch would choose; None when that choice needs a
        launch first (a tuning search or a library duel still to run)."""
        import torch
        from . import triton_backend as tb
        p = self.art.plan
        if self.art.backend != "triton" or p.kind not in ("contraction", "attention"):
            return 0
        L = self._bind(got)
        for F in self._fast.values():
            if F.shape_sig == L.shape_sig:
                return F.reserve if F.lib is not None else F.ws_numel
        if self.force_config is not None:
            if self.force_config.get("LIB"):
                return 0
            return tb.launch_workspace_elems(p, L.env, dict(self.force_config))
        L.device = torch.device("cuda", torch.cuda.current_device())
        sig = self._signature(got)
        form = self._lib_form
        mats = self._slot_mats(got, L)
        try:
            with torch.cuda.device(L.device):
                cfg, _ = self._choose_triton_config(got, L, [], sig, dry=True)
                cfg = tb.default_config(p, L.env) if cfg is None else cfg
        except _NeedsLaunch:
            return None
        ws = tb.launch_workspace_elems(p, L.env, cfg)
        if mats is not None:            # the library duel decides at the first launch; its step
            from . import library       # reserves the larger workspace of the sides (_choose_config)
            ws = max(ws, tb.launch_workspace_elems(p, L.env, tb.default_config(p, L.env)))
            return library.reserve_elems(*mats, bool(getattr(p, "tf32", False)), ws)
        return ws

    def _slot_mats(self, got, L):
        """The (A, B) views of the library slot when the duel will run for this launch (a library
        form, the slot allowed, nothing forced, tuning on, PyTorch's precision the kernel's), else
        None. Shapes and strides only: meta tensors are fine."""
        form = self._lib_form
        if form is None or not self.library or self.force_config is not None or tune.mode(self.tune_mode) == "off":
            return None
        from . import library
        if not library.torch_precision_is(bool(getattr(self.art.plan, "tf32", False))):
            return None
        names = sorted(b.name for b in self.ck.inputs)
        canon = dict(zip(names, [got[n] for n in L.in_order]))
        return library.views(form, canon)

    def _choose_config(self, got, L: "_Launch", int_prefix: list, sig) -> tuple:
        """(launch config or None for the default, source): the Triton config, then, for a
        contraction the library slot can compute, the faster of it and the slot (library.py:
        Lumen's float32 GEMM), measured once per shape bucket and cached with the tuned configs."""
        cfg, src = self._choose_triton_config(got, L, int_prefix, sig)
        form = self._lib_form
        if form is None or not self.library or self.force_config is not None or tune.mode(self.tune_mode) == "off":
            return cfg, src
        from . import library
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        if not library.torch_precision_is(bool(getattr(p, "tf32", False))):
            return cfg, src
        names = sorted(b.name for b in self.ck.inputs)
        canon = dict(zip(names, [got[n] for n in L.in_order]))
        mats = library.views(form, canon)
        if mats is None:
            return cfg, src
        # the Triton side may be this launch's config or, after a later refusal by Lumen (pointer
        # alignment), the default config of the fallback launch (_alt): the larger of the two
        L.reserve = library.reserve_elems(*mats, bool(getattr(p, "tf32", False)), max(
            tb.launch_workspace_elems(p, env, tb.default_config(p, env) if cfg is None else cfg),
            tb.launch_workspace_elems(p, env, tb.default_config(p, env))))
        L.reserved = True
        dev_name = torch.cuda.get_device_name(L.device)
        dtypes = [str(x[2]) for x in sig]
        # the Lumen slot duels on its own key (":library" was the removed cuBLAS slot's)
        key = tune.tune_key(self.tune_base_key + ":library:lumen:rows", env, dtypes, dev_name,
                            ignore=tb.batch_symbols(p) + tb.coarse_symbols(p))

        def check(c):
            ok = isinstance(c, dict) and set(c) == {"LIB"} and c["LIB"] in (0, 1)
            return None if ok else "not a library choice"
        choice = self._tuned.get(key) or tune.load(key, check)
        if choice is None:
            choice, rec = self._canonical_duel(got, L, form, sig)
            rec.update(kernel=self.name, kernel_key=self.key, plan="contraction library",
                       sizes=dict(env), device=dev_name)
            tune.stats.log.append(rec)
            tune.store(key, choice, rec)
        self._tuned[key] = choice
        if choice.get("LIB"):
            return {"LIB": 1}, "library (Lumen only)"
        return cfg, src

    def _canonical_duel(self, got, L, form, sig):
        """The duel on inputs with DUEL_ROWS rows in place of the call's (the weights and every input
        without a row axis are the call's own): ({"LIB": 0 or 1}, record)."""
        from . import library
        import torch
        p = self.art.plan
        rows = set(tb_row_symbols(p))
        env_c = dict(L.env)
        for s in rows:
            env_c[s] = 1
        m = p.m.size
        if not isinstance(m, int) and m.name in rows:
            env_c[m.name] = DUEL_ROWS
        elif rows:                      # static M, symbolic folded batch axes: rows = M x fold
            env_c[sorted(rows)[0]] = max(1, DUEL_ROWS // max(1, int(m) if isinstance(m, int) else 1))
        user = {}
        for b in self.kernel.inputs:
            cb = next(x for x in self.ck.inputs if x.name == self.in_map[b.name])
            for su, sc in zip(b.shape, cb.shape):
                if isinstance(su, ir.Sym) and isinstance(sc, ir.Sym):
                    user[su.name] = env_c[sc.name]
        got_c = {}
        g = torch.Generator(device=L.device).manual_seed(0)
        for b in self.kernel.inputs:
            t = got[b.name]
            shape = tuple(user[s.name] if isinstance(s, ir.Sym) else int(s) for s in b.shape)
            if shape == tuple(t.shape):
                got_c[b.name] = t
            else:
                got_c[b.name] = torch.randn(shape, device=L.device, dtype=torch.float32,
                                            generator=g).to(t.dtype)
        L_c = self._bind(got_c)
        L_c.device = L.device
        strides = []
        for n in L_c.in_order:
            strides += list(got_c[n].stride())
        for _, _, shape, _ in L_c.out_specs:
            strides += _contiguous_strides(shape)
        L_c.torch_dtypes = list(L.torch_dtypes)
        ints = strides + L_c.sym_vals
        sig_c = self._signature(got_c)
        cfg_c, _ = self._choose_triton_config(got_c, L_c, ints, sig_c)
        names = sorted(b.name for b in self.ck.inputs)
        canon_c = dict(zip(names, [got_c[n] for n in L_c.in_order]))
        mats_c = library.views(form, canon_c)
        if mats_c is None:
            return {"LIB": 0}, {"chosen": "triton", "lumen": "no views at the duel rows", "tune_seconds": 0.0}
        choice, rec = self._duel(got_c, L_c, ints, cfg_c, form, canon_c, mats_c)
        rec["duel_rows"] = DUEL_ROWS
        return choice, rec

    def _duel(self, got, L, int_prefix, cfg, form, canon, mats):
        """Time the Triton launch against Lumen's GEMM on these inputs: ({"LIB": 0 or 1}, record).
        Where Lumen does not take these operands the Triton launch is kept without timing (the
        record says so)."""
        from . import library
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        ins = [got[n] for n in L.in_order]
        outs = [torch.empty(shape, dtype=dt, device=L.device)
                for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
        c = tb.default_config(p, env) if cfg is None else cfg
        fn, grid, extra, meta = tb.prepare(self.art.module, self.ck, p, env, config=c)
        post = tb.split_k_epilogue(self.art.module, p, env, c)
        ws = (torch.empty(tb.k_slots(p, env, c) * tb.workspace_elems(p, env), dtype=torch.float32,
                          device=L.device) if post is not None else outs[0])
        ints = int_prefix + extra

        def run_triton():
            fn[grid](*ins, *outs, *ints, ws, **meta)
            if post is not None:
                post[0][post[1]](*ins, *outs, *ints, ws, **post[2])

        def run_lib():
            return library.run(form, canon, outs[0], mats)
        t0 = time.perf_counter()
        with torch.cuda.device(L.device):
            run_triton()          # compiles the Triton binary (needed anyway when it wins)
            if run_lib() is None:     # Lumen refuses these operands: Triton runs
                torch.cuda.synchronize()
                rec = {"triton_ms": None, "library_ms": None, "chosen": "triton", "lumen": "refused",
                       "tune_seconds": time.perf_counter() - t0, "config": c}
                return {"LIB": 0}, rec
            torch.cuda.synchronize()
            # the fastest of interleaved rounds: on a shared GPU a median can hold another job's time
            t_tri = t_lib = float("inf")
            for _ in range(3):   # the fastest of up to three interleaved rounds
                t_tri = min(t_tri, tune._bench(run_triton, 5, "min"))
                t_lib = min(t_lib, tune._bench(run_lib, 5, "min"))
                if max(t_tri, t_lib) >= tune.CLEAR_LEAD * min(t_tri, t_lib):
                    break       # a clear winner after a round: more rounds would not change it
        lib = t_lib < t_tri
        rec = {"triton_ms": t_tri, "library_ms": t_lib, "chosen": "library" if lib else "triton",
               "tune_seconds": time.perf_counter() - t0, "config": c}
        self.tune_seconds += rec["tune_seconds"]
        return {"LIB": int(lib)}, rec

    def _choose_triton_config(self, got, L: "_Launch", int_prefix: list, sig, dry: bool = False) -> tuple:
        """(launch config or None for the default, source) for a new input signature. ``dry``: the
        memory planner's question before any launch; raises _NeedsLaunch where the answer needs a
        timing search (nothing is timed, compiled or stored)."""
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        if self.force_config is not None:
            return dict(self.force_config), "forced"
        # deterministic and the bits follow the config: only the parameters that keep the summation
        # order are tuned (tb.ORDER_FREE), so every choice gives the default's bits on any GPU
        ordered = bool(self.opts.get("deterministic") or _row_invariant(p)) and tb.bits_follow_config(p, env)
        # a contraction keeps its K walk and may move its tile: its default is a plain default and
        # the reuse rule (which keeps the K walk as well) still serves it; folded rows tune nothing
        tiled = ordered and p.kind == "contraction" and not getattr(p, "fold", False)
        fixed = "pinned" if ordered and not tiled else "default"
        m = tune.mode(self.tune_mode)
        if ordered and len(tb.order_candidates(p, env)) < 2:
            return self._reuse(p, env, L.device) if tiled and m != "off" else (None, fixed)
        if m == "off":
            return None, fixed
        # Batch like symbols are not part of the key: one tuned config serves every batch size, so a
        # new batch size never compiles a new Triton variant. A config tuned at a large batch is
        # therefore also used by later small launches of the same kernel. The row count of a
        # contraction is bucketed by powers of four (tb.coarse_symbols), so nearby batch sizes
        # share one search.
        batch = tb.batch_symbols(p)
        coarse = tb.coarse_symbols(p)
        worth = m != "auto" or tb.worth_tuning(p, env)
        if not worth and not batch and not coarse:
            return None, fixed
        dev_name = torch.cuda.get_device_name(L.device)
        dtypes = [str(x[2]) for x in sig]
        key = tune.tune_key(self.tune_base_key, env, dtypes, dev_name, ignore=batch, coarse=coarse)
        okey = tb.order_key(p, env, tb.default_config(p, env)) if ordered else None

        def check(c):
            why = tb.check_config(p, env, c)
            if why is None and ordered and tb.order_key(p, env, c) != okey:
                why = "changes the summation order of a deterministic kernel"
            return why
        if getattr(self.kernel, "wgrad_update", False):
            # a product with the optimizer update in its epilogue: the config its product alone was
            # tuned to comes first, so the K walk (and the bits) are the separate kernel's
            shared = self.tune_shape_key(env, dtypes, dev_name, batch, coarse)
            cfg = tune.load(shared, check) if shared is not None else None
            if cfg is not None:
                return cfg, "shape cache"
        cfg = self._tuned.get(key)
        if cfg is not None and check(cfg) is None:
            return cfg, "order tuned" if ordered else "cache"
        cfg = tune.load(key, check)
        if cfg is not None:
            self._tuned[key] = cfg
            return cfg, "cache"
        # a config tuned for another kernel with the same operands and sizes (only the epilogue
        # differs): the operand loads and the tile loop are what the timing measured
        shape_key = self.tune_shape_key(env, dtypes, dev_name, batch, coarse)
        if shape_key is not None:
            cfg = tune.load(shape_key, check)
            if cfg is not None:
                self._tuned[key] = cfg
                return cfg, "shape cache"
        if not worth:
            return (None, "pinned") if ordered and not tiled else self._reuse(p, env, L.device)
        if dry:
            raise _NeedsLaunch("a tuning search")
        ins = [got[n] for n in L.in_order]
        outs = [torch.empty(shape, dtype=dt, device=L.device)
                for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
        if self.checks:   # a scratch flag buffer: tuning launches never report
            outs.append(torch.zeros(checks_mod.WORDS, dtype=torch.int32, device=L.device))

        def make_launch(c):
            fn, grid, extra, meta = tb.prepare(self.art.module, self.ck, p, env, config=c)
            ints = int_prefix + extra
            post = tb.split_k_epilogue(self.art.module, p, env, c, meta)
            tail = []
            if p.kind in ("contraction", "attention"):
                tail = [torch.empty(tb.launch_workspace_elems(p, env, c), dtype=torch.float32,
                                    device=L.device) if post is not None or meta.get("FUSE") else outs[0]]

            def run():
                fn[grid](*ins, *outs, *ints, *tail, **meta)
                if post is not None:
                    post[0][post[1]](*ins, *outs, *ints, *tail, **post[2])

            def build():
                ks = [fn.warmup(*ins, *outs, *ints, *tail, grid=grid, **meta)]
                if post is not None:
                    ks.append(post[0].warmup(*ins, *outs, *ints, *tail, grid=post[1], **post[2]))
                why = tb.check_resources(ks, c)
                if why is not None:     # the search records the reason and skips the config
                    raise tb.ConfigResourceError(f"[TS700] {why}")
            return run, build

        with torch.cuda.device(L.device):
            best, rec = tune.search(make_launch, tb.order_candidates(p, env) if ordered else tb.candidates(p, env))
            if ordered and best != tb.default_config(p, env):
                # the order argument checked on these inputs: the choice must give the default's bits
                outs_ref = []
                for c in (tb.default_config(p, env), best):
                    make_launch(c)[0]()
                    outs_ref.append([o.clone() for o in outs[:len(L.out_specs)]])
                if not all(torch.equal(a, b) for a, b in zip(*outs_ref)):
                    rec["order_check"] = "failed: kept the default"
                    best = tb.default_config(p, env)
                else:
                    rec["order_check"] = "bitwise equal to the default"
        self.tune_seconds += rec["tune_seconds"]
        rec.update(kernel=self.name, kernel_key=self.key, plan=p.kind, sizes=dict(env),
                   bucket=tune.bucket(env), device=dev_name)
        tune.stats.log.append(rec)
        tune.store(key, best, rec)
        if shape_key is not None:
            tune.store(shape_key, best, rec)
        self._tuned[key] = best
        return best, "order tuned" if ordered else "tuned"

    def tune_shape_key(self, env, dtypes, dev_name, batch, coarse) -> Optional[str]:
        """Tuning cache key of a contraction's operands and sizes, without its epilogue, or None
        for other loop shapes (their best config depends on the whole expression)."""
        p = self.art.plan
        if p is not None and p.kind == "conv":
            # the layers of a network repeat a convolution with another epilogue (batch norm and
            # ReLU, or a residual add as well): one search serves them all. Keyed on the operand
            # expressions, their buffers' dtypes and the sizes, not on the other inputs.
            names = {n.buffer.name for e in (p.a, p.b) for n in ir.walk(e) if isinstance(n, ir.Load)}
            odt = [b.dtype for b in self.ck.inputs if b.name in names]
            sizes = [[a.size if isinstance(a.size, int) else a.size.name for a in axes]
                     for axes in (p.ms, p.ns, p.chain, p.batch)]
            text = "\n".join([f"v{CODEGEN_VERSION}", "conv operands", _opts_text({k: v for k, v in self.opts.items() if k not in ("checks", "check_loads")}),
                              _FLOAT_RE.sub("C", ir.to_text(p.a)), _FLOAT_RE.sub("C", ir.to_text(p.b)),
                              repr(sizes), repr(odt), repr(bool(p.tf32))])
            base = hashlib.sha256(text.encode()).hexdigest()[:32]
            return tune.tune_key(base, env, odt, dev_name, ignore=batch, coarse=coarse)
        if p is None or p.kind != "contraction":
            return None
        if getattr(self.kernel, "wgrad_update", False):
            # the dtypes of the product's operands only: the key the product alone has
            names = {n.buffer.name for e in (p.a, p.b) for n in ir.walk(e) if isinstance(n, ir.Load)}
            dtypes = [dt for b, dt in zip(self.kernel.inputs, dtypes) if self.in_map[b.name] in names]
        sizes = [a.size if isinstance(a.size, int) else a.size.name
                 for a in (p.m, p.n, p.k) + tuple(p.batch) + tuple(getattr(p, "fold", ()))]
        text = "\n".join([f"v{CODEGEN_VERSION}", "contraction operands", _opts_text({k: v for k, v in self.opts.items() if k not in ("checks", "check_loads")}),
                          _FLOAT_RE.sub("C", ir.to_text(p.a)), _FLOAT_RE.sub("C", ir.to_text(p.b)),
                          repr(sizes)])
        base = hashlib.sha256(text.encode()).hexdigest()[:32]
        return tune.tune_key(base, env, dtypes, dev_name, ignore=batch, coarse=coarse)

    def _reuse(self, p, env, device) -> tuple:
        """Config for a launch not worth tuning: the default, unless the default would compile a new
        Triton variant while one this kernel already compiled is about as good here (within
        tb.REUSE_SLACK by tb.estimate) and the launch is small (below tb.REUSE_MAX_WORK). A new batch size then costs no Triton compile. Every config is still
        verified at every new shape signature.

        Only a config that differs from the default in tb.REUSE_ORDER_FREE (the output tile, warps,
        stages, program order) is reused: a dynamic program must give the static compile's bits at
        every shape (TS1426), and the K walk is not bit neutral. On sm_120 a strict float32 dot with K 64 and N 16
        gives other bits with BK 64 than with BK 32; on 26 SMs the default for 17 rows (32 x 64 x 32)
        differs from the one for 8 rows (16 x 64 x 64), the 17 row launch reused the latter and an
        MLP differed from its static compile in 100 of 272 outputs."""
        from . import triton_backend as tb
        import torch
        d = tb.default_config(p, env)
        okey = tb.reuse_key(d)
        have = []
        for L in self._fast.values():
            c = L.config
            if c is not None and c not in have and tb.check_config(p, env, c) is None                     and tb.reuse_key(c) == okey:
                have.append(c)
        if not have or d in have or p.kind != "contraction" or tb.work(p, env) >= tb.REUSE_MAX_WORK:
            return None, "default"
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        best = min(have, key=lambda c: tb.estimate(p, env, c, sms))
        if tb.estimate(p, env, best, sms) <= tb.REUSE_SLACK * tb.estimate(p, env, d, sms):
            return dict(best), "reused"
        return None, "default"

    @property
    def checks(self) -> frozenset:
        """Check classes compiled into this kernel (kernel/checks.py)."""
        text = str(self.opts.get("checks", ""))
        memo = self.__dict__.get("_checks_memo")
        if memo is None or memo[0] != text:      # read on every launch: parsed once per text
            memo = self.__dict__["_checks_memo"] = (text, frozenset(c for c in text.split(",") if c))
        return memo[1]

    def run_args(self, args, _chk=None, _env=None):
        """``self(*args, _chk=_chk)`` for positional CUDA tensors (the compiled program's kernel
        steps call this). A signature already planned and verified, while no check runs on this
        call, launches through the signature's bound launch (``_bind_launch``: argument positions,
        output specs, library views and launch state found once): the same launch, the same outputs.
        Anything else (a first call, TRUESTAR_VERIFY=all, a check collection, inputs that are not
        plain tensors) is ``__call__``.

        ``_env``: ``_call_env()`` read once by the caller for a whole program call (the verify mode
        and the Lumen switch), so a step does not read the process environment again; None reads
        it here."""
        T = _torch_tensor()
        if self.art.backend == "numba" and _LEAN[0] and _CPU_LEAN[0] and _chk is None and T is not None \
                and len(args) == len(self._in_names):
            return self._run_cpu_lean(args, T)
        if not _LEAN[0] or self.art.backend != "triton" or T is None or len(args) != len(self._in_names):
            return self(*args, _chk=_chk)
        try:     # a torch.Size hashes and compares as the tuple of its sizes (_signature's key)
            sig = tuple([(v.shape, v.stride(), v.dtype, v.device) for v in args])
        except AttributeError:
            return self(*args, _chk=_chk)
        L = self._fast.get(sig)
        if L is None or not L.verified or (_chk is None and self.checks) or                 getattr(_tls, "collect", None) is not None or                 (verify.verify_mode() if _env is None else _env[0]) == "all" or                 any([type(v) is not T for v in args]):
            return self(*args, _chk=_chk)
        go = L.go
        if go is None:
            go = _bind_launch(self, L, sig)
            if go is None:      # a library signature whose views are not known yet
                return self._run_args_unbound(args, _chk, L)
            L.go = go
        return go(args, _chk, _env)

    def _run_args_unbound(self, args, _chk, L):
        """run_args before the bound launch (kept as the fallback of a library launch whose
        precision or Lumen switch differs from the bound one): the same launch through
        ``_run_triton``."""
        import torch
        outs = [torch.empty(shape, dtype=dt, device=L.device)
                for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
        got = dict(zip(self._in_names, args))
        res = self._run_triton(got, L, outs) if _chk is None else self._run_triton(got, L, outs, _chk)
        return next(iter(res.values())) if len(res) == 1 else res

    def __call__(self, *args, _chk=None, **kwargs):
        """``_chk``: an int32 tensor of ``checks.WORDS`` flag words on the kernel's device, required
        when the kernel was compiled with checks; a word becomes 1 when its class fired."""
        got = self._gather(args, kwargs)
        sig = self._signature(got)
        L = self._fast.get(sig)
        if L is None:
            L = self._prepare(got, sig)
        if self.checks and _chk is None:
            raise TypeError(f"kernel {self.name} was compiled with checks ({checks_mod.text(self.checks)}); "
                            f"pass the flag buffer as _chk")
        # without a flag buffer the run methods are called as before (tests wrap them)
        if self.art.backend == "triton":
            outs = self._run_triton(got, L) if _chk is None else self._run_triton(got, L, chk=_chk)
        elif self.art.backend == "metal":
            outs = self._run_metal(got, L)
        else:
            outs = self._run_cpu(got, L) if _chk is None else self._run_cpu(got, L, _chk)
        mode = verify.verify_mode()
        col = getattr(_tls, "collect", None)
        if col is not None:
            vkey = _vkey(self.key, L, sig, got, self.art.backend)
            col.seen.add(_vkey_text(vkey))
            if col.defer and mode == "first" and not L.verified:
                if vkey not in _verified:
                    col.pending.append((vkey, L))   # accepted from the program record, or checked
                else:
                    L.verified = True
                mode = "off"
        if mode == "all" or (mode == "first" and not L.verified):
            # a different launch config is a different binary, so it is verified on its own
            vkey = _vkey(self.key, L, sig, got, self.art.backend)
            if mode != "all" and vkey in _verified and verify_group.get() is not None:
                group_skips[0] += 1
            if mode == "all" or vkey not in _verified:
                t = time.perf_counter()
                self.check(got, outs, L.env_user)
                self.verify_seconds += time.perf_counter() - t
                _verified.add(vkey)
            L.verified = True
        if len(outs) == 1:
            return next(iter(outs.values()))
        return outs

    def call_into(self, out, *args, _chk=None):
        """Like ``__call__`` for a one output Triton kernel, but the result is written into ``out``,
        a contiguous tensor of the output's shape and dtype. ``out`` may be the storage of one of the
        inputs: the compiler's memory planner (docs/MEMORY.md) does that only for a kernel it proved
        elementwise in that input (no reduction, every load of it at the output's own index), where
        each element is read by the program that writes it, before it writes it. When the kernel
        layer's check runs on this call, it is given a copy of the inputs taken before the launch.

        A kernel with several outputs takes ``out`` as a list or tuple with one entry per output, in
        the kernel's output order: a tensor to write that output into, or None for a new buffer. It
        returns the outputs by name, as ``__call__`` does. Several targets may each be the storage
        of an input (a fused optimizer update writes the param and both moments over the old ones):
        the generated tile program computes every output's block before it stores any of them
        (triton_backend.gen_tile), so the rule above holds for an input that is loaded, at the
        outputs' own index, by any of the outputs. Two targets must not share a storage."""
        import torch
        got = self._gather(args, {})
        sig = self._signature(got)
        L = self._fast.get(sig)
        if L is None:
            L = self._prepare(got, sig)
        multi = isinstance(out, (list, tuple))
        targets = list(out) if multi else [out]
        if self.art.backend != "triton" or len(L.out_specs) != len(targets) or (not multi and len(L.out_specs) != 1):
            raise TypeError(f"kernel {self.name}: call_into needs a Triton kernel and one target per output "
                            f"({len(L.out_specs)} output(s), {len(targets)} target(s), backend {self.art.backend})")
        bases = set()
        for t, (oname, _, shape, _), dt in zip(targets, L.out_specs, L.torch_dtypes):
            if t is None:
                continue
            if tuple(t.shape) != tuple(shape) or t.dtype != dt or not t.is_contiguous() \
                    or t.device != L.device:
                raise TypeError(f"kernel {self.name}: call_into needs a contiguous {dt} tensor of shape "
                                f"{tuple(shape)} on {L.device}" + (f" for output {oname}" if multi else "")
                                + f", got {t.dtype} {tuple(t.shape)} on {t.device}")
            b = t.untyped_storage().data_ptr()
            if b in bases:
                raise TypeError(f"kernel {self.name}: call_into was given one storage for two outputs")
            bases.add(b)
        if multi:
            targets = [torch.empty(shape, dtype=dt, device=L.device) if t is None else t
                       for t, (_, _, shape, _), dt in zip(targets, L.out_specs, L.torch_dtypes)]
        mode = verify.verify_mode()
        vkey = _vkey(self.key, L, sig, got, self.art.backend)
        col = getattr(_tls, "collect", None)
        if col is not None:
            col.seen.add(_vkey_text(vkey))
            if col.defer and mode == "first" and not L.verified:
                if vkey not in _verified:
                    col.pending.append((vkey, L))
                else:
                    L.verified = True
                mode = "off"
        check = mode == "all" or (mode == "first" and not L.verified and vkey not in _verified)
        if mode == "first" and not L.verified and not check:
            group_skips[0] += 1
        seen = got
        if check:   # the launch overwrites an input: the check reads the values it had before
            seen = {n: (v.clone() if isinstance(v, torch.Tensor) and v.untyped_storage().data_ptr() in bases
                        else v) for n, v in got.items()}
        if self.checks and _chk is None:
            raise TypeError(f"kernel {self.name} was compiled with checks; pass the flag buffer as _chk")
        outs = self._run_triton(got, L, targets) if _chk is None else self._run_triton(got, L, targets, _chk)
        if mode == "all" or (mode == "first" and not L.verified):
            if check:
                t = time.perf_counter()
                self.check(seen, outs, L.env_user)
                self.verify_seconds += time.perf_counter() - t
                _verified.add(vkey)
            L.verified = True
        return outs if multi else out

    def tolerance(self, env: Dict[str, int]) -> float:
        return verify.tolerance(self.kernel, env, allow_tf32=bool(self.opts.get("allow_tf32")))

    def tolerances(self, env: Dict[str, int]) -> Dict[str, float]:
        """{output name: tolerance}: each output against its own bound (verify.output_tolerances)."""
        return verify.output_tolerances(self.kernel, env, allow_tf32=bool(self.opts.get("allow_tf32")))

    def check(self, inputs: Dict, outs: Dict, env: Optional[Dict[str, int]] = None):
        """Compare outputs with the float64 reference; raise KernelMismatchError on mismatch."""
        k = getattr(self, "kernel", None)
        split = verify.split_product_epilogue(k) if getattr(k, "wgrad_update", False) else None
        if split is not None:
            # the optimizer update in the weight gradient kernel: checked as the separate kernels
            # are, the product alone, then the update reading the product the kernel stored
            import copy as _copy
            pk, ek, pname, bname = split
            for sub, sub_in, sub_out in (
                    (pk, {b.name: inputs[b.name] for b in pk.inputs}, {pname: outs[pname]}),
                    (ek, {b.name: (outs[pname] if b.name == bname else inputs[b.name]) for b in ek.inputs},
                     {o.name: outs[o.name] for o in ek.outputs})):
                part = _copy.copy(self)
                part.kernel = sub
                type(self).check(part, sub_in, sub_out, None)
            return
        if env is None:
            env = reference.bind_sizes(self.kernel, {n: tuple(v.shape) for n, v in inputs.items()})
        dev = _reference_device(inputs, outs)
        if dev is not None and verify.verify_device() == "auto" and                 reference.work_estimate(self.kernel, env) < reference.GPU_MIN_WORK:
            dev = None  # small: the NumPy reference is faster than the GPU's fixed costs
        if dev is not None:
            # the float64 working set (inputs, and a few values of the largest output's size) must fit
            # beside the program that launched the kernel (verify.set_gpu_room), else the CPU checks it
            numel = [int(v.numel()) for v in list(inputs.values()) + list(outs.values()) if hasattr(v, "numel")]
            n_out = max([int(v.numel()) for v in outs.values() if hasattr(v, "numel")], default=0)
            if not verify.fits_gpu(8 * (sum(numel) + 4 * n_out), dev):
                # the whole float64 reference does not fit beside the program: check it a block at a
                # time on the GPU (G19: a 124M GPT step's checks fell to the NumPy reference here and
                # took over 20 minutes); a failing or undecided output goes to the whole check below
                n = verify.stream_block_elements(self.kernel, inputs, dev)
                if n and verify.check_streamed(self.kernel, outs, inputs, dev, self.tolerances(env), n):
                    self.streamed_checks = getattr(self, "streamed_checks", 0) + 1
                    return
                dev = None
        if dev is None and verify.verify_device() != "cpu" and _host_tensors(inputs, outs) and                 reference.work_estimate(self.kernel, env) >= reference.CPU_TORCH_MIN_WORK:
            # a big kernel on the CPU: the same float64 interpreter in torch (its gathers and
            # einsums are threaded and use BLAS), 25x faster than the NumPy one on resnet18's
            # convolutions; same math as on a GPU device (docs/VERIFY_COST.md, Cold compile)
            import torch
            dev = torch.device("cpu")
        if dev is not None:
            import torch    # a CUDA reference device means torch is there
            try:
                return self._check_on(dev, inputs, outs, env)
            except torch.cuda.OutOfMemoryError:
                # the GPU is shared or the estimate was low: the CPU runs this check, same float64 math
                torch.cuda.empty_cache()
        self._check_on(None, inputs, outs, env)

    def _check_on(self, dev, inputs: Dict, outs: Dict, env: Dict[str, int]):
        """``check`` with the float64 reference on ``dev`` (a CUDA device) or on the CPU (None)."""
        if dev is not None:
            # float64 reference in torch on the kernel's own device; same math and tolerance as the
            # NumPy one
            refs = reference.run_reference_torch(self.kernel, inputs, dev)

            def mag():
                mk = verify.magnitude_kernel(self.kernel)
                return None if mk is None else reference.run_reference_torch(mk, inputs, dev)
            def rounded():
                return _derived_runs(self.kernel, {n: _to_f64(v) for n, v in inputs.items()},
                                     {o.name: refs[o.name] for o in self.kernel.outputs})
            verify.check_outputs(self.kernel, self.backend, dict(outs), refs, self.tolerances(env), mag,
                                 bool(self.opts.get("allow_tf32")), rounded)
            return
        np_in = {n: _to_f64(v) for n, v in inputs.items()}
        refs = reference.run_reference(self.kernel, np_in)
        np_out = {n: _to_f64(v) for n, v in outs.items()}

        def mag_np():
            mk = verify.magnitude_kernel(self.kernel)
            return None if mk is None else reference.run_reference(mk, np_in)
        def rounded_np():
            return _derived_runs(self.kernel, np_in, refs)
        verify.check_outputs(self.kernel, self.backend, np_out, refs, self.tolerances(env), mag_np,
                             bool(self.opts.get("allow_tf32")), rounded_np)

    def _run_triton(self, got, L: "_Launch", outs=None, chk=None):
        import torch
        if outs is None:
            outs = [torch.empty(shape, dtype=dt, device=L.device)
                    for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
        if L.lib is not None:
            from . import library
            if library.torch_precision_is(bool(getattr(self.art.plan, "tf32", False))):
                canon = dict(zip(L.lib_names, [got[n] for n in L.in_order]))
                mats = library.views_of_signature(L.lib, canon, L)
                if L.device.index is not None and L.device.index != torch.cuda.current_device():
                    with torch.cuda.device(L.device):
                        done = library.run(L.lib, canon, outs[0], mats, L.reserve)
                else:
                    done = library.run(L.lib, canon, outs[0], mats, L.reserve)
                if done is not None:
                    return {spec[0]: t for spec, t in zip(L.out_specs, outs)}
            # PyTorch's precision is not the kernel's now, or the slot met operands Lumen does not
            # take (alignment of this call's pointers): the Triton launch
            L = self._alt(got, L)
        ins = [got[n] for n in L.in_order]
        ptrs = outs if chk is None else outs + [chk]
        if L.device.index is not None and L.device.index != torch.cuda.current_device():
            with torch.cuda.device(L.device):
                self._launch(L, ins, ptrs)
        else:
            self._launch(L, ins, ptrs)
        return {spec[0]: t for spec, t in zip(L.out_specs, outs)}

    def _alt(self, got, L: "_Launch") -> "_Launch":
        """The Triton launch of a signature whose chosen config is the library slot, built once."""
        if L.alt is None:
            from . import triton_backend as tb
            A = _Launch(env_user=L.env_user, env=L.env, out_specs=L.out_specs, in_order=L.in_order,
                        sym_vals=L.sym_vals, shape_sig=L.shape_sig, device=L.device,
                        torch_dtypes=L.torch_dtypes)
            strides = []
            for n in L.in_order:
                strides += list(got[n].stride())
            for _, _, shape, _ in L.out_specs:
                strides += _contiguous_strides(shape)
            fn, grid, extra, meta = tb.prepare(self.art.module, self.ck, self.art.plan, L.env)
            if "amd_arch" in self.opts:   # the same AMD launch options as _set_launch
                from . import rocm
                meta = dict(meta, **rocm.launch_options(rocm.current_target(L.device), self.art.plan.kind))
            A.config = tb.default_config(self.art.plan, L.env)
            A.config_source = "default (PyTorch's precision is not the library choice's)"
            A.fn, A.grid, A.meta = fn, grid, meta
            A.int_args = strides + L.sym_vals + extra
            A.has_ws = True
            A.post = tb.split_k_epilogue(self.art.module, self.art.plan, L.env, A.config)
            if A.post is not None:
                A.ws_numel = tb.k_slots(self.art.plan, L.env, A.config) * tb.workspace_elems(self.art.plan, L.env)
            if L.reserved:              # the step's reservation covers this launch's workspace: the
                A.ws_numel = max(A.ws_numel, L.reserve)          # same allocation as the plan holds
            L.alt = A
        return L.alt

    def _run_metal(self, got, L: "_Launch"):
        import torch
        outs = [torch.empty(shape, dtype=dt, device=L.device)
                for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
        if L.meta["work"] > 0:
            ins = []
            for n in L.in_order:
                t = got[n]
                if not t.is_contiguous():
                    t = t.contiguous()
                elif t.storage_offset() != 0:   # the kernel indexes from the start of the buffer
                    t = t.clone()
                ins.append(t)
            L.fn(*ins, *outs, L.meta["params"], threads=L.grid[0], group_size=L.grid[1])
        return {spec[0]: t for spec, t in zip(L.out_specs, outs)}

    def _build_split(self, got, L: "_Launch"):
        """Compile both kernels of a split K or split KV launch at once (Triton releases the GIL
        for most of a compile), instead of one after the other at the first launch."""
        import torch
        from concurrent.futures import ThreadPoolExecutor
        ins = [got[n] for n in L.in_order]
        outs = [torch.empty(shape, dtype=dt, device=L.device)
                for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
        if self.checks:   # a scratch flag buffer for the compile launches
            outs.append(torch.zeros(checks_mod.WORDS, dtype=torch.int32, device=L.device))
        ws = torch.empty(L.ws_numel, dtype=torch.float32, device=L.device)
        fn2, grid2, meta2 = L.post
        with torch.cuda.device(L.device), ThreadPoolExecutor(2) as ex:
            jobs = [ex.submit(L.fn.warmup, *ins, *outs, *L.int_args, ws, grid=L.grid, **L.meta),
                    ex.submit(fn2.warmup, *ins, *outs, *L.int_args, ws, grid=grid2, **meta2)]
            kernels = [j.result() for j in jobs]
        self._check_resources(kernels, L)
        return kernels

    def _build_one(self, got, L: "_Launch"):
        """Compile the launch's kernel before its first run, so its resources are checked."""
        import torch
        ins = [got[n] for n in L.in_order]
        outs = [torch.empty(shape, dtype=dt, device=L.device)
                for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
        tail = [outs[0]] if L.has_ws else []    # no split: the workspace pointer is not read
        if L.has_ws and L.ws_numel:             # a fused split KV decode: its float32 workspace
            tail = [torch.empty(1, dtype=torch.float32, device=L.device)]
        if self.checks:   # the flag buffer follows the outputs, as in every launch; scratch, never read
            outs.append(torch.zeros(checks_mod.WORDS, dtype=torch.int32, device=L.device))
        with torch.cuda.device(L.device):
            kernels = [L.fn.warmup(*ins, *outs, *L.int_args, *tail, grid=L.grid, **L.meta)]
        self._check_resources(kernels, L)
        return kernels

    def _check_resources(self, kernels, L: "_Launch"):
        import torch
        from . import triton_backend as tb
        with torch.cuda.device(L.device):   # reading the spill count loads each binary on its device
            why = tb.check_resources(kernels, L.config)
        if why is not None:
            raise tb.ConfigResourceError(f"[TS700] kernel {self.name}: {why}")

    @staticmethod
    def _launch(L: "_Launch", ins, outs):
        if not L.has_ws:
            _lean_launch(L, 0, L.fn, L.grid, L.meta, [*ins, *outs, *L.int_args])
            return
        import torch
        # contraction and attention: the split K or split KV workspace (any pointer when there is
        # no split, it is not read)
        ws = outs[0] if not L.ws_numel else torch.empty(L.ws_numel, dtype=torch.float32,
                                                        device=L.device)
        args = [*ins, *outs, *L.int_args, ws]
        _lean_launch(L, 0, L.fn, L.grid, L.meta, args)
        if L.post is not None:
            fn, grid, meta = L.post
            _lean_launch(L, 1, fn, grid, meta, args)

    def _run_cpu_lean(self, args, T):
        """The numba launch of a signature already planned and verified, with no check running:
        the arrays go to the kernel in the order _run_cpu passes them, without its name keyed
        dicts. Anything else (a first call, TRUESTAR_VERIFY=all, a check collection, half
        precision values, inputs that are not plain CPU tensors) is ``__call__``."""
        try:
            sig = tuple([(tuple(v.shape), v.stride(), v.dtype, v.device) for v in args])
        except AttributeError:
            return self(*args)
        L = self._fast.get(sig)
        plan = None if L is None else L.cpu_lean
        if plan is None or not L.verified or self.checks or getattr(_tls, "collect", None) is not None \
                or verify.verify_mode() == "all" or any(type(v) is not T for v in args):
            if L is not None and plan is None and L.verified:
                L.cpu_lean = self._cpu_lean_plan(L)
            return self(*args)
        if plan is False:
            return self(*args)
        pos, outs, syms = plan
        from_numpy = _from_numpy()
        arrays = [args[i].detach().numpy() for i in pos]
        res = [np.empty(shape, dtype=dt) for shape, dt, _ in outs]
        self.art.module.kern(*arrays, *res, *syms)
        if len(res) == 1:
            arr = res[0]
            return from_numpy(arr.reshape(()) if not outs[0][2] else arr)
        return {o.name: from_numpy(arr.reshape(()) if not spec[2] else arr)
                for o, arr, spec in zip(self.kernel.outputs, res, outs)}

    def _cpu_lean_plan(self, L: "_Launch"):
        """(input positions in the kernel's argument order, [(shape, numpy dtype, has axes)] per
        output, symbol values), or False when a value needs the conversions of _run_cpu."""
        import torch
        half = (torch.float16, torch.bfloat16)
        if any(b.dtype in ("float16", "bfloat16") for b in self.kernel.inputs) or \
                any(o.dtype not in ("float32", "float64") for o in self.kernel.outputs) or \
                any(dt in half for dt in L.torch_dtypes or ()):
            return False
        names = self._in_names
        order = sorted(self.ck.inputs, key=lambda b: b.name)
        back = {v: k for k, v in self.in_map.items()}
        try:
            pos = tuple(names.index(back[b.name]) for b in order)
        except (KeyError, ValueError):
            return False
        env = L.env
        outs = []
        for co, o in zip(self.ck.outputs, self.kernel.outputs):
            shape = tuple(a.size if isinstance(a.size, int) else env[a.size.name] for a in co.axes)
            outs.append((shape if shape else (1,), np.float64 if o.dtype == "float64" else np.float32, bool(shape)))
        syms = tuple(env[s.name] for s in sorted(self.ck.symbols(), key=lambda s: s.name))
        return pos, outs, syms

    def _run_cpu(self, got, L: "_Launch", chk=None):
        env = L.env
        import torch
        arrays = {}
        for b in self.kernel.inputs:
            v = got[b.name]
            if isinstance(v, torch.Tensor):
                if v.device.type != "cpu":
                    raise TypeError(f"kernel {self.name} on cpu: input {b.name} is on {v.device}")
                v = v.detach()
                if v.dtype in (torch.float16, torch.bfloat16):
                    v = v.float()
                v = v.numpy()
            else:
                v = np.asarray(v)
                if v.dtype == np.float16:
                    v = v.astype(np.float32)
            arrays[self.in_map[b.name]] = v
        outs_np = {}
        for co, o in zip(self.ck.outputs, self.kernel.outputs):
            shape = tuple(a.size if isinstance(a.size, int) else env[a.size.name] for a in co.axes)
            dt = np.float64 if o.dtype == "float64" else np.float32
            outs_np[co.name] = np.empty(shape if shape else (1,), dtype=dt)
        args = [arrays[b.name] for b in sorted(self.ck.inputs, key=lambda b: b.name)]
        args += [outs_np[o.name] for o in self.ck.outputs]
        args += [env[s.name] for s in sorted(self.ck.symbols(), key=lambda s: s.name)]
        words = None
        if chk is not None:
            words = np.zeros(checks_mod.WORDS, dtype=np.int32)
            args.append(words)
        self.art.module.kern(*args)
        res = {}
        for o, co in zip(self.kernel.outputs, self.ck.outputs):
            arr = outs_np[co.name]
            if not co.axes:
                arr = arr.reshape(())
            res[o.name] = torch.from_numpy(arr).to(getattr(torch, o.dtype))
            if words is not None and "overflow" in self.checks and o.dtype in ("float16", "bfloat16"):
                # numba stores float32; the rounding to half precision happens here
                if bool((torch.isinf(res[o.name]) & torch.isfinite(torch.from_numpy(arr))).any()):
                    words[checks_mod.SLOT["overflow"]] = 1
        if words is not None:
            chk.copy_(torch.maximum(chk, torch.from_numpy(words).to(chk.device)))
        return res


@dataclass
class _Launch:
    env_user: Dict[str, int]
    env: Dict[str, int]
    out_specs: list
    in_order: list
    sym_vals: list
    shape_sig: tuple
    verified: bool = False
    device: object = None
    fn: object = None
    grid: tuple = ()
    meta: dict = field(default_factory=dict)
    int_args: list = field(default_factory=list)
    torch_dtypes: list = field(default_factory=list)
    config: Optional[dict] = None
    config_source: str = ""
    has_ws: bool = False        # contraction and attention kernels take a workspace pointer
    post: Optional[tuple] = None  # split K second pass (function, grid, meta)
    ws_numel: int = 0
    lib: object = None          # library.LibForm when the launch runs in the library slot (Lumen's GEMM)
    reserve: int = 0            # float32 workspace of a library slot step, whichever side runs
    reserved: bool = False      # the duel ran for this step: the Triton side allocates reserve too
    cpu_lean: object = None     # numba: the plan of CompiledKernel._run_cpu_lean (False: not lean)
    lib_names: list = field(default_factory=list)   # canonical input names in in_order
    alt: Optional["_Launch"] = None   # the Triton launch, when PyTorch's precision is not the kernel's
    # lean launch state (_lean_launch) of this signature's launches (0: main, 1: split K second pass)
    lean: list = field(default_factory=lambda: [None, None])
    lib_geom: object = None     # library.run: the [rows, K] and [K, N] view geometry of this signature
    in_pos: Optional[tuple] = None   # positions of in_order in the kernel's inputs (run_args)
    go: object = None           # the bound launch of this signature (_bind_launch), made on first use


_TORCH_TENSOR = []


def _torch_tensor():
    """torch.Tensor once torch is imported (an exact type check is the cheapest test per argument)."""
    if not _TORCH_TENSOR:
        t = sys.modules.get("torch")
        if t is None:
            return None
        _TORCH_TENSOR.append(t.Tensor)
    return _TORCH_TENSOR[0]


class _Lean:
    """One launch of one input signature without Triton's per call binder (docs/RUNTIME.md, Lean
    launch). Of what Triton's ``JITFunction.run`` computes per call, everything is fixed for a
    signature except the 16 byte alignment of the pointers: the int arguments (strides, sizes) and
    the dtypes are part of the signature and the constexprs are the launch config's. So the compiled
    kernel Triton picked is kept per pointer alignment pattern and called through its C launcher. A
    pattern not seen yet, launch hooks (a profiler) or a function that is not a plain JIT function
    take Triton's own path, which also fills the table. The binary is the one Triton launches, so the
    bits are the same."""

    __slots__ = ("tail", "kernels", "grid", "ok", "ptrs")

    def __init__(self, fn, grid, meta, n_pos):
        g = tuple(grid)
        self.grid = g + (1,) * (3 - len(g))
        self.kernels: Dict[tuple, object] = {}
        self.tail = []
        self.ptrs = None      # positions of the tensor arguments (the same at every call)
        params = getattr(fn, "params", None)
        names = getattr(fn, "arg_names", None)
        self.ok = (len(g) <= 3 and all(type(x) is int for x in g) and params is not None
                   and names is not None and hasattr(fn, "device_caches") and n_pos <= len(names))
        if not self.ok:
            return
        for k, nm in enumerate(names):
            if k < n_pos:
                continue
            if nm in meta:
                self.tail.append(meta[nm])
            elif params[k].has_default:
                self.tail.append(params[k].default)
            else:
                self.ok = False
                return


_TRITON_RT = []     # (triton.knobs, triton.runtime.driver), imported once


def _triton_rt():
    if not _TRITON_RT:
        from triton import knobs
        from triton.runtime import driver
        _TRITON_RT.append((knobs, driver))
    return _TRITON_RT[0]


def _no_hook(h) -> bool:
    """No launch hook to call: None, or Triton 3.7's empty ``HookChain`` (a profiler adds to it)."""
    return h is None or (type(h).__name__ == "HookChain" and not getattr(h, "calls", True))


def _lean_launch(L, slot, fn, grid, meta, args):
    lean = L.lean[slot]
    if lean is None:
        lean = L.lean[slot] = _Lean(fn, grid, meta, len(args))
    if lean.ok and _LEAN[0]:
        knobs, driver = _triton_rt()
        rt = knobs.runtime
        if _no_hook(rt.launch_enter_hook) and _no_hook(rt.launch_exit_hook):
            T = _torch_tensor()
            pos = lean.ptrs
            if pos is None:
                pos = lean.ptrs = tuple(i for i, a in enumerate(args) if type(a) is T)
            # pointers as ints: Triton's launcher then skips its per pointer attribute query (the
            # tensors were checked to be CUDA tensors on this device when the signature was planned)
            vals = list(args)
            for i in pos:
                vals[i] = args[i].data_ptr()
            align = tuple([vals[i] & 15 for i in pos])
            k = lean.kernels.get(align)
            if k is not None:
                drv = driver.active
                # the device torch.cuda.current_device() returns (Triton's get_current_device),
                # without its lazy init wrapper: a kernel has launched, so CUDA is initialized
                stream = drv.get_current_stream(_cuda_device())
                g = lean.grid
                k.run(g[0], g[1], g[2], stream, k.function, k.packed_metadata, None, None, None, *vals, *lean.tail)
                return
            k = fn[grid](*args, **meta)
            if k is not None and getattr(k, "function", None) is not None:
                lean.kernels[align] = k
            return
    fn[grid](*args, **meta)


_CUDA_DEVICE = []


def _cuda_device() -> int:
    """torch.cuda.current_device() without its lazy init wrapper (only called once a kernel of this
    process has launched, so CUDA is initialized)."""
    if not _CUDA_DEVICE:
        import torch
        _CUDA_DEVICE.append(torch._C._cuda_getDevice)
    get_device = _CUDA_DEVICE[0]          # a device getter, not a kernel[grid] launch (test_fp_fusion_lint)
    return get_device()


def _call_env(mode: Optional[str] = None) -> tuple:
    """What a kernel launch reads from the process environment, read once for a whole program call
    (compiler/runtime.py passes it to run_args): (TRUESTAR_VERIFY's mode, TRUESTAR_LUMEN on).
    ``mode``: the verify mode when the caller has already read it."""
    from . import library
    return (verify.verify_mode() if mode is None else mode, library._lumen_requested())


def _bind_launch(ck: "CompiledKernel", L: "_Launch", sig: tuple):
    """The launch of one planned and verified signature as a closure ``go(args, chk, env)``: what
    ``run_args`` and ``_run_triton`` work out on every call from the signature alone (argument
    positions, output shapes and dtypes, the device, the library views' geometry, which torch call a
    library form is) is worked out here once. The launch it issues is the one ``_run_triton`` issues,
    so the bits are the same (tests/test_launchpath.py)."""
    import torch
    names = ck._in_names
    pos = tuple(names.index(n) for n in L.in_order)
    if type(ck)._run_triton is not CompiledKernel._run_triton:
        # a routed kernel (lumen/decode.py route_decode) launches through its own _run_triton: the
        # binary its first call verified. A direct Triton launch here would run another binary.
        return lambda args, chk, env: ck._run_args_unbound(args, chk, L)
    if L.lib is not None:
        if L.lib_geom is None:      # its first launches took the Triton path: bind it later
            return None
        go = _bind_library(ck, L, pos, sig)
        if go is not None:
            return go
        return lambda args, chk, env: ck._run_args_unbound(args, chk, L)
    specs = [(tuple(shape), dt) for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
    out_names = [spec[0] for spec in L.out_specs]
    dev = L.device
    dev_index = dev.index
    empty = torch.empty
    launch = CompiledKernel._launch
    if len(specs) == 1:
        (shape0, dt0), = specs

        def go(args, chk, env):
            out = empty(shape0, dtype=dt0, device=dev)
            ins = [args[i] for i in pos]
            ptrs = [out] if chk is None else [out, chk]
            if dev_index is not None and dev_index != _cuda_device():
                with torch.cuda.device(dev):
                    launch(L, ins, ptrs)
            else:
                launch(L, ins, ptrs)
            return out
        return go

    def go_multi(args, chk, env):
        outs = [empty(shape, dtype=dt, device=dev) for shape, dt in specs]
        ins = [args[i] for i in pos]
        ptrs = outs if chk is None else outs + [chk]
        if dev_index is not None and dev_index != _cuda_device():
            with torch.cuda.device(dev):
                launch(L, ins, ptrs)
        else:
            launch(L, ins, ptrs)
        return dict(zip(out_names, outs))
    return go_multi


def _bind_library(ck: "CompiledKernel", L: "_Launch", pos: tuple, sig: tuple):
    """The bound launch of a signature that runs in the library slot (Lumen's float32 GEMM,
    library.run), or None when its left factor is copied on each call (no fixed view geometry) or it
    has several outputs.

    Per call it does what ``_run_triton`` then ``library.run`` do: the precision test (PyTorch's
    float32 matmul precision must still be the kernel's, else the unbound path takes the Triton
    launch), the two views at this call's storage offsets, and the same Lumen launch with the same
    fused epilogue into a contiguous [rows, N] output; where Lumen does not take this call's
    operands (pointer alignment) the unbound path runs the Triton launch. Never a torch matmul."""
    import torch
    from . import library
    form, g = L.lib, L.lib_geom
    if not g or len(L.out_specs) != 1:
        return None
    sa, ta, sb, tb_ = g
    cpos = dict(zip(L.lib_names, pos))      # canonical input name -> argument position
    pa, pb = cpos[form.a], cpos[form.b]
    pbias = cpos[form.bias] if form.bias else None
    pres = cpos[form.res] if form.res is not None else None
    rows, N = int(sa[0]), int(sb[1])
    shape = tuple(L.out_specs[0][2])
    dt = L.torch_dtypes[0]
    if dt != torch.float32:
        return None
    reshape_out = shape != (rows, N)
    tf32 = bool(getattr(ck.art.plan, "tf32", False))
    precision_is = library.torch_precision_is
    lumen = library._lumen
    dev = L.device
    dev_index = dev.index
    empty = torch.empty

    def view(p, s_, t_):
        """args[p] as the [s_] view with strides t_ at its storage offset: the tensor itself when its
        signature's shape and strides already are that view's (same storage, offset and geometry)."""
        if tuple(sig[p][0]) == tuple(s_) and tuple(sig[p][1]) == tuple(t_):
            return lambda args: args[p]
        return lambda args: args[p].as_strided(s_, t_, args[p].storage_offset())
    va, vb = view(pa, sa, ta), view(pb, sb, tb_)
    vr = None
    if pres is not None:
        rshape, rstride = tuple(sig[pres][0]), tuple(sig[pres][1])
        if rshape == (rows, N) and _is_contiguous(rshape, rstride):
            def vr(args):
                return args[pres]
        elif _is_contiguous(rshape, rstride):
            def vr(args):
                return args[pres].view(rows, N)
        else:
            def vr(args):
                return args[pres].reshape(rows, N)

    reserve = L.reserve
    bound = [None]          # gemm_f32.BoundGemm of this signature, False where it cannot bind

    def gemm(args):
        o = empty((rows, N), dtype=dt, device=dev)
        ws = empty(reserve, dtype=torch.float32, device=dev) if reserve else None   # the step's reservation
        ok = lumen(va(args), vb(args), o, None if pbias is None else args[pbias],
                   None if vr is None else vr(args), form.relu, form.gelu, ws)
        return o if ok else None

    def bind(args):
        """The Lumen launch of this signature prepared once (lumen/gemm_f32.bind): the same operand
        views and epilogue library._lumen passes to gemm_f32.matmul."""
        from ..lumen import gemm_f32
        B = vb(args)
        if B.shape[1] == 1 or B.stride(1) == 1:
            Bm, layout = B, "kn"
        elif B.stride(0) == 1:
            Bm, layout = B.t(), "nk"
        else:
            return False
        o = empty((rows, N), dtype=dt, device=dev)
        g = gemm_f32.bind(va(args), Bm, layout, "tf32" if tf32 else "strict",
                          None if pbias is None else args[pbias], None if vr is None else vr(args),
                          form.relu, form.gelu, out=o)
        return g if g is not None else False

    def fast(args):
        g = bound[0]
        if g is None:
            g = bound[0] = bind(args)
        if g is False:
            return gemm(args)
        o = empty((rows, N), dtype=dt, device=dev)
        # the split partials in the step's reservation (it covers them); a one pass launch writes no
        # workspace, so none is allocated (the plan's reservation is an upper bound)
        ws = empty(max(reserve, g.ws_need), dtype=torch.float32, device=dev) if g.S > 1 else None
        r = vr(args) if vr is not None else None
        if g.run(args[pa].data_ptr(), args[pb].data_ptr(), o,
                 args[pbias].data_ptr() if pbias is not None else 0,
                 r.data_ptr() if r is not None else 0, ws):
            return o
        return gemm(args)       # this call's pointers are not the bound alignment: the full path

    def go(args, chk, env):
        if not precision_is(tf32):
            return ck._run_args_unbound(args, chk, L)
        if dev_index is not None and dev_index != _cuda_device():
            with torch.cuda.device(dev):
                o = fast(args)
        else:
            o = fast(args)
        if o is None:
            return ck._run_args_unbound(args, chk, L)
        return o.view(shape) if reshape_out else o
    return go


def tb_row_symbols(p) -> list:
    """The symbolic sizes that set a contraction's row count (its M and folded batch axes)."""
    from . import triton_backend as tb
    return list(tb.coarse_symbols(p))


def _row_invariant(p) -> bool:
    """A contraction: its K walk is a function of the weight alone in every mode
    (triton_backend.generate), so tuning moves only the parameters that keep the summation order."""
    return p is not None and p.kind == "contraction" and bool(getattr(p, "deterministic", False))


# The library duel (Lumen's GEMM against the Triton launch) is timed at this row count, whatever
# rows the call has, and keyed without the rows: one choice per weight, so a row never changes
# sides with the batch it is in (the two sides give other bits: tests/test_batch_invariance.py).
DUEL_ROWS = 32


def _is_contiguous(shape, stride) -> bool:
    want = 1
    for d, st in zip(reversed(tuple(shape)), reversed(tuple(stride))):
        if d != 1 and st != want:
            return False
        want *= d
    return True


def lean_enabled() -> bool:
    """False when ``_LEAN[0]`` is set False (tests/test_lean_launch.py and scripts/bench_gapinfer.py do,
    to compare): every kernel then launches through Triton's JIT call and run_args is __call__, as
    before the lean path. Both paths give the same bits (tests/test_lean_launch.py)."""
    return _LEAN[0]


_CPU_LEAN = [True]   # the lean numba launch (CompiledKernel._run_cpu_lean); scripts/bench_cpu.py --ab turns it off


def _from_numpy():
    import torch
    return torch.from_numpy


_LEAN = [True]


_FLOAT_RE = re.compile(r"(?<![\w.])(?:\d+\.\d*(?:e[-+]?\d+)?|\d+e[-+]?\d+)")


# ----------------------------------------------------------------------------- prefetch

_prefetch_pool = None
_prefetch_lock = threading.Lock()
_prefetch_inflight: Dict[tuple, object] = {}   # (kernel key, signature, config) -> future


def prefetch_enabled() -> bool:
    """TRUESTAR_PREFETCH=0 compiles every kernel at its own first launch (for measurement)."""
    return os.environ.get("TRUESTAR_PREFETCH", "1").strip().lower() not in ("0", "off", "false", "no")


class _PtrArg:
    """A tensor argument as Triton's specialization reads it (dtype, address for the 16 byte
    alignment), holding no memory."""

    __slots__ = ("dtype", "_ptr")

    def __init__(self, t):
        self.dtype, self._ptr = t.dtype, t.data_ptr()

    def data_ptr(self):
        return self._ptr


def _sig_text(sig) -> str:
    return repr(tuple((s[0], s[1], str(s[2])) for s in sig))


def _submit_prefetch(ident, fn, grid, meta, post, args, device):
    """One background compile (Triton warmup: compile and load, no launch), shared by every kernel
    object with the same binary."""
    from concurrent.futures import ThreadPoolExecutor
    global _prefetch_pool
    with _prefetch_lock:
        f = _prefetch_inflight.get(ident)
        if f is not None:
            return f
        if _prefetch_pool is None:
            _prefetch_pool = ThreadPoolExecutor(tune._workers(), thread_name_prefix="truestar-prefetch")

        def job():
            import torch
            with torch.cuda.device(device):
                fn.warmup(*args, grid=grid, **meta)
                if post is not None:
                    post[0].warmup(*args, grid=post[1], **post[2])
        f = _prefetch_pool.submit(job)
        _prefetch_inflight[ident] = f
        if len(_prefetch_inflight) > 4096:      # done futures are only a dedupe hint
            for k in [k for k, v in _prefetch_inflight.items() if v.done()]:
                del _prefetch_inflight[k]
        return f


def prefetch_wait(futs) -> None:
    """Wait for prefetch compiles; a failed one is compiled (and its error raised) by the call."""
    for f in futs:
        try:
            f.result()
        except Exception:  # noqa: BLE001
            pass


class _NeedsLaunch(Exception):
    """A launch config question the memory planner cannot answer before the first launch."""


_PDL_DEVICES: Dict[int, bool] = {}


def pdl_enabled() -> bool:
    """TRUESTAR_PDL=1: CUDA kernels wait for the previous grid as their first statement and are
    launched with programmatic dependent launch, so each one starts while the kernel before it
    drains (timing only, the same bits). Needs sm_90 or newer (griddepcontrol, PTX ISA 7.8); on an
    older GPU, without CUDA, or with the variable unset or 0, kernels launch as before."""
    if os.environ.get("TRUESTAR_PDL", "0").strip().lower() not in ("1", "on", "true", "yes"):
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        dev = torch.cuda.current_device()
        hit = _PDL_DEVICES.get(dev)
        if hit is None:
            hit = _PDL_DEVICES[dev] = torch.version.hip is None and torch.cuda.get_device_capability(dev) >= (9, 0)
        return hit
    except Exception:   # noqa: BLE001  (no usable CUDA runtime: plain launches)
        return False


def _spills(kernels) -> int:
    """Bytes of local memory (spilled registers, scratch on AMD) per thread of the worst kernel."""
    from .triton_backend import local_bytes
    return max((local_bytes(k) for k in kernels), default=0)


def _contiguous_strides(shape) -> list:
    st, acc = [], 1
    for x in reversed(shape):
        st.append(acc)
        acc *= x
    return list(reversed(st))


def _reference_device(inputs: Dict, outs: Dict):
    """The CUDA device to run the float64 reference on, or None for the NumPy reference: every
    input and output must be a tensor on the same CUDA device, and TRUESTAR_VERIFY_DEVICE must
    not be 'cpu'. The size rule of the default 'auto' mode is applied by the caller."""
    if verify.verify_device() == "cpu":
        return None
    try:
        import torch
    except ImportError:
        return None
    dev = None
    for v in list(inputs.values()) + list(outs.values()):
        if not isinstance(v, torch.Tensor) or v.device.type != "cuda":
            return None
        if dev is not None and v.device != dev:
            return None
        dev = v.device
    return dev


def _host_tensors(inputs: Dict, outs: Dict) -> bool:
    """Every input and output is a CPU torch tensor or a NumPy array (a CPU backend kernel)."""
    try:
        import torch
    except ImportError:
        return False
    for v in list(inputs.values()) + list(outs.values()):
        if isinstance(v, torch.Tensor):
            if v.device.type != "cpu":
                return False
        elif not isinstance(v, (np.ndarray, np.generic, int, float, bool)):
            return False
    return True


def _to_f64(v) -> np.ndarray:
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return verify.to_host_f64(v).numpy()
    except ImportError:
        pass
    return np.asarray(v, dtype=np.float64)


def compile(k: ir.Kernel, backend: str = "cuda", allow_tf32: bool = False,
            tune: Optional[bool] = None, deterministic: bool = False, checks=None,
            check_loads: Optional[Dict[str, tuple]] = None, library: bool = False,
            order_free: bool = False, math: str = "default", portable_tensor_cores: bool = False,
            **hidden) -> CompiledKernel:
    """Compile kernel k for backend 'cuda' (Triton), 'rocm' (Triton on an AMD GPU), 'cpu'
    (numba) or 'metal' (Metal Shading Language compiled at run time on macOS, docs/METAL.md).

    On a ROCm build of torch the GPU is torch "cuda", so 'cuda' and 'rocm' both compile for the
    attached AMD GPU; 'rocm' without ROCm raises RocmUnavailable (TS883), never another device.
    AMD builds follow the GPU's arch, wave size, CUs and LDS (kernel/rocm.py, docs/ROCM.md); TF32
    on an arch without it runs strict float32 (TS884).

    allow_tf32 lets float32 dot products use TF32 tensor cores (faster, about 1e-3 relative error);
    it is off by default so float32 stays float32. Raises triton_backend.Unschedulable when the
    kernel does not fit a GPU loop shape: there is no silent fallback to another backend. Raises
    truestar.deps.MissingDependencyError (TS022) for 'cpu' when numba is not installed.

    deterministic: contraction results must not depend on the launch config, and so not on the
    batch size: split K is never used, the K sum starts from a zero Triton cannot fold an epilogue
    add into, and tuning keeps the default's K walk (see docs/KERNEL_IR.md, determinism). Every kernel is
    deterministic run to run in either mode (no atomics; split K adds partials in a fixed order).

    tune: True autotunes every GPU launch config, False never does (fixed heuristic), None
    follows TRUESTAR_TUNE (default auto: tune launches big enough to matter). Tuned configs are
    cached on disk per kernel, shape bucket, dtypes and device (see tune.py).

    checks: compiled in runtime checks (kernel/checks.py): None or "" for none, else classes such
    as "nan,div". A kernel with checks is a different binary and takes the ``_chk`` flag buffer.
    check_loads: {input name: classes} also checked where the kernel loads that input (GPU only).

    order_free: every sum of a row reduction kernel becomes an order free sum (osum,
    docs/ORDER_FREE_SUM.md): the same float32 bits for any block size, order, split or SM count,
    so such a kernel is tuned even when deterministic. Contractions and attention keep their sums
    (tensor core inner loops; the result's order_free dict says which way a kernel went).

    math: "default" (native exp, log, tanh, erf, rsqrt, sigmoid) or "round_once": each of those is
    evaluated in float64 by Truestar's own correctly rounded operation sequence and rounded once to
    float32, so its bits are the same on every device (docs/ROUND_ONCE.md). Triton launches of such
    kernels run with enable_fp_fusion=False. In the attention loop shape the online softmax's exp is
    round once too, its key block row sums are exact fixed point sums and 1 / l is IEEE division
    (Triton). Refused, never silently downgraded (Metal has a round once form since 2026-11-25): an
    unknown mode (TS1090), float64 buffers (TS1091), ops without a round once form (TS1092) and a
    loop shape function without one (TS1093).

    portable_tensor_cores: float16, bfloat16 and TF32 dot products (contraction, convolution and
    attention kernels) run as exact tensor core blocks (kernel/tcexact.py, docs/PORTABLE_TC.md):
    every tensor core instruction sums integers exactly, and all rounding happens in a fixed order
    in float32, so the bits are the same on every NVIDIA generation from sm_80 on and on AMD GPUs
    (integer matrix instructions only there, docs/CROSS_VENDOR.md). Implies deterministic. Refused,
    never downgraded: a backend other than Triton (TS1330), an NVIDIA GPU below sm_80 (TS1331), a
    dot product K block outside 16 to 128 (TS1332).
    """
    of_note = None
    if order_free:
        k, of_note = _order_free_kernel(k)
    if backend not in _BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; use 'cuda', 'rocm', 'cpu' or 'metal'")
    be = _BACKENDS[backend]
    from . import roundonce
    roundonce.check_mode(math)
    if math == "round_once":
        roundonce.check_kernel(k, be)
    amd = None
    if backend in ("rocm", "hip"):
        from . import rocm
        rocm.require_hip(f"K.compile(..., {backend!r})")
        amd = rocm.current_target()
    elif be == "triton":
        from . import rocm
        if rocm.hip_version() and rocm.hip_available()[0]:
            amd = rocm.current_target()
    if be == "numba":
        from ..deps import require
        require("numba", _NUMBA_PURPOSE)
    opts = {}
    if be == "metal":
        from . import metal_backend as mb
        mb.require("the kernel layer's 'metal' backend")
        if checks_mod.text(checks_mod.parse(checks)):
            raise mb.MetalUnsupported("TS842", f"kernel {k.name}: compiled in checks (sentinels) are not "
                                               f"generated for Metal kernels yet; compile without checks")
        opts["simdgroup"] = mb.simdgroup_enabled()
        opts["attention"] = mb.attention_option()
    if allow_tf32:
        opts["allow_tf32"] = True
    if math == "round_once":
        opts["math"] = "round_once"
    if portable_tensor_cores:
        from . import tcexact
        if be != "triton":
            raise tcexact.PortableTensorCoreError(
                "TS1330", f"kernel {k.name}: portable tensor cores are generated for the CUDA Triton "
                          f"backend only, not {backend!r}")
        tcexact.check_device()   # NVIDIA below sm_80: TS1331; AMD: the int8 engine everywhere
        opts["portable_tc"] = True
        deterministic = True
    if deterministic:
        opts["deterministic"] = True
    chk = checks_mod.text(checks_mod.parse(checks))
    if chk:
        opts["checks"] = chk
    if amd is not None:
        from . import rocm
        opts, notes = rocm.kernel_opts(amd, opts)
        for n in notes:
            warnings.warn(n, rocm.RocmNote, stacklevel=2)
    if "_break" in hidden:
        opts["_break"] = hidden.pop("_break")
    if "_sched" in hidden:  # measurement hook: override code generation choices
        opts["_sched"] = dict(hidden.pop("_sched"))
    force = hidden.pop("_config", None)  # test hook: launch with this config (not tuned)
    if be == "triton" and amd is None and pdl_enabled():
        opts["pdl"] = True     # programmatic dependent launch (triton_backend.with_grid_wait)
    if hidden:
        raise TypeError(f"unknown compile options: {', '.join(hidden)}")
    ck, in_map, out_map = ir.canonicalize(k)
    if check_loads and chk and be == "triton":
        # input buffer name -> classes checked on every load of it (the GPU backend only)
        parts = sorted(f"{in_map[n]}:{'+'.join(c for c in checks_mod.CLASSES if c in set(cls))}"
                       for n, cls in check_loads.items() if n in in_map and cls)
        if parts:
            opts["check_loads"] = ";".join(parts)
    text = _key_text(ck, be, opts)
    key = hashlib.sha256(text.encode()).hexdigest()[:32]
    with _lock:
        art = _memory.get(key)
        if art is not None:
            stats.memory_hits += 1
        else:
            art = _build(ck, be, opts, key)
            _memory[key] = art
    out = CompiledKernel(k, _DEVICE_OF[be], art, ck, in_map, out_map, opts,
                         tune_mode=tune, force_config=force, library=library)
    out.order_free = of_note
    if be == "triton" and amd is None and (os.environ.get("TRUESTAR_LUMEN_DECODE") == "1"
                                           or os.environ.get("TRUESTAR_LUMEN") == "1"):
        from ..lumen import decode as lumen_decode   # opt in: Lumen decode attention (docs/LUMEN.md 12)
        out = lumen_decode.route_decode(out, opts)
    if be == "triton" and amd is None and os.environ.get("TRUESTAR_LUMEN") == "1":
        from .. import lumen   # opt in: Lumen PTX for the kernels it covers (docs/LUMEN.md)
        return lumen.route(out, k, opts)
    return out


def _order_free_kernel(k: ir.Kernel):
    """(kernel, note): k with its sums made order free when it is a row reduction kernel."""
    from . import triton_backend as tb
    sums = sum(1 for r in k.reduces() if r.op == "sum")
    if not sums:
        return k, {"applied": False, "sums": 0, "reason": "no sum to rewrite"}
    try:
        kind = tb.plan(k).kind
    except tb.Unschedulable as e:
        kind = f"unschedulable ({e})"
    if kind != "tile":
        return k, {"applied": False, "sums": sums,
                   "reason": f"loop shape {kind}: only row reductions take order free sums"}
    new = ir.Kernel(k.name, [ir.Output(o.name, o.axes, ir.to_order_free(o.expr), o.dtype)
                             for o in k.outputs])
    return new, {"applied": True, "sums": sums, "reason": ""}


def _derived_runs(k, np_in, refs, samples: int = 8):
    """{output: (rounded run, sigma)} of kernel k on these inputs (NumPy, float64): the run with every
    node rounded to float32 and the spread of ``samples`` error model runs around the float64 result
    (reference.RoundedEvaluator, reference.ErrorModelEvaluator; docs/TOLERANCE.md, Kernels)."""
    import numpy as np
    from . import verify as _v
    rr = reference.run_reference(k, np_in, reference.RoundedEvaluator)
    r64 = {n: _v.to_host_f64(v).numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float64)
           for n, v in refs.items()}
    acc = {n: np.zeros_like(r64[n]) for n in r64}
    for s in range(samples):
        runs = reference.run_reference(k, np_in, lambda inp, env, s=s: reference.ErrorModelEvaluator(inp, env, s))
        for n in acc:
            d = np.where(np.isfinite(r64[n]), runs[n] - r64[n], 0.0)
            acc[n] += np.nan_to_num(d) ** 2
    return {n: (rr[n], np.sqrt(acc[n] / samples)) for n in acc}
