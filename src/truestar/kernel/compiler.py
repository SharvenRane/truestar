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
from . import checksums, ir, projcheck, reference, tune, verify
from .. import progress as _progress
from .. import _binsink, _launchrec

_BIN_SINK = _binsink.SINK    # (bound once: read on every launch)
_REC = _launchrec.REC        # a program image recording (truestar._launchrec), read on every launch

CODEGEN_VERSION = "29"  # 3: contraction tiles and split K (main); 4: strided loads, conv and window shapes; 5: sentinels in the conv and window shapes; 6: batch axes folded into contraction rows; 7: deterministic K chunks (det_k_chunk); 8: deterministic attention spells out its fused multiply adds; 9: deterministic contractions start their K sum from an opaque zero (triton_backend._acc_zero); 10: every contraction and implicit GEMM convolution does, in the default mode too, and Metal sources turn FP contraction off; 11: the sprint 1 merge (round32 for fused CPU float32 values, rnd_bfloat16 and rnd_float16 inline roundings, twin contractions and row statistic prologues, the frozen K walk buckets, folded grouped query decode, attention log sum exp output, 512 element pointwise tiles, unrolled short reductions); 12: one split KV chunk rule for every mode (decode_kv_chunk) and the chunk merge kernel of the decode attention; 13: strided loads compute in the kernel's math dtype (float64 islands read through a concatenation); 14: every contraction takes the deterministic K walk (batch invariant rows in the default mode); 15: contraction kernels with several outputs of one product (the optimizer update in the weight gradient epilogue) and the programmatic dependent launch header (PDL); 16: cross vendor exact kernels (portable tensor cores on AMD integer matrix instructions, round once attention); 17: half precision contractions sum K in deterministic chunks (HALF_K_CHUNK), decode rows split along them, twins too; split KV decodes run whole leaves per program, KV_LEAF and KV_ALL; 18: float32 attention products as three float16 tensor core products (x3); 19: max and min (elementwise, reductions, max pool windows, Lumen tiles) propagate NaN (a development branch; 19 in merge order after decode03's 17 and attn03's 18); 21: a row reduction over a symbolic size of at most UNROLL_MAX terms is written out first to last at run time, as the static kernel of that size is (triton_backend.unrolled_when_short; 21 in merge order after attn03b's 20); 22: a float32 exp of a kernel expression forms x log2 e with log2 e in two float32 parts (triton_backend.EXP_SOURCE: no one way lean from log2 e rounded to float32); 23: a float64 contraction (a float64 island of a float32 program) dots float64 operands into a float64 accumulator, one program along K (triton_backend ContractionPlan.f64, a development branch; 23 in merge order after expcodegen's 22); 24: a launch over tensors past 2**31 elements runs the wide form of its program, int64 strides and program indices (triton_backend.widen, a development branch; narrow programs unchanged); 25: a tap mode implicit GEMM conv addresses and masks its A tile per tile row (triton_conv.ROW_OPERAND; same bits, a new source under the same kernel text, and the conv tiles are tuned again for it); 26: K chunk contractions take tk_addr and FUSE, the split K merge fused into the main kernel by the last program of each tile (triton_backend.splitk_tickets; FUSE 0 keeps kern_splitk, the same bits); 27: float32 split product attention takes 64 row forward tiles and 32 key, one stage backward tiles (the same bits, new launch defaults) (26 and 27 in merge order after the tap conv's 25); 28: a split KV decode skips a key block whose scores are masked to -inf for every row of its program (triton_backend.DECODE_SKIP_MASKED, a development branch of lane l4s4); 29: a window kernel over a channels last input (its channel dim at stride 1) runs blocks of pixels by channels, the per channel loads one row of the block (triton_conv._lane_axis; the same bits, a new source) (29 in merge order after l4s4's 28)

_BACKENDS = {"cuda": "triton", "gpu": "triton", "triton": "triton", "rocm": "triton", "hip": "triton",
             "cpu": "numba", "numba": "numba", "metal": "metal"}
_DEVICE_OF = {"triton": "cuda", "numba": "cpu", "metal": "metal"}
_NUMBA_PURPOSE = "The kernel layer's 'cpu' backend"


def cache_dir() -> Path:
    """The kernel compile cache directory: TRUESTAR_CACHE_DIR when set, else ``~/.cache/truestar/kernels``.
    Nothing is created here."""
    d = os.environ.get("TRUESTAR_CACHE_DIR")
    return Path(d) if d else Path.home() / ".cache" / "truestar" / "kernels"


@dataclass
class CacheStats:
    """Kernel cache counters of this process: memory hits, disk hits and misses."""
    memory_hits: int = 0
    disk_hits: int = 0
    misses: int = 0

    def reset(self):
        """Zero every counter."""
        self.memory_hits = self.disk_hits = self.misses = 0


stats = CacheStats()
_memory: Dict[str, "_Artifact"] = {}
# the generated kernel modules _load_module put in sys.modules (the truestar_kernel_* ones that back
# _memory): clear_memory_cache drops them, else every module loaded in this process, with its compiled
# kernels, stayed reachable from sys.modules after the cache that used it was cleared
_kernel_modules: set = set()
_verified: set = set()  # (artifact key, input signature) already checked against the reference
# what each check in _verified measured (verify.check_outputs: the output closest to its bar), so a
# kernel that skips its check because an identical launch was checked keeps the number (profile)
_checked_errors: dict = {}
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
    serial_path: Optional[Path] = None   # numba: the same body compiled serial (CompiledKernel.serial_kern)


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
        # sha256 of every kernel binary a program step launched in the block (truestar._binsink)
        self.binaries: set = set()

    def __enter__(self):
        self._prev = getattr(_tls, "collect", None)
        _tls.collect = self
        return self

    def __exit__(self, *exc):
        _tls.collect = self._prev

    def accept(self) -> None:
        """Mark every pending first call check as verified and clear the list."""
        for vkey, L in self.pending:
            _verified.add(vkey)
            L.verified = True
        self.pending = []


def clear_memory_cache():
    """Forget loaded kernels in this process (the disk cache stays), and which program records this
    process has verified (compile_cache.checked_here): what a new process starts from. Program images
    queued for process exit (compiler/image.py defer_record) are recorded first: a queued record holds
    its program, and so its kernel modules, alive."""
    image = sys.modules.get("truestar.compiler.image")
    if image is not None:
        image.flush_pending()
    _memory.clear()
    _verified.clear()
    _checked_errors.clear()
    for name in _kernel_modules:
        sys.modules.pop(name, None)
    _kernel_modules.clear()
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


UNROLL_VERSION = "2"        # 1: short row reductions written out term by term (triton_backend.unrolled); 2: also a symbolic size at run time (unrolled_when_short)
UNROLL_KEY_MAX = 8          # triton_backend.UNROLL_MAX (tests check they match)
WIDE_COLUMNS_VERSION = "1"  # 1: a looped column sum as the wide program (triton_backend.wide_columns)
MULTI_OUTPUT_VERSION = "1"  # 1: a Triton tile program computes every output's block before any store
OSUM_STACK_VERSION = "1"    # 1: the order free sums of a one row tile program side by side (triton_backend._emit_osum_stack)
SHARED_LOOP_VERSION = "1"   # 1: the reductions of a looped tile program share one chunk loop (triton_backend.looped_groups)


def _shares_a_loop(ck: ir.Kernel) -> bool:
    """True when the looped tile program of ck runs two reductions in one chunk loop
    (triton_backend.looped_groups) or its outputs over the row in its reduction loop
    (triton_backend.outputs_in_reduction_loop): another program than before those rules."""
    if not any(r.op != "osum" for r in ck.reduces()):
        return False
    from . import triton_backend as tb
    try:
        p = tb.plan(ck)
    except Exception:  # noqa: BLE001  no tile plan: nothing of these rules applies
        return False
    if getattr(p, "kind", None) != "tile" or not p.reduces:
        return False
    return any(len(g) > 1 for g in tb.looped_groups(p.reduces)) or tb.outputs_in_reduction_loop(p)


def _wide_columns_of(ck: ir.Kernel) -> bool:
    """True when the looped tile program of ck is a wide column sum (triton_backend.wide_columns)."""
    if not any(r.op == "sum" for r in ck.reduces()):
        return False
    from . import triton_backend as tb
    try:
        p = tb.plan(ck)
    except Exception:  # noqa: BLE001  no tile plan: the rule does not apply
        return False
    return getattr(p, "kind", None) == "tile" and bool(tb.wide_columns(p))


def _ck_text(ck: ir.Kernel) -> str:
    """``ck.to_text()``, rendered once per canonical kernel: the cache key and the tuning key both
    hash it (17 of a ResNet 18's 31 kernels rendered it twice in a warm process, 7 ms each). A
    canonical kernel is not edited after it is built; the memo also checks the sizes of what the
    text lists."""
    shape = (len(ck.outputs), len(ck.inputs), len(getattr(ck, "derived", None) or {}))
    got = ck.__dict__.get("_ts_text")
    if got is not None and got[0] == shape:
        return got[1]
    text = ck.to_text()
    ck.__dict__["_ts_text"] = (shape, text)
    return text


def _key_text(ck: ir.Kernel, be: str, opts: Dict) -> str:
    """The text a kernel's cache key hashes: codegen version, backend, options and the canonical
    kernel (its text lists every output with its dtype, axes and expression, so kernels that differ
    in any output never share a key). A Triton kernel with several outputs also carries
    MULTI_OUTPUT_VERSION: its generated program differs from the one made before that rule
    existed (stores interleaved with the next output's loads), so neither its source, its tuned
    configs nor a verification recorded for the old program is reused. One output kernels keep
    their keys."""
    text = f"v{CODEGEN_VERSION}\n{be}\n{_opts_text(opts)}\n{_ck_text(ck)}"
    if be == "triton" and len(ck.outputs) > 1:
        text += f"\nmulti_output=v{MULTI_OUTPUT_VERSION}"
    if be == "triton" and any(getattr(b, "cl", False) for b in ck.inputs):
        # a pointwise reader of a channels last buffer walks its rows channel first
        # (triton_backend._cl_channel_row): the order is part of the program, so of its key
        from . import triton_backend
        text += f"\ncl_rows={int(triton_backend.TRANSPOSE_CL)}"
    if be == "metal":
        from . import metal_backend
        text += f"\nmetal=v{metal_backend.SOURCE_VERSION}"
    if be == "triton" and any(isinstance(r.axis.size, int) and r.axis.size <= UNROLL_KEY_MAX for r in ck.reduces()):
        # a short reduction may be written out term by term (triton_backend.unrolled): another
        # program and another summation order than the block reduction generated before
        text += f"\nunroll=v{UNROLL_VERSION}"
    if be == "triton" and sum(1 for r in ck.reduces() if r.op == "osum") >= 2:
        # a one row tile kernel computes its order free sums side by side (triton_backend.stacks_osums):
        # another program with the same bits, never the one compiled before that rule
        text += f"\nosum_stack=v{OSUM_STACK_VERSION}"
    if be == "triton" and _shares_a_loop(ck):
        # its looped program runs two or more sums, maxima or minima in one chunk loop, or its
        # outputs over the row in that loop (_shares_a_loop): another program with the same bits,
        # never the one compiled before that rule
        text += f"\nshared_loop=v{SHARED_LOOP_VERSION}"
    if be == "triton" and _wide_columns_of(ck):
        # a looped column sum runs as the wide program (triton_backend.wide_columns): another program
        # with the same bits
        text += f"\nwide_cols=v{WIDE_COLUMNS_VERSION}"
    if be == "triton" and opts.get("math") == "round_once":
        from . import roundonce
        if roundonce.fast_functions():
            # certified float32 pairs (roundonce.FAST_FUNCTIONS): another program with the same bits;
            # a cached float64 only program is not reused, so the speed reaches warm caches. The key
            # names the fast functions and hashes the generated helpers (roundonce.fast_key), so a
            # program built under another FAST_FUNCTIONS or fallback is never reused
            text += f"\nro_fast={roundonce.fast_key()}"
        if opts.get("deterministic"):
            # same bits mode stores float32 NaNs as the canonical NaN (triton_backend.store_cast):
            # another program than the one cached before that rule
            text += "\nf32_nan_store=v1"
    if opts.get("half_tables"):
        from . import halftable
        # half tables (kernel/halftable.py): another program with the same bits
        text += f"\nhalf_tables=v{halftable.VERSION}"
        if be == "triton":
            text += f"\nht_read=v{halftable.TRITON_READ_VERSION}"
    if be == "numba":
        from . import cpu_backend   # not cpu_wide: it imports numba (TS022 must come from _build)
        # the contraction contract (cpu_backend.acc_mode): version 2, float32 accumulators with one
        # fused multiply add per product (the default); TRUESTAR_CPU_ACC=float64 keeps version 1,
        # exact products in float64 accumulators (kernel/cpu_wide.py), and the key from before
        text += f"\ncpu_product=v{cpu_backend.product_version()}"
        if cpu_backend.acc_mode() == "float32":
            text += f"\ncpu_wide={cpu_backend.WIDE_VERSION}"   # the fma32 the kernels inline
        # the canonical NaN stores of the plain loop nests (cpu_backend.NAN_STORE_VERSION)
        text += f"\ncpu_nan_store=v{cpu_backend.NAN_STORE_VERSION}"
        # Truestar's own transcendental functions (kernel/cpu_math.py) in place of the C library's
        text += f"\ncpu_math=v{cpu_backend.MATH_VERSION}"
        if cpu_backend.same_bits_mode(opts):
            # same bits mode: IEEE float32 operations and canonical NaN stores (cpu_backend.SAME_BITS_VERSION),
            # another program with other bits than before; other modes keep their keys
            text += f"\ncpu_same_bits=v{cpu_backend.SAME_BITS_VERSION}"
        if cpu_backend.NAN_RULE:
            # the NaN rule helpers (cpu_backend.NAN_RULE, arm64): other NaN bits than the plain
            # source; off on x86_64, whose keys stay the ones from before
            text += f"\ncpu_nan=v{cpu_backend.NAN_RULE_VERSION}"
        if cpu_backend.tile_enabled():
            # tiled contractions (cpu_backend.emit_tiled): another program, the same bits; with
            # cpu_backend.TILE off the key and the loop nests are the ones from before
            text += f"\ncpu_tile=v{cpu_backend.TILE_VERSION}\ncpu_bits={cpu_backend.BITS_VERSION}"
            if cpu_backend.acc_mode() == "float32":
                # the float32 contract's matmul tiles (kernel/cpu_mm32.py), linked as symbols: the
                # key carries their source's hash
                text += f"\ncpu_mm32={cpu_backend.MM32_VERSION}"
            if cpu_backend.pool_enabled() and any(cpu_backend.pool_plan(o) is not None for o in ck.outputs):
                # the max pool form (cpu_backend.emit_pool): another program, the same bits; with
                # cpu_backend.POOL off the key from before
                text += f"\ncpu_pool=v{cpu_backend.POOL_VERSION}"
            if len(ck.outputs) > 1:
                # several outputs in one loop nest (cpu_backend.emit_fused): another program, the
                # same bits as the loop nest per output generated before it
                text += f"\ncpu_multi=v{cpu_backend.MULTI_VERSION}"
            if cpu_backend.vexp_enabled() and opts.get("math") != "round_once":
                # flat loops with vector math (kernel/cpu_vexp.py: exp vectorized, the other
                # cpu_math calls moved out of the loop, branch free stores): another program, the
                # same bits; with cpu_backend.VEXP off the key from before
                text += f"\ncpu_vexp=v{cpu_backend.VEXP_VERSION}"
    return text


def kernel_key(k: ir.Kernel, backend: str, opts: Optional[Dict] = None) -> str:
    """The cache key of a kernel: a hash of its canonical form, the backend and the options.

    Args:
        k: the kernel.
        backend: the backend name.
        opts: the compile options.

    Returns:
        32 hex digits.
    """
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


def _quiet_uncacheable_kern() -> None:
    """Hide numba's "Cannot cache compiled function "kern" as it uses dynamic globals" for
    Truestar's generated CPU kernels (named ``kern``): a kernel that calls a shared kernel through
    its address cannot go to numba's disk cache, which is expected and costs only its compile. The
    warning was the first line `python examples/quickstart.py` printed on a fresh install
    (2026-12-06), ANSI codes included on Windows. Numba code of the user's own keeps the warning."""
    warnings.filterwarnings("ignore", message=r'.*Cannot cache compiled function "kern" as it uses dynamic globals')


def _load_module(path: Path, name: str, tries: int = 20):
    _quiet_uncacheable_kern()
    for i in range(tries):
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
            if name.startswith("truestar_kernel_"):
                _kernel_modules.add(name)
            return mod
        except PermissionError:   # Windows: another process is replacing the file this moment
            sys.modules.pop(name, None)
            if i == tries - 1:
                raise
            time.sleep(0.005 * (i + 1))


def _publish(tmp, path, src: str) -> None:
    """Move a freshly written kernel source into the cache. Several ranks of one job compile the same
    kernel at the same moment; on Windows the rename is refused (WinError 5) while another process
    holds the target open or has just renamed its own copy there. A target that already holds `src`
    is the result wanted: keep it and drop the copy. Used for a file no other program can be
    written to (_own_path); the key's own file is created with _create, never replaced."""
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


def _own_path(path: Path, src: str) -> Path:
    """The file of ``src`` when the key's file holds another program: named by the digest of the
    source itself, so two programs never share it."""
    return path.with_name(f"{path.stem}_{hashlib.sha256(src.encode()).hexdigest()[:16]}{path.suffix}")


def _create(tmp: Path, path: Path, src: str) -> bool:
    """Put the written ``tmp`` at ``path`` only if no file is there (a hard link: atomic, and it never
    replaces a file another process may be loading); False when one is. On a file system without
    hard links: _publish."""
    try:
        os.link(tmp, path)
    except FileExistsError:
        return False
    except OSError:
        _publish(tmp, path, src)
        return True
    try:
        os.unlink(tmp)
    except OSError:
        pass
    return True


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
        # The key hashes the kernel IR, the backend and the options, not the source: another checkout
        # or version of Truestar sharing this cache, or a patched generator, can hold another program
        # under the same key. Replacing that file let a process load the other program between its own
        # write and its import (2 processes, 7 of 300 loads, docs/FLAKY_TESTS.md); the key's file is
        # now created and never replaced, and a program that finds another one there gets a file of its own.
        stats.misses += 1
        _progress.stage("cold_compile", f"compiling new kernels ({backend}); the first run on a cold cache takes "
                        f"longer, later runs reuse them from {cache_dir()}")
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(src, encoding="utf-8")
        if not _create(tmp, path, src) and not _same_text(path, src):
            path = _own_path(path, src)
            if _same_text(path, src):
                tmp.unlink(missing_ok=True)
            else:
                _publish(tmp, path, src)
        else:
            tmp.unlink(missing_ok=True)
    serial_path = None
    if backend == "numba" and "numba.prange(" in src and "_sh." not in src:
        # the same body compiled serial (opts serial), written with the kernel and counted with it:
        # a tape that launches it later (CompiledKernel.serial_kern) asks the kernel cache for
        # nothing. Loading it costs about a millisecond; numba compiles it only when it is called
        ssrc = cb.generate(ck, dict(opts, serial=True))
        serial_path = path.with_name(f"{path.stem}_serial.py")   # follows _own_path: one per program
        if not _same_text(serial_path, ssrc):
            tmp = serial_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(ssrc, encoding="utf-8")
            _publish(tmp, serial_path, ssrc)
    if backend == "metal":   # the library compiled by torch.mps.compile_shader, and its kernel
        from . import metal_backend as mb
        return _Artifact(key, backend, mb.load(src, ck.name, str(path)), plan, path, src)
    if backend == "numba":
        # the threading layer is chosen before numba compiles a parallel loop: compiling one starts
        # numba's layer in its default order (kernel/cpu_threads.py, TS1835)
        try:
            from . import cpu_threads
            cpu_threads.ensure()
        except ModuleNotFoundError:
            pass                             # no numba: _load_module raises TS022 below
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
    if backend == "numba" and hasattr(mod, "kern"):
        from . import cpu_procs
        cpu_procs.attach(mod.kern)           # a call waits for a worker compiling its signature
    return _Artifact(key, backend, mod, plan, path, src, serial_path)


class CompiledKernel:
    """A kernel compiled for one backend. Call it with the input tensors (by name or position).
    Built by ``compile``, not directly.

    Args:
        k: the kernel as the user built it.
        backend: the code generator, "triton", "numba" or "metal".
        art: the compiled artifact (cache key, source, plan).
        ck: the canonicalized kernel the artifact was built from.
        in_map: input name -> canonical input name.
        out_map: output name -> canonical output name.
        opts: the compile options (allow_tf32, deterministic, checks and so on), a dict.
        tune_mode: True, False or None, as ``compile``'s ``tune``.
        force_config: a launch config to use instead of tuning, or None.
        library: True when the library slot (Lumen's GEMM) may run the kernel, default False.
    """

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
        self.projcheck = projcheck.Stats()   # opt in projection prefilter and later call samples
        self.tune_seconds = 0.0
        self._tuned: Dict[str, dict] = {}   # tune key -> config chosen in this process
        self.tune_mode = tune_mode
        self.force_config = force_config
        self.library = bool(library)   # may run in the library slot, Lumen's GEMM, when measured faster (library.py)
        self._fast: Dict[tuple, _Launch] = {}
        self._prefetched: Dict[tuple, list] = {}   # input signature -> compile futures (prefetch)

    @property
    def key(self) -> str:
        """The compile cache key of the artifact, a hex str."""
        return self.art.key

    @property
    def source(self) -> str:
        """The generated source code of the artifact, a str."""
        return self.art.source

    @property
    def plan_kind(self) -> str:
        """The GPU loop shape the kernel was scheduled as (e.g. contraction, attention, conv), or
        "loops" when it has no plan (the plain loop nest)."""
        return "loops" if self.art.plan is None else self.art.plan.kind

    @property
    def tune_base_key(self) -> str:
        """Key of the kernel's structure for the tuning cache: the cache key with every float
        constant blanked, so editing a scale or an epsilon reuses the tuned launch configs (the
        new binary is still verified on its first call)."""
        text = _FLOAT_RE.sub("C", _ck_text(self.ck))
        # compiled in checks add flag stores, not another loop shape: they share tuned configs
        opts = {k: v for k, v in self.opts.items() if k not in ("checks", "check_loads")}
        text = f"v{CODEGEN_VERSION}\n{self.art.backend}\n{_opts_text(opts)}\n{text}"
        return hashlib.sha256(text.encode()).hexdigest()[:32]
        text = _FLOAT_RE.sub("C", self.ck.to_text())
        # compiled in checks add flag stores, not another loop shape: they share tuned configs
        opts = {k: v for k, v in self.opts.items() if k not in ("checks", "check_loads")}
        text = f"v{CODEGEN_VERSION}\n{self.art.backend}\n{_opts_text(opts)}\n{text}"
        got = self.__dict__["_tune_base_key"] = hashlib.sha256(text.encode()).hexdigest()[:32]
        return got

    def launch_configs(self) -> list:
        """[(shape signature, launch config, source)] for every input signature seen so far;
        source is 'default', 'tuned' (searched in this process), 'order tuned' (deterministic and
        its bits follow its config: searched or read over the parameters that keep the summation
        order only, triton_backend.ORDER_FREE), 'cache' (read from disk),
        'shape cache' (tuned for another kernel with the same operands and sizes), 'reused' (a
        config this kernel already compiled for another size, see _reuse), 'pinned' (the default,
        because the kernel is compiled deterministic and its bits depend on the config, see
        triton_backend.bits_follow_config) or 'forced' (the _config test hook); a default or forced
        config over the GPU's shared memory reads '<source>, fitted to shared memory (same bits)'."""
        return [(L.shape_sig, L.config, L.config_source) for L in self._fast.values()
                if L.config is not None]

    def _gather(self, args, kwargs) -> Dict[str, object]:
        names = self._in_names
        if not kwargs and len(args) == len(names):
            return dict(zip(names, args))
        if len(args) > len(names):
            raise TypeError(f"[TS2211] kernel {self.name} takes {len(names)} inputs ({', '.join(names)}), "
                            f"got {len(args)}")
        got = dict(zip(names, args))
        for kname, v in kwargs.items():
            if kname not in names:
                raise TypeError(f"[TS2211] kernel {self.name} has no input {kname!r}; inputs: "
                                f"{', '.join(names)}")
            got[kname] = v
        missing = [n for n in names if n not in got]
        if missing:
            raise TypeError(f"[TS2211] kernel {self.name} is missing inputs: {', '.join(missing)}")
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
        if self.ck.derived:
            ir.bind_derived(self.ck, env)
        out_specs = []
        orders = self.__dict__.get("out_orders") or ()
        for i, (o, co) in enumerate(zip(self.kernel.outputs, self.ck.outputs)):
            shape = tuple(a.size if isinstance(a.size, int) else env[a.size.name] for a in co.axes)
            if i < len(orders) and orders[i] is not None and len(orders[i]) == len(shape):
                shape = _OShape(shape, orders[i])
            out_specs.append((o.name, co.name, shape, o.dtype))
        canon_to_user = {c: u for u, c in self.in_map.items()}
        in_order = [canon_to_user[b.name] for b in sorted(self.ck.inputs, key=lambda b: b.name)]
        sym_vals = [env[s.name] for s in sorted(self.ck.symbols(), key=lambda s: s.name)]
        L = _Launch(env_user=env_user, env=env, out_specs=out_specs, in_order=in_order,
                    sym_vals=sym_vals, shape_sig=tuple((n, shapes[n]) for n in sorted(shapes)))
        if self.art.backend == "triton":
            L.wide = _wide_launch(got, out_specs)
            L.rows_only = _rows_only_launch(self.art.plan, got, canon_to_user)
        return L

    def _art_for(self, L: "_Launch") -> _Artifact:
        """The artifact a launch runs: the kernel's own, or its wide form for tensors past 2**31
        elements (triton_backend.widen: the same program with 64 bit offsets, same bits)."""
        if getattr(L, "rows_only", False):
            return self.rows_art(L.wide)
        return self.wide_art() if L.wide else self.art

    def wide_art(self) -> _Artifact:
        """The wide form of this Triton kernel (opts idx64), built on first use."""
        art = self.__dict__.get("_wide_art")
        if art is None:
            opts = dict(self.opts, idx64=True)
            key = hashlib.sha256(_key_text(self.ck, self.art.backend, opts).encode()).hexdigest()[:32]
            with _lock:
                art = _memory.get(key)
                if art is None:
                    art = _memory[key] = _build(self.ck, self.art.backend, opts, key)
            self.__dict__["_wide_art"] = art
        return art

    def rows_art(self, idx64: bool = False) -> _Artifact:
        """This Triton kernel with its looped column sum as the row program (opts rows_only,
        triton_backend.wide_columns), built on first use: a launch the wide program cannot match
        bit for bit runs it (_rows_only_launch).

        Args:
            idx64: also the wide form (64 bit offsets).
        """
        slot = "_rows_art64" if idx64 else "_rows_art"
        art = self.__dict__.get(slot)
        if art is None:
            opts = dict(self.opts, rows_only=True, **({"idx64": True} if idx64 else {}))
            key = hashlib.sha256(_key_text(self.ck, self.art.backend, opts).encode()).hexdigest()[:32]
            with _lock:
                art = _memory.get(key)
                if art is None:
                    art = _memory[key] = _build(self.ck, self.art.backend, opts, key)
            self.__dict__[slot] = art
        return art

    def serial_kern(self):
        """This numba kernel compiled serial (opts serial: the same body with parallel=False, so
        its parallel loop runs in order on the calling thread), or None for another backend or a
        body without a parallel loop of its own or with a shared kernel call (cpu_shared runs its
        own parallel loops). Each iteration of a parallel loop writes its own outputs and reduces
        in a fixed order inside itself (kernel/cpu_backend.py), so the bits are the parallel
        kernel's; a tape launches it when it measures faster (compiler/cpu_tape.py). Its source
        was written with the kernel (_build): this asks the kernel cache for nothing."""
        art = self.art
        if art.backend != "numba" or art.serial_path is None:
            return None
        mod = self.__dict__.get("_serial_mod")
        if mod is None:
            with _lock:
                mod = self.__dict__.get("_serial_mod")
                if mod is None:
                    mod = _load_module(art.serial_path, f"truestar_kernel_numba_{art.key}_serial")
                    self.__dict__["_serial_mod"] = mod
        return mod.kern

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
                    raise TypeError(f"[TS2211] kernel {self.name} on cuda: input {b.name} must be a CUDA "
                                    f"tensor")
                if str(t.dtype).replace("torch.", "") != b.dtype:
                    raise TypeError(f"[TS2211] kernel {self.name}: input {b.name} is {t.dtype}, the kernel "
                                    f"was built for {b.dtype}")
                if dev is not None and t.device != dev:
                    raise TypeError(f"[TS2211] kernel {self.name}: inputs are on different devices")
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
                        raise ValueError(f"[TS2212] kernel {self.name}: launch config {{'LIB': 1}} needs a contraction "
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
            except tb.ConfigResourceError as e:
                if getattr(e, "shared", None) and L.config_source in ("default", "pinned", "forced"):
                    # the default config needs more shared memory than this GPU has (a T4's 64 KiB):
                    # a smaller config with the same bits, else TS700 with the device limit. A forced
                    # config only drops pipeline stages (its tile, key block and warps stay as asked:
                    # sm_120's 101376 B against 110592 B for a float32 split decode, BN 64, 2 stages)
                    kernels = self._fit_shared(got, L, env, strides + sym_vals, e)
                    relieve = relieve and bool(_spills(kernels))
                elif not relieve:
                    raise
                else:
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
        after the other. A binary is the same whoever compiles it, so results do not change.

        Args:
            args: the positional inputs, as a call would take them.
        """
        import torch
        if self.art.backend == "numba":
            return self._prefetch_cpu(args)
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
        if L.wide or L.rows_only:   # tensors past 2**31 elements, or a column sum on a unit stride
            return None             # along it: the first call compiles that form itself
        dev = next((got[b.name].device for b in self.kernel.inputs), None) or \
            torch.device("cuda", torch.cuda.current_device())
        L.device = dev
        dts = [getattr(torch, dt) for *_, dt in L.out_specs]
        outs = [_out_empty(shape, dt, dev).zero_() for (_, _, shape, _), dt in zip(L.out_specs, dts)]
        res = outs[0] if len(outs) == 1 else {spec[0]: t for spec, t in zip(L.out_specs, outs)}
        if sig in self._fast or sig in self._prefetched:
            return res
        if self._lib_form is not None and self._prefetch_library(got, L):
            self._prefetched[sig] = []      # Lumen's launch: no Triton binary for the first call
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
                _compile_early(ident, fn, a, meta, dev)
                futs.append(_submit_prefetch(ident, fn, grid, meta, post, a, dev))
        self._prefetched[sig] = futs
        return res

    def _prefetch_cpu(self, args):
        """prefetch for a numba kernel: hand the compile of ``kern`` for the numba types a first
        call on inputs like these passes (_run_cpu's arrays) to a compile worker
        (kernel/cpu_procs.py), and the shared kernels it calls that this machine has not built
        yet. The worker writes numba's disk cache; the first call waits for the job (_prepare)
        and loads the kernel from there. Nothing is submitted for a signature numba's cache
        already holds (a warm run starts no worker)."""
        import torch
        from . import cpu_procs
        if not cpu_procs.enabled() or self.checks:
            return None
        got = self._gather(args, {})
        for b in self.kernel.inputs:
            t = got[b.name]
            if not isinstance(t, torch.Tensor) or t.device.type != "cpu":
                return None
        sig = self._signature(got)
        L = self._bind(got)
        outs = [torch.zeros(shape, dtype=getattr(torch, dt)) for (_, _, shape, dt) in L.out_specs]
        res = outs[0] if len(outs) == 1 else {spec[0]: t for spec, t in zip(L.out_specs, outs)}
        if sig in self._fast or sig in self._prefetched:
            return res
        try:
            import numba

            from . import cpu_shared
            tys = {}
            for b in self.kernel.inputs:
                v = got[b.name].detach()
                if v.dtype in (torch.float16, torch.bfloat16):
                    v = v.float()
                tys[self.in_map[b.name]] = numba.typeof(v.numpy())
            nsig = [tys[b.name] for b in sorted(self.ck.inputs, key=lambda b: b.name)]
            env = L.env
            for co, o in zip(self.ck.outputs, self.kernel.outputs):
                shape = tuple(a.size if isinstance(a.size, int) else env[a.size.name] for a in co.axes)
                dt = np.float64 if o.dtype == "float64" else np.float32
                nsig.append(numba.typeof(np.empty(shape if shape else (1,), dtype=dt)))
            nsig += [numba.typeof(env[s.name]) for s in sorted(self.ck.symbols(), key=lambda s: s.name)]
            nsig = tuple(nsig)
            kern = self.art.module.kern
            if nsig in kern.overloads or _numba_cached(kern, nsig):
                self._prefetched[sig] = []
                return res
            cpu_shared.submit_for(kern, nsig)
            f = cpu_procs.submit_kernel(str(self.art.path), self.art.module.__name__, nsig)
        except Exception:  # noqa: BLE001 (the first call compiles the kernel itself, as before)
            return res
        self._prefetched[sig] = [f] if f is not None else []
        return res

    def prefetch_guess(self, env_syms=None) -> bool:
        """For a numba kernel the dry run did not reach (it stops at a step it cannot run without
        values): hand ``kern``'s compile to a worker for the signature a first call most likely
        passes, every array C contiguous in its buffer's dtype (float16 and bfloat16 arrive as
        float32) and every size an int64. A call that passes another layout compiles its own, as
        without the guess; nothing changes but the wasted worker time. True when a job started.

        Args:
            env_syms: unused; every symbol (a size) is guessed as an int64, whatever the
                environment holds.

        Returns:
            True when a worker compile job started for the guessed signature, else False.
        """
        from . import cpu_procs
        if self.art.backend != "numba" or self.checks or not cpu_procs.enabled():
            return False
        try:
            import numba

            from . import cpu_shared

            def arr(dt, nd):
                dt = "float32" if dt in ("float16", "bfloat16") else dt
                return numba.types.Array(numba.from_dtype(np.dtype(dt)), max(1, nd), "C")

            nsig = [arr(b.dtype, len(b.shape)) for b in sorted(self.ck.inputs, key=lambda b: b.name)]
            for co, o in zip(self.ck.outputs, self.kernel.outputs):
                nsig.append(arr("float64" if o.dtype == "float64" else "float32", len(co.axes)))
            nsig += [numba.int64 for _ in self.ck.symbols()]
            nsig = tuple(nsig)
            kern = self.art.module.kern
            if nsig in kern.overloads or _numba_cached(kern, nsig):
                return False
            cpu_shared.submit_for(kern, nsig)
            return cpu_procs.submit_kernel(str(self.art.path), self.art.module.__name__, nsig) is not None
        except Exception:  # noqa: BLE001 (the first call compiles the kernel itself, as before)
            return False

    def _prefetch_library(self, got, L) -> bool:
        """A launch the route rule (library.covers) gives to Lumen: start building the schedules its
        first call times (library.prefetch_lumen), so the prebuilds of every GEMM of the program
        overlap, and return True (its first call compiles no Triton binary: _choose_config). The
        call decides the route again, the same rule on the same operands."""
        try:
            mats = self._slot_mats(got, L)
            if mats is None:
                return False
            from . import library
            names = sorted(b.name for b in self.ck.inputs)
            canon = dict(zip(names, [got[n] for n in L.in_order]))
            if not library.covers(self._lib_form, canon, mats):
                return False
        except Exception:  # noqa: BLE001 (a dry run never fails the call)
            return False
        try:
            library.prefetch_lumen(self._lib_form, canon, mats)
        except Exception:  # noqa: BLE001
            pass
        return True

    def _planned_configs(self, L: "_Launch", sig) -> list:
        """The launch configs (None for the default) the first call at this signature compiles:
        _choose_triton_config's decision when it needs no timing, else its search's candidates.
        Read only: no statistics, warnings or writes."""
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        if self.force_config is not None:
            return [dict(self.force_config)]
        ordered = tb.bits_follow_config(p, env)     # in every mode (_choose_triton_config)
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
        # a folded contraction's tile is kept only where it gives FOLDED_TILE's bits, a fact about
        # this GPU, its driver and this Truestar: its choices are keyed by all three
        folded = ordered and p.kind == "contraction" and bool(getattr(p, "fold", False))
        fdev = f"{dev_name}|driver {tb.driver_version()}|truestar {_truestar_version()}" if folded else dev_name
        key = tune.tune_key(self.tune_base_key, env, dtypes, fdev, ignore=batch, coarse=coarse)

        def gate(cfg, src):
            # a folded choice read from the disk cache is checked bitwise against the default on
            # this process's first use (_folded_gate); a choice this process tuned was checked then
            if not folded and not (ordered and tb.moves_kblock(p, env, cfg)):
                return cfg, src
            return self._folded_gate(got, L, int_prefix, key, cfg, src, dry)

        def check(c):
            why = tb.check_config(p, env, c)
            if why is None and ordered and not tb.same_order(p, env, tb.default_config(p, env), c):
                why = "changes the summation order (only order free parameters are tuned, in every mode)"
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
                raise TypeError(f"[TS2211] kernel {self.name} on metal: input {b.name} must be an MPS tensor")
            if str(t.dtype).replace("torch.", "") != b.dtype:
                raise TypeError(f"[TS2211] kernel {self.name}: input {b.name} is {t.dtype}, the kernel "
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
            fn, grid, extra, meta = tb.prepare(self._art_for(L).module, self.ck, self.art.plan, env, config=cfg)
            L.config = tb.default_config(self.art.plan, env) if cfg is None else cfg
            if "amd_arch" in self.opts:
                from . import rocm
                meta = dict(meta, **rocm.launch_options(rocm.current_target(L.device), self.art.plan.kind))
        L.fn, L.grid, L.meta = fn, grid, meta
        L.int_args = list(ints) + extra
        L.has_ws = self.art.plan.kind in ("contraction", "attention")
        L.ws_numel = 0
        L.post = tb.split_k_epilogue(self._art_for(L).module, self.art.plan, env, L.config, meta)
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

    def planned_workspace_elems(self, got, unknown_offset=()) -> Optional[int]:
        """float32 elements of the workspace (split K partials, split KV chunks) a launch on inputs
        shaped like ``got`` (meta tensors are fine) allocates and frees inside its call, for the
        memory planner (compiler/memory.py), without launching anything. The launch of that shape
        if it exists, else the config the first launch would choose. Where that choice needs a
        tuning search first, a WorkspaceBound: the largest workspace of the configs the search may
        pick (2026-12-01: the plan of a never launched program left a tuning
        contraction's split K partials out, 2 to 4.7 MB short). 0 for a kernel that is not a Triton
        contraction or attention.

        Args:
            got: input name -> tensor (meta tensors are fine).
            unknown_offset: names of inputs whose storage offset the plan cannot know, default ().
        """
        import torch
        from . import triton_backend as tb
        p = self.art.plan
        if self.art.backend != "triton" or p.kind not in ("contraction", "attention"):
            return 0
        L = self._bind(got)
        for F in self._fast.values():
            if F.shape_sig == L.shape_sig:
                if F.lib is None:
                    return F.ws_numel
                # the duel gave this signature to the library: what its call allocates (the
                # reservation, F.reserve, is only the bound held before the side is known)
                from . import library
                if not library.torch_precision_is(bool(getattr(p, "tf32", False))):
                    return F.reserve
                canon = dict(zip(F.lib_names, [got[n] for n in F.in_order]))
                loose = {c for c, n in zip(F.lib_names, F.in_order) if n in set(unknown_offset)}
                return library.call_elems(F.lib, canon, F.reserve, loose)
        if self.force_config is not None:
            if self.force_config.get("LIB"):
                return 0
            return tb.launch_workspace_elems(p, L.env, dict(self.force_config))
        L.device = torch.device("cuda", torch.cuda.current_device())
        sig = self._signature(got)
        form = self._lib_form
        mats = self._slot_mats(got, L)
        pending = False
        try:
            with torch.cuda.device(L.device):
                cfg, _ = self._choose_triton_config(got, L, [], sig, dry=True)
                cfg = tb.default_config(p, L.env) if cfg is None else cfg
            ws = tb.launch_workspace_elems(p, L.env, cfg)
        except _NeedsLaunch:
            pending = True
            ws = self._candidates_workspace(L)
        bound = WorkspaceBound if pending else int
        if mats is not None:            # the route rule (library.covers) gives the side before any
            from . import library       # launch: the library side plans its call (and holds the
            names = sorted(b.name for b in self.ck.inputs)   # reservation for a refused call's
            canon = dict(zip(names, [got[n] for n in L.in_order]))       # Triton fallback, _alt)
            if self._route_choice(got, L, form, canon, mats)[0].get("LIB"):
                ws = max(ws, tb.launch_workspace_elems(p, L.env, tb.default_config(p, L.env)))
                reserve = library.reserve_elems(*mats, bool(getattr(p, "tf32", False)), ws)
                loose = {c for c, n in zip(names, L.in_order) if n in set(unknown_offset)}
                return library.call_elems(form, canon, reserve, loose)
        return bound(ws)

    def _candidates_workspace(self, L) -> int:
        """The largest float32 workspace among the configs a tuning search of this launch may pick:
        the candidates it times (tb.order_candidates where the bits follow the config, else
        tb.candidates) and the default it falls back to, whether or not a candidate later fails its
        resource check. Shapes only: nothing is compiled or launched."""
        from . import triton_backend as tb
        p, env = self.art.plan, L.env
        ordered = tb.bits_follow_config(p, env)     # in every mode (_choose_triton_config)
        cands = list(tb.order_candidates(p, env) if ordered else tb.candidates(p, env))
        cands.append(tb.default_config(p, env))
        return max(tb.launch_workspace_elems(p, env, c) for c in cands)

    def _slot_mats(self, got, L):
        """The (A, B) views of the library slot when the route rule applies to this launch (a
        library form, the slot allowed, nothing forced, PyTorch's precision the kernel's), else
        None. Shapes and strides only: meta tensors are fine. The tune mode plays no part: the
        side is a rule, so TRUESTAR_TUNE=off gives the same bits as a tuned run."""
        form = self._lib_form
        if form is None or not self.library or self.force_config is not None:
            return None
        from . import library
        if not library.torch_precision_is(bool(getattr(self.art.plan, "tf32", False))):
            return None
        names = sorted(b.name for b in self.ck.inputs)
        canon = dict(zip(names, [got[n] for n in L.in_order]))
        return library.views(form, canon)

    def _route_choice(self, got, L, form, canon, mats) -> tuple:
        """The library slot's side for this launch by the route rule (library.covers): ({"LIB": 1}
        where Lumen takes the operands, else {"LIB": 0}, record). Nothing is timed and nothing is
        read from or written to the tune cache, so a cleared, warm or older cache gives the same
        side (R21-H4: the two sides give different bits; until 2026-12-03 a timed duel chose)."""
        from . import library
        lib = library.covers(form, canon, mats)
        return {"LIB": int(lib)}, {"chosen": "library" if lib else "triton", "rule": "library.covers",
                                   "tune_seconds": 0.0}

    def _choose_config(self, got, L: "_Launch", int_prefix: list, sig) -> tuple:
        """(launch config or None for the default, source): the Triton config, then, for a
        contraction the library slot can compute, the slot (library.py: Lumen's float32 GEMM) where
        the route rule says it takes the operands. The rule, not a timing, picks the side: the two
        sides give different bits (R21-H4)."""
        form = self._lib_form
        mats = self._slot_mats(got, L)
        if mats is None:
            return self._choose_triton_config(got, L, int_prefix, sig)
        from . import library
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        names = sorted(b.name for b in self.ck.inputs)
        canon = dict(zip(names, [got[n] for n in L.in_order]))
        choice, rec = self._route_choice(got, L, form, canon, mats)
        rec.update(kernel=self.name, kernel_key=self.key, plan="contraction library", sizes=dict(env),
                   device=torch.cuda.get_device_name(L.device))
        tune.stats.log.append(rec)
        if not choice.get("LIB"):
            return self._choose_triton_config(got, L, int_prefix, sig)
        # Lumen's side: no Triton config is chosen (2026-12-05: a tuning search compiled and timed
        # candidates no launch ran). The Triton side of a call Lumen refuses after all (a LumenError
        # the shapes do not show) is the fallback launch _alt, always the default config: the step
        # reserves its workspace beside Lumen's split partials
        L.reserve = library.reserve_elems(*mats, bool(getattr(p, "tf32", False)),
                                          tb.launch_workspace_elems(p, env, tb.default_config(p, env)))
        L.reserved = True
        return {"LIB": 1}, "library (Lumen only)"

    def _choose_triton_config(self, got, L: "_Launch", int_prefix: list, sig, dry: bool = False) -> tuple:
        """(launch config or None for the default, source) for a new input signature. ``dry``: the
        memory planner's question before any launch; raises _NeedsLaunch where the answer needs a
        timing search (nothing is timed, compiled or stored)."""
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        if self.force_config is not None:
            return dict(self.force_config), "forced"
        # the bits follow the config: in EVERY mode only the parameters that keep the summation order
        # are tuned (tb.ORDER_FREE, each pick checked bitwise against the default), so a timing never
        # chooses bits: the order setting parameters are the default's, a fixed rule. Before
        # 2026-12-03 (R21-H4) the default mode timed every candidate of an attention, a convolution or
        # a row reduction, and a program's bits followed its tune cache.
        ordered = tb.bits_follow_config(p, env)
        # a contraction keeps its K walk and may move its tile: its default is a plain default and
        # the reuse rule (which keeps the K walk as well) still serves it; folded rows tune nothing
        tiled = ordered and p.kind == "contraction" and not getattr(p, "fold", False)
        # the source label: "pinned" in deterministic mode (no relief ladder, _build), "default" in
        # the default mode as before (the ladder is a rule from the compiled spills, not a timing)
        det = bool(self.opts.get("deterministic") or _row_invariant(p))
        fixed = "pinned" if det and ordered and not tiled else "default"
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
        # a folded contraction's tile is kept only where it gives FOLDED_TILE's bits, a fact about
        # this GPU, its driver and this Truestar: its choices are keyed by all three
        folded = ordered and p.kind == "contraction" and bool(getattr(p, "fold", False))
        fdev = f"{dev_name}|driver {tb.driver_version()}|truestar {_truestar_version()}" if folded else dev_name
        key = tune.tune_key(self.tune_base_key, env, dtypes, fdev, ignore=batch, coarse=coarse)

        def gate(cfg, src):
            # a folded choice read from the disk cache is checked bitwise against the default on
            # this process's first use (_folded_gate); a choice this process tuned was checked then
            if not folded and not (ordered and tb.moves_kblock(p, env, cfg)):
                return cfg, src
            return self._folded_gate(got, L, int_prefix, key, cfg, src, dry)

        def check(c):
            why = tb.check_config(p, env, c)
            if why is None and ordered and not tb.same_order(p, env, tb.default_config(p, env), c):
                why = "changes the summation order (only order free parameters are tuned, in every mode)"
            return why
        # A product with the optimizer update in its epilogue never takes the config its product
        # alone was tuned to: its epilogue loads and stores the param and every slot (AdamW: 26
        # bytes per output against the product's 2 to 4), so the product's best tile is not its
        # own (mlp AdamW, 4096 x 4096 x 512 bfloat16 on an L40S, 2026-12-05: the product's 64 x 128
        # tile 922 us, its own search's 64 x 64 685 us). The bits do not move: a tuned config keeps
        # the default's K walk (check above), and the default is the product's (one plan).
        wgrad = bool(getattr(self.kernel, "wgrad_update", False))
        cfg = self._tuned.get(key)
        if cfg is not None and check(cfg) is None:
            return cfg, "order tuned" if ordered else "cache"
        cfg = tune.load(key, check)
        if cfg is not None:
            cfg, src = gate(cfg, "cache")
            if src != FOLDED_NO_ROOM:     # the default run for want of room is no choice: never kept
                self._tuned[key] = cfg
            return cfg, src
        # a config tuned for another kernel with the same operands and sizes (only the epilogue
        # differs): the operand loads and the tile loop are what the timing measured
        shape_key = None if wgrad else self.tune_shape_key(env, dtypes, fdev, batch, coarse)
        if shape_key is not None:
            cfg = tune.load(shape_key, check)
            if cfg is not None:
                cfg, src = gate(cfg, "shape cache")
                if src != FOLDED_NO_ROOM:
                    self._tuned[key] = cfg
                return cfg, src
        if not worth:
            return (None, fixed) if ordered and not tiled else self._reuse(p, env, L.device)
        if dry:
            raise _NeedsLaunch("a tuning search")
        ins = [got[n] for n in L.in_order]
        outs = [_out_empty(shape, dt, L.device)
                for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
        if self.checks:   # a scratch flag buffer: tuning launches never report
            outs.append(torch.zeros(checks_mod.WORDS, dtype=torch.int32, device=L.device))

        def make_launch(c):
            fn, grid, extra, meta = tb.prepare(self._art_for(L).module, self.ck, p, env, config=c)
            ints = int_prefix + extra
            post = tb.split_k_epilogue(self._art_for(L).module, p, env, c, meta)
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
                try:
                    why = tb.check_resources(ks, c)
                except Exception as e:   # noqa: BLE001 (Triton's OutOfResources: never raw, as _check_resources)
                    raise _resource_error(e, self.name, c, L.device) from None
                if why is not None:     # the search records the reason and skips the config
                    raise tb.ConfigResourceError(f"[TS700] {why}")
            return run, build

        with torch.cuda.device(L.device):
            try:
                best, rec = tune.search(make_launch, tb.order_candidates(p, env) if ordered else tb.candidates(p, env))
            except tb.ConfigResourceError as e:
                if not getattr(e, "shared", None):
                    raise
                # the default (the search's first candidate) is over this GPU's shared memory (a T4's
                # 64 KiB): no search; the default path fits it with the same bits or raises TS700
                # (_fit_shared). Before, Triton's OutOfResources escaped from here (Kaggle T4 suite)
                return None, "default"
            if ordered and best != tb.default_config(p, env):
                # the order argument checked on these inputs: the choice must give the default's bits
                if folded or tb.moves_kblock(p, env, best):
                    # on fixed seeded operands, never the call's: a zero first call (a zero
                    # initialized weight) gives every tile the same zeros
                    same = self._same_output(got, L, int_prefix, tb.default_config(p, env), best)
                else:
                    outs_ref = []
                    for c in (tb.default_config(p, env), best):
                        make_launch(c)[0]()
                        outs_ref.append([o.clone() for o in outs[:len(L.out_specs)]])
                    same = all(bits_equal(a, b) for a, b in zip(*outs_ref))
                if not same:
                    rec["order_check"] = "failed: kept the default"
                    gated = folded or tb.moves_kblock(p, env, best)
                    refused, best = best, tb.default_config(p, env)
                    alt = None
                    if gated:
                        # the timed tiles that beat the default, its K walk first, each under the same
                        # bitwise check on the seeded operands (a refused BK 64 pick no longer drops
                        # the launch to the 16 x 64 default when a tile on the default's own K walk
                        # was faster: S1 GPT-124M and ViT-B/16 weight gradients on an L40S, 2026-12-10)
                        alt = self._folded_next(got, L, int_prefix, rec, refused, p, env)
                    if alt is not None:
                        best = alt
                        rec["order_check"] = ("failed for the fastest tile; the next fastest that is "
                                              "bitwise equal to the default kept")
                    elif gated:
                        _folded_refused(self.name, refused, "tuning")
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

    def _folded_next(self, got, L, int_prefix, rec: dict, refused: dict, p, env) -> Optional[dict]:
        """After the search's fastest tile failed the bitwise check (_same_output): the next
        timed tiles that were faster than the default, those on the default's K walk first (each
        group fastest first), at most FOLDED_NEXT_TRIES of them, each checked the same way; the
        first that gives the default's bits, or None (the default stays). Every pick is checked: a
        tile on the default's K walk is not taken on trust."""
        from . import triton_backend as tb
        d = tb.default_config(p, env)

        def moves(c):
            try:
                return bool(tb.moves_kblock(p, env, c))
            except Exception:  # noqa: BLE001 (an unknown tile is tried last)
                return True
        # the tiles on the default's K walk first (only those can give its bits as a rule: on
        # the S1 GPT-124M step the three fastest after the refused pick all moved the K block)
        timed = sorted(((c, ms) for c, ms in rec.get("timed", ()) if c != refused and c != d),
                       key=lambda x: (moves(x[0]), x[1]))
        tries = 0
        for c, ms in timed:
            if ms >= rec.get("default_ms", float("inf")):
                continue
            if tries >= FOLDED_NEXT_TRIES:
                break
            tries += 1
            ok = self._same_output(got, L, int_prefix, d, c)
            rec.setdefault("next_checked", []).append([c, ms, ok])
            if ok:
                rec["kept_ms"] = ms
                return c
        return None

    def _folded_gate(self, got, L, int_prefix, key, cfg, src, dry) -> tuple:
        """(config, source) for a folded contraction's cached choice: the choice when it equals the
        default or when its output equals the default's bit for bit (check_operands), checked
        once per process and choice on seeded operands (FOLDED_CHECKED); else the default, with TS1790."""
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        d = tb.default_config(p, env)
        if cfg == d:
            return cfg, src
        mark = (key, repr(sorted(cfg.items())))
        ok = FOLDED_CHECKED.get(mark)
        if ok is None:
            if dry:
                raise _NeedsLaunch("the bitwise check of a cached folded tile")
            need = self._same_output_bytes(got, L, d, cfg)
            piece = None
            if L.device.type == "cuda" and not verify.fits_gpu(need, L.device):
                piece = self._fold_piece(got, L, d, cfg)
            if L.device.type == "cuda" and piece is None and not verify.fits_gpu(need, L.device):
                # the check's seeded operands, outputs and workspaces do not fit beside the program
                # (verify.set_gpu_room): the default tile runs, whose bits the cached choice could
                # only match, and nothing is recorded, so a call with room checks the choice
                # (2026-12-01: an encoder layer's first call capped at 1.2x eager's steady peak ran
                # out of GPU memory in this check, tests/test_memory_rows.py). The check is asked
                # again at the end of this call (settle_folded), under the same rule, when the
                # program's peak is known: before, the default stayed for the whole process, so a
                # warm tune cache ran a training step's SwiGLU products on the 16 x 64 default tile
                # (llama1b block B4 on an L40S, 2026-12-10: 2.7 ms each against 0.85 tuned, the step
                # 3.8 ms slower than with a cold cache, whose search runs without this rule)
                tune.stats.log.append({"kernel": self.name, "plan": "contraction folded", "config": dict(cfg),
                                       "order_check": "not run: no GPU room, kept the default", "source": src})
                _later_add(self, L, key, cfg, src, int_prefix, got)
                return d, FOLDED_NO_ROOM
            ok = FOLDED_CHECKED[mark] = self._same_output(got, L, int_prefix, d, cfg, piece)
            tune.stats.log.append({"kernel": self.name, "plan": "contraction folded", "config": dict(cfg),
                                   "order_check": "bitwise equal to the default" if ok
                                   else "failed: kept the default", "source": src})
        if ok:
            return cfg, src
        _folded_refused(self.name, cfg, src)
        return d, "pinned (folded check failed)"

    def _admit_later(self, L, key, cfg: dict, src: str, int_prefix: list, got: dict, small: dict) -> bool:
        """The bitwise check _folded_gate had no GPU room for at the launch, now (settle_folded):
        when it fits beside the program by the rule installed now (verify.fits_gpu) and passes, the
        launch moves to the cached tile, whose output equals FOLDED_TILE's bit for bit on the seeded
        operands, as a check at the launch would have admitted it. ``got``: the launch's operands as
        meta tensors (shapes, strides and dtypes; the check draws its own values, check_operands);
        ``small``: one element operands of the same dtypes on the device, to compile the launch.
        A tile that needs a workspace or a second pass the default's launch did not plan for
        is not taken (the program's memory plan holds the default's). Returns True when the
        launch moved."""
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        d = tb.default_config(p, env)
        if L.config != d or L.config_source != FOLDED_NO_ROOM or L.lib is not None or L.alt is not None:
            return False
        mark = (key, repr(sorted(cfg.items())))
        ok = FOLDED_CHECKED.get(mark)
        if ok is None:
            need = self._same_output_bytes(got, L, d, cfg)
            piece = None
            if not verify.fits_gpu(need, L.device):
                piece = self._fold_piece(got, L, d, cfg)
                if piece is None:
                    return False     # still no room: the default stays, nothing recorded
            ok = FOLDED_CHECKED[mark] = self._same_output(got, L, int_prefix, d, cfg, piece)
            tune.stats.log.append({"kernel": self.name, "plan": "contraction folded", "config": dict(cfg),
                                   "order_check": ("bitwise equal to the default" if ok
                                                   else "failed: kept the default") + " (after the call)",
                                   "source": src})
        if not ok:
            _folded_refused(self.name, cfg, src)
            L.config_source = "pinned (folded check failed)"
            return False
        ws = L.ws_numel
        L.go, L.into, L.lean = None, None, [None, None]      # bound launches of the old config
        with torch.cuda.device(L.device):
            try:
                self._set_launch(small, L, env, cfg, int_prefix)
                fits = L.post is None and L.ws_numel <= ws
            except tb.ConfigResourceError:
                fits = False
            if not fits:
                self._set_launch(small, L, env, d, int_prefix)
                L.config_source = FOLDED_NO_ROOM
                return False
        L.config_source = f"{src}, checked after the call"
        self._tuned[key] = cfg
        return True

    def _fold_axes(self, L):
        """{symbol name: ([axis of each input in in_order, or None], [axis of each output])} for the
        symbols that size exactly one axis of every output and at most one of every input: a
        launch on a slice of such an axis computes the same elements, the same way, as the whole
        launch does on those rows (every config fixes the tile and the K walk; the size is a
        runtime argument)."""
        by_name = {b.name: b for b in self.ck.inputs}
        canon = {u: c for u, c in self.in_map.items()}
        found = {}
        for sym in sorted(self.ck.symbols(), key=lambda x: x.name):
            ins_ax, ok = [], True
            for n in L.in_order:
                axes = [i for i, d in enumerate(by_name[canon[n]].shape)
                        if isinstance(d, ir.Sym) and d.name == sym.name]
                if len(axes) > 1:
                    ok = False
                ins_ax.append(axes[0] if axes else None)
            outs_ax = []
            for co in self.ck.outputs:
                axes = [i for i, a in enumerate(co.axes) if isinstance(a.size, ir.Sym) and a.size.name == sym.name]
                if len(axes) != 1:
                    ok = False
                outs_ax.append(axes[0] if axes else None)
            if ok and not self.ck.derived:
                found[sym.name] = (ins_ax, outs_ax)
        return found

    def _fold_piece(self, got, L, a: dict, b: dict):
        """(symbol, rows per piece) for a bitwise config check made a slice of the folded batch at
        a time, when the whole check does not fit beside the program (verify.fits_gpu) and a
        slice does; else None. Every element is still compared: the pieces cover the whole axis,
        on the same seeded operands (sliced, never drawn again)."""
        import torch
        from . import triton_backend as tb
        p, env = self.art.plan, L.env
        axes = self._fold_axes(L)
        if not axes:
            return None
        name = max(axes, key=lambda n: env.get(n, 0))
        size = int(env.get(name, 0))
        ins = sum(int(got[n].numel()) * got[n].element_size() for n in L.in_order
                  if isinstance(got[n], torch.Tensor))
        outs = 0
        for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes):
            n = 1
            for d in shape:
                n *= int(d)
            outs += n * torch.empty((), dtype=dt).element_size()
        rows = size // 2
        while rows >= 1:
            sub = dict(env, **{name: rows})
            ws = max(4 * int(tb.launch_workspace_elems(p, sub, c)) for c in (a, b))
            if verify.fits_gpu(ins + 2 * (outs * rows // max(size, 1)) + ws, L.device):
                return name, rows
            rows //= 2
        return None

    def _same_output(self, got, L, int_prefix, a: dict, b: dict, piece=None) -> bool:
        """True when launch configs a and b give the same output bits on check operands: the
        call's shapes, strides and dtypes filled from a fixed seed (check_operands), never the
        call's values, so a check cannot pass because the call's data hides the difference.
        ``piece`` (symbol, rows): the check runs a slice of that axis at a time (_fold_piece)."""
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        ins = check_operands([got[n] for n in L.in_order], L.device)
        if piece is not None:
            name, rows = piece
            in_ax, out_ax = self._fold_axes(L)[name]
            size = int(env[name])
            syms = [x.name for x in sorted(self.ck.symbols(), key=lambda x: x.name)]
            for lo in range(0, size, rows):
                n = min(rows, size - lo)
                sub_env = dict(env, **{name: n})
                sub_ins = [t.narrow(ax, lo, n) if ax is not None else t for t, ax in zip(ins, in_ax)]
                shapes = [tuple(n if i == ax else d for i, d in enumerate(shape))
                          for (_, _, shape, _), ax in zip(L.out_specs, out_ax)]
                strides = []
                for t in sub_ins:
                    if isinstance(t, torch.Tensor):
                        strides += list(t.stride())
                for shp in shapes:
                    strides += _contiguous_strides(shp)
                ints = strides + [sub_env[x] for x in syms]
                if not self._same_on(sub_ins, shapes, L, p, sub_env, ints, a, b):
                    return False
            return True
        res = []
        with torch.cuda.device(L.device):
            for c in (a, b):
                outs = [_out_empty(shape, dt, L.device)
                        for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
                if self.checks:
                    outs.append(torch.zeros(checks_mod.WORDS, dtype=torch.int32, device=L.device))
                fn, grid, extra, meta = tb.prepare(self._art_for(L).module, self.ck, p, env, config=c)
                post = tb.split_k_epilogue(self._art_for(L).module, p, env, c, meta)
                tail = [torch.empty(tb.launch_workspace_elems(p, env, c), dtype=torch.float32,
                                    device=L.device) if post is not None or meta.get("FUSE") else outs[0]]
                ints = int_prefix + extra
                fn[grid](*ins, *outs, *ints, *tail, **meta)
                if post is not None:
                    post[0][post[1]](*ins, *outs, *ints, *tail, **post[2])
                res.append(outs[:len(L.out_specs)])     # fresh for each config: kept, not cloned
                del outs, tail
        return all(bits_equal(x, y) for x, y in zip(*res))

    def _same_on(self, ins, shapes, L, p, env, int_prefix, a: dict, b: dict) -> bool:
        """_same_output's comparison on given operands, output shapes, sizes and integer arguments."""
        from . import triton_backend as tb
        import torch
        res = []
        with torch.cuda.device(L.device):
            for c in (a, b):
                outs = [_out_empty(shape, dt, L.device) for shape, dt in zip(shapes, L.torch_dtypes)]
                if self.checks:
                    outs.append(torch.zeros(checks_mod.WORDS, dtype=torch.int32, device=L.device))
                fn, grid, extra, meta = tb.prepare(self._art_for(L).module, self.ck, p, env, config=c)
                post = tb.split_k_epilogue(self._art_for(L).module, p, env, c, meta)
                tail = [torch.empty(tb.launch_workspace_elems(p, env, c), dtype=torch.float32,
                                    device=L.device) if post is not None or meta.get("FUSE") else outs[0]]
                ints = int_prefix + extra
                fn[grid](*ins, *outs, *ints, *tail, **meta)
                if post is not None:
                    post[0][post[1]](*ins, *outs, *ints, *tail, **post[2])
                res.append(outs[:len(shapes)])
                del outs, tail
        return all(bits_equal(x, y) for x, y in zip(*res))

    def _same_output_bytes(self, got, L, a: dict, b: dict) -> int:
        """GPU bytes _same_output holds at its peak: the seeded operands, both configs' outputs and
        the larger split workspace."""
        from . import triton_backend as tb
        import torch
        p, env = self.art.plan, L.env
        ins = sum(int(got[n].numel()) * got[n].element_size() for n in L.in_order
                  if isinstance(got[n], torch.Tensor))
        outs = 0
        for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes):
            n = 1
            for d in shape:
                n *= int(d)
            outs += n * torch.empty((), dtype=dt).element_size()
        ws = max(4 * int(tb.launch_workspace_elems(p, env, c)) for c in (a, b))
        return ins + 2 * outs + ws

    def tune_shape_key(self, env, dtypes, dev_name, batch, coarse) -> Optional[str]:
        """Tuning cache key of a contraction's (or convolution's) operands and sizes, without its
        epilogue, or None for other loop shapes (their best config depends on the whole expression).

        Args:
            env: canonical symbol name -> size, an int.
            dtypes: the input dtypes, in the kernel's input order.
            dev_name: the device name the key is for, a str.
            batch: symbol names left out of the size bucket (batch like symbols).
            coarse: symbol names bucketed to a power of four instead of two.
        """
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
        it here.

        Args:
            args: the positional input tensors.
            _chk: the int32 check flag buffer, or None.
            _env: the call environment read by the caller, or None.

        Returns:
            the output tensor for one output, else a dict output name -> tensor.
        """
        T = _TORCH_TENSOR[0] if _TORCH_TENSOR else _torch_tensor()
        if self.art.backend == "numba" and _LEAN[0] and _CPU_LEAN[0] and _chk is None and T is not None \
                and len(args) == len(self._in_names):
            return self._run_cpu_lean(args, T, _env)
        names = self.__dict__.get("_in_names_cached") or self._in_names     # (the property, without its call)
        if not _LEAN[0] or self.art.backend != "triton" or T is None or len(args) != len(names):
            return self(*args, _chk=_chk)
        try:     # a torch.Size hashes and compares as the tuple of its sizes (_signature's key)
            sig = tuple([(v.shape, v.stride(), v.dtype, v.device) for v in args])
        except AttributeError:
            return self(*args, _chk=_chk)
        L = self._fast.get(sig)
        if L is None or not L.verified or (_chk is None and (_m[1] if (_m := self.__dict__.get("_checks_memo")) is not None else self.checks)) or                 getattr(_tls, "collect", None) is not None or                 ((verify.verify_mode() == "all" or _later_checks()) if _env is None else (_env[0] == "all" or _env[2])) or                 any([type(v) is not T for v in args]):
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
        outs = [_out_empty(shape, dt, L.device)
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
            raise TypeError(f"[TS2211] kernel {self.name} was compiled with checks ({checks_mod.text(self.checks)}); "
                            f"pass the flag buffer as _chk")
        # without a flag buffer the run methods are called as before (tests wrap them)
        col = getattr(_tls, "collect", None)
        sink = _binsink.SINK
        prev = sink[0]
        if col is not None:     # the binaries this launch runs, for the check receipt (_binsink)
            sink[0] = col.binaries
        try:
            if self.art.backend == "triton":
                outs = self._run_triton(got, L) if _chk is None else self._run_triton(got, L, chk=_chk)
            elif self.art.backend == "metal":
                outs = self._run_metal(got, L)
            else:
                outs = self._run_cpu(got, L) if _chk is None else self._run_cpu(got, L, _chk)
        finally:
            sink[0] = prev
        mode = verify.verify_mode()
        if col is not None:
            vkey = _vkey(self.key, L, sig, got, self.art.backend)
            col.seen.add(_vkey_text(vkey))
            if col.defer and mode == "first" and not L.verified:
                if vkey not in _verified:
                    col.pending.append((vkey, L))   # accepted from the program record, or checked
                else:
                    L.verified = True
                mode = "off"
        judged = False
        if mode == "all" or (mode == "first" and not L.verified):
            # a different launch config is a different binary, so it is verified on its own
            vkey = _vkey(self.key, L, sig, got, self.art.backend)
            if mode != "all" and vkey in _verified and verify_group.get() is not None:
                group_skips[0] += 1
            if mode == "all" or vkey not in _verified:
                t = time.perf_counter()
                self._chk_cfg = None if L.lib is not None else L.config
                self.check(got, outs, L.env_user)
                self.verify_seconds += time.perf_counter() - t
                _verified.add(vkey)
                _checked_errors[vkey] = getattr(self, "checked_error", None)
                judged = True
            elif getattr(self, "checked_error", None) is None:
                self.checked_error = _checked_errors.get(vkey)
            L.verified = True
        elif mode == "first":
            self._sample_later(got, outs, L)
        if not judged and checksums.enabled():
            self._checksum_call(got, outs, True)
        if len(outs) == 1:
            return next(iter(outs.values()))
        return outs

    def _checksum_call(self, got: Dict, outs: Dict, inputs_intact: bool) -> None:
        """TRUESTAR_CHECKSUMS (opt in, kernel/checksums.py): the GEMM checksums and the softmax and
        layer norm tripwires of a call its float64 check did not judge. They read the inputs and
        outputs only. ``inputs_intact``: False when the launch wrote over one of its inputs (then
        only the checks that read the output alone run). A breach raises its coded error."""
        t = time.perf_counter()
        try:
            checksums.check_call(self.kernel, got, outs, tf32=bool(self.opts.get("allow_tf32")),
                                 inputs_intact=inputs_intact)
        finally:
            self.__dict__["checksum_seconds"] = self.__dict__.get("checksum_seconds", 0.0) + time.perf_counter() - t

    def _sample_later(self, got: Dict, outs: Dict, L) -> None:
        """TRUESTAR_VERIFY_SAMPLE (opt in, kernel/projcheck.py): a later call of a verified GEMM shaped
        kernel is picked with that probability (a generator seeded by TRUESTAR_VERIFY_SAMPLE_SEED and the
        kernel's key) and gets the float projection check. A consistent projection lets the call go on;
        an inconsistent one runs the full float64 check on this call, which refuses a wrong result
        (KernelMismatchError) or passes it. The projection never refuses on its own."""
        rate = projcheck.sample_rate()
        if rate <= 0.0 or projcheck.gemm_form(self.kernel) is None:
            return
        rng = self.__dict__.get("_sample_rng")
        if rng is None:
            import zlib
            rng = self._sample_rng = np.random.default_rng(
                [projcheck.sample_seed() & 0xFFFFFFFF, zlib.crc32(repr(getattr(self, "key", self.name)).encode())])
        if rng.random() >= rate:
            return
        st = self.__dict__.setdefault("projcheck", projcheck.Stats())
        t = time.perf_counter()
        fr = projcheck.later_call(self.kernel, got, outs, rng, tf32=bool(self.opts.get("allow_tf32")))
        dt = time.perf_counter() - t
        st.samples += 1
        st.sample_seconds += dt
        if fr.consistent:
            st.consistent += 1
            projcheck.record_total(lambda tt: tt.add(projcheck.Stats(samples=1, consistent=1, sample_seconds=dt)))
            return
        st.escalations += 1
        projcheck.record_total(lambda tt: tt.add(projcheck.Stats(samples=1, escalations=1, sample_seconds=dt)))
        t = time.perf_counter()
        self._chk_cfg = None if L.lib is not None else L.config
        try:
            self._check_full(got, outs, L.env_user)
        finally:
            self.verify_seconds += time.perf_counter() - t

    def run_into_args(self, js, args, _chk=None, _env=None):
        """``call_into`` for the compiled program's in place steps, with the targets named by
        position: ``js`` is an input position (one output kernel) or a tuple with one position or -1
        (a new buffer) per output; ``args`` the positional inputs. A signature already planned and
        verified, while no check runs on this call, launches through the bound in place launch of
        that signature and target choice (``_bind_into``: target shapes, dtypes and contiguity are
        fixed by the signature, so they are judged once); the per call rule that two targets never
        share a storage still runs. Anything else is ``call_into`` with the same targets, which
        plans, checks and raises as before. Same launch, same bits (tests/test_plain_step_host.py).

        Args:
            js: an input position, or a tuple with one input position or -1 per output.
            args: the positional input tensors.
            _chk: the int32 check flag buffer, or None.
            _env: the call environment read by the caller, or None.
        """
        T = _TORCH_TENSOR[0] if _TORCH_TENSOR else _torch_tensor()
        multi = js.__class__ is tuple
        names = self.__dict__.get("_in_names_cached") or self._in_names     # (the property, without its call)
        if not _LEAN[0] or self.art.backend != "triton" or T is None or len(args) != len(names):
            return self._into_slow(js, args, _chk, multi)
        try:
            sig = tuple([(v.shape, v.stride(), v.dtype, v.device) for v in args])
        except AttributeError:
            return self._into_slow(js, args, _chk, multi)
        L = self._fast.get(sig)
        if L is None or not L.verified or (_chk is None and (_m[1] if (_m := self.__dict__.get("_checks_memo")) is not None else self.checks)) or \
                getattr(_tls, "collect", None) is not None or \
                ((verify.verify_mode() == "all" or _later_checks()) if _env is None else (_env[0] == "all" or _env[2])) or \
                any([type(v) is not T for v in args]):
            return self._into_slow(js, args, _chk, multi)
        into = L.into
        if into is None:
            into = L.into = {}
        go = into.get(js)
        if go is None:
            go = into[js] = _bind_into(self, L, js, sig)
        if go is False:
            return self._into_slow(js, args, _chk, multi)
        return go(args, _chk)

    def run_targets_args(self, targets, args, _chk=None, _env=None):
        """``call_into`` with targets that are not inputs (a training step's new weight copy written over
        the old copy, compiler/runtime.py ``_into_targets``): ``targets`` is a tensor (one output) or a
        list with a tensor or None per output; ``args`` the positional inputs. A signature already
        planned and verified, while no check runs on this call, launches through a bound launch of that
        signature (``_bind_targets``), the launch ``call_into`` issues with the same targets, so the same
        bits; each target's shape, dtype, device and layout, and that no two share a storage, are
        checked on every call, since the signature does not fix them. Anything else is ``call_into``.

        Args:
            targets: a tensor, or a list with a tensor or None per output.
            args: the positional input tensors.
            _chk: the int32 check flag buffer, or None.
            _env: the call environment read by the caller, or None.
        """
        T = _TORCH_TENSOR[0] if _TORCH_TENSOR else _torch_tensor()
        names = self.__dict__.get("_in_names_cached") or self._in_names
        if not _LEAN[0] or self.art.backend != "triton" or T is None or len(args) != len(names):
            return self.call_into(targets, *args, _chk=_chk)
        try:
            sig = tuple([(v.shape, v.stride(), v.dtype, v.device) for v in args])
        except AttributeError:
            return self.call_into(targets, *args, _chk=_chk)
        L = self._fast.get(sig)
        if L is None or not L.verified or (_chk is None and (_m[1] if (_m := self.__dict__.get("_checks_memo")) is not None else self.checks)) or \
                getattr(_tls, "collect", None) is not None or \
                ((verify.verify_mode() == "all" or _later_checks()) if _env is None else (_env[0] == "all" or _env[2])) or \
                any([type(v) is not T for v in args]):
            return self.call_into(targets, *args, _chk=_chk)
        multi = targets.__class__ is list
        mask = tuple([t is not None for t in targets]) if multi else True
        into = L.into
        if into is None:
            into = L.into = {}
        go = into.get(("targets", mask))
        if go is None:
            go = into[("targets", mask)] = _bind_targets(self, L, mask)
        if go is False:
            return self.call_into(targets, *args, _chk=_chk)
        got = go(targets, args, _chk)
        if got is None:      # a target this signature's launch cannot take: call_into decides
            return self.call_into(targets, *args, _chk=_chk)
        return got

    def _into_slow(self, js, args, _chk, multi):
        """``run_into_args`` through ``call_into`` (targets as the compiled program passed them)."""
        if multi:
            targets = [args[j] if j >= 0 else None for j in js]
            targets = [t.reshape(1) if t is not None and t.dim() == 0 else t for t in targets]
            return self.call_into(targets, *args, _chk=_chk)
        return self.call_into(args[js], *args, _chk=_chk)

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
        outputs' own index, by any of the outputs. Two targets must not share a storage.

        Args:
            out: the target tensor, or for several outputs a list or tuple of tensors or None.
            *args: the input tensors, in the kernel's input order.
            _chk: the int32 check flag buffer, required when compiled with checks, else None.

        Returns:
            ``out`` for one output, else a dict output name -> tensor.
        """
        import torch
        got = self._gather(args, {})
        sig = self._signature(got)
        L = self._fast.get(sig)
        if L is None:
            L = self._prepare(got, sig)
        multi = isinstance(out, (list, tuple))
        targets = list(out) if multi else [out]
        if self.art.backend != "triton" or len(L.out_specs) != len(targets) or (not multi and len(L.out_specs) != 1):
            raise TypeError(f"[TS2211] kernel {self.name}: call_into needs a Triton kernel and one target per output "
                            f"({len(L.out_specs)} output(s), {len(targets)} target(s), backend {self.art.backend})")
        bases = set()
        for t, (oname, _, shape, _), dt in zip(targets, L.out_specs, L.torch_dtypes):
            if t is None:
                continue
            if tuple(t.shape) != tuple(shape) or t.dtype != dt or not t.is_contiguous() \
                    or t.device != L.device:
                raise TypeError(f"[TS2211] kernel {self.name}: call_into needs a contiguous {dt} tensor of shape "
                                f"{tuple(shape)} on {L.device}" + (f" for output {oname}" if multi else "")
                                + f", got {t.dtype} {tuple(t.shape)} on {t.device}")
            b = t.untyped_storage().data_ptr()
            if b in bases:
                raise TypeError(f"[TS2211] kernel {self.name}: call_into was given one storage for two outputs")
            bases.add(b)
        if multi:
            targets = [_out_empty(shape, dt, L.device) if t is None else t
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
            over = [n for n, v in got.items()
                    if isinstance(v, torch.Tensor) and v.untyped_storage().data_ptr() in bases]
            nbytes = sum(int(got[n].numel()) * got[n].element_size() for n in over)
            # on the GPU only when they fit beside the program (verify.set_gpu_room), else on the
            # host, the same values: an AdamW update's parameter and moments were cloned whole on the
            # GPU in a first call capped near eager's peak (2026-12-01, tests/test_memory_rows.py)
            host = bool(over) and L.device.type == "cuda" and not verify.fits_gpu(nbytes, L.device)
            if host:
                verify.commit_guard(nbytes)
            seen = dict(got)
            for n in over:
                seen[n] = got[n].detach().to("cpu", copy=True) if host else got[n].clone()
        if self.checks and _chk is None:
            raise TypeError(f"[TS2211] kernel {self.name} was compiled with checks; pass the flag buffer as _chk")
        sink = _binsink.SINK
        prev = sink[0]
        if col is not None:     # the binaries this launch runs, for the check receipt (_binsink)
            sink[0] = col.binaries
        try:
            outs = self._run_triton(got, L, targets) if _chk is None else self._run_triton(got, L, targets, _chk)
        finally:
            sink[0] = prev
        judged = False
        if mode == "all" or (mode == "first" and not L.verified):
            if check:
                t = time.perf_counter()
                self._chk_cfg = None if L.lib is not None else L.config
                self.check(seen, outs, L.env_user)
                self.verify_seconds += time.perf_counter() - t
                _verified.add(vkey)
                judged = True
            L.verified = True
        elif mode == "first" and col is None and not any(
                isinstance(v, torch.Tensor) and v.untyped_storage().data_ptr() in bases for v in got.values()):
            # a GEMM never writes over its own input (memory planner: elementwise kernels only), so the
            # inputs are the values the launch read
            self._sample_later(got, outs, L)
        if not judged and checksums.enabled():
            self._checksum_call(got, outs, not any(
                isinstance(v, torch.Tensor) and v.untyped_storage().data_ptr() in bases for v in got.values()))
        return outs if multi else out

    def tolerance(self, env: Dict[str, int]) -> float:
        """The error bound the outputs are checked against at these sizes (verify.tolerance), with
        the kernel's allow_tf32 setting.

        Args:
            env: symbol name -> size, an int.
        """
        return verify.tolerance(self.kernel, env, allow_tf32=bool(self.opts.get("allow_tf32")))

    def tolerances(self, env: Dict[str, int]) -> Dict[str, float]:
        """{output name: tolerance}: each output against its own bound (verify.output_tolerances).

        Args:
            env: symbol name -> size, an int.
        """
        return verify.output_tolerances(self.kernel, env, allow_tf32=bool(self.opts.get("allow_tf32")))

    def check(self, inputs: Dict, outs: Dict, env: Optional[Dict[str, int]] = None):
        """Compare outputs with the float64 reference; raise KernelMismatchError on mismatch.

        ``TRUESTAR_VERIFY_PROJECT`` (kernel/projcheck.py, off by default): ``shadow`` runs the
        projection prefilter first and records its decision and cost (``self.projcheck``), then this
        check as always; ``accept`` also skips this kernel's own float64 reference when the prefilter
        accepts, which it does only for an integer valued GEMM proven exact by the modular check (every
        element's error is then 0, so this check would pass). Every other decision defers to it.

        Args:
            inputs: input name -> tensor the kernel was called with.
            outs: output name -> tensor the kernel returned.
            env: symbol name -> size, default None (bound from the input shapes).
        """
        # stand in objects in the tests borrow only ``check``: they get the class's full check
        full = getattr(self, "_check_full", None) or (lambda *a: CompiledKernel._check_full(self, *a))
        pmode = projcheck.first_call_mode()
        if pmode != "off" and projcheck.gemm_form(self.kernel) is not None:
            d = projcheck.prefilter(self.kernel, inputs, outs, tf32=bool(self.opts.get("allow_tf32")),
                                    project=pmode == "shadow")
            st = self.__dict__.setdefault("projcheck", projcheck.Stats())
            st.record(d)
            projcheck.record_total(lambda t: t.record(d))
            if pmode == "accept" and d.accept:
                o = self.kernel.outputs[0].name
                self.checked_error = {"error": 0.0, "tolerance": self.tolerances(env or reference.bind_sizes(
                    self.kernel, {n: tuple(v.shape) for n, v in inputs.items()}))[o], "value": o, "ratio": 0.0}
                return
            t = time.perf_counter()
            try:
                return full(inputs, outs, env)
            finally:
                dt = time.perf_counter() - t
                st.full_seconds += dt
                projcheck.record_total(lambda tt: setattr(tt, "full_seconds", tt.full_seconds + dt))
        return full(inputs, outs, env)

    def _witness_product(self, inputs: Dict, outs: Dict, pname: str):
        """The float32 product a fused update kernel summed but did not store, or None.

        A weight gradient that only its update reads is never written (compiler/lower.py
        _wgrad_groups, a step with monitor=False), so its value is not there to check the two halves
        on. The witness is the same kernel with the product as one more output: the same plan and
        K walk, launched with the checked launch's config, on the inputs the check reads. Its
        product is used only when every output it shares with the checked kernel has the checked
        kernel's bits, so the product is the one the update was computed from; otherwise None (the
        caller then checks the whole kernel as one formula, which can refuse but never accept more).
        The witness itself is not verified on its own: its product is checked by the caller."""
        import torch
        k = self.kernel
        if self.art.backend != "triton" or getattr(self, "_chk_cfg", None) is None:
            return None
        if any(not isinstance(v, torch.Tensor) for v in outs.values()):
            return None
        dev = next(iter(outs.values())).device
        if dev.type != "cuda":
            return None
        split = verify.split_product_epilogue(k)
        red = split[0].outputs[0].expr if split is not None else None
        prod = split[0].outputs[0] if split is not None else None
        if prod is None or prod.name != pname or not isinstance(red, ir.Reduce):
            return None
        wk = ir.Kernel(f"{k.name}:witness", [prod] + list(k.outputs))
        for a in ("derived",):
            if getattr(k, a, None) is not None:
                setattr(wk, a, getattr(k, a))
        wk.wgrad_update = True
        opts = {n: v for n, v in self.opts.items() if n not in ("checks", "check_loads")}
        try:
            ck, in_map, out_map = ir.canonicalize(wk)
            key = hashlib.sha256(_key_text(ck, self.art.backend, opts).encode()).hexdigest()[:32]
            with _lock:
                art = _memory.get(key)
                if art is None:
                    art = _build(ck, self.art.backend, opts, key)
                    _memory[key] = art
            w = CompiledKernel(wk, self.backend, art, ck, in_map, out_map, opts, tune_mode=False,
                               force_config=dict(self._chk_cfg), library=False)
            got = {n: (v.to(dev) if isinstance(v, torch.Tensor) and v.device != dev else v)
                   for n, v in inputs.items() if n in {b.name for b in wk.inputs}}
            got = {n: (v.clone() if isinstance(v, torch.Tensor) else v) for n, v in got.items()}
            sig = w._signature(got)
            L = w._prepare(got, sig)
            wout = w._run_triton(got, L)
        except Exception as e:  # noqa: BLE001 (no witness: the whole formula check decides)
            self.witness_error = f"{type(e).__name__}: {e}"
            return None
        for o in k.outputs:
            a, b = wout.get(o.name), outs[o.name]
            if a is None or a.shape != b.shape or a.dtype != b.dtype or not torch.equal(
                    a.detach().contiguous().view(-1).view(torch.uint8) if a.numel() else a,
                    b.detach().to(dev).contiguous().view(-1).view(torch.uint8) if b.numel() else b):
                self.witness_error = f"output {o.name}: the witness bits differ from the checked launch"
                return None
        self.witness_checks = getattr(self, "witness_checks", 0) + 1
        return wout[pname]

    def _check_full(self, inputs: Dict, outs: Dict, env: Optional[Dict[str, int]] = None):
        """``check`` without the projection prefilter: the kernel's own float64 reference."""
        k = getattr(self, "kernel", None)
        split = verify.split_product_epilogue(k) if getattr(k, "wgrad_update", False) else None
        if split is not None:
            # the optimizer update in the weight gradient kernel: checked as the separate kernels
            # are, the product alone, then the update reading the product the kernel stored
            pname = split[2]
            if pname not in outs:
                # the kernel does not store its product (nothing but the update reads the gradient):
                # the product comes from a witness launch of the same kernel that also stores it,
                # accepted only when its update outputs are the checked kernel's bits
                prod = self._witness_product(inputs, outs, pname)
                if prod is None:
                    split = None        # no witness: the whole kernel as one float64 formula, below
                else:
                    outs = dict(outs)
                    outs[pname] = prod
        if split is not None:
            import copy as _copy
            pk, ek, pname, bname = split
            for sub, sub_in, sub_out in (
                    (pk, {b.name: inputs[b.name] for b in pk.inputs}, {o.name: outs[o.name] for o in pk.outputs}),
                    (ek, {b.name: (outs[pname] if b.name == bname else inputs[b.name]) for b in ek.inputs},
                     {o.name: outs[o.name] for o in ek.outputs})):
                part = _copy.copy(self)
                part.kernel = sub
                type(self).check(part, sub_in, sub_out, None)
            return
        if env is None:
            env = reference.bind_sizes(self.kernel, {n: tuple(v.shape) for n, v in inputs.items()})
        dev = _reference_device(inputs, outs)
        left_gpu = False    # a CUDA check moved off the GPU for room: the torch interpreter on the host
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
                if n and verify.stream_blocks(self.kernel, inputs, n) <= verify.STREAM_MAX_BLOCKS and                         verify.check_streamed_within_memory(self.kernel, outs, inputs, dev, self.tolerances(env), n):
                    self.streamed_checks = getattr(self, "streamed_checks", 0) + 1
                    return
                dev = None
                left_gpu = True
        if dev is None and not left_gpu and _host_and_cuda(inputs, outs):
            left_gpu = True     # inputs kept on the host for room (call_into): checked as one that left the GPU
        mps = dev is None and _on_mps(inputs, outs)     # a Metal kernel: no float64 on its device
        if dev is None and verify.verify_device() != "cpu" and (left_gpu or mps or _host_tensors(inputs, outs)) and                 reference.work_estimate(self.kernel, env) >= reference.CPU_TORCH_MIN_WORK:
            # a big kernel on the CPU: the same float64 interpreter in torch (its gathers and
            # einsums are threaded and use BLAS), 25x faster than the NumPy one on resnet18's
            # convolutions; same math as on a GPU device (docs/VERIFY_COST.md, Cold compile). Also a
            # CUDA kernel whose check left the GPU for room (2026-11-30: it took the one threaded
            # NumPy reference before): its inputs and outputs are copied to the host first
            import torch
            dev = torch.device("cpu")
            if left_gpu or mps:
                # the host copies go through the Windows commit guard as every host float64 check does
                # (TS1650 instead of the allocator's access violation)
                verify.commit_guard(sum(int(v.numel()) * v.element_size() for v in list(inputs.values())
                                        + list(outs.values()) if isinstance(v, torch.Tensor)))
                inputs = {n: v.detach().cpu()
                          if isinstance(v, torch.Tensor) else v for n, v in inputs.items()}
                outs = {n: v.detach().cpu() if isinstance(v, torch.Tensor) else v for n, v in outs.items()}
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
                mk = verify.magnitude_kernel(self.kernel, self.tolerances(env), tf32=bool(self.opts.get("allow_tf32")))
                return None if mk is None else reference.run_reference_torch(mk, inputs, dev)
            def rounded():
                return _derived_runs(self.kernel, {n: _to_f64(v) for n, v in inputs.items()},
                                     {o.name: refs[o.name] for o in self.kernel.outputs})
            lens = verify.chunk_lengths_within(
                _sum_lengths(self.kernel, env, getattr(self, '_chk_cfg', None), getattr(self, 'art', None)),
                {n: int(v.numel()) for n, v in refs.items()})
            def sq():
                # on the host: the chunk sums hold (terms / chunk) values per output element, which on
                # the GPU raised a GPT step's first call peak from 552 MiB (eager) to 1243 MiB
                sk = verify.chunked_sumsq_kernel(self.kernel, lens)
                return None if sk is None else reference.run_reference_torch(sk, inputs, "cpu")
            def eb():
                ek = verify.elementwise_bound_kernel(self.kernel)
                return None if ek is None else reference.run_reference_torch(ek, inputs, dev)
            def ob():
                return verify.osum_bounds(self.kernel, env, lambda bk: reference.run_reference_torch(bk, inputs, dev))
            self.checked_error = verify.check_outputs(self.kernel, self.backend, dict(outs), refs, self.tolerances(env), mag,
                                 bool(self.opts.get("allow_tf32")), rounded, sq, lens, eb, ob)
            return
        np_in = {n: _to_f64(v) for n, v in inputs.items()}
        refs = reference.run_reference(self.kernel, np_in)
        np_out = {n: _to_f64(v) for n, v in outs.items()}

        def mag_np():
            mk = verify.magnitude_kernel(self.kernel, self.tolerances(env), tf32=bool(self.opts.get("allow_tf32")))
            return None if mk is None else reference.run_reference(mk, np_in)
        def rounded_np():
            return _derived_runs(self.kernel, np_in, refs)
        lens = verify.chunk_lengths_within(
            _sum_lengths(self.kernel, env, getattr(self, '_chk_cfg', None), getattr(self, 'art', None)),
            {n: int(np.size(v)) for n, v in refs.items()})
        def sq_np():
            sk = verify.chunked_sumsq_kernel(self.kernel, lens)
            return None if sk is None else reference.run_reference(sk, np_in)
        def eb_np():
            ek = verify.elementwise_bound_kernel(self.kernel)
            return None if ek is None else reference.run_reference(ek, np_in)
        def ob_np():
            return verify.osum_bounds(self.kernel, env, lambda bk: reference.run_reference(bk, np_in))
        self.checked_error = verify.check_outputs(self.kernel, self.backend, np_out, refs, self.tolerances(env), mag_np,
                             bool(self.opts.get("allow_tf32")), rounded_np, sq_np, lens, eb_np, ob_np)

    def _run_triton(self, got, L: "_Launch", outs=None, chk=None):
        import torch
        if outs is None:
            outs = [_out_empty(shape, dt, L.device)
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
            fn, grid, extra, meta = tb.prepare(self._art_for(L).module, self.ck, self.art.plan, L.env)
            if "amd_arch" in self.opts:   # the same AMD launch options as _set_launch
                from . import rocm
                meta = dict(meta, **rocm.launch_options(rocm.current_target(L.device), self.art.plan.kind))
            A.config = tb.default_config(self.art.plan, L.env)
            A.config_source = "default (PyTorch's precision is not the library choice's)"
            A.fn, A.grid, A.meta = fn, grid, meta
            A.int_args = strides + L.sym_vals + extra
            A.has_ws = True
            A.post = tb.split_k_epilogue(self._art_for(L).module, self.art.plan, L.env, A.config, meta)
            if A.post is not None or meta.get("FUSE"):     # FUSE: merged in the main kernel
                A.ws_numel = tb.k_slots(self.art.plan, L.env, A.config) * tb.workspace_elems(self.art.plan, L.env)
            if L.reserved:              # the step's reservation covers this launch's workspace: the
                A.ws_numel = max(A.ws_numel, L.reserve)          # same allocation as the plan holds
            L.alt = A
        return L.alt

    def _run_metal(self, got, L: "_Launch"):
        import torch
        outs = [_out_empty(shape, dt, L.device)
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
        # a compile reads only the dtype and the 16 byte alignment of a pointer: one element stand
        # ins (the caching allocator aligns every block to 512 bytes) instead of the outputs and the
        # workspace at full size (a 64 MiB workspace ran a capped first call out of memory, 2026-11-30)
        outs = [torch.empty(1, dtype=dt, device=L.device) for dt in L.torch_dtypes]
        if self.checks:   # a scratch flag buffer for the compile launches
            outs.append(torch.zeros(checks_mod.WORDS, dtype=torch.int32, device=L.device))
        ws = torch.empty(1, dtype=torch.float32, device=L.device)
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
        outs = [torch.empty(1, dtype=dt, device=L.device) for dt in L.torch_dtypes]   # see _build_split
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
        try:
            with torch.cuda.device(L.device):   # reading the spill count loads each binary on its device
                why = tb.check_resources(kernels, L.config)
        except Exception as e:   # noqa: BLE001 (only Triton's OutOfResources is turned into TS700)
            raise _resource_error(e, self.name, L.config, L.device) from None
        if why is not None:
            raise tb.ConfigResourceError(f"[TS700] kernel {self.name}: {why}")

    def _fit_shared(self, got, L: "_Launch", env, ints, first) -> list:
        """The default (or forced) config is over this GPU's shared memory: walk triton_backend.same_bits_shrinks
        (fewer pipeline stages, and for a default attention config fewer query rows per program; neither moves a
        bit) and keep the first config that loads. A forced config only drops stages. None loads: TS700 naming
        the config's need and the device limit."""
        from . import triton_backend as tb
        start = dict(L.config)
        kind = "forced" if L.config_source == "forced" else "default"
        for c in tb.same_bits_shrinks(self.art.plan, start, stages_only=kind == "forced"):
            try:
                ks = self._set_launch(got, L, env, c, ints)
            except tb.ConfigResourceError as e:
                if getattr(e, "shared", None):
                    continue
                raise
            L.config_source = f"{kind}, fitted to shared memory (same bits)"
            return ks
        need, limit = first.shared
        what = "fewer stages" if kind == "forced" else "fewer stages, fewer rows per program"
        raise tb.ConfigResourceError(
            f"[TS700] kernel {self.name}: the {kind} config {start} needs {need} bytes of shared memory and this "
            f"GPU allows {limit}; no config with the same bits fits ({what})")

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

    def _run_cpu_lean(self, args, T, _env=None):
        """The numba launch of a signature already planned and verified, with no check running:
        the arrays go to the kernel in the order _run_cpu passes them, without its name keyed
        dicts. Anything else (a first call, TRUESTAR_VERIFY=all, a check collection, half
        precision values, inputs that are not plain CPU tensors) is ``__call__``.

        ``_env``: the program call's ``_call_env()`` (verify mode first), read once per program
        call (run_args) instead of the process environment on every launch."""
        try:     # a torch.Size hashes and compares as the tuple of its sizes (_signature's key)
            sig = tuple([(v.shape, v.stride(), v.dtype, v.device) for v in args])
        except AttributeError:
            return self(*args)
        L = self._fast.get(sig)
        plan = None if L is None else L.cpu_lean
        # a plan exists only for a kernel without compiled in checks (_cpu_lean_plan)
        if plan is None or not L.verified or getattr(_tls, "collect", None) is not None \
                or ((verify.verify_mode() == "all" or _later_checks()) if _env is None else (_env[0] == "all" or _env[2])) \
                or any([type(v) is not T for v in args]):
            if L is not None and plan is None and L.verified:
                L.cpu_lean = self._cpu_lean_plan(L)
            return self(*args)
        if plan is False:
            return self(*args)
        pos, outs, syms, kern, from_numpy = plan
        try:     # .numpy() refuses a tensor that requires grad: detach only then
            arrays = [args[i].numpy() for i in pos]
        except RuntimeError:
            arrays = [args[i].detach().numpy() for i in pos]
        res = [np.empty(shape, dtype=dt) for shape, dt, _ in outs]
        kern(*arrays, *res, *syms)
        if len(res) == 1:
            arr = res[0]
            return from_numpy(arr.reshape(()) if not outs[0][2] else arr)
        return {o.name: from_numpy(arr.reshape(()) if not spec[2] else arr)
                for o, arr, spec in zip(self.kernel.outputs, res, outs)}

    def _cpu_lean_plan(self, L: "_Launch"):
        """(input positions in the kernel's argument order, [(shape, numpy dtype, has axes)] per
        output, symbol values, the numba kernel, torch.from_numpy), or False when a value needs
        the conversions of _run_cpu or the kernel has compiled in checks."""
        import torch
        half = (torch.float16, torch.bfloat16)
        if self.checks or any(b.dtype in ("float16", "bfloat16") for b in self.kernel.inputs) or \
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
        syms += tuple(getattr(self.art.module, "TS_HALF_TABLES", ()))   # half tables follow the sizes
        from . import cpu_threads     # workqueue layer: concurrent launches take one lock (TS1835)
        return pos, outs, syms, cpu_threads.locked(self.art.module.kern), _from_numpy()

    def _run_cpu(self, got, L: "_Launch", chk=None):
        env = L.env
        import torch
        arrays = {}
        for b in self.kernel.inputs:
            v = got[b.name]
            if isinstance(v, torch.Tensor):
                if v.device.type != "cpu":
                    raise TypeError(f"[TS2211] kernel {self.name} on cpu: input {b.name} is on {v.device}")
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
        args += list(getattr(self.art.module, "TS_HALF_TABLES", ()))   # half tables (kernel/halftable.py)
        words = None
        if chk is not None:
            words = np.zeros(checks_mod.WORDS, dtype=np.int32)
            args.append(words)
        from . import cpu_threads
        if cpu_threads.ensure():      # numba's workqueue layer: one parallel launch at a time (TS1835)
            with cpu_threads.LOCK:
                self.art.module.kern(*args)
        else:
            self.art.module.kern(*args)
        res = {}
        from .cpu_backend import same_bits_mode
        same_bits = same_bits_mode(self.opts)
        for o, co in zip(self.kernel.outputs, self.ck.outputs):
            arr = outs_np[co.name]
            if not co.axes:
                arr = arr.reshape(())
            res[o.name] = torch.from_numpy(arr).to(getattr(torch, o.dtype))
            if o.dtype in ("float16", "bfloat16") and same_bits:
                # same bits mode (cpu_backend.same_bits_mode): torch's cast keeps a NaN's payload
                # (a float32 NaN became the bfloat16 0xFFFF); the Triton store writes the canonical
                # quiet NaN, so the half output's NaNs are set to it here
                y = res[o.name]
                nan = torch.isnan(y)
                if bool(nan.any()):
                    y.view(torch.int16)[nan] = 0x7E00 if o.dtype == "float16" else 0x7FC0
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
    into: Optional[dict] = None   # the bound in place launches of this signature by target choice (_bind_into)
    wide: bool = False          # tensors past 2**31 elements: the wide form runs (CompiledKernel._art_for)
    rows_only: bool = False     # a wide column sum on a unit stride along its sum: the row program runs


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

    __slots__ = ("tail", "kernels", "grid", "ok", "ptrs", "direct")

    def __init__(self, fn, grid, meta, n_pos):
        g = tuple(grid)
        self.grid = g + (1,) * (3 - len(g))
        self.kernels: Dict[tuple, object] = {}
        self.tail = []
        self.ptrs = None      # positions of the tensor arguments (the same at every call)
        self.direct = {}      # per alignment pattern: the C launch of that kernel (_direct_launch), or None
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


# Triton versions whose CUDA launcher (backends/nvidia/driver.py CudaLauncher) was read for
# _direct_launch: its __call__ takes exactly the parameters below and passes them, with the fixed
# values _direct_launch reads, to its C launch function in the order _lean_launch calls it. 3.8.0's
# call does the same when both scratch sizes are 0 and its sanitizer (gsan_enabled) is off: with no
# profile allocator set it asks the driver for a default profile scratch, None at size 0 as before.
# Without the direct launch its call adds Python frames on every launch (an A10G plain
# f32 AdamW step on Triton 3.8.0 went over the test_plain_step_host bar, 586 calls for 24 plan steps).
# 3.9.0's call (read on the L40S box, 2026-12-09) is 3.8.0's: with both scratch sizes 0 the global
# scratch is None and the profile scratch is None from either branch (a profile allocator set or the
# driver's default, both asked for size 0), with gsan_enabled off the arguments go as they are, and it
# passes the same 16 values to the C launch; it also reads driver.active, which has no side effect once
# the driver exists (an L40S plain f32 AdamW step went over the bar without it, 621 calls for 24 steps).
DIRECT_LAUNCH_VERSIONS = ("3.7.1", "3.8.0", "3.9.0")
_LAUNCHER_PARAMS = ("self", "gridX", "gridY", "gridZ", "stream", "function", "kernel_metadata",
                    "launch_metadata", "launch_enter_hook", "launch_exit_hook", "args")
_DIRECT_OK: list = []     # [bool]: decided once per process (_direct_allowed)


class DirectLaunchOff(UserWarning):
    """The direct C launch of the lean path is off for this Triton (another version, or a launcher
    whose call does not have the parameters it was written for): launches take Triton's launcher."""


def _direct_allowed(run) -> bool:
    """True when this process's Triton is a version in DIRECT_LAUNCH_VERSIONS and its launcher's
    __call__ has exactly _LAUNCHER_PARAMS; else False, with one DirectLaunchOff warning per process."""
    if _DIRECT_OK:
        return _DIRECT_OK[0]
    why = None
    try:
        import inspect
        import triton
        ver = getattr(triton, "__version__", "?")
        if ver not in DIRECT_LAUNCH_VERSIONS:
            why = f"Triton {ver} is not one of {', '.join(DIRECT_LAUNCH_VERSIONS)}"
        else:
            params = tuple(inspect.signature(type(run).__call__).parameters)
            if params != _LAUNCHER_PARAMS:
                why = f"the launcher's call takes ({', '.join(params)})"
    except Exception as e:  # noqa: BLE001 (anything unreadable: the launcher's own call)
        why = f"the launcher could not be read ({type(e).__name__})"
    _DIRECT_OK.append(why is None)
    if why is not None:
        warnings.warn(f"the lean launch calls Triton's launcher, not its C launch: {why}", DirectLaunchOff,
                      stacklevel=3)
    return why is None


def _direct_launch(k):
    """(C launch function, cooperative grid, PDL, argument annotations, kernel signature) of a compiled
    Triton kernel whose launcher needs no scratch memory, or None. Triton's Python launcher object
    (``k.run``) only allocates the global and profile scratch (none when both sizes are 0) and then
    calls this C function with these fixed values, so calling it directly issues the same launch of
    the same binary. Only for a Triton version and launcher this was written against
    (``_direct_allowed``); anything else is None and keeps ``k.run``."""
    run = getattr(k, "run", None)
    try:
        if type(run).__name__ != "CudaLauncher" or run.global_scratch_size or run.profile_scratch_size \
                or getattr(run, "gsan_enabled", False):
            return None
        if not _direct_allowed(run):
            return None
        return (run.launch, run.launch_cooperative_grid, run.launch_pdl, run.arg_annotations,
                run.kernel_signature)
    except AttributeError:
        return None


def _lean_launch(L, slot, fn, grid, meta, args):
    lean = L.lean[slot]
    if lean is None:
        lean = L.lean[slot] = _Lean(fn, grid, meta, len(args))
    if lean.ok and _LEAN[0]:
        knobs, driver = _TRITON_RT[0] if _TRITON_RT else _triton_rt()
        rt = knobs.runtime
        h0, h1 = rt.launch_enter_hook, rt.launch_exit_hook
        # _no_hook, written out (two calls per launch)
        if (h0 is None or (type(h0).__name__ == "HookChain" and not getattr(h0, "calls", True))) and                 (h1 is None or (type(h1).__name__ == "HookChain" and not getattr(h1, "calls", True))):
            T = _TORCH_TENSOR[0] if _TORCH_TENSOR else _torch_tensor()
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
                if _BIN_SINK[0] is not None:
                    _note_binary(k, fn)
                # the active driver: DriverConfig.active returns its _active once set (a call less)
                drv = getattr(driver, "_active", None) or driver.active
                # the device torch.cuda.current_device() returns (Triton's get_current_device),
                # without its lazy init wrapper: a kernel has launched, so CUDA is initialized
                stream = drv.get_current_stream(_GET_DEVICE() if _GET_DEVICE is not None else _cuda_device())
                g = lean.grid
                d = lean.direct.get(align)
                if _REC[0] is not None:     # a program image is recorded (truestar._launchrec)
                    _REC[0].triton(k, g, stream, vals, lean.tail, pos)
                if d is not None:
                    c_launch = d[0]
                    c_launch(g[0], g[1], g[2], stream, k.function, d[1], d[2], k.packed_metadata, None, None, None,
                         None, None, d[3], d[4], (*vals, *lean.tail))
                    return
                k.run(g[0], g[1], g[2], stream, k.function, k.packed_metadata, None, None, None, *vals, *lean.tail)
                return
            k = fn[grid](*args, **meta)
            if _BIN_SINK[0] is not None:
                _note_binary(k, fn)
            if k is not None and getattr(k, "function", None) is not None:
                lean.kernels[align] = k
                lean.direct[align] = _direct_launch(k)
            return
    k = fn[grid](*args, **meta)
    if _BIN_SINK[0] is not None:
        _note_binary(k, fn)


def _note_binary(k, fn) -> None:
    """Add the digest of the Triton binary ``k`` (what ``fn[grid]`` returned) to the check collection's
    binaries (truestar._binsink); a launch whose binary cannot be read is noted as unknown, which no
    check receipt accepts."""
    d = _binsink.triton_digest(k) if k is not None else None
    _BIN_SINK[0].add(d if d is not None else "unknown:" + getattr(fn, "__name__", repr(fn)))


_CUDA_DEVICE = []


_GET_DEVICE = None    # torch's device getter once _cuda_device has run


def _cuda_device() -> int:
    """torch.cuda.current_device() without its lazy init wrapper (only called once a kernel of this
    process has launched, so CUDA is initialized)."""
    if not _CUDA_DEVICE:
        import torch
        _CUDA_DEVICE.append(torch._C._cuda_getDevice)
    global _GET_DEVICE
    _GET_DEVICE = _CUDA_DEVICE[0]       # the hot paths call it by this name, without this function
    get_device = _CUDA_DEVICE[0]          # a device getter, not a kernel[grid] launch (test_fp_fusion_lint)
    return get_device()


def _call_env(mode: Optional[str] = None) -> tuple:
    """What a kernel launch reads from the process environment, read once for a whole program call
    (compiler/runtime.py passes it to run_args): (TRUESTAR_VERIFY's mode, TRUESTAR_LUMEN on,
    TRUESTAR_VERIFY_SAMPLE above 0 or TRUESTAR_CHECKSUMS on: later calls of verified kernels take
    ``__call__`` to be sampled or checked).
    ``mode``: the verify mode when the caller has already read it."""
    from . import library
    return (verify.verify_mode() if mode is None else mode, library._lumen_requested(), _later_checks())


def _later_checks() -> bool:
    """A check of later calls is asked for: TRUESTAR_VERIFY_SAMPLE above 0 (kernel/projcheck.py) or
    TRUESTAR_CHECKSUMS on (kernel/checksums.py). Later calls of verified kernels then take
    ``__call__``, which runs them; with both off the bound launches run as before."""
    return projcheck.sample_rate() > 0 or checksums.enabled()


def _bind_launch(ck: "CompiledKernel", L: "_Launch", sig: tuple):
    """The launch of one planned and verified signature as a closure ``go(args, chk, env)``: what
    ``run_args`` and ``_run_triton`` work out on every call from the signature alone (argument
    positions, output shapes and dtypes, the device, the library views' geometry, which torch call a
    library form is) is worked out here once. The launch it issues is the one ``_run_triton`` issues,
    so the bits are the same (tests/test_launchpath.py)."""
    import torch
    names = ck._in_names
    pos = tuple(names.index(n) for n in L.in_order)
    lb = getattr(ck, "_lumen_bind", None)
    if lb is not None:          # a Lumen routed kernel's own bound launch (lumen/conv.py), when it has one
        go = lb(L)
        if go is not None:
            return go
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
    specs = [(shape if getattr(shape, "order", None) is not None else tuple(shape), dt)
             for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes)]
    out_names = [spec[0] for spec in L.out_specs]
    dev = L.device
    dev_index = dev.index
    empty = torch.empty
    launch = CompiledKernel._launch
    if len(specs) == 1:
        (shape0, dt0), = specs
        plain0 = getattr(shape0, "order", None) is None

        def go(args, chk, env):
            out = empty(shape0, dtype=dt0, device=dev) if plain0 else _out_empty(shape0, dt0, dev)
            ins = [args[i] for i in pos]
            ptrs = [out] if chk is None else [out, chk]
            if dev_index is not None and dev_index != (_GET_DEVICE() if _GET_DEVICE is not None else _cuda_device()):
                with torch.cuda.device(dev):
                    launch(L, ins, ptrs)
            else:
                launch(L, ins, ptrs)
            return out
        return go

    plain = all(getattr(shape, "order", None) is None for shape, _ in specs)

    def go_multi(args, chk, env):
        outs = ([empty(shape, dtype=dt, device=dev) for shape, dt in specs] if plain else
                [_out_empty(shape, dt, dev) for shape, dt in specs])
        ins = [args[i] for i in pos]
        ptrs = outs if chk is None else outs + [chk]
        if dev_index is not None and dev_index != (_GET_DEVICE() if _GET_DEVICE is not None else _cuda_device()):
            with torch.cuda.device(dev):
                launch(L, ins, ptrs)
        else:
            launch(L, ins, ptrs)
        return dict(zip(out_names, outs))
    return go_multi


def _bind_into(ck: "CompiledKernel", L: "_Launch", js, sig: tuple):
    """The in place launch of one planned and verified signature and one choice of targets (``js``,
    as ``run_into_args`` takes it) as a closure ``go(args, chk)``, or False when ``call_into`` must
    take it (a library slot launch without a bound geometry, a routed kernel, or targets ``call_into`` refuses: it then raises
    its own error). What ``call_into`` checks of a target from its shape, strides, dtype and device
    is fixed by the signature, so it is checked here once; what depends on the tensors themselves
    (two targets on one storage) is checked on every call."""
    import torch
    if type(ck)._run_triton is not CompiledKernel._run_triton:
        return False
    names = ck._in_names
    try:
        pos = tuple(names.index(n) for n in L.in_order)
    except ValueError:
        return False
    multi = js.__class__ is tuple
    if L.lib is not None:
        # the library slot's bound launch (the one a call that is not in place takes) writing into the
        # target: the same Lumen launch, split partials and fallbacks, so the same bits and the same
        # allocations the memory plan counts for the step (a residual add after a projection)
        if multi or L.lib_geom is None or not (0 <= js < len(sig)) or len(L.out_specs) != 1:
            return False
        tshape, tstride, tdt, tdev = sig[js]
        if tuple(tshape) != tuple(L.out_specs[0][2]) or tdt != L.torch_dtypes[0] or tdev != L.device                 or not _is_contiguous(tuple(tshape), tuple(tstride)):
            return False
        lib = _bind_library(ck, L, pos, sig, into=js)
        if lib is None:
            return False
        return lambda args, chk: lib(args, chk, None)
    jl = list(js) if multi else [js]
    if len(jl) != len(L.out_specs):
        return False
    flat = []        # per output: (input position or -1, reshape a 0 dim target to (1,), shape, dtype)
    for j, (_, _, shape, _), dt in zip(jl, L.out_specs, L.torch_dtypes):
        shape = tuple(shape)
        if j < 0:
            if not multi:
                return False
            flat.append((-1, False, shape, dt))
            continue
        if j >= len(sig):
            return False
        tshape, tstride, tdt, tdev = sig[j]
        tshape, tstride = tuple(tshape), tuple(tstride)
        unit = multi and len(tshape) == 0
        if unit:
            tshape, tstride = (1,), (1,)
        if tshape != shape or tdt != dt or tdev != L.device or not _is_contiguous(tshape, tstride):
            return False
        flat.append((j, unit, shape, dt))
    dev = L.device
    dev_index = dev.index
    launch = CompiledKernel._launch
    empty = torch.empty

    def issue(ins, ptrs):
        if dev_index is not None and dev_index != (_GET_DEVICE() if _GET_DEVICE is not None else _cuda_device()):
            with torch.cuda.device(dev):
                launch(L, ins, ptrs)
        else:
            launch(L, ins, ptrs)

    if not multi:
        j0 = jl[0]

        def go(args, chk):
            out = args[j0]
            issue([args[i] for i in pos], [out] if chk is None else [out, chk])
            return out
        return go
    out_names = [spec[0] for spec in L.out_specs]
    shared = [j for j, *_ in flat if j >= 0]
    check_shared = len(shared) > 1

    def go_multi(args, chk):
        if check_shared:
            ptrs = [args[j].untyped_storage().data_ptr() for j in shared]
            if len(set(ptrs)) != len(ptrs):       # call_into raises its error for this call
                return ck._into_slow(js, args, chk, True)
        outs = [empty(shape, dtype=dt, device=dev) if j < 0 else (args[j].reshape(1) if unit else args[j])
                for j, unit, shape, dt in flat]
        issue([args[i] for i in pos], outs if chk is None else outs + [chk])
        return dict(zip(out_names, outs))
    return go_multi


def _bind_targets(ck: "CompiledKernel", L: "_Launch", mask):
    """The launch of one planned and verified signature writing into targets that are not inputs, as a
    closure ``go(targets, args, chk)`` (``run_targets_args``; ``mask`` is True for one output, else
    per output whether a target is given), or False when ``call_into`` must take every call (a library
    slot launch, a routed kernel, an output stored in another layout). ``go`` returns None for a target
    this launch cannot take (shape, dtype, device, layout, or two targets on one storage): ``call_into``
    then plans, checks or raises as before. Same launch as ``call_into`` and ``_bind_into``, same bits."""
    import torch
    if type(ck)._run_triton is not CompiledKernel._run_triton or L.lib is not None:
        return False
    names = ck._in_names
    try:
        pos = tuple(names.index(n) for n in L.in_order)
    except ValueError:
        return False
    specs = []
    for (_, _, shape, _), dt in zip(L.out_specs, L.torch_dtypes):
        if getattr(shape, "order", None) is not None:
            return False
        specs.append((tuple(shape), dt))
    multi = mask is not True
    if (len(mask) if multi else 1) != len(specs):
        return False
    dev = L.device
    dev_index = dev.index
    launch = CompiledKernel._launch
    empty = torch.empty

    def issue(ins, ptrs):
        if dev_index is not None and dev_index != (_GET_DEVICE() if _GET_DEVICE is not None else _cuda_device()):
            with torch.cuda.device(dev):
                launch(L, ins, ptrs)
        else:
            launch(L, ins, ptrs)

    if not multi:
        (shape0, dt0), = specs

        def go(t, args, chk):
            if tuple(t.shape) != shape0 or t.dtype != dt0 or t.device != dev or not t.is_contiguous():
                return None
            issue([args[i] for i in pos], [t] if chk is None else [t, chk])
            return t
        return go
    out_names = [spec[0] for spec in L.out_specs]
    given = [k for k, m in enumerate(mask) if m]

    def go_multi(targets, args, chk):
        for k in given:
            t = targets[k]
            shape, dt = specs[k]
            if tuple(t.shape) != shape or t.dtype != dt or t.device != dev or not t.is_contiguous():
                return None
        if len(given) > 1:
            ptrs = [targets[k].untyped_storage().data_ptr() for k in given]
            if len(set(ptrs)) != len(ptrs):
                return None
        outs = [empty(shape, dtype=dt, device=dev) if t is None else t for t, (shape, dt) in zip(targets, specs)]
        issue([args[i] for i in pos], outs if chk is None else outs + [chk])
        return dict(zip(out_names, outs))
    return go_multi


def _bind_library(ck: "CompiledKernel", L: "_Launch", pos: tuple, sig: tuple, into: Optional[int] = None):
    """The bound launch of a signature that runs in the library slot (Lumen's float32 GEMM,
    library.run), or None when its left factor is copied on each call (no fixed view geometry) or it
    has several outputs. ``into``: the argument position whose buffer the output is written over (the
    memory planner's in place write, ``_bind_into``; its shape, dtype and contiguity are the output's,
    checked there), else a new buffer per call.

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
    # a left factor stored [K, M] that library.run copies to row order (library._km_copy, R21-M8: Lumen
    # reads it in place only where that gives the row order bits) is copied here as well, so the bound
    # launch has the first call's bits; it handed Lumen the [K, M] view, and K above SPLIT_KM summed in
    # the km split order after the first call (2026-12-05). The copy's buffer is the one the plan counts
    # (library.call_elems). _km_copy reads the geometry and the precision; go() runs only while the
    # precision is the kernel's, so the answer is the kernel precision's, fixed per signature.
    meta_a = torch.empty_strided(sa, ta, device="meta")
    if library._km_copy(meta_a, tf32):
        va_view = va

        def va(args):
            return va_view(args).contiguous()
        meta_a = torch.empty(sa, device="meta")
        a_ptr = None                       # the copy's address, per call
    else:
        a_ptr = pa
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

    # Lumen's split partials of this signature (0 for a one pass GEMM): what a call allocates. The
    # step's reservation (L.reserve) is the memory plan's upper bound; library.run says why the
    # rest of it is not allocated on every call
    meta_b = torch.empty_strided(sb, tb_, device="meta")
    split = library._pad4(library.lumen_workspace_elems(meta_a, meta_b, tf32)) if L.reserve else 0
    bound = [None]          # gemm_f32.BoundGemm of this signature, False where it cannot bind

    def new_out(args):
        """(the output in its own shape, its [rows, N] view for the launch). The output owns its
        storage: a view returned in its place kept the [rows, N] base alive beside it, so the memory
        planner's runtime guard (memory.sole_owner) never let a later step write over it."""
        o = empty(shape, dtype=dt, device=dev) if into is None else args[into]
        return o, (o.view(rows, N) if reshape_out else o)

    def gemm(args):
        o, o2 = new_out(args)
        ws = empty(split, dtype=torch.float32, device=dev) if split else None   # the split partials
        ok = lumen(va(args), vb(args), o2, None if pbias is None else args[pbias],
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
        # geometry only (nothing is launched): an in place step binds on its target, so the first
        # call holds no [rows, N] buffer beside it
        o = empty((rows, N), dtype=dt, device=dev) if into is None else new_out(args)[1]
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
        o, o2 = new_out(args)
        # the split partials alone; a one pass launch writes no workspace, so none is allocated
        # (the plan's reservation is an upper bound)
        ws = empty(g.ws_need, dtype=torch.float32, device=dev) if g.S > 1 else None
        r = vr(args) if vr is not None else None
        A = args[a_ptr] if a_ptr is not None else va(args)     # (held until the launch is issued)
        if g.run(A.data_ptr(), args[pb].data_ptr(), o2,
                 args[pbias].data_ptr() if pbias is not None else 0,
                 r.data_ptr() if r is not None else 0, ws):
            return o
        return gemm(args)       # this call's pointers are not the bound alignment: the full path

    def unbound(args, chk):
        if into is None:
            return ck._run_args_unbound(args, chk, L)
        return ck._into_slow(into, args, chk, False)

    def go(args, chk, env):
        if not precision_is(tf32):
            return unbound(args, chk)
        if dev_index is not None and dev_index != (_GET_DEVICE() if _GET_DEVICE is not None else _cuda_device()):
            with torch.cuda.device(dev):
                o = fast(args)
        else:
            o = fast(args)
        if o is None:
            return unbound(args, chk)
        return o
    return go


def _row_invariant(p) -> bool:
    """A contraction: its K walk is a function of the weight alone in every mode
    (triton_backend.generate), so tuning moves only the parameters that keep the summation order."""
    return p is not None and p.kind == "contraction" and bool(getattr(p, "deterministic", False))


# The library slot's side (Lumen's GEMM or the Triton launch, which give other bits) is the route
# rule library.covers, never a timing (R21-H4, 2026-12-03). Until then a timed duel at 32 rows picked
# it and the tune cache kept the winner under keys ending ":library:lumen:rows" (":v2" from the
# morning of 2026-12-03); such entries are never read now.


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
_driver_thread: Optional[threading.Thread] = None


_lumen_pool_started = False


def _start_lumen_pool() -> None:
    """A kernel a library slot can take (a float32 GEMM Lumen may time on its first call): start
    Lumen's prebuild workers now (gemm_f32.start_prebuild_pool), once per process."""
    global _lumen_pool_started
    _lumen_pool_started = True
    try:
        from ..lumen import gemm_f32
        gemm_f32.start_prebuild_pool()
    except Exception:  # noqa: BLE001 (the first prebuild starts them, as before)
        pass


def warm_triton_driver() -> None:
    """Start building Triton's driver (in a cold cache its C utilities, a host C compile of 0.3 to
    0.4 s) in a background thread, once per process: from the compile of the first kernel whose
    first call compiles a Triton binary, so the build overlaps the rest of the compile and the
    first call's start instead of holding up the first prefetch (encoder cold first result: the
    dry run started 0.12 s after compile_program, resnet18 0.6 s). The first prefetch waits for it;
    nothing else changes (the same driver, built once)."""
    global _driver_thread
    with _prefetch_lock:
        if _driver_thread is not None:
            return

        def build():
            try:    # the Triton compile workers (kernel/triton_procs.py) start beside the driver
                from . import triton_procs
                triton_procs.start()
            except Exception:  # noqa: BLE001 (no worker: the threads compile, as before)
                pass
            try:
                from triton.runtime import driver
                driver.active.get_current_device()
            except Exception:  # noqa: BLE001 (the compiles raise their own)
                pass
        _driver_thread = threading.Thread(target=build, daemon=True, name="truestar-triton-driver")
        _driver_thread.start()


def _numba_cached(kern, sig) -> bool:
    """numba's disk cache holds ``kern`` compiled for ``sig`` (its index names that signature for
    this source and machine); False when that cannot be told."""
    try:
        cache = kern._cache
        key = cache._index_key(sig, kern.targetctx.codegen())
        return key in cache._cache_file._load_index()
    except Exception:  # noqa: BLE001 (numba's cache internals: unknown means not cached)
        return False


PREFETCH = True     # kernels compiled ahead in a pool; False: each at its own first launch (for measurement)


def prefetch_enabled() -> bool:
    """PREFETCH False compiles every kernel at its own first launch (for measurement)."""
    return PREFETCH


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


_early_sent: set = set()


def _compile_early(ident, fn, args, meta, device) -> None:
    """While Triton's driver is still building (warm_triton_driver), hand a prefetch's compile to
    a worker process now (triton_procs.compile_early) instead of after the driver; the prefetch
    job's warmup then waits for that compile. Once per binary; nothing when the driver is ready."""
    t = _driver_thread
    if t is None or not t.is_alive() or ident in _early_sent:
        return
    try:
        import torch
        from . import triton_procs
        _early_sent.add(ident)
        triton_procs.compile_early(fn, args, meta, torch.cuda.get_device_capability(device))
    except Exception:  # noqa: BLE001 (the prefetch compiles it, as before)
        pass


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
            if _driver_thread is not None:      # warm_triton_driver started it: wait, never twice
                _driver_thread.join()
            else:
                try:    # Triton's driver (it builds its C utilities in a cold cache) once, here: else
                    from triton.runtime import driver   # every pool thread builds the same one at once
                    driver.active.get_current_device()
                except Exception:  # noqa: BLE001 (the compiles raise their own)
                    pass
            _prefetch_pool = ThreadPoolExecutor(tune._workers(), thread_name_prefix="truestar-prefetch")

        def job():
            import torch
            with torch.cuda.device(device):
                ks = [fn.warmup(*args, grid=grid, **meta)]
                if post is not None:
                    ks.append(post[0].warmup(*args, grid=post[1], **post[2]))
                for k in ks:
                    _prebuild_launcher(k)
        f = _prefetch_pool.submit(job)
        _prefetch_inflight[ident] = f
        if len(_prefetch_inflight) > 4096:      # done futures are only a dedupe hint
            for k in [k for k, v in _prefetch_inflight.items() if v.done()]:
                del _prefetch_inflight[k]
        return f


launcher_prebuilds = [0]    # launchers a prefetch built (tests read it)


def _prebuild_launcher(k) -> None:
    """Build the C launcher of a compiled kernel's signature into Triton's cache (Triton compiles
    one with the host C compiler, 0.2 to 0.3 s, at the kernel's first load), here in the prefetch
    thread instead of on the calling thread at the first launch. The kernel object is not touched
    (nothing is loaded on the GPU): its own first load finds the launcher in the cache."""
    if k is None or getattr(k, "module", None) is not None:
        return
    try:
        from triton.runtime import driver
        driver.active.launcher_cls(k.src, k.metadata)
        launcher_prebuilds[0] += 1
    except Exception:  # noqa: BLE001 (the first load builds it and raises what it raises)
        pass


def prefetch_wait(futs) -> None:
    """Wait for prefetch compiles; a failed one is compiled (and its error raised) by the call.
    Meanwhile the GEMMs later in the program time their Lumen schedules (gemm_f32.tune_ahead)."""
    if futs and any(not f.done() for f in futs):
        try:
            from ..lumen import gemm_f32
            if gemm_f32._ahead:
                from concurrent.futures import FIRST_COMPLETED, wait as fwait

                def pending():
                    return [f for f in futs if not f.done()]

                def nap(s):     # True while a compile is still running after s seconds
                    left = pending()
                    if left:
                        fwait(left, timeout=s, return_when=FIRST_COMPLETED)
                    return bool(pending())
                gemm_f32.tune_ahead(lambda: bool(pending()), nap)
        except Exception:  # noqa: BLE001 (each GEMM's first call times it, as before)
            pass
    for f in futs:
        try:
            f.result()
        except Exception:  # noqa: BLE001
            pass


# (tuning key, config) of a folded contraction's cached tile -> its bitwise check on this process
# passed (True) or failed (False). Every process checks a cached choice before its first use.
FOLDED_CHECKED: Dict[tuple, bool] = {}
# after a refused tuning pick, how many of the next fastest timed tiles are checked (_folded_next)
FOLDED_NEXT_TRIES = 3


class FoldedTileRefused(UserWarning):
    """A folded contraction's tile gave other bits than FOLDED_TILE here; FOLDED_TILE runs instead."""


CHECK_SEED = 0x5EED_F01D


def bits_equal(x, y) -> bool:
    """True when two outputs hold the same bits: same shape and dtype and equal bytes. A config
    check is a bits check, and torch.equal is a value check: it calls a NaN unequal to itself and
    -0 equal to +0. Seeded check operands (check_operands) are standard normal, so an epilogue that
    takes a square root or a log of an operand (a layer norm's variance, read as a random value)
    gives NaN in the default's output too, and torch.equal refused every tile against the default
    (S1 ViT-B/16 %d_mul_66 and GPT-124M %d_mul_71 on an L40S, 2026-12-10: the default ran at 0.63
    and 0.79 ms against 0.27 and 0.31 for tiles with its bits)."""
    import torch
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.numel() == 0:
        return True
    return bool(torch.equal(x.detach().contiguous().view(-1).view(torch.uint8),
                            y.detach().contiguous().view(-1).view(torch.uint8)))


def check_operands(ins: list, device=None) -> list:
    """Operands for a bitwise config check: every float tensor of ``ins`` replaced by standard
    normal values from CHECK_SEED (one generator per device, input i draws after inputs 0..i-1)
    with the same shape, strides (stride 0 included) and dtype; a boolean mask read as bytes (uint8, compiler/lower.py
    Lowering.bool_bytes) is the same draw compared with 0, what its float copy gave; other inputs (indices, flags) are the call's. The
    same shapes give the same operands in every process. ``device``: where the operands are made,
    for ``ins`` given as meta tensors (settle_folded); None: each operand's own device."""
    import torch
    gens: Dict[str, object] = {}
    out = []
    for t in ins:
        if not isinstance(t, torch.Tensor) or not (t.is_floating_point() or t.dtype is torch.uint8):
            out.append(t)
            continue
        dev = t.device if device is None or t.device.type != "meta" else device
        g = gens.get(str(dev))
        if g is None:
            g = gens[str(dev)] = torch.Generator(device=dev).manual_seed(CHECK_SEED)
        # a flat seeded buffer over the operand's whole extent, viewed with its exact sizes and
        # strides: a broadcast (stride 0) or otherwise overlapping operand keeps its layout, and
        # the elements it shares are one value as in the call (writing randn through the view
        # itself fails on overlapping memory)
        extent = 1 + sum((n - 1) * st for n, st in zip(t.size(), t.stride())) if t.numel() else 0
        base = torch.randn(max(extent, 1), generator=g, device=dev, dtype=torch.float32)
        base = (base != 0).to(torch.uint8) if t.dtype is torch.uint8 else base.to(t.dtype)
        out.append(base.as_strided(t.size(), t.stride()))
    return out


# folded checks _folded_gate had no GPU room for, per thread (the room rule is per thread,
# verify.set_gpu_room): (kernel, launch, tuning key, config, source, integer prefix, meta operands)
_LATER = threading.local()
FOLDED_NO_ROOM = "pinned (no GPU room for the folded check)"


def _later_add(ck, L, key, cfg, src, int_prefix, got) -> None:
    """Keep a folded check for settle_folded: the operands as meta tensors (no GPU memory is held;
    the check draws its own values), the kernel by weak reference. A launch with an index operand
    (whose values the check takes from the call) is not kept: it stays on the default."""
    import torch
    import weakref
    metas = {}
    for n in L.in_order:
        t = got[n]
        if isinstance(t, torch.Tensor):
            if not (t.is_floating_point() or t.dtype is torch.uint8):
                return
            t = torch.empty_strided(tuple(t.size()), tuple(t.stride()), dtype=t.dtype, device="meta")
        metas[n] = t
    q = getattr(_LATER, "q", None)
    if q is None:
        q = _LATER.q = []
    q.append((weakref.ref(ck), L, key, dict(cfg), src, list(int_prefix), metas))


def folded_later() -> int:
    """How many folded checks wait for settle_folded on this thread."""
    return len(getattr(_LATER, "q", None) or ())


def settle_folded() -> int:
    """Run the folded tile checks the launches of this call had no GPU room for (_folded_gate), now
    that the call has run: under the room rule still installed (compiler/runtime.py calls this at
    the end of a checked first call, when the program's peak is known), each check that fits runs
    on its seeded operands, and a tile that gives FOLDED_TILE's bits replaces the default for the
    next calls. A check that still does not fit leaves its launch on the default. Returns the
    number of launches that moved."""
    import torch
    q = getattr(_LATER, "q", None)
    if not q:
        return 0
    _LATER.q = []
    moved = 0
    for ref, L, key, cfg, src, int_prefix, metas in q:
        ck = ref()
        if ck is None or not any(x is L for x in ck._fast.values()):
            continue
        # the launch compiles against one element operands of the call's dtypes on its device
        # (_build_one reads only their dtypes and alignment), never the meta tensors
        small = {n: (torch.empty(1, dtype=t.dtype, device=L.device) if isinstance(t, torch.Tensor) else t)
                 for n, t in metas.items()}
        if ck._admit_later(L, key, cfg, src, int_prefix, metas, small):
            moved += 1
    return moved


def _folded_refused(name: str, cfg: dict, src: str) -> None:
    warnings.warn(f"[TS1790] kernel {name}: the folded tile {dict(cfg)} ({src}) gave other bits than "
                  f"FOLDED_TILE on this GPU; the launch keeps FOLDED_TILE (slower, the reference bits)",
                  FoldedTileRefused, stacklevel=3)


def _truestar_version() -> str:
    from .. import __version__
    return __version__


class _NeedsLaunch(Exception):
    """A launch config question the memory planner cannot answer before the first launch."""


class WorkspaceBound(int):
    """A planned workspace (float32 elements) that is an upper bound, not the exact size: the
    launch config is chosen by a tuning search at the first launch (planned_workspace_elems)."""


_PDL_DEVICES: Dict[int, bool] = {}
PDL = False     # programmatic dependent launch (pdl_enabled): off by default, a measurement hook


def pdl_enabled() -> bool:
    """PDL True: CUDA kernels wait for the previous grid as their first statement and are
    launched with programmatic dependent launch, so each one starts while the kernel before it
    drains (timing only, the same bits). Needs sm_90 or newer (griddepcontrol, PTX ISA 7.8); on an
    older GPU, without CUDA, or with PDL False, kernels launch as before."""
    if not PDL:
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
    order = getattr(shape, "order", None)
    if order is not None:      # an output stored in another dim order (_OShape): its logical strides
        phys = _contiguous_strides(tuple(shape[d] for d in order))
        return [phys[order.index(k)] for k in range(len(shape))]
    st, acc = [], 1
    for x in reversed(shape):
        st.append(acc)
        acc *= x
    return list(reversed(st))


class _OShape(tuple):
    """An output's shape whose buffer is stored in the dim ``order`` (outermost first, the last dim
    innermost): ``CompiledKernel.out_orders``, set by the compiled program for a kernel whose layout
    readers view that order without a copy (compiler/layout_chain.py choose_source_orders). The
    kernel writes through the strides it is given, so the entries are the same in any order."""

    order: tuple = ()

    def __new__(cls, shape, order):
        t = super().__new__(cls, shape)
        t.order = tuple(int(d) for d in order)
        return t


def _out_empty(shape, dtype, device):
    """A new output buffer: contiguous, or stored in ``shape.order`` for an _OShape."""
    import torch
    order = getattr(shape, "order", None)
    if order is None:
        return torch.empty(shape, dtype=dtype, device=device)
    phys = torch.empty([shape[d] for d in order], dtype=dtype, device=device)
    return phys.permute(*[order.index(k) for k in range(len(shape))])


def _resource_error(e: Exception, name: str, config, device) -> Exception:
    """TS700 for Triton's OutOfResources (loading a binary found it over a hardware limit: never a raw
    Triton error; ``.shared`` = (need, limit) for shared memory); any other exception unchanged."""
    if type(e).__name__ != "OutOfResources":
        return e
    import torch
    from . import triton_backend as tb
    err = tb.ConfigResourceError(
        f"[TS700] kernel {name}: launch config {config} needs {getattr(e, 'required', '?')} "
        f"bytes of {getattr(e, 'name', 'a resource')}, this GPU ({torch.cuda.get_device_name(device)}) "
        f"allows {getattr(e, 'limit', '?')}")
    if getattr(e, "name", "") == "shared memory":
        err.shared = (int(e.required), int(e.limit))
    return err


def _rows_only_launch(plan, got, canon_to_user) -> bool:
    """True when a wide looped column sum (triton_backend.wide_columns) is launched on an input whose
    stride along the sum is 1 (a transposed view), or on a value per term (a norm's mean) with
    another stride or an address that is not a multiple of 16 bytes: Triton specializes these, the
    row program's block takes another layout and so another summation tree, which the wide
    program does not write out; and any launch of one on a Triton release not in
    triton_backend.WIDE_THREAD_ORDER. Such a launch runs the row program
    (CompiledKernel.rows_art), so its bits are the row program's as before."""
    from . import triton_backend as tb
    if plan is None or getattr(plan, "kind", None) != "tile":
        return False
    dims = tb.wide_lane_dims(plan)
    if tb.wide_columns(plan) and tb.wide_thread_order() is None:
        return True         # a Triton release whose order of a thread's terms has not been read
    for cname, d, rule in dims:
        t = got.get(canon_to_user.get(cname, cname))
        if t is None or not (hasattr(t, "stride") and callable(t.stride)):
            continue
        st = t.stride()[d]
        if rule == "unit":      # a value per term: the row program's vector loads need both
            if st != 1 or t.data_ptr() % 16:
                return True
        elif rule == "div16":
            if st % 16:
                return True
        elif st == 1:
            return True
    return False


def _wide_launch(got, out_specs) -> bool:
    """True when a Triton launch on these inputs (and outputs of these specs) addresses an element
    past triton_backend.WIDE_ELEMS, so it needs the wide form (64 bit offsets). An input's reach
    is its extent from its own first element (the kernel is passed that element's address)."""
    from . import triton_backend as tb
    ext = []
    for v in got.values():
        if hasattr(v, "stride") and callable(v.stride):
            ext.append(tb.extent(tuple(v.shape), v.stride()))
    for spec in out_specs:
        shape = spec[2]
        n = 1
        for x in shape:
            n *= int(x)
        ext.append(n)
    return tb.needs_wide(ext)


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


def _host_and_cuda(inputs: Dict, outs: Dict) -> bool:
    """Some tensors of a check on the CPU and the others on a CUDA device (inputs of an in place
    launch copied to the host for room, call_into)."""
    try:
        import torch
    except ImportError:
        return False
    kinds = {v.device.type for v in list(inputs.values()) + list(outs.values()) if isinstance(v, torch.Tensor)}
    return "cpu" in kinds and "cuda" in kinds


def _on_mps(inputs: Dict, outs: Dict) -> bool:
    """Some tensor of a check on an MPS device (a Metal kernel's buffers)."""
    try:
        import torch
    except ImportError:
        return False
    return any(isinstance(v, torch.Tensor) and v.device.type == "mps" for v in list(inputs.values()) + list(outs.values()))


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


def _f32_x3(ck, opts) -> bool:
    """True when canonical kernel ck is a float32 attention whose products take the split float16
    path (TRUESTAR_ATTENTION_F32, default x3): not with TF32, round once math or portable tensor cores
    (those keep their own product), and only for an attention plan."""
    if opts.get("allow_tf32") or opts.get("math") or opts.get("portable_tc"):
        return False
    try:
        from . import triton_backend as tb
        p = tb.plan(ck)
    except Exception:  # noqa: BLE001 (not schedulable here: generate reports it)
        return False
    if getattr(p, "kind", None) != "attention":
        return False
    # the switch lives in a torch free module: this runs for every float32 kernel, also in the torch
    # free runtime, where truestar.compiler (attention_bwd's package) cannot be imported
    from .f32products import f32_products
    if f32_products() != "x3":
        return False
    return any(tb._dot_dtype(t.q, t.kk) == "float32" for t in p.terms) or tb._dot_dtype(p.v) == "float32"


def compile(k: ir.Kernel, backend: str = "cuda", allow_tf32: bool = False,
            tune: Optional[bool] = None, deterministic: bool = False, checks=None,
            check_loads: Optional[Dict[str, tuple]] = None, library: bool = False,
            order_free=False, math: str = "default", portable_tensor_cores: bool = False,
            policy_invariant: bool = False, half_tables=None, **hidden) -> CompiledKernel:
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
    add into, and tuning keeps the default's K walk (see docs/KERNEL_IR.md, determinism).

    Run to run, in either mode: the same kernel, inputs (shapes, strides, dtypes, values), options,
    GPU model, driver, Truestar, Triton and PyTorch versions give the same output bits in every
    call and every process, with the tune cache cold, warm, cleared or written by an older version,
    and with tuning on or off. No kernel uses atomics; split K adds partials in a fixed order; and
    no choice that can change bits is made by a timing (since 2026-12-03): tuning times
    only parameters that keep the summation order (triton_backend.ORDER_FREE, each pick checked
    bitwise against the default, a cached pick with another order refused), the order setting
    parameters are the default's, a rule of the shapes and the GPU's SM count, and the library
    slot's side (Lumen's GEMM or the Triton launch) is the route rule library.covers. Across GPU
    models the default mode promises nothing (deterministic=True does, where measured).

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
    order_free="binned" rewrites them into the binned variant (bsum) instead: one pass and no
    anchor, the exact sum of the float32 terms rounded once, with other bits than osum in general
    (docs/ORDER_FREE_SUM.md, binned variant). Generated for 'cpu', 'cuda' and 'rocm'; refused on
    'metal' (TS1083). Anything else than False, True or "binned" is refused (TS1082).

    math: "default" (native exp, log, tanh, erf, rsqrt, sigmoid) or "round_once": each of those is
    evaluated in float64 by Truestar's own correctly rounded operation sequence and rounded once to
    float32, so its bits are the same on every device (docs/ROUND_ONCE.md). Triton launches of such
    kernels run with enable_fp_fusion=False. In the attention loop shape the online softmax's exp is
    round once too, its key block row sums are exact fixed point sums and 1 / l is IEEE division
    (Triton). Refused, never silently downgraded (Metal has a round once form since 2026-11-25): an
    unknown mode (TS1090), float64 buffers (TS1091), ops without a round once form (TS1092) and a
    loop shape function without one (TS1093).

    half_tables (opt in, with math="round_once"): a round once function whose input is a float16
    or bfloat16 value (a load of such a buffer, or rnd_float16 / rnd_bfloat16) is read from a
    65,536 entry table built from the float64 sequence (kernel/halftable.py, docs/ROUND_ONCE.md,
    "16 bit input tables"): the same bits as without it. True or "functions": the functions alone;
    "expressions": every largest subexpression of one 16 bit value that holds a round once function
    (GELU, SiLU), its table computed by the backend's own code for it. 'cpu' (numba) and Triton
    elementwise and row kernels; the result's ``half_tables`` dict says what was tabled. Refused
    (TS2041): another backend, another math mode, an unknown mode.

    portable_tensor_cores: float16, bfloat16 and TF32 dot products (contraction, convolution and
    attention kernels) run as exact tensor core blocks (kernel/tcexact.py, docs/PORTABLE_TC.md):
    every tensor core instruction sums integers exactly, and all rounding happens in a fixed order
    in float32, so the bits are the same on every NVIDIA generation from sm_80 on and on AMD GPUs
    (integer matrix instructions only there, docs/CROSS_VENDOR.md). Implies deterministic. Refused,
    never downgraded: a backend other than Triton (TS1330), an NVIDIA GPU below sm_80 (TS1331), a
    dot product K block outside 16 to 128 (TS1332).

    policy_invariant: every attention launch takes one config per dtype and never splits the keys,
    so a row's bits do not depend on its query count, key count or padding. Implies deterministic.

    Raises ValueError for an unknown backend and TypeError for an unknown keyword.

    Args:
        k: the Kernel.
        backend: "cuda", "rocm", "cpu" or "metal", default "cuda".
        allow_tf32: let float32 dot products use TF32, default False.
        tune: True, False or None (follow TRUESTAR_TUNE), default None.
        deterministic: make contraction results independent of the launch config, default False.
        checks: runtime check classes such as "nan,div", default None.
        check_loads: input name -> check classes applied where that input is loaded, default None.
        library: allow the library slot (Lumen's GEMM) for a float32 contraction, default False.
        order_free: turn every sum of a row reduction kernel into an order free sum, default False.
        math: "default" or "round_once", default "default".
        portable_tensor_cores: run 16 bit and TF32 dot products as exact tensor core blocks, default False.
        policy_invariant: pin attention configs per dtype, default False.
        **hidden: test and measurement hooks (``_break``, ``_sched``, ``_config``); others raise TypeError.

    Returns:
        a CompiledKernel.
    """
    of_note = None
    if order_free not in (False, True, None, "binned"):
        from .ordersum import BinnedSumError
        raise BinnedSumError(f"order_free takes False, True or 'binned', got {order_free!r} (TS1082)")
    if order_free:
        k, of_note = _order_free_kernel(k, binned=order_free == "binned")
    if backend not in _BACKENDS:
        raise ValueError(f"[TS2212] unknown backend {backend!r}; use 'cuda', 'rocm', 'cpu' or 'metal'")
    be = _BACKENDS[backend]
    from . import roundonce
    roundonce.check_mode(math)
    if math == "round_once":
        roundonce.check_kernel(k, be)
    from . import halftable
    ht_mode = halftable.check_request(half_tables, math, be)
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
    if ht_mode:
        opts["half_tables"] = ht_mode
    if portable_tensor_cores:
        from . import tcexact
        if be != "triton":
            raise tcexact.PortableTensorCoreError(
                "TS1330", f"kernel {k.name}: portable tensor cores are generated for the CUDA Triton "
                          f"backend only, not {backend!r}")
        tcexact.check_device()   # NVIDIA below sm_80: TS1331; AMD: the int8 engine everywhere
        opts["portable_tc"] = True
        deterministic = True
    if policy_invariant:
        # truestar.onpolicy: every attention launch of this kernel takes one config per dtype
        # (triton_backend.POLICY_ATTENTION), never a split KV chunk, so a row's bits do not depend
        # on its query count, key count or padding; contractions are deterministic (no cuBLAS)
        opts["policy_invariant"] = True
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
        raise TypeError(f"[TS2212] unknown compile options: {', '.join(hidden)}")
    ck, in_map, out_map = ir.canonicalize(k)
    if be == "triton" and amd is None and _f32_x3(ck, opts):
        opts["f32_x3"] = True     # float32 attention products as three float16 products (X3_SOURCE)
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
    _progress.tick()            # one kernel more: a cold compile shows as work, not a hang (truestar.progress)
    out.order_free = of_note
    if be == "triton" and amd is None and art.plan is not None and prefetch_enabled():
        try:
            lib = out._lib_form
        except Exception:  # noqa: BLE001 (the call computes it again and raises there)
            lib = True
        if lib is None:         # a kernel no library slot can take: its first call compiles Triton
            if _driver_thread is None:
                warm_triton_driver()
            from . import triton_procs
            triton_procs.need()     # enough of them grow the compile workers (triton_procs.GROW_AT)
        elif lib is not True and not _lumen_pool_started:
            _start_lumen_pool()
    out.half_tables = halftable.note(ck, be, ht_mode, art) if ht_mode else None
    if be == "triton" and amd is None and art.plan is not None and art.plan.kind == "conv":
        from ..lumen import conv as lumen_conv   # the tap conv: the Triton conv's order, same bits
        if lumen_conv.enabled():
            out = lumen_conv.route_conv(out, opts)
    if be == "triton" and amd is None and (os.environ.get("TRUESTAR_LUMEN_DECODE") == "1"
                                           or os.environ.get("TRUESTAR_LUMEN") == "1"):
        from ..lumen import decode as lumen_decode   # opt in: Lumen decode attention (docs/LUMEN.md 12)
        out = lumen_decode.route_decode(out, opts)
    if be == "triton" and amd is None and os.environ.get("TRUESTAR_LUMEN") == "1":
        from .. import lumen   # opt in: Lumen PTX for the kernels it covers (docs/LUMEN.md)
        return lumen.route(out, k, opts)
    return out


def _order_free_kernel(k: ir.Kernel, binned: bool = False):
    """(kernel, note): k with its sums made order free when it is a row reduction kernel (binned:
    the binned variant bsum, else the anchored osum)."""
    from . import triton_backend as tb
    sums = sum(1 for r in k.reduces() if r.op == "sum")
    if not sums:
        return k, {"applied": False, "sums": 0, "reason": "no sum to rewrite"}
    if any(b.dtype == "float64" for b in k.inputs) or any(o.dtype == "float64" for o in k.outputs):
        # osum is a float32 algorithm (2**-40 grid, docs/ORDER_FREE_SUM.md): a float64 island's row sum
        # keeps its exact float64 path (a policy invariant program forced it through osum and its own
        # float64 first call check refused it)
        return k, {"applied": False, "sums": sums, "reason": "float64 kernel: keeps its float64 sum"}
    try:
        kind = tb.plan(k).kind
    except tb.Unschedulable as e:
        kind = f"unschedulable ({e})"
    if kind != "tile":
        return k, {"applied": False, "sums": sums,
                   "reason": f"loop shape {kind}: only row reductions take order free sums"}
    new = ir.Kernel(k.name, [ir.Output(o.name, o.axes, ir.to_order_free(o.expr, binned), o.dtype, getattr(o, "vec", 0))
                             for o in k.outputs])
    # the sizes no input dim carries (a reduction over a symbolic batch folded with a static dim,
    # d64xB) are bound from the same rules: before (2026-12-03) the rewrite dropped them and a same
    # bits training step over a dynamic batch failed its first call with a ShapeError
    for nm, rule in (getattr(k, "derived", None) or {}).items():
        new.derive_size(nm, rule)
    note = {"applied": True, "sums": sums, "reason": ""}
    if binned:
        note["variant"] = "binned"     # the anchored note stays as it was (tests compare it whole)
    return new, note


def _sum_lengths(kernel, env: Dict[str, int], cfg=None, art=None) -> Dict[str, tuple]:
    """{output name: (terms, chunks)} of the outputs judged by verify.sum_bound: a float32 sum of a Triton
    contraction launched with a known config (``cfg``: its SPLIT_K gives the chunks), in float32 (no TF32).
    Anything else (a library launch, a convolution, TF32, the CPU loops) keeps the fixed tolerance."""
    if not cfg:
        return {}
    plan = getattr(art, "plan", None) if art is not None else None
    if art is not None and (plan is None or plan.kind != "contraction" or getattr(plan, "tf32", False)):
        return {}
    lens = {}
    for o in verify.bounded_sum_outputs(kernel):
        n = o.expr.axis.size
        n = n if isinstance(n, int) else env.get(n.name)
        if n:
            lens[o.name] = (int(n), int(cfg.get("SPLIT_K", 1)))
    return lens


def _derived_runs(k, np_in, refs, samples: int = 8):
    """{output: (rounded run, sigma)} of kernel k on these inputs (NumPy, float64): the run with every
    node rounded to float32 and the spread of ``samples`` error model runs around the float64 result
    (reference.RoundedEvaluator, reference.ErrorModelEvaluator; docs/TOLERANCE.md, The compiled executor's first call checks)."""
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
