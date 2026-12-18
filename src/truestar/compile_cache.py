"""Persistent compile cache: what a new process needs to reach its first result without compiling
or tuning again; its first call is still verified (docs/COMPILER.md, Compile cache).

Everything lives under one directory, ``TRUESTAR_CACHE_DIR`` (default ``~/.cache/truestar/kernels``)::

    triton/k_<kernel key>.py       generated kernel source (kernel/compiler.py, keyed on the kernel IR)
    triton/tune/<tune key>.json    launch config and cuBLAS choices per shape bucket (kernel/tune.py)
    triton/bin/<hash>/...          Triton's compiled binaries: TRITON_CACHE_DIR points here unless the
                                   user set it
    numba/, metal/                 the CPU and Metal backends' generated sources
    programs/<key>.json            one record per verified first call (below)

A program record holds the RESULT of a program's first call verification: the bitwise digest of its
outputs, the kernel launches it checked (kernel key, shapes, dtypes, launch config), the largest end
to end and region errors and the conditioning notes. Its key covers everything that check depends on:
the IR program with its weights (``ir.serialize.program_hash``), the compile options, the input
values, shapes and dtypes of that call, the ``update`` spec, the verify mode and device rule, the
cuDNN and matmul precision flags, the Truestar sources of the compiler, kernel and IR packages (a
content hash, not the version number), Truestar's codegen and tuning versions, torch, Triton and
CUDA versions, the installed Triton build, JAX, jaxlib and HIP versions (``truestar.toolchain``)
and the GPU.

A record never replaces the float64 verification in a new process (owner decision 2026-11-28): the
first call of a program in a process is verified against float64 even when a record for its key is
on disk. The record is then compared with what the verified call did (the kernel binaries it ran
and its output bits, or the canary's for a signature keyed record): equal, the call is reported as
rechecked (TS1355); different, TS1354 and the record is rewritten. Only a record this process has
itself verified (``checked_here``) may stand for a later first call in this process (another
compile of the same program), accepted as before on the same binaries and the same bits: that is
the one verification per process, not a skip of it.

Safe by construction: every write goes to a temporary file renamed over the target (atomic on one
file system); every record carries a format version and a sha256 of its content, and a record that
fails to parse, has another version or a wrong digest is ignored with a TS1351 warning and
rebuilt; the directory is capped (``TRUESTAR_CACHE_MAX_MB``, default 4096) by deleting the least
recently used entries (TS1352). ``TRUESTAR_COMPILE_CACHE=0`` turns the cross process reuse off
(program records, the Triton directory, tuned configs read from disk). ``truestar cache info`` and
``truestar cache clear`` show and empty it.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import warnings
import weakref
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

FORMAT = 2
DEFAULT_MAX_MB = 4096
CANARY_INT_BYTES = 1 << 20      # integer and bool inputs kept in a record for the canary, at most


class CompileCacheWarning(UserWarning):
    """A cache entry was unreadable (ignored and rebuilt) or the cache was trimmed."""


_lock = threading.Lock()
_triton_installed: Optional[str] = None
_src_digest: Optional[str] = None
# id(program): (a weak reference to the program, _identity, hash). Weak: a strong one kept every
# program compiled in the process alive, with its weights, until 65 had piled up
_hash_memo: Dict[int, Tuple[Any, tuple, str]] = {}
_trimmed = False
# keys of the program records a verified call of THIS process wrote or rechecked: only these may
# stand for a later first call in this process (kernel.compiler.clear_memory_cache forgets them,
# as a new process would not have them)
_checked_here: set = set()


def checked_here(key: str) -> bool:
    """True when a verified call of this process wrote or rechecked the record of ``key``."""
    return key in _checked_here


def mark_checked(key: str) -> None:
    """Note that a verified call of this process wrote or rechecked the record of ``key``.

    Args:
        key: the program record key.
    """
    _checked_here.add(key)


def forget_process() -> None:
    """Forget which records this process has verified (what a new process starts from)."""
    _checked_here.clear()


def enabled() -> bool:
    """False when TRUESTAR_COMPILE_CACHE is 0, off, false or no (any case), True otherwise."""
    return os.environ.get("TRUESTAR_COMPILE_CACHE", "1").strip().lower() not in ("0", "off", "false", "no")


def keying() -> str:
    """How a program record is keyed: "signature" (the default: the input shapes and dtypes, a
    hit is trusted after the canary run reproduces the recorded bits) or "inputs"
    (``TRUESTAR_COMPILE_CACHE=inputs``: the input values too, a hit only for a call on inputs a
    verified call has seen)."""
    v = os.environ.get("TRUESTAR_COMPILE_CACHE", "1").strip().lower()
    return "inputs" if v in ("inputs", "values") else "signature"


def root() -> Path:
    """The cache directory: kernel.compiler.cache_dir(), TRUESTAR_CACHE_DIR or ``~/.cache/truestar/kernels``."""
    from .kernel.compiler import cache_dir
    return cache_dir()


def programs_dir() -> Path:
    """The directory of the program records, ``programs`` under the cache root."""
    return root() / "programs"


def triton_dir() -> Path:
    """The directory for Triton's compiled binaries, ``triton/bin`` under the cache root."""
    return root() / "triton" / "bin"


def max_bytes() -> int:
    """The cache size cap in bytes: TRUESTAR_CACHE_MAX_MB (default 4096) times 2**20.

    A value that does not parse as a number falls back to 4096 MiB.
    """
    try:
        return int(float(os.environ.get("TRUESTAR_CACHE_MAX_MB", DEFAULT_MAX_MB)) * 2 ** 20)
    except ValueError:
        return DEFAULT_MAX_MB * 2 ** 20


def install_triton_dir() -> Optional[str]:
    """Point Triton's binary cache into the Truestar cache, unless the user chose a directory
    (TRITON_CACHE_DIR set) or the cache is off. Process wide: Triton reads the variable when it
    compiles. Returns the directory Triton uses for Truestar kernels, or None for its default."""
    global _triton_installed
    if not enabled():
        return os.environ.get("TRITON_CACHE_DIR")
    want = str(triton_dir())
    cur = os.environ.get("TRITON_CACHE_DIR")
    if cur is not None and cur != _triton_installed:
        return cur                      # the user's choice
    if cur != want:                     # first use, or TRUESTAR_CACHE_DIR changed since
        os.makedirs(want, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = want
        _triton_installed = want
    return want


# ----------------------------------------------------------------------------- keys


def _py_sources(top: str) -> List[str]:
    """Every ``*.py`` file under ``top`` (symbolic links to directories not followed), in the order
    ``sorted(Path(top).rglob("*.py"))`` gives: by path components, case folded where the platform
    folds case. One os.scandir walk: cheaper than the pathlib walk, which built a Path per entry."""
    found, stack = [], [top]
    while stack:
        with os.scandir(stack.pop()) as it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
                elif e.name.endswith(".py"):
                    found.append(e.path)
    found.sort(key=lambda p: os.path.normcase(p).split(os.sep))
    return found


_SOURCE_SETTLE_NS = 2_000_000_000


def source_digest() -> str:
    """sha256 over the Truestar sources a compiled program and its checks depend on (the compiler,
    kernel and IR packages), so an edit of any of them never reuses a record made before it.

    A process looks the digest up by the files' stat first (path, size, modification time in ns,
    inode: what Python itself trusts to reuse a compiled module, plus the change time), in
    ``sources/`` under the cache root; only a new stat reads and hashes the sources (about 25 ms
    of a warm start, 150 files). The memo is written only when no file changed in the last 2 s,
    so a same size rewrite inside one timestamp tick never leaves a stale digest behind.
    ``TRUESTAR_SOURCE_MEMO=0`` always reads them."""
    global _src_digest
    if _src_digest is None:
        base = Path(__file__).parent
        files = [p for pkg in ("compiler", "kernel", "ir") for p in _py_sources(str(base / pkg))]
        memo = None
        settled = False
        if os.environ.get("TRUESTAR_SOURCE_MEMO", "1").strip().lower() not in ("0", "off", "false", "no"):
            try:
                t0 = time.time_ns()
                newest = 0
                st = hashlib.sha256(b"truestar source stat v2\0")
                for p in files + [str(base / "compile_cache.py")]:
                    s = os.stat(p)
                    st.update(f"{p}\0{s.st_size}\0{s.st_mtime_ns}\0{s.st_ctime_ns}\0{s.st_ino}\n".encode())
                    newest = max(newest, s.st_mtime_ns, s.st_ctime_ns)
                # a file changed within the settle window may change again under the same stat
                # (coarse timestamps, same size rewrite in place): such a tree is never memoized
                settled = newest < t0 - _SOURCE_SETTLE_NS
                memo = root() / "sources" / (st.hexdigest()[:40] + ".txt")
                got = memo.read_text(encoding="ascii").strip()
                if len(got) == 64 and all(c in "0123456789abcdef" for c in got):
                    _src_digest = got
                    return got
            except (OSError, UnicodeDecodeError):
                pass
        h = hashlib.sha256()
        for p in files:
            h.update(os.path.relpath(p, base).replace(os.sep, "/").encode() + b"\0")
            h.update(Path(p).read_bytes())
        h.update((base / "compile_cache.py").read_bytes())
        _src_digest = h.hexdigest()
        if memo is not None and settled:
            try:
                memo.parent.mkdir(parents=True, exist_ok=True)
                tmp = memo.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(_src_digest, encoding="ascii")
                os.replace(tmp, memo)
            except OSError:
                pass
    return _src_digest


def environment(device: str) -> Dict[str, Any]:
    """The versions and hardware a program record depends on.

    Args:
        device: the compile device; for "cuda", "gpu", "rocm" or "hip" with CUDA available, the
            GPU name, compute capability, multiprocessor count and driver version are added.

    Returns:
        A dict with the record format, Truestar version, source digest, codegen and tune versions,
        torch, CUDA and Triton versions (Triton None when it is not installed), and ``toolchain``:
        the installed Triton build, JAX, jaxlib, JAX plugin and HIP versions read from their
        distributions (truestar.toolchain), so a Triton post release, a ROCm upgrade or a JAX
        upgrade never reuses a record made before it.
    """
    import torch
    from . import __version__, toolchain
    from .kernel import compiler as KC, tune
    env: Dict[str, Any] = {"format": FORMAT, "truestar": __version__, "sources": source_digest(),
                           "codegen": KC.CODEGEN_VERSION, "tune": tune.TUNE_VERSION,
                           "torch": torch.__version__, "cuda": torch.version.cuda}
    try:
        import triton
        env["triton"] = triton.__version__
    except ImportError:
        env["triton"] = None
    env["toolchain"] = toolchain.versions()
    if device in ("cuda", "gpu", "rocm", "hip") and torch.cuda.is_available():
        i = torch.cuda.current_device()
        p = torch.cuda.get_device_properties(i)
        env["gpu"] = [torch.cuda.get_device_name(i), list(torch.cuda.get_device_capability(i)),
                      int(p.multi_processor_count)]
        env["driver"] = driver_version()
    return env


_driver: List[Any] = []


def driver_version() -> Optional[int]:
    """The CUDA driver's version number (cuDriverGetVersion), or None when it cannot be read."""
    if not _driver:
        v = None
        try:
            import ctypes
            import sys
            lib = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
            n = ctypes.c_int(0)
            if lib.cuDriverGetVersion(ctypes.byref(n)) == 0:
                v = int(n.value)
        except (OSError, AttributeError):
            v = None
        _driver.append(v)
    return _driver[0]


def _identity(prog) -> tuple:
    """What must not have changed for a memoized hash to still hold: the node list and every
    weight tensor's storage and in place version counter."""
    data = getattr(prog, "param_data", {}) or {}
    return (len(prog.nodes), tuple((n, t.data_ptr(), t._version, tuple(t.shape), str(t.dtype))
                                   for n, t in sorted(data.items())))


def program_hash(prog) -> str:
    """ir.serialize.program_hash (structure and weights), memoized per Program object while its
    nodes and weights are unchanged (an in place edit of a weight bumps its version counter)."""
    hit = _hash_memo.get(id(prog))
    if hit is not None:
        ref, ident, digest = hit
        if ref() is prog and ident == _identity(prog):     # a weak reference: a dropped Program is freed
            return digest
    from .ir.serialize import program_hash as ph
    h = ph(prog)
    remember_hash(prog, h)
    return h


def remember_hash(prog, h: str) -> None:
    """Record a program hash already computed (ir.serialize.loads checked it against the file)."""
    if len(_hash_memo) > 64:
        _hash_memo.clear()
    key = id(prog)

    def gone(ref, key=key):
        # the program was freed: drop its entry (unless a newer program with the same id took it)
        hit = _hash_memo.get(key)
        if hit is not None and hit[0] is ref:
            _hash_memo.pop(key, None)
    try:
        ref = weakref.ref(prog, gone)
    except TypeError:          # an object that takes no weak reference: not memoized
        return
    _hash_memo[key] = (ref, _identity(prog), h)


def tensor_digest(ts: Iterable[Any]) -> str:
    """sha256 of dtype, shape and the bytes of every tensor (moved to the host)."""
    import torch
    h = hashlib.sha256()
    for t in ts:
        if isinstance(t, torch.Tensor):
            t = t.detach()
            h.update(f"{t.dtype}|{tuple(t.shape)}|".encode())
            c = t.cpu().contiguous()
            if c.numel():
                h.update(memoryview(c.reshape(-1).view(torch.uint8).numpy()))
        else:
            h.update(repr(t).encode())
        h.update(b";")
    return h.hexdigest()


def _cpu_acc() -> str:
    from .kernel import cpu_backend
    return cpu_backend.acc_mode()


def _split_small_m_on() -> bool:
    """lumen.gemm_f32.split_small_m_on, read here without importing Lumen (about 23 ms of a warm
    start): on for on/1, off for off/0/unset, and any other value counts as on (it is refused at
    the GEMM, not here)."""
    v = os.environ.get("TRUESTAR_LUMEN_SPLIT_SMALL_M", "off").strip().lower()
    return v not in ("off", "0", "")


def _split_all_m_on() -> bool:
    try:
        from .lumen.gemm_f32 import split_all_m_on
        return split_all_m_on()
    except Exception:  # noqa: BLE001 (a bad value is refused at the GEMM, not here)
        return True


def _hopper_mma_on() -> bool:
    from . import hopper_mma
    return hopper_mma.enabled()


def _flag(module: str, name: str, default: Any) -> Any:
    """A module level flag of ``truestar.<module>`` (a measurement hook that tests set with
    monkeypatch.setattr; environment switches until 0.7), read without importing the module: one
    that is not imported yet still has its default."""
    import sys
    mod = sys.modules.get("truestar." + module)
    return default if mod is None else getattr(mod, name, default)


def _off(module: str, name: str) -> Optional[str]:
    """A True by default flag as the key held it when it was an environment switch: None (unset) on,
    "0" off, so a record made with the default keeps its key."""
    return None if _flag(module, name, True) else "0"


def _one(module: str, name: str) -> str:
    """A True by default flag as the key held it when the switch read as "1" when unset."""
    return "1" if _flag(module, name, True) else "0"


def _word(module: str, name: str) -> Optional[str]:
    """A word flag ("1" by default) as the key held it when it was an environment switch read as
    unset by default: None at "1", the word otherwise."""
    v = str(_flag(module, name, "1"))
    return None if v == "1" else v


def _flags() -> Dict[str, Any]:
    import torch
    from .kernel import verify
    # TRUESTAR_VERIFY_HEADROOM_MB is not here (2026-12-01): it only decides whether a check's float64
    # run fits beside the program on its GPU (runtime.gpu_room), the same math on either side, and the
    # unset default already moves checks with the free memory of the moment; keyed, every other
    # headroom value was a needless miss (tests/test_compile_cache.py)
    return {"verify_device": verify.verify_device(), "gpu_mb": os.environ.get("TRUESTAR_VERIFY_GPU_MB"),
            "cudnn": [torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark,
                      torch.backends.cudnn.deterministic, torch.backends.cudnn.allow_tf32],
            "matmul": str(torch.get_float32_matmul_precision()),
            # the library slot is Lumen's float32 GEMM since Lumen's float32 GEMM became the default (cuBLAS before 2026-11-28, Triton
            # only until gemm32): a record from an older slot is never reused
            "library": "lumen",
            # Lumen tile kernels on or off
            "lumen": "on" if os.environ.get("TRUESTAR_LUMEN", "0") == "1" else "off", "tune": os.environ.get("TRUESTAR_TUNE"),
            # Lumen decode attention on or off (lumen/decode.py): other kernels than the Triton decode, other bits
            "lumen_decode": "on" if os.environ.get("TRUESTAR_LUMEN_DECODE", "0") == "1" else "off",
            # the small M split order of the strict float32 GEMM (lumen/gemm_f32.py): other bits and
            # another workspace; keyed only when on, so every record made with it off keeps its key
            **({"lumen_split_small_m": "on"} if _split_small_m_on() else {}),
            # the split order at every M (lumen/gemm_f32.py): other bits, keyed only when on
            **({"lumen_split_all_m": "on"} if _split_all_m_on() else {}),
            # sm_90 dots on Triton's wgmma instead of mma.sync (hopper_mma): other bits there; keyed
            # only when on, so every record made with the default keeps its key
            **({"hopper_wgmma": "on"} if not _hopper_mma_on() else {}),
            # kernels with several outputs on, off or forced: another set of kernels (compiler/lower.py)
            "multi_output": _word("compiler.lower", "MULTI_OUTPUT"),
            # the CPU loop nests on or off: on, a CPU program groups an optimizer update into one kernel
            "cpu_tile": _off("kernel.cpu_backend", "TILE"),
            # padded feeds on or off: another set of CPU kernels, the same bits (compiler/lower.py _pad_feeds)
            "cpu_pad_feed": _off("compiler.lower", "CPU_PAD_FEED"),
            # 1 x 1 conv weights in blocks on or off: other CPU kernels, the same bits (compiler/conv_rules.py)
            "cpu_ds_blocks": _off("compiler.conv_rules", "CPU_DS_BLOCKS"),
            # the CPU max pool form on or off: another CPU kernel, the same bits (kernel/cpu_backend.py emit_pool)
            "cpu_pool": _off("kernel.cpu_backend", "POOL"),
            # the CPU contraction contract (kernel/cpu_backend.acc_mode): float32 accumulators (the
            # default) or the float64 contract, other kernels and other bits
            "cpu_acc": _cpu_acc(),
            "attention_lse": os.environ.get("TRUESTAR_ATTENTION_LSE"),
            # float32 attention products: split float16 (x3, default) or IEEE FMA, other kernels and bits
            "attention_f32": os.environ.get("TRUESTAR_ATTENTION_F32"),
            # view fusion and row outputs on or off: another set of kernels (compiler/lower.py)
            "view_fusion": _word("compiler.lower", "VIEW_FUSION"),
            "row_outputs": _word("compiler.lower", "ROW_OUTPUTS"),
            "fuse_skip": os.environ.get("TRUESTAR_FUSE_SKIP"),
            "row_joins": {"auto": None, "on": "1", "off": "0"}.get(_flag("compiler.lower", "ROW_JOINS", "auto"), "?"),
            "row_fusion": os.environ.get("TRUESTAR_ROW_FUSION"),
            # default on (2026-11-29): unset reads as "1", so programs cached when unset meant off miss
            "native_conv_grad": os.environ.get("TRUESTAR_NATIVE_CONV_GRAD", "1"),
            # opt in Winograd input gradient: another kernel and another order of the sums
            "conv_winograd": os.environ.get("TRUESTAR_CONV_WINOGRAD", "0"),
            # 2026-11-30 defaults on, unset read as "1": reductions over merged dims, the channels last
            # weight gradient and the pool winners kernel give other plans than with each off
            "reduce_merge": os.environ.get("TRUESTAR_REDUCE_MERGE", "1"),
            "wgrad_cl": os.environ.get("TRUESTAR_WGRAD_CL", "1"),
            "rowsums": os.environ.get("TRUESTAR_ROWSUMS", "1"),
            "rowfold": os.environ.get("TRUESTAR_ROWFOLD", "1"),
            "pool_winners": _one("compiler.conv_rules", "POOL_WINNERS"),
            # layout chains over a stored result composed into one strided view: other layout steps
            "layout_compose": _one("compiler.layout_chain", "COMPOSE"),
            # a stored result in the dim order its layout readers view, a view chain stored at its
            # copying reshape: other layout steps and kernels
            "source_order": _one("compiler.layout_chain", "SOURCE_ORDER"),
            "cast_order": _one("compiler.layout_chain", "CAST_ORDER"),
            # zero padded sums of dq, dk and dv read as a view of the stacked result: other steps
            "zero_cat_view": _one("compiler.layout_chain", "ZERO_CAT_VIEW"),
            # 16 bit batch norm results under CUDA autocast (default on, unset reads as "1"): another
            # program, so a cached float32 result program never serves the 16 bit one
            "bn_low_result": os.environ.get("TRUESTAR_BN_LOW_RESULT", "1"),
            # float32 x3 attention backward on the stored score gradient schedule: other bits
            "attention_x3_stored": os.environ.get("TRUESTAR_ATTENTION_X3_STORED", "1"),
            # the attention backward's one pass visit order (opt in): another kernel, a dq workspace
            "attention_bwd_order": os.environ.get("TRUESTAR_ATTENTION_BWD_ORDER", "two"),
            "ce_grad_cast": _one("compiler.layout_chain", "CE_GRAD_CAST"),
            "view_store": _one("compiler.lower", "VIEW_STORE"),
            "scatter_order": os.environ.get("TRUESTAR_SCATTER_ORDER", "position"),
            # decode step fusions (twin contractions, row statistic prologues): another set of kernels
            "decode_fusion": os.environ.get("TRUESTAR_DECODE_FUSION"),
            # linear attention decode: the one step kernel (fast) or the chunk kernels (trainer), other bits
            "linattn_decode": os.environ.get("TRUESTAR_LINATTN_DECODE") or "fast",
            # IR lowering choices (ir/attention_grad.py, ir/fused_ce.py): another set of ops, other bits
            "fused_attention_grad": "on" if _flag("ir.attention_grad", "ENABLED", True) else "off",
            "pw_grad16": "on" if _flag("ir.autodiff", "PW_GRAD16", False) else "off",
            "linear_ce": "on" if _flag("ir.fused_ce", "LINEAR", True) else "off",
            # which tuning candidates finish decides the launch config (the order free parameters only
            # since 2026-12-03, R21-H4, so not the bits; kept in the key so records stay comparable)
            "tune_budget": os.environ.get("TRUESTAR_TUNE_BUDGET"), "tune_workers": os.environ.get("TRUESTAR_TUNE_WORKERS"),
            # contraction tiles of the frozen K walk or of before 2026-11-28 (kernel/triton_backend.py)
            "frozen_walk": "on" if _flag("kernel.triton_backend", "FROZEN_WALK", True) else "off",
            # grouped kernels or one cuBLAS matmul per expert (moe/routed.py)
            "moe_method": os.environ.get("TRUESTAR_MOE_METHOD", "").strip().lower() or "tiles",
            # Metal backend (cannot run off a Mac): every choice that picks another kernel, keyed as set
            "metal": [os.environ.get(k) for k in ("TRUESTAR_METAL_SIMDGROUP", "TRUESTAR_METAL_ATTENTION")]
            + [None if v is None else str(v) for v in (_flag("kernel.metal_backend", "ATT_GROUP_PICK", None),
                                                       _flag("kernel.metal_backend", "ATT_TILE_PICK", None))],
            # the optimizer update inside the weight gradient kernel on or off (compiler/lower.py)
            "wgrad_update": _word("compiler.lower", "WGRAD_UPDATE"),
            # 16384, the default, keyed as unset (as before 0.7)
            "wgrad_fuse_max_k": (None if _flag("compiler.lower", "WGRAD_FUSE_MAX_K", 16384) == 16384
                                 else str(_flag("compiler.lower", "WGRAD_FUSE_MAX_K", 16384))),
            "conv_tail": _word("compiler.lower", "CONV_TAIL"),
            # programmatic dependent launch: other launches, other kernel binaries (kernel/compiler.py)
            "pdl": "1" if _flag("kernel.compiler", "PDL", False) else None}


def input_signature(inputs: Iterable[Any]) -> List[Any]:
    """dtype and shape of every input (the values are not part of it)."""
    import torch
    return [[str(t.dtype), list(t.shape)] if isinstance(t, torch.Tensor) else repr(t) for t in inputs]


def verify_key(cp, inputs, update: Dict[int, int], mode: str, keyed: str = "inputs") -> Optional[str]:
    """The program record key of this first call, or None when it may not be cached. ``keyed``:
    "signature" (shapes and dtypes of the inputs) or "inputs" (their values too)."""
    o = cp.opts
    if not enabled() or o.hidden or o.checks:
        return None
    text = json.dumps({"env": environment(o.device), "program": program_hash(cp.program),
                       "opts": repr(o), "verify": mode, "update": sorted(update.items()),
                       "end_to_end": [getattr(cp, "end_to_end", "auto"), "noise3"],   # noise3: winners, routes
                       "flags": _flags(), "keyed": keyed,
                       "inputs": input_signature(inputs) if keyed == "signature" else tensor_digest(inputs),
                       "budget": [cp.memory_budget, cp.memory_dims, cp.recompute]},
                      sort_keys=True, default=repr)
    return hashlib.sha256(text.encode()).hexdigest()[:40]


# ----------------------------------------------------------------------------- canary
#
# A signature keyed record written or rechecked by this process is trusted on a later first call
# in this process with other input values only after a canary run (a record from another process
# is never trusted: the call is verified, then the canary is compared): the program, run without checks on inputs made from the record (floating inputs generated
# from their position by integer arithmetic, integer and bool inputs as the verified call had
# them), must launch exactly the recorded kernel binaries and give exactly the recorded output
# bits. Programs whose behaviour could depend on the canary's made up float values beyond the
# bits (control flow regions, sampling ops that require valid probabilities, float values turned
# into integers that could index memory) are keyed on their input values instead. So are programs
# that take decisions on float values (a comparison, an argmax, a max pool winner, a topk route):
# their verdict adjudicates the decisions of the call it judged, near ties and far flips, and says
# nothing about the decisions other values lead to.

_SAMPLING_OPS = frozenset({"multinomial", "bernoulli", "searchsorted", "bucketize", "histc", "nonzero",
                           "unique"})
_INDEX_FROM_FLOAT_OK = frozenset({"argmax", "argmin", "topk", "sort", "argsort"})
# ops with float leaves that are not values but parameters of a packed format (a quantized weight's
# scales, a quantized KV cache's scales): the canary's made up floats in [-1, 1) make negative scales
# and overflowing outputs there, which hide a changed implementation, so such a program is keyed on
# its input values
_PACKED_LEAF_OPS = frozenset({"quant_linear", "kvq_attention"})
# ops whose result is an order of float values (which element is first, largest, or where a value
# falls): a record made on one input's order says nothing about another's, so a program with one
# on float inputs is keyed on its input values (torch's argsort, msort, kthvalue and median import
# as sort or topk; the names that are not IR ops are listed so a later op of that name is covered)
ORDER_OPS = frozenset({"sort", "argsort", "msort", "argmax", "argmin", "topk", "kthvalue", "median",
                       "searchsorted", "bucketize", "unique"})


def canary_ok(prog, inputs, kinds) -> bool:
    """True when a signature keyed record (with a canary) may stand for this program and call."""
    import torch
    from .compiler.lower import kind_of
    from .compiler.runtime import _DECISION_OPS, _ONE_INPUT_DECISION_OPS
    decisions = frozenset(_DECISION_OPS + _ONE_INPUT_DECISION_OPS) | ORDER_OPS
    ints = 0
    for t, k in zip(inputs, kinds):
        if not isinstance(t, torch.Tensor):
            return False
        if k != "f":
            ints += t.numel() * t.element_size()
    if ints > CANARY_INT_BYTES:
        return False
    for n in prog.nodes:
        if n.op in _SAMPLING_OPS or n.op in _PACKED_LEAF_OPS:
            return False
        if n.op in decisions and any(x is not None and kind_of(x.type.dtype) == "f" for x in n.inputs):
            return False          # the verdict depends on the values: judged again for every new input
        if any(type(a).__name__ == "Program" for a in n.attrs.values()):
            return False          # a control flow region: a made up value could change the trip count
        if n.op in _INDEX_FROM_FLOAT_OK:
            continue
        if any(kind_of(o.type.dtype) == "i" for o in n.outputs) and \
                any(x is not None and kind_of(x.type.dtype) == "f" for x in n.inputs):
            return False          # a float turned into an integer (a cast that could feed an index)
    return True


def pack_ints(inputs, kinds) -> Dict[str, str]:
    """The integer and bool inputs of this call, as base64 of their bytes (host order)."""
    import base64
    import torch
    out = {}
    for i, (t, k) in enumerate(zip(inputs, kinds)):
        if k != "f":
            c = t.detach().cpu().contiguous()
            out[str(i)] = base64.b64encode(c.reshape(-1).view(torch.uint8).numpy().tobytes()).decode()
    return out


def canary_inputs(args, kinds, ints: Dict[str, str]) -> List[Any]:
    """Fresh tensors with the shapes, dtypes and devices of ``args``: floating ones filled from
    their element index by integer arithmetic (the same values on every run, no random number
    generator involved, every value in [-1, 1)), integer and bool ones from ``ints``."""
    import base64
    import torch
    out = []
    for i, (t, k) in enumerate(zip(args, kinds)):
        if k != "f":
            raw = base64.b64decode(ints[str(i)])
            buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8) if raw else torch.empty(0, dtype=torch.uint8)
            out.append(buf.view(t.dtype).reshape(t.shape).to(t.device))
            continue
        n = t.numel()
        if t.device.type != "cpu" and n <= _HOST_CANARY and t.dtype in (
                torch.float32, torch.float64, torch.float16, torch.bfloat16):   # host and device round alike
            # the same values made on the host and copied over once: a few small integer kernels
            # on the device cost more than the arithmetic (each is loaded on its first use)
            import numpy as np
            v = (np.arange(n, dtype=np.int64) * 2654435761 + 97 * (i + 1)) % 4093
            val = (v.astype(np.float32) - np.float32(2046.0)) / np.float32(2048.0)
            out.append(torch.from_numpy(val).to(t.dtype).reshape(t.shape).to(t.device))
            continue
        idx = torch.arange(n, dtype=torch.int64, device=t.device)
        v = (idx * 2654435761 + 97 * (i + 1)) % 4093       # a prime: no period of a power of two size
        val = (v.to(torch.float32) - 2046.0) / 2048.0         # exact in float32, in [-1, 1)
        out.append(val.to(t.dtype).reshape(t.shape))
    return out


_HOST_CANARY = 1 << 24      # canary tensors up to this many elements are made on the host
_HOST_PRINT = 1 << 22       # tensors up to this many elements are fingerprinted on the host


def _host_pair(t) -> List[int]:
    """fingerprint's two sums for one tensor, computed on the host: the same integers (the device
    sums wrap modulo 2^64 as int64; here uint64 wraps and the result is read back as signed)."""
    import numpy as np
    import torch
    flat = t.detach().reshape(-1).cpu()
    if t.dtype == torch.bool:
        b = flat.to(torch.uint8).numpy().astype(np.int64)
    else:
        b = flat.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[flat.element_size()]
                      ).numpy().astype(np.int64)
    w = np.arange(b.size, dtype=np.int64)
    bu = b.view(np.uint64)
    with np.errstate(over="ignore"):
        s1 = int(np.sum(bu * (2 * w + 1).view(np.uint64), dtype=np.uint64))
        s2 = int(np.sum(bu * ((w * 40503) % 65536 * 2 + 1).view(np.uint64), dtype=np.uint64))
    return [x - (1 << 64) if x >= 1 << 63 else x for x in (s1, s2)]


_FP_CHUNK = 1 << 22


def fingerprint(ts: Iterable[Any]) -> str:
    """A fingerprint of the bits of every tensor, computed on the tensor's own device: dtype,
    shape and two position weighted sums of the bit patterns (integers, exact, modulo 2^64, so
    the order of the reduction does not matter). Any single element that differs changes both
    sums (the weights are odd). Only the sums travel to the host."""
    import torch
    heads: List[str] = []
    sums: List[Any] = []          # one int64 pair per nonempty tensor, still on its device
    for t in ts:
        if not isinstance(t, torch.Tensor):
            heads.append(repr(t))
            continue
        t = t.detach()
        heads.append(f"{t.dtype}|{tuple(t.shape)}")
        flat = t.contiguous().reshape(-1)
        if not flat.numel():
            continue
        if flat.numel() <= _HOST_PRINT:
            sums.append(_host_pair(flat))
            continue
        if t.dtype == torch.bool:
            bits = flat.to(torch.uint8)
        else:
            bits = flat.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[flat.element_size()])
        acc = None
        for s in range(0, bits.numel(), _FP_CHUNK):
            b = bits[s:s + _FP_CHUNK].to(torch.int64)
            w = torch.arange(s, s + b.numel(), dtype=torch.int64, device=b.device)
            pair = torch.stack(((b * (2 * w + 1)).sum(), (b * ((w * 40503) % 65536 * 2 + 1)).sum()))
            acc = pair if acc is None else acc + pair
        sums.append(acc)
    h = hashlib.sha256("\n".join(heads).encode())
    if sums:            # one read back for all the device sums
        dev = [s for s in sums if not isinstance(s, list)]
        got = iter(torch.stack([s.to(dev[0].device) for s in dev]).tolist() if dev else ())
        h.update(repr([s if isinstance(s, list) else next(got) for s in sums]).encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- records


def _digest(body: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _warn(msg: str) -> None:
    warnings.warn(f"[TS1351] truestar compile cache: {msg}; ignored, it is rebuilt", CompileCacheWarning,
                  stacklevel=4)


def load(key: str) -> Optional[Dict[str, Any]]:
    """The record for key, or None (missing; or unreadable: warned TS1351, counted, deleted)."""
    got = load_sealed(key)
    return None if got is None else got[0]


def load_sealed(key: str) -> Optional[Tuple[Dict[str, Any], bool]]:
    """(the record for key, whether its seal holds), or None as for ``load``. The seal is the keyed
    hash of the body with this machine's receipt key (``seal``): False when the record has none,
    another one, or the key cannot be read; only a sealed record's check receipt is reused."""
    path = programs_dir() / f"{key}.json"
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    try:
        rec = json.loads(raw.decode("utf-8"))
        if not isinstance(rec, dict):
            raise ValueError("not a JSON object")
        if rec.get("format") != FORMAT:
            raise ValueError(f"format {rec.get('format')!r}, expected {FORMAT}")
        body = rec.get("body")
        if not isinstance(body, dict) or body.get("key") != key:
            raise ValueError("key does not match the file name")
        if rec.get("digest") != _digest(body):
            raise ValueError("digest mismatch (edited or truncated)")
    except (ValueError, UnicodeDecodeError) as e:
        stats.rejected += 1
        _warn(f"record {path} is unreadable ({e})")
        try:
            path.unlink()
        except OSError:
            pass
        return None
    try:
        os.utime(path)                  # least recently used order for trim()
    except OSError:
        pass
    s = rec.get("seal")
    want = seal(body)
    if not s or want is None:
        return body, False
    import hmac
    return body, hmac.compare_digest(str(s), want)


def store(key: str, body: Dict[str, Any]) -> None:
    """Write the record of ``key`` atomically (temporary file, then replace) and trim the cache once.

    The body is stored with ``key`` and a ``created`` time added, wrapped with the format version,
    the sha256 of the body and its seal (the keyed hash with this machine's receipt key, when that
    key can be read).

    Args:
        key: the program record key, also the file name.
        body: the record content.
    """
    d = programs_dir()
    d.mkdir(parents=True, exist_ok=True)
    body = dict(body, key=key, created=time.time())
    rec = {"format": FORMAT, "body": body, "digest": _digest(body)}
    s = seal(body)
    if s is not None:
        rec["seal"] = s
    path = d / f"{key}.json"
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
    replace(tmp, path)
    stats.stores += 1
    trim_once()


def replace(tmp: Path, path: Path, tries: int = 20) -> None:
    """os.replace, retried: on Windows replacing a file that another process has open for reading
    (a concurrent load of the same record) fails with PermissionError for that moment."""
    for i in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == tries - 1:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            time.sleep(0.005 * (i + 1))


class Stats:
    """Counters of this process's compile cache use: hits, misses, rejected, stores, mismatched,
    evicted, rechecks, reused and refused receipts.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        """Set every counter to 0."""
        self.hits = self.misses = self.rejected = self.stores = self.mismatched = 0
        self.evicted = 0
        self.rechecks = 0       # a record from another process, verified again and found equal
        self.reused = 0         # a check receipt of another process reused (TS1356)
        self.receipt_refused = 0   # a receipt whose seal failed: the call was checked again (TS1357)


# ----------------------------------------------------------------------------- check receipts
#
# Owner decision 2026-12-10: the float64 check runs on the first ever call per exact key; a later
# process reuses the stored result (the check receipt) instead of checking again. The key is the
# record key above (the program with its weights, the compile options and switches, the input
# signature or values, the GPU model and its driver, the stack: Truestar's sources, torch, CUDA,
# Triton and the rest of truestar.toolchain) plus the sha256 of every kernel binary the checked
# call launched, which the reusing process compares with the binaries its own run launched. The
# receipt is sealed with a keyed hash (HMAC SHA256) under a key kept outside the cache directory;
# a receipt whose seal fails (edited, written by another machine, no key) or that cannot be read
# is never reused: the call is checked again and a new receipt written. TRUESTAR_RECHECK=1 checks
# every first call of a new process again, as before this decision (TS1355).

RECEIPT_VERSION = 1
RECEIPT_KEY_BYTES = 32
_seal_keys: Dict[str, Optional[bytes]] = {}


def recheck_forced() -> bool:
    """True when TRUESTAR_RECHECK is 1, on, true or yes (any case): no receipt is reused."""
    return os.environ.get("TRUESTAR_RECHECK", "0").strip().lower() in ("1", "on", "true", "yes")


def receipt_key_path() -> Path:
    """The file of this machine's receipt key: TRUESTAR_RECEIPT_KEY_FILE, else
    ``~/.config/truestar/receipt.key``. Outside the cache directory on purpose, so a cache directory
    copied or edited elsewhere cannot carry a valid seal."""
    p = os.environ.get("TRUESTAR_RECEIPT_KEY_FILE")
    return Path(p) if p else Path.home() / ".config" / "truestar" / "receipt.key"


def _seal_key() -> Optional[bytes]:
    """The receipt key (RECEIPT_KEY_BYTES random bytes), made on first use with owner only
    permissions; None when it cannot be read or made, or has another size (then nothing is sealed
    and no receipt is reused)."""
    path = receipt_key_path()
    k = str(path)
    if k in _seal_keys:
        return _seal_keys[k]
    key = None
    try:
        try:
            key = path.read_bytes()
        except FileNotFoundError:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
            except FileExistsError:       # another process made it this moment
                key = path.read_bytes()
            else:
                with os.fdopen(fd, "wb") as f:
                    f.write(os.urandom(RECEIPT_KEY_BYTES))
                key = path.read_bytes()
    except OSError:
        key = None
    if key is not None and len(key) != RECEIPT_KEY_BYTES:
        key = None
    _seal_keys[k] = key
    return key


def seal(body: Dict[str, Any]) -> Optional[str]:
    """HMAC SHA256 of the record body under this machine's receipt key, or None without a key."""
    key = _seal_key()
    if key is None:
        return None
    import hmac
    return hmac.new(key, json.dumps(body, sort_keys=True).encode(), hashlib.sha256).hexdigest()


def make_receipt(env: Dict[str, Any], program: str, binaries: Iterable[str]) -> Dict[str, Any]:
    """The check receipt stored in a record: the date the check ran (UTC), the GPU, its driver, the
    stack, the program digest and the sorted sha256 of the kernel binaries the checked run launched.

    Args:
        env: ``environment(device)`` of the checking process.
        program: the program digest (``program_hash``).
        binaries: the binary digests (truestar._binsink).
    """
    import datetime
    stack = {k: env.get(k) for k in ("format", "truestar", "sources", "codegen", "tune", "torch", "cuda",
                                     "triton", "toolchain")}
    return {"version": RECEIPT_VERSION,
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "gpu": env.get("gpu"), "driver": env.get("driver"), "stack": stack, "program": program,
            "binaries": sorted(binaries)}


def receipt_refusal(body: Dict[str, Any], sealed: bool, env: Dict[str, Any], program: str) -> Optional[str]:
    """Why the check receipt of ``body`` may not stand for this call's check, or None when it may.

    Args:
        body: the record body.
        sealed: whether its seal holds (``load_sealed``).
        env: ``environment(device)`` of this process.
        program: this program's digest.
    """
    if recheck_forced():
        return "TRUESTAR_RECHECK=1"
    r = body.get("receipt")
    if not isinstance(r, dict) or r.get("version") != RECEIPT_VERSION:
        return "the record carries no check receipt"
    if not sealed:
        return "the receipt's seal does not hold (edited, made on another machine, or no receipt key)"
    if r.get("program") != program:
        return "the program digest differs"
    if r.get("gpu") != env.get("gpu"):
        return "the GPU model differs"
    if r.get("driver") != env.get("driver"):
        return "the driver differs"
    if r.get("stack") != make_receipt(env, program, ())["stack"]:
        return "the stack differs"
    bins = r.get("binaries")
    if not isinstance(bins, list) or any(not isinstance(b, str) or b.startswith("unknown:") for b in bins):
        return "a kernel binary of the checked call has no digest"
    return None


def receipt_warn(reason: str, key: str) -> None:
    """TS1357: a check receipt was found but refused for its seal; the call is checked again."""
    stats.receipt_refused += 1
    warnings.warn(f"[TS1357] truestar check receipt {key[:12]}: {reason}; the first call was checked against "
                  f"float64 again and a new receipt written", CompileCacheWarning, stacklevel=4)


stats = Stats()


# ----------------------------------------------------------------------------- size cap and CLI


def _entries(base: Path) -> List[Tuple[float, int, Path]]:
    """(last use, bytes, path) per evictable entry: every file outside triton/bin and every
    directory of Triton's (one compiled kernel each)."""
    out: List[Tuple[float, int, Path]] = []
    if not base.exists():
        return out
    tb = base / "triton" / "bin"
    for dirpath, dirnames, filenames in os.walk(base):
        p = Path(dirpath)
        if p == tb:
            for dn in dirnames:
                q = p / dn
                size, last = 0, 0.0
                for f in q.iterdir():
                    try:
                        s = f.stat()
                    except OSError:
                        continue
                    size += s.st_size
                    last = max(last, s.st_mtime, s.st_atime)
                out.append((last, size, q))
            dirnames[:] = []
            continue
        for fn in filenames:
            f = p / fn
            try:
                s = f.stat()
            except OSError:
                continue
            out.append((max(s.st_mtime, s.st_atime), s.st_size, f))
    return out


def info() -> Dict[str, Any]:
    """Summary of the cache for ``truestar cache info``.

    Returns:
        A dict with the directory, whether the cache is enabled, the Triton binary directory, the
        total and maximum bytes, the record format, the count and bytes per entry kind (programs,
        program images, triton binaries, tuned configs, kernel sources) and near_cap (at least 90% of the cap); near
        the cap, hint says how to trim it.
    """
    base = root()
    ents = _entries(base)
    kinds: Dict[str, List[int]] = {}
    for _, size, p in ents:
        rel = p.relative_to(base).as_posix()
        k = ("programs" if rel.startswith("programs/") else "program images" if rel.startswith("images/")
             else "triton binaries" if rel.startswith("triton/bin/")
             else "tuned configs" if rel.startswith("triton/tune/") else "kernel sources")
        n = kinds.setdefault(k, [0, 0])
        n[0] += 1
        n[1] += size
    total, cap = sum(s for _, s, _ in ents), max_bytes()
    doc = {"dir": str(base), "enabled": enabled(), "triton_binaries": os.environ.get("TRITON_CACHE_DIR") or (str(triton_dir()) if enabled() else None),
           "bytes": total, "max_bytes": cap, "format": FORMAT,
           "entries": {k: {"count": v[0], "bytes": v[1]} for k, v in sorted(kinds.items())},
           "near_cap": near_cap(total, cap)}
    if doc["near_cap"]:
        doc["hint"] = near_cap_line(total, cap)
    return doc


NEAR_CAP = 0.9      # the fraction of the cap trim() brings the cache under; at or above it, info says so


def near_cap(total: int, cap: int) -> bool:
    """True when the cache holds at least NEAR_CAP (90%) of its cap, the level a trim brings it under."""
    return cap > 0 and total >= NEAR_CAP * cap


def near_cap_line(total: int, cap: int) -> str:
    """The one line truestar cache info prints on stderr when the cache is near its cap."""
    return (f"the compile cache is near its cap: {total / 2 ** 20:.0f} of {cap / 2 ** 20:.0f} MiB; "
            f"`truestar cache trim` deletes the least recently used entries (TRUESTAR_CACHE_MAX_MB sets the cap)")


def _remove(p: Path) -> None:
    import shutil
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    else:
        try:
            p.unlink()
        except OSError:
            pass


def trim(limit: Optional[int] = None) -> int:
    """Delete least recently used entries until the cache is under 90% of its cap (when over the
    cap). Returns the number of entries deleted."""
    limit = max_bytes() if limit is None else limit
    ents = _entries(root())
    total = sum(s for _, s, _ in ents)
    if total <= limit:
        return 0
    n = 0
    for last, size, p in sorted(ents, key=lambda e: e[0]):
        if total <= 0.9 * limit:
            break
        _remove(p)
        total -= size
        n += 1
    stats.evicted += n
    warnings.warn(f"[TS1352] truestar compile cache over {limit / 2 ** 20:.0f} MiB: deleted the {n} least "
                  f"recently used entries", CompileCacheWarning, stacklevel=3)
    return n


def trim_once() -> None:
    """trim() at most once per process (a directory walk), after the first record is written."""
    global _trimmed
    with _lock:
        if _trimmed:
            return
        _trimmed = True
    trim()


def clear() -> int:
    """Delete the whole cache directory's content. Returns the number of entries deleted."""
    from .kernel import compiler as KC
    ents = _entries(root())
    for _, _, p in ents:
        _remove(p)
    KC.clear_memory_cache()
    return len(ents)
