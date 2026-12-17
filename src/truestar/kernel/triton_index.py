"""A direct index from a generated kernel's compile request to the Triton binary already built for it.

On a cache hit Triton's own compile() still computes its cache key first, and that key starts
with ``triton_key()``: a sha256 of every file of Triton's compiler, backends and language
packages and of the whole libtriton binary, about 80 ms per process on Windows and more where
libtriton is larger. A restarted process that only loads binaries pays it for nothing.

This module wraps the ``compile`` of each JITFunction in a generated Truestar kernel module
(kernel/compiler.py loads them). The wrapper keys a request on everything Triton's key covers,
with the Triton install identified by the path, size and modification time of exactly the files
triton_key() reads (a stat each, not a read): the Triton version, the target, the kernel's name,
signature, constants and attributes, the compile options, Triton's cache invalidating
environment variables and the sha256 of the generated module's source (the kernel and every
helper it calls). A known request loads its binary straight from Triton's cache directory
(``triton.compiler.CompiledKernel``, exactly what Triton's compile() returns on its own hit); an
unknown one goes through Triton's compile() and its result directory is recorded. Anything
unexpected (a missing file, another Triton layout, TRITON_CACHE_DIR changed after the kernel was
indexed) takes Triton's own path. A Triton cache directory the user chose is indexed as the
Truestar managed one is (index_for). ``TRUESTAR_COMPILE_CACHE=0`` turns it off with the rest of the cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_lock = threading.Lock()
_install: Optional[str] = None
_portable: Optional[str] = None
_memo: Dict[Tuple[str, str], Dict[str, Any]] = {}     # (index directory, request key): record


class Stats:
    """Counters of the Triton index: hits, misses and fallbacks."""
    def __init__(self):
        self.hits = self.misses = self.fallbacks = 0


stats = Stats()


def _install_ids() -> None:
    """One walk over the files triton_key() hashes: a local id (path, size and mtime, for this
    install's index) and a portable one (relative path and size, for the shipped library, whose
    binaries were built from another copy of the same wheel)."""
    global _install, _portable
    import sysconfig

    import triton
    base = Path(triton.__file__).parent
    h = hashlib.sha256(f"{triton.__version__}|{base}".encode())
    hp = hashlib.sha256(f"{triton.__version__}".encode())
    files = [base / "runtime" / "cache.py"]
    for sub in ("compiler", "backends", "language"):
        for dirpath, dirnames, filenames in os.walk(base / sub):
            dirnames.sort()
            files += [Path(dirpath) / f for f in sorted(filenames) if f.endswith(".py")]
    ext = sysconfig.get_config_var("EXT_SUFFIX").split(".")[-1]
    files.append(base / "_C" / f"libtriton.{ext}")
    for f in files:
        s = f.stat()
        rel = f.relative_to(base).as_posix()
        h.update(f"{rel}|{s.st_size}|{s.st_mtime_ns};".encode())
        hp.update(f"{rel}|{s.st_size};".encode())
    _portable = hp.hexdigest()
    _install = h.hexdigest()


def install_fingerprint() -> str:
    """sha256 over (path, size, mtime) of the files triton_key() hashes, and Triton's version."""
    if _install is None:
        _install_ids()
    return _install


def portable_fingerprint() -> str:
    """sha256 over (relative path, size) of the files triton_key() hashes, and Triton's version."""
    if _portable is None:
        _install_ids()
    return _portable


def _index_dir(triton_dir: str) -> Path:
    return Path(triton_dir).parent / "index"


def index_for(triton_dir: Optional[str]) -> Optional[Path]:
    """The index directory serving Triton's binary cache ``triton_dir``, or None (not indexed: no
    TRITON_CACHE_DIR, or the compile cache is off). The Truestar managed cache keeps its index next
    to it (``triton/index``). A directory the user chose (TRITON_CACHE_DIR set before Truestar
    pointed it into its cache) is indexed too, under the Truestar cache (``triton/index_user/<id>``,
    the id a sha256 of the directory's absolute path): its binaries stay where Triton wrote them,
    and nothing is written into the user's directory that Triton's own compile would not write."""
    from .. import compile_cache
    if not triton_dir or not compile_cache.enabled():
        return None
    mine = compile_cache.triton_dir()
    if os.path.normcase(os.path.abspath(triton_dir)) == os.path.normcase(os.path.abspath(str(mine))):
        return _index_dir(triton_dir)
    tag = hashlib.sha256(os.path.normcase(os.path.abspath(triton_dir)).encode()).hexdigest()[:16]
    return mine.parent / "index_user" / tag


def _request_key(src, target, options, env_vars, module_digest: str) -> str:
    text = repr((install_fingerprint(), repr(target), src.name, sorted((str(k), str(v)) for k, v in src.signature.items()),
                 sorted((repr(k), repr(v)) for k, v in src.constants.items()),
                 sorted((repr(k), repr(v)) for k, v in (src.attrs or {}).items()),
                 sorted((str(k), repr(v)) for k, v in dict(options or {}).items()),
                 sorted(env_vars.items()), module_digest))
    return hashlib.sha256(text.encode()).hexdigest()[:40]


def wrap(fn, module_digest: str, triton_dir: str, index: Optional[Path] = None) -> None:
    """Route ``fn``'s compiles through the index (once per JITFunction)."""
    if getattr(fn, "_truestar_indexed", False):
        return
    caches = getattr(fn, "device_caches", None)
    factory = getattr(caches, "default_factory", None)
    if factory is None:
        return
    # Triton sets fn.compile when it first prepares a device (create_binder, the factory of
    # device_caches): wrap it right after that, and now if a device is already prepared
    def prepared():
        r = factory()
        fn.compile = _wrapped(fn.compile, module_digest, triton_dir, index)
        return r
    caches.default_factory = prepared
    if hasattr(fn, "compile"):
        fn.compile = _wrapped(fn.compile, module_digest, triton_dir, index)
    fn._truestar_indexed = True


def _wrapped(orig, module_digest: str, triton_dir: str, index: Optional[Path] = None):
    if getattr(orig, "_truestar_index", False):
        return orig

    def compile(src, target=None, options=None, _env_vars=None):
        try:
            from triton.compiler.compiler import get_cache_invalidating_env_vars
            env_vars = get_cache_invalidating_env_vars() if _env_vars is None else _env_vars
            if os.environ.get("TRITON_CACHE_DIR") != triton_dir or target is None:
                raise LookupError("TRITON_CACHE_DIR moved since the kernel was indexed")
            key = _request_key(src, target, options, env_vars, module_digest)
        except Exception:   # noqa: BLE001 (another Triton layout: its own path)
            stats.fallbacks += 1
            return orig(src, target=target, options=options, _env_vars=_env_vars)
        k = _load(key, src, triton_dir, index)
        if k is not None:
            stats.hits += 1
            return k
        stats.misses += 1
        from . import aotlib
        k = aotlib.load(src, target, options, env_vars)     # built ahead of time, shipped with Truestar
        if k is not None:
            return k
        # a worker process compiles it into the same cache (triton_procs: off the GIL), then
        # Triton's own compile() below finds it there; else it compiles here, as before
        try:
            from . import triton_procs
            triton_procs.compile_in_worker(src, target, options, env_vars, triton_dir)
        except Exception:  # noqa: BLE001 (a closed or broken worker: compiled here)
            pass
        k = orig(src, target=target, options=options, _env_vars=env_vars)
        _record(key, k, triton_dir, index)
        aotlib.record(src, target, options, env_vars, k)    # the library builder only
        return k

    compile._truestar_index = True
    return compile


def _load(key: str, src, triton_dir: str, index: Optional[Path] = None):
    idx = index if index is not None else _index_dir(triton_dir)
    path = idx / f"{key}.json"
    try:
        rec = _memo.get((str(idx), key)) or json.loads(path.read_text(encoding="utf-8"))
        d = Path(triton_dir) / rec["dir"]
        if Path(rec["dir"]).is_absolute() or ".." in Path(rec["dir"]).parts:
            return None
        group = {f: str(d / f) for f in rec["files"]}
        if f"{src.name[:150]}.json" not in group or not all(os.path.exists(p) for p in group.values()):
            return None
        from triton.compiler.compiler import CompiledKernel
        k = CompiledKernel(src, group, rec["hash"])
        _memo[(str(idx), key)] = rec
        return k
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return None


def _plain(p: str) -> str:
    """An absolute path without the Windows long path prefix Triton puts on its file names."""
    p = str(p)
    if p.startswith("\\\\?\\"):
        p = p[4:]
    return os.path.abspath(p)


def _record(key: str, k, triton_dir: str, index: Optional[Path] = None) -> None:
    try:
        group = dict(getattr(k, "metadata_group", {}) or {})
        dirs = {os.path.dirname(_plain(p)) for p in group.values()}
        if len(dirs) != 1:
            return
        d = Path(dirs.pop())
        if os.path.normcase(str(d.parent)) != os.path.normcase(_plain(triton_dir)):
            return
        rec = {"dir": d.name, "files": sorted(os.path.basename(p) for p in group.values()), "hash": k.hash}
        idx = index if index is not None else _index_dir(triton_dir)
        idx.mkdir(parents=True, exist_ok=True)
        path = idx / f"{key}.json"
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(rec), encoding="utf-8")
        from ..compile_cache import replace
        replace(tmp, path)
        _memo[(str(idx), key)] = rec
    except OSError:
        pass


def wrap_module(mod, source: str) -> None:
    """Index every JITFunction defined in a generated kernel module."""
    triton_dir = os.environ.get("TRITON_CACHE_DIR")
    index = index_for(triton_dir)
    if index is None:
        return
    try:
        from triton.runtime.jit import JITFunction
    except ImportError:
        return
    digest = hashlib.sha256(source.encode()).hexdigest()
    for v in list(vars(mod).values()):
        if isinstance(v, JITFunction) and getattr(getattr(v, "fn", None), "__module__", None) == mod.__name__:
            wrap(v, digest, triton_dir, index)


_static_digests: Dict[str, str] = {}


def wrap_static(fns, module_file: str) -> None:
    """Index the JITFunctions of a fixed Truestar module (not a generated one: compiler/
    gather_native.py's kernels, defined when first used), keyed on the sha256 of that module's
    file, so their compiles go through the index and the shipped ahead of time library
    (kernel/aotlib.py) as a generated kernel's do, in the Triton cache index_for serves (the Truestar
    managed one or one the user chose); with no such cache Triton compiles them as before."""
    try:
        triton_dir = os.environ.get("TRITON_CACHE_DIR")
        index = index_for(triton_dir)
        if index is None:
            return
        digest = _static_digests.get(module_file)
        if digest is None:
            digest = _static_digests[module_file] = hashlib.sha256(Path(module_file).read_bytes()).hexdigest()
        for fn in fns:
            wrap(fn, digest, triton_dir, index)
    except Exception:  # noqa: BLE001 (another Triton layout: Triton's own compile)
        pass
