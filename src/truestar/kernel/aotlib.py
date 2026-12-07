"""Triton binaries of generated kernels built ahead of time and shipped with the package.

A cold process compiles every Triton kernel of its program, even ones every user of a common layer
compiles the same way: a TransformerEncoderLayer's attention kernel took 1.4 s of Triton compile
in a process of its own (encoder cold first result, L40S, 2026-12-06), longer than torch.compile's
whole first result. ``scripts/build_aot_library.py`` compiles the kernels of a declared list of
common layer configurations once, at build time, and stores each binary here (``aotlib/``, package
data) under a key over everything its compile read:

* the Triton install (its version and the relative path and size of every file triton_key()
  hashes), the ptxas version Triton's backend reports for the arch, and the target (backend,
  arch, warp size);
* the generated module's source (sha256: the kernel and every helper it calls) and the kernel's name;
* the signature, the constants, the attributes, the compile options (library paths by file name)
  and Triton's cache invalidating environment variables; library files (libdevice) by sha256 of
  their contents, so TRITON_LIBDEVICE_PATH or TRITON_PTXAS_PATH elsewhere misses.

Each shipped file's sha256 is checked before it is loaded; a mismatch, or anything unexpected,
compiles as before.

A compile request with the same key loads the shipped binary (``triton.compiler.CompiledKernel``,
what Triton's own compile() returns), and nothing is compiled. Any other request compiles as
before. The library is read only and is not a cache: a new cache directory per process (the cold
benchmark's isolation) still finds it, as any install does, and nothing a process compiles is ever
added to it. Results are unchanged: the binary is the one this Triton builds from the same request,
and every first call is still checked against float64 as before. ``TRUESTAR_AOT=0`` turns it off.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from pathlib import Path
from typing import Dict, Optional

LIB = Path(__file__).parent / "aotlib"
stats = {"hits": 0, "misses": 0, "recorded": 0}
# Triton's cache invalidating variables the key leaves out. TRITON_DISABLE_LINE_INFO decides only
# whether the binary carries source line records (the build's file paths); the machine code is the
# same. The builder sets it, so no build path ships, and a user's request without it still finds
# the entry.
KEY_IGNORED_ENV = ("TRITON_DISABLE_LINE_INFO",)
_digests: Dict[str, str] = {}
_index: Optional[set] = None
_lock = threading.Lock()


def enabled() -> bool:
    """True unless TRUESTAR_AOT is 0, off, false or no: the shipped library is read."""
    return os.environ.get("TRUESTAR_AOT", "1").strip().lower() not in ("0", "off", "false", "no")


def _module_digest(src) -> Optional[str]:
    import sys
    mod = sys.modules.get(src.fn.fn.__module__)
    path = getattr(mod, "__file__", None)
    if not path:
        return None
    d = _digests.get(path)
    if d is None:
        d = _digests[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return d


def _file_sha(path) -> str:
    path = str(path)
    d = _digests.get(path)
    if d is None:
        d = _digests[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return d


def _opt_text(k, v) -> str:
    if k == "extern_libs" and v:
        v = tuple((name, os.path.basename(str(p)), _file_sha(p)) for name, p in v)
    return f"{k}={v!r}"


def _tools(target) -> str:
    """Triton's install and the ptxas it would run for this target (what its own backend hash covers)."""
    from . import triton_index
    tool = ""
    if target.backend == "cuda":
        from triton.backends.nvidia.compiler import get_ptxas_version
        tool = get_ptxas_version(target.arch)
    return f"{triton_index.portable_fingerprint()}|{tool}"


def key(src, target, options, env_vars) -> Optional[str]:
    """The library key of a compile request, or None when it cannot be formed."""
    try:
        import triton
        digest = _module_digest(src)
        if digest is None:
            return None
        text = repr((triton.__version__, _tools(target), target.backend, target.arch, target.warp_size, digest, src.name,
                     sorted((str(k), str(v)) for k, v in src.signature.items()),
                     sorted((repr(k), repr(v)) for k, v in src.constants.items()),
                     sorted((repr(k), repr(v)) for k, v in (src.attrs or {}).items()),
                     sorted(_opt_text(k, v) for k, v in dict(options or {}).items()),
                     sorted((str(k), str(v)) for k, v in dict(env_vars).items() if str(k) not in KEY_IGNORED_ENV)))
        return hashlib.sha256(text.encode()).hexdigest()[:40]
    except Exception:  # noqa: BLE001
        return None


def _have(k: str) -> bool:
    global _index
    if _index is None:
        with _lock:
            if _index is None:
                try:
                    _index = {p.name for p in LIB.iterdir() if p.is_dir()}
                except OSError:
                    _index = set()
    return k in _index


def contains(src, target, options, env_vars) -> bool:
    """True when the library holds a binary under the key of this compile request (``key``)."""
    if not enabled():
        return False
    k = key(src, target, options, env_vars)
    return k is not None and _have(k)


def load(src, target, options, env_vars):
    """The shipped binary of this request (a CompiledKernel), or None."""
    if not enabled():
        return None
    k = key(src, target, options, env_vars)
    if k is None or not _have(k):
        stats["misses"] += 1
        return None
    try:
        d = LIB / k
        rec = json.loads((d / "entry.json").read_text())
        group = {f: str(d / f) for f in rec["files"]}
        sums = rec["sha256"]
        if f"{src.name[:150]}.json" not in group or set(sums) != set(group) or \
                any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != sums[f] for f, p in group.items()):
            stats["misses"] += 1
            return None
        from triton.compiler.compiler import CompiledKernel
        out = CompiledKernel(src, group, rec["hash"])
        stats["hits"] += 1
        return out
    except Exception:  # noqa: BLE001 (a broken or foreign entry: compiled as before)
        stats["misses"] += 1
        return None


def scrub_meta(meta: dict) -> dict:
    """A compiled kernel's metadata as shipped: each extern library path (libdevice, a path inside
    the builder's Triton install) reduced to its file name. The binary is already linked, so loading
    it does not read that path."""
    out = dict(meta)
    libs = out.get("extern_libs")
    if libs:
        out["extern_libs"] = [[name, os.path.basename(str(p).replace("\\", "/"))] for name, p in libs]
    return out


def record(src, target, options, env_vars, k) -> None:
    """Builder only (TRUESTAR_AOT_RECORD=<library directory>): store compiled kernel ``k``."""
    out = os.environ.get("TRUESTAR_AOT_RECORD")
    if not out:
        return
    try:
        lk = key(src, target, options, env_vars)
        group = dict(getattr(k, "metadata_group", {}) or {})
        meta = f"{src.name[:150]}.json"
        binary = next((f for f in group if f.endswith(".cubin")), None)
        if lk is None or meta not in group or binary is None:
            return
        d = Path(out) / lk
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(group[binary], d / binary)
        (d / meta).write_text(json.dumps(scrub_meta(json.loads(Path(group[meta]).read_text()))))
        sums = {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in (meta, binary)}
        (d / "entry.json").write_text(json.dumps({"files": sorted([meta, binary]), "hash": k.hash,
                                                  "name": src.name, "sha256": sums}, indent=0))
        stats["recorded"] += 1
    except Exception:  # noqa: BLE001
        pass
