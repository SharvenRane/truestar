"""Strict rounding for Truestar's Triton launches on GPUs with packed float32 instructions.

Every Truestar Triton launch passes ``enable_fp_fusion=False`` (triton_backend.FP_FUSION), which
makes LLVM emit round to nearest multiplies and adds (``mul.rn``, ``add.rn``) and passes
``--fmad=false`` to ptxas. That is not enough from sm_100 on. There LLVM packs two float32 values
into one 64 bit register and emits ``mul.rn.f32x2`` and ``add.rn.f32x2``, and ptxas (12.8.93, the
one Triton 3.7.1 ships) contracts such a packed multiply into the packed add that follows, at
every optimization level above 0, in spite of ``.rn`` and of ``--fmad=false``. Measured
2026-11-28 on an RTX 5070 Ti (sm_120): ``q * c + r * s`` over loaded values, launched with
``enable_fp_fusion=False``, gave fma(q, c, r * s) in all 65536 elements (16181 differ from the two
multiplies and the add rounded one by one), while ``q * cos(t) + r * sin(t)`` with the cosine and
sine computed in the same kernel stayed scalar and was not contracted. So the bits of an
expression followed whether LLVM happened to pack it: a rotary embedding that reads stored
cosines differed from one that computes them, and a paged decode step from the dense one
(tests/test_paged_kv.py, tests/test_prefixcheck.py).

The fix is at the PTX level, where the problem is. Triton's pipeline stage hook
(``knobs.runtime.add_stages_inspection_hook``) lets a caller wrap a stage; for a launch with
``enable_fp_fusion=False`` this module wraps the PTX stage and rewrites every packed
``add``, ``sub`` and ``mul`` into its two scalar ``.rn`` instructions, which ptxas leaves alone
under ``--fmad=false``. A packed ``fma`` is an fma the kernel spelled (tl.fma, or tl.dot's
accumulator) and stays. Launches with fusion on (another library's kernels in the same process)
are not touched. The hook's key is part of Triton's cache key, so binaries compiled before this
module existed are not reused.

`install()` is idempotent and keeps a hook somebody else installed (it runs first). The package
installs it as soon as Triton is imported (truestar/__init__.py), so the 25 modules that build
their own Triton kernels need no call. This module imports only the standard library, since the
package imports it eagerly.
"""

from __future__ import annotations

import re
import warnings
from typing import Callable, List, Optional

KEY = "truestar-fpstrict-1"   # bump when the rewrite changes: part of Triton's cache key

_PACKED = re.compile(r"^(?P<ind>[ \t]*)(?P<op>add|sub|mul)(?:\.rn)?\.f32x2[ \t]+(?P<d>%[\w$.]+),[ \t]*"
                     r"(?P<a>%[\w$.]+),[ \t]*(?P<b>%[\w$.]+);[ \t]*(?P<tail>//.*)?$")
_ANY_PACKED = re.compile(r"\b(add|sub|mul)(\.\w+)*\.f32x2\b")


def scalarize(ptx: str) -> str:
    """ptx with every packed float32 add, sub and mul replaced by two scalar round to nearest
    instructions on the unpacked halves, in a scope of its own (six scratch registers).

    The halves are unpacked and packed in the same order, and each half is computed as the packed
    instruction defines it (element by element, round to nearest even), so a kernel ptxas did not
    contract keeps its bits. A packed instruction in a form this does not know (never seen from
    LLVM: an immediate operand, a predicate) is left as it is and reported once."""
    if "f32x2" not in ptx:
        return ptx
    out: List[str] = []
    unknown: Optional[str] = None
    for line in ptx.split("\n"):
        m = _PACKED.match(line)
        if m is None:
            if unknown is None and _ANY_PACKED.search(line) and not line.lstrip().startswith("//"):
                unknown = line.strip()
            out.append(line)
            continue
        ind, op, d, a, b = m["ind"], m["op"], m["d"], m["a"], m["b"]
        out += [f"{ind}{{",
                f"{ind}.reg .b32 %tsx<6>;",
                f"{ind}mov.b64 {{%tsx0, %tsx1}}, {a};",
                f"{ind}mov.b64 {{%tsx2, %tsx3}}, {b};",
                f"{ind}{op}.rn.f32 %tsx4, %tsx0, %tsx2;",
                f"{ind}{op}.rn.f32 %tsx5, %tsx1, %tsx3;",
                f"{ind}mov.b64 {d}, {{%tsx4, %tsx5}};",
                f"{ind}}}"]
    if unknown is not None:
        warnings.warn(f"truestar: a packed float32 instruction was left as it is ({unknown}); ptxas may "
                      f"contract it into a fused multiply add", RuntimeWarning, stacklevel=2)
    return "\n".join(out)


_PREV: List[Optional[Callable]] = [None]


def _hook(*args):
    """Triton's pipeline stage hook. Without arguments: (cache key part, specialization hash).
    With (backend, stages, options, language, capability): wrap the PTX stage of a launch whose
    fusion is pinned off."""
    prev = _PREV[0]
    if not args:
        k, h = prev() if prev is not None else ("", "")
        return f"{k}{KEY}", f"{h}{KEY}"
    if prev is not None:
        prev(*args)
    stages, options = args[1], args[2]
    make = stages.get("ptx")
    if make is not None and getattr(options, "enable_fp_fusion", True) is False:
        stages["ptx"] = lambda src, metadata: scalarize(make(src, metadata))
    return None


def installed() -> bool:
    """True when Truestar's stages inspection hook is the one Triton has installed."""
    try:
        from triton import knobs
    except Exception:  # noqa: BLE001  (no Triton, or a Triton without knobs)
        return False
    return getattr(knobs.runtime, "add_stages_inspection_hook", None) is _hook


def install() -> bool:
    """Install the stage hook (once). False when this Triton has no stage hook: its launches then
    compile as Triton and ptxas decide (a fingerprint records which: ``fpstrict_hook`` in its
    environment, fingerprint/run.py)."""
    try:
        from triton import knobs
    except Exception:  # noqa: BLE001
        return False
    rt = getattr(knobs, "runtime", None)
    if rt is None or not hasattr(rt, "add_stages_inspection_hook"):
        return False
    try:   # sm_90: Truestar's kernels take mma.sync, never wgmma (hopper_mma.py)
        from . import hopper_mma
        hopper_mma.install()
    except Exception:  # noqa: BLE001 (another Triton layout: its own instruction choice)
        pass
    cur = rt.add_stages_inspection_hook
    if cur is _hook:
        return True
    _PREV[0] = cur
    rt.add_stages_inspection_hook = _hook
    return True


def watch() -> None:
    """Install now when Triton is already imported, else right after its import finishes.

    Called from the package's __init__, which must not import Triton itself (a CPU only install
    has none, and the import is slow): a finder on sys.meta_path wraps Triton's loader so that
    `install()` runs when the import of `triton` completes. The finder leaves sys.meta_path only
    then, not when it is asked: a lookup alone (importlib.util.find_spec("triton"), which torch's
    has_triton makes) returns a spec that is never loaded, and a finder gone after it left the
    import that follows without the hook."""
    import sys
    if getattr(sys.modules.get("triton"), "knobs", None) is not None:
        install()
        return
    import importlib.abc
    import importlib.util

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner, finder):
            self.inner, self.finder = inner, finder

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            if self.finder in sys.meta_path:
                sys.meta_path.remove(self.finder)     # Triton is loaded: nothing left to watch
            install()

        def __getattr__(self, name):   # get_code, get_filename, ... of the real loader
            return getattr(self.inner, name)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name != "triton":
                return None
            at = sys.meta_path.index(self) if self in sys.meta_path else None
            if at is not None:
                sys.meta_path.pop(at)            # the real finders answer the lookup below
            try:
                spec = importlib.util.find_spec(name)
            finally:
                if at is not None and self not in sys.meta_path:
                    sys.meta_path.insert(at, self)   # still watching until Triton is loaded
            if spec is None or spec.loader is None or isinstance(spec.loader, _Loader):
                return spec
            spec.loader = _Loader(spec.loader, self)
            return spec

    if not any(type(f).__name__ == "_Finder" and type(f).__module__ == __name__ for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
