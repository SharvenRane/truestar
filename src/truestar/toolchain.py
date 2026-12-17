"""The installed code generators and array libraries whose release can move output bits.

``triton.__version__`` alone does not name the build that generated a kernel: the Windows wheel
reports ``3.7.1`` for every ``triton-windows 3.7.1.postN`` release, and the ROCm wheel ships under
another distribution name. A cache key or a fingerprint that only holds ``__version__`` keeps
kernels and claims made on an older build. This module reads the installed distributions from
their metadata (no import, so a JAX install is not initialised and claims no GPU memory):

* ``triton``: every installed Triton distribution with its full release, ``"triton-windows
  3.7.1.post27"`` (several are joined with ``"; "``), or None.
* ``jax`` and ``jaxlib``: ``"jax 0.12.1"``, or None. JAX 0.12.1 changed ``lax.logistic`` on GPU and
  in float16, which moves the JAX baseline bits and the TPU same bits rows.
* ``jax_plugins``: the JAX GPU plugins and PJRT runtimes (``jax-cuda13-plugin 0.12.1`` ...), or None.
* ``hip``: ``torch.version.hip`` (the ROCm runtime of a ROCm torch), or None. On ROCm
  ``torch.version.cuda`` is None, so without it a ROCm upgrade under one torch string goes unseen.

The scan runs once per process; :func:`forget` drops it (tests, or after an install in process).
"""

from __future__ import annotations

from typing import Dict, List, Optional

# distribution names that install the ``triton`` package (normalised: lower case, "-" for "_" and ".")
TRITON_DISTS = ("triton", "triton-windows", "pytorch-triton", "pytorch-triton-rocm", "pytorch-triton-xpu")
# prefixes of JAX's accelerator plugins and PJRT runtimes
JAX_PLUGIN_PREFIXES = ("jax-cuda", "jax-rocm", "jax-tpu")

_memo: Dict[str, Optional[str]] = {}


def _norm(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(".", "-")


def _wanted(name: str) -> bool:
    """A distribution ``versions`` reads (Triton, JAX, jaxlib or a JAX plugin), by normalised name."""
    return name in TRITON_DISTS or name in ("jax", "jaxlib") or name.startswith(JAX_PLUGIN_PREFIXES)


def _installed() -> Dict[str, str]:
    """{normalised distribution name: version} of the installed distributions ``versions`` reads,
    found where importlib.metadata finds them (the ``.dist-info`` and ``.egg-info`` folders on
    sys.path, first one wins). Only those few metadata files are parsed: parsing all of them (140 on
    the bench venv) took 0.11 s of every warm process's first call (2026-12-10, L40S)."""
    import os
    import sys
    from importlib.metadata import PathDistribution
    from pathlib import Path
    out: Dict[str, str] = {}
    for entry in sys.path:
        try:
            names = os.listdir(entry or ".")
        except OSError:
            continue
        for fn in names:
            if not fn.endswith((".dist-info", ".egg-info")):
                continue
            stem = fn.rsplit(".", 1)[0]
            name = _norm(stem.split("-", 1)[0])
            if not _wanted(name) or name in out:
                continue
            try:
                d = PathDistribution(Path(entry or ".") / fn)
                real = d.metadata["Name"]
                version = d.version
            except Exception:  # noqa: BLE001  a broken dist-info must not break a key
                continue
            if real and version:
                out.setdefault(_norm(real), str(version))
    return out


def _join(found: Dict[str, str], names: List[str]) -> Optional[str]:
    parts = [f"{n} {found[n]}" for n in names if n in found]
    return "; ".join(parts) or None


def versions() -> Dict[str, Optional[str]]:
    """The installed Triton, JAX, jaxlib, JAX plugin and HIP versions (see the module docstring).

    Returns:
        A dict with the keys ``triton``, ``jax``, ``jaxlib``, ``jax_plugins`` and ``hip``, each a
        str or None.
    """
    if not _memo:
        try:
            found = _installed()
        except Exception:  # noqa: BLE001  no metadata at all: nothing recorded rather than a crash
            found = {}
        _memo["triton"] = _join(found, list(TRITON_DISTS))
        _memo["jax"] = _join(found, ["jax"])
        _memo["jaxlib"] = _join(found, ["jaxlib"])
        _memo["jax_plugins"] = _join(found, sorted(n for n in found if n.startswith(JAX_PLUGIN_PREFIXES)))
        try:
            import torch
            hip = getattr(torch.version, "hip", None)
        except Exception:  # noqa: BLE001
            hip = None
        _memo["hip"] = str(hip) if hip else None
    return dict(_memo)


def forget() -> None:
    """Drop the scan, so the next :func:`versions` reads the installed distributions again."""
    _memo.clear()
