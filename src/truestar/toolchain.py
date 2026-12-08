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


def _installed() -> Dict[str, str]:
    """{normalised distribution name: version} of every installed distribution."""
    from importlib.metadata import distributions
    out: Dict[str, str] = {}
    for d in distributions():
        try:
            name = d.metadata["Name"]
        except Exception:  # noqa: BLE001  a broken dist-info must not break a key
            name = None
        if name:
            out.setdefault(_norm(name), str(d.version))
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
