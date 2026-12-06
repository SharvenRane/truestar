"""Hub kernels off for an import (hf525, transformers 5.25).

From transformers 5.25 the ``kernels`` package is a default dependency and ``from_pretrained`` loads
with ``use_kernels=True``: ``kernelize`` may replace the forward of supported layers (RMSNorm, RoPE,
activations, the causal convolution and chunked scans of linear attention layers) on a model
instance with a kernel downloaded from the Hub. A replaced forward is the kernel's code, not the
layer's own, so the importer would read the kernel (or fail inside it), and the float64 reference
would no longer be the model the user wrote.

``reference_forwards(model)`` puts every replaced forward back to the layer class's own for the
duration of an import and restores the kernels on exit, also on an error. A replaced forward is
recognized the way ``kernels`` writes it: an instance level ``forward`` next to the ``_kernel_repo``
the kernel came from, on a layer or on a layer's private function wrapper (``_kernel_funcs``).
"""

from __future__ import annotations

import contextlib
from typing import Iterator, List, Tuple

import torch


def kernelized(model: torch.nn.Module) -> List[Tuple[object, object]]:
    """(holder, its instance forward) for every forward ``kernels`` replaced in ``model``."""
    out = []
    for m in model.modules():
        holders = [m] + [f for f in (m.__dict__.get("_kernel_funcs") or {}).values() if hasattr(f, "__dict__")]
        for h in holders:
            if "_kernel_repo" in h.__dict__ and "forward" in h.__dict__:
                out.append((h, h.__dict__["forward"]))
    return out


@contextlib.contextmanager
def reference_forwards(model: torch.nn.Module) -> Iterator[int]:
    """Every hub kernel of ``model`` off (the layer's own forward) while the block runs; yields how many."""
    found = kernelized(model)
    for h, _ in found:
        del h.__dict__["forward"]
    try:
        yield len(found)
    finally:
        for h, f in found:
            h.__dict__["forward"] = f
