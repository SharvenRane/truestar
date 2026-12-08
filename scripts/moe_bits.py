"""Output hashes of the routed mixture of experts, strict float32, at a tree's default tiles.

Runs truestar.moe.routed forward (silu, saved for the backward) and backward on fixed shapes, inputs
drawn on the CPU from a seeded generator and moved to CUDA, and prints the sha256 of each output
(out, dx, dw, d_gate_up, d_down) and one over all of them. Shapes cover both tile rules: 96 rows per
expert or more (the 128 row tiles and the da kernel) and fewer (the 64 row tiles). Comparing two trees
compares their default launch tiles' bits:

    PYTHONPATH=<an extracted truestar 0.3.1 wheel> python scripts/moe_bits.py
    PYTHONPATH=src python scripts/moe_bits.py

Needs CUDA and Triton. TF32 is off, so every config is strict float32.
"""

from __future__ import annotations

import hashlib
import os
import sys

SHAPES = (  # (T, E, H, I, k); rows per expert = T * k / E
    (300, 4, 256, 384, 2), (160, 16, 256, 192, 4), (512, 8, 1024, 3584, 2), (512, 64, 2048, 768, 8),
    (2048, 8, 1024, 1792, 2), (1024, 64, 1024, 512, 8))


def main() -> int:
    os.environ.pop("TRUESTAR_MOE_METHOD", None)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    import truestar
    from truestar.moe import routed as R
    if not (torch.cuda.is_available() and R.available()):
        print("needs CUDA and Triton", file=sys.stderr)
        return 2
    print("truestar", getattr(truestar, "__version__", "?"), "DA_TILE", R.DA_TILE, "WG_TILE", getattr(R, "WG_TILE", None))
    total = hashlib.sha256()
    for (T, E, H, I, k) in SHAPES:
        g = torch.Generator().manual_seed(T * 7 + E)
        x = torch.randn(T, H, generator=g)
        w, idx = torch.topk(torch.softmax(torch.randn(T, E, generator=g), -1), k, -1)
        w = w / w.sum(-1, keepdim=True)
        gu = torch.randn(E, 2 * I, H, generator=g) / H ** 0.5
        dn = torch.randn(E, H, I, generator=g) / I ** 0.5
        dout = torch.randn(T, H, generator=g)
        x, idx, w, gu, dn, dout = (t.cuda() for t in (x, idx, w, gu, dn, dout))
        out, _bad, saved = R.forward(x, idx, w, gu, dn, "silu", save=True)
        grads = R.backward(dout, x, idx, w, gu, dn, "silu", saved)
        parts = []
        for name, t in zip(("out", "dx", "dw", "dgu", "ddn"), (out,) + tuple(grads)):
            b = t.contiguous().cpu().view(torch.uint8).numpy().tobytes()
            total.update(b)
            parts.append(f"{name}={hashlib.sha256(b).hexdigest()[:12]}")
        print((T, E, H, I, k), "rows/expert", T * k // E, " ".join(parts))
    print("ALL", total.hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
