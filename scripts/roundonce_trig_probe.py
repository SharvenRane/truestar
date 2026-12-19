"""Quick probe of round once cos and sin against mpmath (ROADMAP 05-27a): a random float32 sample in
|x| <= 2^24, the RoPE angles of a 4096 position table, and the generated numba and Triton sources.

    PYTHONPATH=src python scripts/roundonce_trig_probe.py [n]
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import roundonce_ref as ref  # noqa: E402
from truestar.kernel import roundonce as R  # noqa: E402


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    g = np.random.default_rng(3)
    e = g.uniform(-30, 24, n)
    xs = (g.choice([-1.0, 1.0], n) * np.exp2(e)).astype(np.float32)
    inv = (10000.0 ** (-np.arange(0, 64, 2) / 64.0)).astype(np.float32)
    rope = (np.arange(4096, dtype=np.float32)[:, None] * inv[None, :]).ravel()
    rope = rope[g.integers(0, rope.size, n)]
    for name in ("cos", "sin"):
        for tag, x in (("random", xs), ("rope", rope)):
            y = R.apply(name, torch.from_numpy(x.copy())).numpy()
            bad = [(float(a), float(b), ref.reference(name, float(a), "float32"))
                   for a, b in zip(x, y) if not (b == ref.reference(name, float(a), "float32")
                                                 or (np.isnan(b) and np.isnan(ref.reference(name, float(a), "float32"))))]
            print(name, tag, "n", len(x), "mismatch", len(bad), bad[:5], flush=True)
    src = R.numba_source(["cos", "sin"]) + R.triton_source(["cos", "sin"]) + R.triton_source(["cos"], hip=True)
    print("sources", len(src), "chars")


if __name__ == "__main__":
    main()
