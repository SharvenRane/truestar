"""Keyed random numbers (docs/RANDOM.md): the same seed gives the same bits on every executor.

    python examples/rng_keyed.py

`noisy` draws a dropout mask and Gaussian noise inside a `@truestar.native` function with
`seed=42`. Each draw is a function of (seed, call number, site name, element index), so the float64
reference interpreter and the compiled CPU kernels (numba) keep the same elements and draw the same
noise bits, and an eager `ops.randn(..., key=noisy.key_for(0))` reproduces call 0's noise outside the
function. Call 1 draws other numbers. Exits 1 if any of that does not hold. CPU only.
"""
import sys

import torch

import truestar
from truestar import Tensor, ops
from truestar.compiler import CompiledExecutor
from truestar.frontend.function import ReferenceExecutor


def build(executor):
    @truestar.native(seed=42, executor=executor)
    def noisy(x: Tensor["B", 64]) -> (Tensor["B", 64], Tensor["B", 64]):
        return ops.dropout(x, 0.25), ops.randn(x.shape)
    return noisy


def main():
    x = torch.ones(4, 64)
    ref = build(ReferenceExecutor())
    cpu = build(CompiledExecutor("cpu", "float32"))
    print("random sites:", ", ".join(ref.sites))
    (rm, rn), (cm, cn) = ref(x), cpu(x)
    same = torch.equal(rm != 0, cm != 0) and torch.equal(rn.float(), cn)
    print(f"call 0: reference and compiled CPU keep the same elements and draw the same noise bits: {same}")
    eager = torch.as_tensor(ops.randn((4, 64), key=ref.key_for(0), name=ref.sites[1])).float()
    replay = torch.equal(eager, cn)
    print(f"call 0: eager randn with key_for(0) gives the same noise bits: {replay}")
    other = not torch.equal(ref(x)[1].float(), cn)
    print(f"call 1 draws other numbers: {other}")
    print(f"dropout kept {int((cm != 0).sum())} of {cm.numel()} at p = 0.25")
    return 0 if same and replay and other else 1


if __name__ == "__main__":
    sys.exit(main())
