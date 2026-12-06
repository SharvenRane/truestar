"""A native function compiled for the CPU (docs/COMPILER.md): typed shapes, numba kernels, float64 check.

    python examples/compiled_native.py

`mlp` is written with `@truestar.native` and runs through `CompiledExecutor("cpu", "float32")`:
the program is compiled once to CPU kernels (numba) and its first call is checked against Truestar's
float64 reference interpreter before the result is returned. A call at another batch size reuses
the same program, since B is a symbolic dim. Exits 1 if the check fails or the output differs from
PyTorch float64 by more than 1e-5 relative error. CPU only.
"""
import sys

import torch

import truestar
from truestar import Tensor, ops
from truestar.compiler import CompiledExecutor

ex = CompiledExecutor("cpu", "float32")


@truestar.native(executor=ex)
def mlp(x: Tensor["B", 16], w1: Tensor[16, 64], w2: Tensor[64, 4]) -> Tensor["B", 4]:
    return ops.tanh(x @ w1) @ w2


def main():
    g = torch.Generator().manual_seed(0)
    w1, w2 = 0.3 * torch.randn(16, 64, generator=g), 0.3 * torch.randn(64, 4, generator=g)
    print(mlp.signature)
    worst = 0.0
    for b in (8, 3):
        x = torch.randn(b, 16, generator=g)
        got = mlp(x, w1, w2)
        want = torch.tanh(x.double() @ w1.double()) @ w2.double()
        worst = max(worst, ((got.double() - want).norm() / want.norm()).item())
        print(f"B={b}: output {got.dtype} {tuple(got.shape)}")
    cp = ex.programs[0]
    print(f"compiled programs: {len(ex.programs)}; verified against float64 on its first call: {cp.verified} "
          f"(largest error {cp.max_error:.0e})")
    print(f"relative error vs PyTorch float64 under 1e-5: {worst < 1e-5}")
    return 0 if cp.verified and worst < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
