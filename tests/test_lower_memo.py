"""The fusion pass builds each shared subexpression once per kernel (compiler/lower.py Lowering.expr).

A value read more than once inside one fused kernel used to be rebuilt per read. The QAT binary
search of the largest power of two below x (quant/qat.py before 6fe33392) reads the previous step
twice per step (c = p * 2^k, then where(x >= c, c, p)): its kernel expression was built 2^n
times per kernel build, and the fusion search builds kernels many times (19 GB, killed; fp8 QAT
first call time mostly in this walk). Now a value read at the same index is built once per kernel,
so the count is linear in the steps. The kernels are the same (kernel IR expressions compare by
structure; tests/ kernel hash comparison in reports/lowermemo_0.3.md).
"""
import pytest
import torch

import truestar
from truestar import Tensor, ops
from truestar.compiler import compile_program
from truestar.compiler import lower as L


@truestar.native
def _pow2_below_6(x: Tensor["B", 64, "f32"]) -> Tensor["B", 64, "f32"]:
    p = x * 0.0 + 2.0 ** -126
    for k in (32, 16, 8, 4, 2, 1):
        c = p * 2.0 ** k
        p = ops.where(x >= c, c, p)
    return p


@truestar.native
def _pow2_below_10(x: Tensor["B", 64, "f32"]) -> Tensor["B", 64, "f32"]:
    p = x * 0.0 + 2.0 ** -126
    for k in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        c = p * 2.0 ** k
        p = ops.where(x >= c, c, p)
    return p


def _meter(monkeypatch):
    """(expression builds, kernel builds) of the compiles in the test."""
    n = {"builds": 0, "kernels": 0}
    name = "_expr" if hasattr(L.Lowering, "_expr") else "expr"   # before the memo: every read
    orig = getattr(L.Lowering, name)

    def counted(self, *a, **k):
        n["builds"] += 1
        return orig(self, *a, **k)
    monkeypatch.setattr(L.Lowering, name, counted)
    for kname in ("kernel_for", "kernel_for_group"):
        korig = getattr(L.Lowering, kname)

        def kc(self, *a, _o=korig, **k):
            n["kernels"] += 1
            return _o(self, *a, **k)
        monkeypatch.setattr(L.Lowering, kname, kc)
    return n


def _want(x, steps):
    p = torch.full_like(x, 2.0 ** -126, dtype=torch.float64)
    for k in steps:
        c = p * 2.0 ** k
        p = torch.where(x.double() >= c, c, p)
    return p


@truestar.native
def _pow2_below_3(x: Tensor["B", 64, "f32"]) -> Tensor["B", 64, "f32"]:
    p = x * 0.0 + 2.0 ** -126
    for k in (4, 2, 1):
        c = p * 2.0 ** k
        p = ops.where(x >= c, c, p)
    return p


@pytest.mark.parametrize("fn,steps", [(_pow2_below_6, (32, 16, 8, 4, 2, 1)),
                                      (_pow2_below_10, (512, 256, 128, 64, 32, 16, 8, 4, 2, 1))],
                         ids=["6", "10"])
def test_expression_builds_per_kernel_are_linear_in_the_steps(monkeypatch, fn, steps):
    """Fail before: 2^n growth (each step reads the previous one twice), measured per kernel build.
    After: at most 12 builds per step per kernel build (the step's mul, where, comparison, the
    constants and the input, each once), far under 2^n at n = 10.

    No first call here: numba compiling the CPU source of these kernels takes minutes (the CPU
    backend writes a shared subexpression out per read, 2^n times; reports/lowermemo_0.3.md), 298 s
    at 6 steps on the public CI repro with Python 3.10 and over the 900 s cap with 3.12. The values
    are checked on the 3 step search below, the same kernel shape."""
    n = _meter(monkeypatch)
    compile_program(fn.program, "cpu", "float32")
    assert n["kernels"] >= 1
    per_kernel = n["builds"] / n["kernels"]
    assert per_kernel <= 12 * len(steps) + 8, (n, per_kernel)


def test_the_memoized_search_kernel_gives_torch_s_values():
    """The compiled 3 step search (each step reads the previous one twice, as the 6 and 10 step
    ones) gives the float64 reference's values bit for bit."""
    cp = compile_program(_pow2_below_3.program, "cpu", "float32")
    x = torch.rand(3, 64, generator=torch.Generator().manual_seed(3)) * 1e6 + 1e-3
    got = cp([x])[0]
    assert torch.equal(got.double(), _want(x, (4, 2, 1)))
