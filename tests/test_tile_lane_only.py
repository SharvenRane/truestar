"""Tile kernels whose one output axis would be the lane axis, with no row axis
(kernel/triton_backend._plan_tile).

ViT-B/16's training step had a kernel over unit axes: two outputs of shape [1] from reductions over
axes of size 1 (a flag from max(x != 0) and a sum of two [1] buffers). The plan put the output axis
on the lanes and left no row axis, so the stored block was [BR, BC] (the reductions are [BR, 1])
while its addresses were [1, BC]: Triton refused the store ("Expected pointer argument to have shape
[16, 16] but got [1, 16]") and the step stopped at its first call. Such kernels now take the row
plan; kernels with a row axis keep their plan.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


def _unit_kernel():
    """The ViT step's kernel: o0 = 1 where either [1] buffer is nonzero, o1 = the sum of the others."""
    a, b = K.Buffer("a", (1,), "bfloat16"), K.Buffer("b", (1,), "bfloat16")
    c, d = K.Buffer("c", (1,), "float32"), K.Buffer("d", (1,), "float32")
    u = K.axis("u", 1)
    r1, r2, r3, r4 = (K.axis(n, 1) for n in ("r1", "r2", "r3", "r4"))
    flag = (kir.Reduce("max", r1, K.where(kir.ne(a[r1], 0.0), 1.0, 0.0)) > 0.5) | \
        (kir.Reduce("max", r2, K.where(kir.ne(b[r2], 0.0), 1.0, 0.0)) > 0.5)
    return K.kernel("unit", [K.output("o0", (u,), K.where(flag, 1.0, 0.0), "bfloat16"),
                             K.output("o1", (u,), kir.Reduce("sum", r3, c[r3]) + kir.Reduce("sum", r4, d[r4]),
                                      "float32")])


def _lane_kernel(n):
    """out[i] = x[i] + sum_j y[j]: the reduction does not read i, and i has the reduction's size."""
    x, y = K.Buffer("x", (n,), "float32"), K.Buffer("y", (n,), "float32")
    i, j = K.axis("i", n), K.axis("j", n)
    return K.kernel("lane", [K.output("o", (i,), x[i] + kir.Reduce("sum", j, y[j]), "float32")])


def test_a_lone_output_axis_never_takes_the_lanes():
    for k in (_unit_kernel(), _lane_kernel(16)):
        p = tb.plan(kir.canonicalize(k)[0])
        lane, rows = getattr(p, "lane", None), getattr(p, "rows", ())
        assert not (lane is not None and not rows), (lane, rows)


@gpu
@pytest.mark.parametrize("vals", [(0.0, 0.0), (0.0, 2.0), (-1.5, 0.0)])
def test_the_unit_kernel_compiles_and_runs(vals):
    a = torch.tensor([vals[0]], dtype=torch.bfloat16, device="cuda")
    b = torch.tensor([vals[1]], dtype=torch.bfloat16, device="cuda")
    c = torch.tensor([0.25], device="cuda")
    d = torch.tensor([-3.0], device="cuda")
    r = K.compile(_unit_kernel(), "cuda")(a, b, c, d)
    assert r["o0"].item() == (1.0 if any(v != 0.0 for v in vals) else 0.0)
    assert r["o1"].item() == -2.75


@gpu
def test_the_lane_kernel_compiles_and_runs():
    g = torch.Generator().manual_seed(0)
    x, y = (torch.randn(16, generator=g).cuda() for _ in range(2))
    r = K.compile(_lane_kernel(16), "cuda")(x, y)
    out = r if torch.is_tensor(r) else r["o"]
    assert torch.allclose(out, x + y.sum(), rtol=1e-6, atol=1e-6)
