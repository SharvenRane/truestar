"""Plain torch repros behind the arm64 only strict xfails and the arm64 design choices (0.6 J4, local_agents/DONE_06_L9.md).

Each runs only on arm64 and asserts what torch's own CPU kernels do there, measured on a Graviton3
(c7g, torch 2.15.0+cpu) against x86_64 (c7i, same wheel index). When a torch release changes the
behaviour the repro fails here, and the strict xfail it backs fails too, so both are removed."""
import math
import platform

import pytest
import torch
import torch.nn.functional as F

from truestar.kernel import gemmproject as GP
from truestar.kernel import verify as KV

ARM64 = platform.machine().lower() in ("arm64", "aarch64")
pytestmark = pytest.mark.skipif(not ARM64, reason="repros of torch's arm64 CPU kernels")


def _heads(t, h):
    return t.view(8, 4, h, 4).transpose(1, 2)


def test_batched_matmul_bits_depend_on_the_batch_count():
    """Why the tree step runs batched matmuls as truestar.parallel.tree.batched_tree (one attention
    head per rank at tp=4, 6, 8; test_tree_tp::test_batched_tree_gives_a_head_alone_its_bits_in_the_batch).
    torch's float32 batched matmul gives other bits for a head computed alone than for the same head
    inside the batch of 4 heads: 167 of 512 scores on a Graviton3, 0 on x86_64. Through it the tree
    check's claim, the tp step bitwise equal to the one device step, could not hold on arm64; neither
    result is wrong (both within 2 ulp of the exact product). When a torch release changes this the
    repro fails here and is removed."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8, 4, 16, generator=g)
    q = _heads(x, 4)
    whole = q @ q.transpose(-1, -2)
    differ = 0
    for r in range(4):
        q1 = _heads(x[..., 4 * r:4 * r + 4].contiguous(), 1)
        differ += int(((q1 @ q1.transpose(-1, -2)) != whole[:, r:r + 1]).sum())
    assert differ > 0


def test_float32_linear_error_sends_it_past_the_gemm_prefilter():
    """Backs test_gemm_project::test_the_prefilter_accepts_a_correct_float32_linear. torch's
    F.linear 256 x 1024 x 1024 has an rms error of 1.83e-5 on a Graviton3 (1.08e-5 on x86_64; the
    correctly rounded product 8.1e-7). Every element is inside the kernel check's bar (worst at 0.051
    of it), so the output is correct, but its residual is over the prefilter's acceptance threshold:
    the prefilter defers it to the full float64 check, the designed answer when it cannot certify."""
    g = torch.Generator().manual_seed(2)
    x, w, bias = torch.randn(256, 1024, generator=g), torch.randn(1024, 1024, generator=g), torch.randn(1024, generator=g)
    y = F.linear(x, w, bias)
    ref = x.double() @ w.double().T + bias.double()
    err = (y.double() - ref).abs()
    assert float(err.pow(2).mean().sqrt()) > 1.5e-5
    tol = KV.BASE_TOL["float32"] * max(1.0, math.log2(1024) / 4.0)
    lo = min(KV.FLOOR_REDUCE * float(ref.pow(2).mean().sqrt()), float(ref.abs().max()))
    assert float((err / ref.abs().clamp_min(lo)).max()) < 0.1 * tol
    v = GP.prefilter(GP.contraction("linear", [x, w, bias], y), tol, KV.FLOOR_REDUCE, seed=4)
    assert not v.accepted and "residual" in v.reason
