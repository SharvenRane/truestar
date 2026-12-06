"""The eager routed call's TS1180 check (routed_experts, check_index=True) reads the bad index flag
from a pinned host copy taken right after the plan (routed._early_flag), so the host no longer
waits for the expert kernels: the call returns while they still run, makes no synchronizing CUDA
call in sync debug mode, and a bad index still raises TS1180 in the same call."""

from __future__ import annotations

import pytest
import torch

from truestar.moe import routed as R

_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and R.available()), reason="needs CUDA and Triton")


def _args(T, E, H, I, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, device="cuda", generator=g)
    w, idx = torch.topk(torch.softmax(torch.randn(T, E, device="cuda", generator=g), -1), k, -1)
    w = w / w.sum(-1, keepdim=True)
    gu = torch.randn(E, 2 * I, H, device="cuda", generator=g) / H ** 0.5
    dn = torch.randn(E, H, I, device="cuda", generator=g) / I ** 0.5
    return x, idx, w, gu, dn


@_cuda
def test_checked_eager_call_returns_before_the_expert_kernels_finish(monkeypatch):
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    x, idx, w, gu, dn = _args(4096, 8, 1024, 3584, 2)      # several ms of strict float32 work
    R.routed_experts(x, idx, w, gu, dn, "silu")
    torch.cuda.synchronize()
    pending = 0
    for _ in range(3):
        out = R.routed_experts(x, idx, w, gu, dn, "silu")
        done = torch.cuda.Event()
        done.record()
        pending += not done.query()
        torch.cuda.synchronize()
    assert pending == 3, pending
    plain = R.forward(x, idx, w, gu, dn, "silu")[0]
    assert torch.equal(out, plain)


@_cuda
def test_checked_eager_call_makes_no_synchronizing_cuda_call(monkeypatch):
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    x, idx, w, gu, dn = _args(203, 9, 72, 40, 3)
    R.routed_experts(x, idx, w, gu, dn, "silu")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        R.routed_experts(x, idx, w, gu, dn, "silu")
    finally:
        torch.cuda.set_sync_debug_mode("default")


@_cuda
def test_bad_index_still_raises_in_the_same_call(monkeypatch):
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    x, idx, w, gu, dn = _args(64, 4, 32, 16, 2)
    for v in (-1, 4, 11):
        bad = idx.clone()
        bad[5, 1] = v
        with pytest.raises(ValueError, match="TS1180"):
            R.routed_experts(x, bad, w, gu, dn, "silu")
    early = R._early_flag(torch.ones((), dtype=torch.bool, device="cuda"))
    assert early is not None and early[0].is_pinned()
