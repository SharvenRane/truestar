"""Strict float32 routed experts, round 2 of the L40S tuning (routed.config):

* the da kernel takes ``DA_TILE`` (32 x 128 on 4 warps since 12-07, 64 x 256 on 8 before) at every strict float32 batch of the 128
  row rule, never the tile whose epilogue held three accumulators per thread;
* from ``K_MAJOR_ROWS`` rows per expert on, the forward reads n contiguous copies of gate_up and
  down (``tw``, ``_k_major``): a function of the dims (mixtral T2048 and T8192, qwen3 T8192 take it,
  qwen3 T2048 does not; 16 bit, TF32 and the FMA rule never do);
* CUDA: the copies are one transpose launch per weight, hold exactly the weights, and the forward
  and every gradient keep the bits of the plain layout, two runs are bitwise equal, the result
  matches float64, and a token's rows do not depend on whether its batch takes the rule.
"""

from __future__ import annotations

import pytest
import torch

from truestar.moe import routed as R

_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and R.available()), reason="needs CUDA and Triton")


def test_da_kernel_takes_its_own_tile_at_every_strict_float32_batch():
    for (E, k, H, I) in ((8, 2, 1024, 3584), (64, 8, 2048, 768)):
        for T in (512, 2048, 8192, 65536):
            c = R.config(torch.float32, T, k, E, H, I)
            if T * k / E < 96:
                continue
            assert c["da"] == dict(BM=32, BN=128, num_warps=4, num_stages=4) == R.DA_TILE, (E, T, c)
            assert R._sub(c["BM"], c["da"]) == (4, 32)


def test_k_major_rule_is_rows_per_expert_in_strict_float32_only():
    mix, qwen = (8, 2, 1024, 3584), (64, 8, 2048, 768)
    for dims, T, want in ((mix, 512, False), (mix, 1024, False), (mix, 2048, True), (mix, 8192, True),
                          (qwen, 2048, False), (qwen, 4096, True), (qwen, 8192, True)):
        E, k, H, I = dims
        assert bool(R.config(torch.float32, T, k, E, H, I).get("tw")) is want, (dims, T)
        for dt, tf32 in ((torch.bfloat16, False), (torch.float16, False), (torch.float32, True)):
            assert "tw" not in R.config(dt, T, k, E, H, I, tf32), (dims, T, dt, tf32)
    assert R.K_MAJOR_ROWS == 512


def _args(T, E, H, I, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, device="cuda", generator=g)
    w, idx = torch.topk(torch.softmax(torch.randn(T, E, device="cuda", generator=g), -1), k, -1)
    w = w / w.sum(-1, keepdim=True)
    gu = torch.randn(E, 2 * I, H, device="cuda", generator=g) / H ** 0.5
    dn = torch.randn(E, H, I, device="cuda", generator=g) / I ** 0.5
    dout = torch.randn(T, H, device="cuda", generator=g)
    return x, idx, w, gu, dn, dout


def _step(x, idx, w, gu, dn, dout, cfg=None):
    out, _bad, saved = R.forward(x, idx, w, gu, dn, "silu", save=True, cfg=cfg)
    return (out,) + tuple(R.backward(dout, x, idx, w, gu, dn, "silu", saved, cfg=cfg))


@_cuda
def test_k_major_copy_is_the_weight_in_one_launch():
    for shape in ((3, 200, 72), (2, 64, 64), (1, 1, 5)):
        wt = torch.randn(*shape, device="cuda")
        R.LAUNCHES.clear()
        got = R._k_major(wt)
        assert R.LAUNCHES == {("copy", "transpose"): 1}, R.LAUNCHES
        E, N, K = shape
        assert got.shape == wt.shape and got.stride() == (N * K, 1, N), got.stride()
        assert torch.equal(got, wt)


@_cuda
def test_k_major_forward_keeps_the_bits_and_matches_float64(monkeypatch):
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    T, E, H, I, k = 600, 2, 256, 384, 2                  # 600 rows per expert: the rule applies
    cfg = R.config(torch.float32, T, k, E, H, I)
    assert cfg.get("tw"), cfg
    a = _args(T, E, H, I, k)
    R.LAUNCHES.clear()
    got = _step(*a)
    assert R.LAUNCHES.get(("copy", "transpose")) == 2, R.LAUNCHES      # gate_up and down, forward only
    assert all(torch.equal(p, q) for p, q in zip(got, _step(*a)))
    plain = _step(*a, cfg={kk: v for kk, v in cfg.items() if kk != "tw"})
    for nm, p, q in zip(("out", "dx", "dw", "dgu", "ddn"), got, plain):
        assert torch.equal(p, q), nm
    x, idx, w, gu, dn, dout = (t.detach().cpu().double() if t.is_floating_point() else t.cpu() for t in a)
    x, w, gu, dn = (t.requires_grad_() for t in (x, w, gu, dn))
    ref = torch.zeros_like(x)
    for j in range(k):
        for e in range(E):
            m = idx[:, j] == e
            gt, up = (x[m] @ gu[e].T).chunk(2, -1)
            ref = ref.index_add(0, m.nonzero()[:, 0], w[m, j, None] * ((torch.nn.functional.silu(gt) * up) @ dn[e].T))
    grads = torch.autograd.grad(ref, (x, w, gu, dn), dout)
    for nm, p, r in zip(("out", "dx", "dw", "dgu", "ddn"), got, (ref,) + grads):
        err = ((p.double().cpu() - r).abs().max() / r.abs().max()).item()
        assert err < 1e-5, (nm, err)


@_cuda
def test_token_bits_do_not_depend_on_whether_its_batch_takes_the_k_major_rule(monkeypatch):
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    T, E, H, I, k = 4096, 4, 256, 512, 2
    assert R.config(torch.float32, T, k, E, H, I).get("tw")
    assert not R.config(torch.float32, 512, k, E, H, I).get("tw")
    x, idx, w, gu, dn, dout = _args(T, E, H, I, k)
    full = _step(x, idx, w, gu, dn, dout)
    for sel in (slice(0, 512), slice(7, 8), slice(5, 4000, 9)):
        part = _step(x[sel].contiguous(), idx[sel].contiguous(), w[sel].contiguous(), gu, dn, dout[sel].contiguous())
        for nm, p, f in zip(("out", "dx", "dw"), part[:3], full[:3]):
            assert torch.equal(p, f[sel]), (nm, sel)
