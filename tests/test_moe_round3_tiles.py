"""Strict float32 routed experts, round 3 of the L40S tuning (routed.config, 12-07):

* the da kernel takes ``DA_TILE`` (32 x 128 on 4 warps, 4 stages) and the weight gradients
  ``WG_TILE`` (128 x 128 on 8 warps, 2 stages) at every strict float32 batch;
* under 96 rows per expert (64 row tiles) the up projection is 128 columns wide;
* 16 bit and TF32 configs keep their tiles;
* CUDA: the new tiles give the bits of the round 2 tiles, forward and every gradient, on a batch of
  each rule (strict float32: each output is one fused multiply add chain over its reduction index in
  order, whatever the tile).
"""

from __future__ import annotations

import pytest
import torch

from truestar.moe import routed as R

_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and R.available()), reason="needs CUDA and Triton")

ROUND2_DA = dict(BM=64, BN=256, num_warps=8, num_stages=3)
ROUND2_WG_BIG = dict(BM=128, BN=256, BK=16, num_warps=8, num_stages=3)
ROUND2_WG_SMALL = dict(BM=128, BN=128, BK=16, num_warps=4, num_stages=3)


def test_round3_tiles_in_strict_float32():
    assert R.DA_TILE == dict(BM=32, BN=128, num_warps=4, num_stages=4)
    assert R.WG_TILE == dict(BM=128, BN=128, BK=16, num_warps=8, num_stages=2)
    for (E, k, H, I) in ((8, 2, 1024, 3584), (64, 8, 2048, 768)):
        for T in (512, 2048, 8192):
            c = R.config(torch.float32, T, k, E, H, I)
            assert c["wg"] == R.WG_TILE, (E, T, c)
            if T * k / E >= 96:
                assert c["da"] == R.DA_TILE and c["BM"] == 128, (E, T, c)
            else:
                assert c["BM"] == 64 and c["up"] == dict(BN=128, num_warps=4, num_stages=3), (E, T, c)
                assert "da" not in c, (E, T, c)


def test_round3_leaves_16_bit_and_tf32_alone():
    for T in (512, 2048, 8192):
        for dt, tf32 in ((torch.bfloat16, False), (torch.float16, False), (torch.float32, True)):
            c = R.config(dt, T, 8, 64, 2048, 768, tf32)
            assert c["wg"]["BN"] == 128 and c["wg"]["num_warps"] == 4, (T, dt, c)
            assert c.get("da", R.HALF_DA) != R.DA_TILE, (T, dt, c)
            if tf32:
                assert "da" not in c and c["up"]["BN"] == 64, (T, c)
            else:       # 16 bit: its own tiles (tests/test_moe_half_tiles.py), none of the strict float32 rounds
                assert c["up"] in (R.HALF_UP, dict(BN=64, num_warps=4, num_stages=3), dict(BN=64, num_warps=8, num_stages=3)), (T, dt, c)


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


def _round2(cfg):
    old = dict(cfg)
    if cfg["BM"] == 128:
        old["da"] = dict(ROUND2_DA)
        old["wg"] = dict(ROUND2_WG_BIG)
    else:
        old["up"] = dict(BN=64, num_warps=4, num_stages=3)
        old["wg"] = dict(ROUND2_WG_SMALL)
    return old


@_cuda
@pytest.mark.parametrize("dims", [(300, 4, 256, 384, 2), (160, 16, 256, 192, 4)])
def test_round3_tiles_keep_the_round2_bits(dims, monkeypatch):
    """(300, 4, ...): 150 rows per expert, the 128 row rule; (160, 16, ...): 40, the 64 row rule."""
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    T, E, H, I, k = dims
    cfg = R.config(torch.float32, T, k, E, H, I)
    a = _args(T, E, H, I, k)
    got = _step(*a)
    old = _step(*a, cfg=_round2(cfg))
    for nm, p, q in zip(("out", "dx", "dw", "dgu", "ddn"), got, old):
        assert torch.equal(p, q), nm
    assert all(torch.equal(p, q) for p, q in zip(got, _step(*a)))
