"""16 bit routed experts, the wider tiles of routed.config (12-09, L40S):

* the rule is a function of the dims: from ``HALF_ROWS`` (512) rows per expert the forward's up and
  down projections take ``HALF_UP`` and ``HALF_DOWN`` and the backward's da, dx and gate_up weight
  gradient kernels take ``HALF_DA``, ``HALF_DX`` and ``HALF_WGU``; below that nothing changes; BK and
  the down weight gradient's tile never change (BK sets the order of every sum);
* CUDA: the new tiles give the bits of the old tiles, forward and every gradient, in bfloat16 and
  float16, at dims that take the rule.
"""

from __future__ import annotations

import pytest
import torch

from truestar.moe import routed as R

_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and R.available()), reason="needs CUDA and Triton")
OLD128 = dict(up=dict(BN=64, num_warps=8, num_stages=3), rows=dict(BN=128, num_warps=8, num_stages=3),
              wg=dict(BM=128, BN=128, BK=64, num_warps=4, num_stages=3))
NEW_KEYS = ("down", "da", "dx", "wgu")


def test_half_tile_rule_follows_rows_per_expert():
    mix, qwen = (8, 2, 1024, 3584), (64, 8, 2048, 768)
    # (dims, T, wider tiles): rows per expert 128, 512, 2048 / 64, 256, 1024
    for dims, T, new in ((mix, 512, False), (mix, 2048, True), (mix, 8192, True),
                         (qwen, 512, False), (qwen, 2048, False), (qwen, 8192, True)):
        E, k, H, I = dims
        for dt in (torch.bfloat16, torch.float16):
            c = R.config(dt, T, k, E, H, I)
            assert c["BK"] == 64 and c["wg"] == OLD128["wg"] and "wgd" not in c, (dims, T, c)
            assert c["BM"] == (128 if T * k // E >= 256 else 64), (dims, T, c)
            if new:
                assert c["up"] == R.HALF_UP and c["down"] == R.HALF_DOWN, (dims, T, c)
                assert c["da"] == R.HALF_DA and c["dx"] == R.HALF_DX and c["wgu"] == R.HALF_WGU, (dims, T, c)
            else:
                assert not any(kn in c for kn in NEW_KEYS) and c["up"] != R.HALF_UP, (dims, T, c)
    for t in (R.HALF_UP, R.HALF_DOWN, R.HALF_DA, R.HALF_DX):
        assert R._sub(128, t) == (2, 64)
    assert R.HALF_WGU["BK"] == OLD128["wg"]["BK"] and R.HALF_ROWS == 512


def _args(T, E, H, I, k, dt, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, device="cuda", generator=g).to(dt)
    w, idx = torch.topk(torch.softmax(torch.randn(T, E, device="cuda", generator=g), -1), k, -1)
    w = (w / w.sum(-1, keepdim=True)).to(dt)
    gu = (torch.randn(E, 2 * I, H, device="cuda", generator=g) / H ** 0.5).to(dt)
    dn = (torch.randn(E, H, I, device="cuda", generator=g) / I ** 0.5).to(dt)
    dout = torch.randn(T, H, device="cuda", generator=g).to(dt)
    return x, idx, w, gu, dn, dout


def _step(x, idx, w, gu, dn, dout, cfg=None):
    out, _bad, saved = R.forward(x, idx, w, gu, dn, "silu", save=True, cfg=cfg)
    return (out,) + tuple(R.backward(dout, x, idx, w, gu, dn, "silu", saved, cfg=cfg))


@_cuda
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dims", [(1200, 4, 256, 384, 2), (1100, 4, 256, 320, 2)])
def test_half_tiles_keep_the_old_tiles_bits(dims, dt, monkeypatch):
    """600 and 550 rows per expert (the wider tiles); I 320: the 128 and 256 column tiles end in
    masked columns, and 550 rows end in a partial 128 row plan tile."""
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    T, E, H, I, k = dims
    cfg = R.config(dt, T, k, E, H, I)
    assert cfg["BM"] == 128 and cfg.get("down") == R.HALF_DOWN and cfg.get("dx") == R.HALF_DX, cfg
    old = {kk: v for kk, v in cfg.items() if kk not in NEW_KEYS} | {kk: dict(v) for kk, v in OLD128.items()}
    a = _args(T, E, H, I, k, dt)
    got = _step(*a)
    want = _step(*a, cfg=old)
    for nm, p, q in zip(("out", "dx", "dw", "dgu", "ddn"), got, want):
        assert torch.equal(p, q), nm
    assert all(torch.equal(p, q) for p, q in zip(got, _step(*a)))
