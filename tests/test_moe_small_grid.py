"""Strict float32 routed experts on small grids: each row kernel may cut the plan's 128 row tiles
into 64 row programs (routed.config's small grid rule, routed._sub).

* the rule is a function of the dims (mixtral T512 and T2048 take it, T8192 does not; 16 bit and
  TF32 configs never do), and a sub tile must divide the plan tile;
* CUDA: the small grid configs give the bits of the plain 128 row tiles, forward and every gradient,
  two runs are bitwise equal, the result matches float64, and a token's rows are the same bits in
  a batch that takes the rule and in one that does not.
"""

from __future__ import annotations

import pytest
import torch

from truestar.moe import routed as R

MIXTRAL = dict(k=2, E=8, H=1024, I=3584)
SUBS = ("up", "down", "da", "dx")
_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and R.available()), reason="needs CUDA and Triton")


def _cfg(T, dtype=torch.float32, tf32=False, **d):
    d = {**MIXTRAL, **d}
    return R.config(dtype, T, d["k"], d["E"], d["H"], d["I"], tf32)


def test_small_grids_take_64_row_programs_in_strict_float32():
    """mixtral T512: up 8 x 28 programs, down 8 x 4, da 8 x 14, dx 8 x 4 at the 128 row tile."""
    for T in (512, 2048):
        c = _cfg(T)
        assert c["BM"] == 128 and c["BK"] == 16
        for kname in ("up", "down", "dx"):
            assert c[kname]["BM"] == 64 and c[kname]["num_warps"] == 4, (T, kname, c)
        assert c["da"] == R.DA_TILE, c                  # da: its own tile at every batch
    big = _cfg(8192)
    assert big["BM"] == 128
    assert "BM" not in big["up"] and not any(kn in big for kn in ("down", "dx")), big
    assert big["da"] == R.DA_TILE, big


def test_small_grid_rule_leaves_16_bit_tf32_and_wgrad_alone():
    for T in (512, 2048, 8192):
        c = _cfg(T, torch.float32, True)
        assert set(c) == {"BM", "BK", "up", "rows", "wg"} and "BM" not in c["up"], (T, c)
        for dt in (torch.bfloat16, torch.float16):
            # 16 bit: its own tiles (tests/test_moe_half_tiles.py), never the strict float32 small grid ones
            c = _cfg(T, dt)
            assert c["BK"] == 64 and c.get("up") in (R.HALF_UP, dict(BN=64, num_warps=4, num_stages=3), dict(BN=64, num_warps=8, num_stages=3)), (T, dt, c)
            assert c.get("down", R.HALF_DOWN) == R.HALF_DOWN and c.get("dx", R.HALF_DX) == R.HALF_DX, (T, dt, c)
        assert not any(kn in _cfg(T) for kn in ("wgd", "wgu"))


def test_sub_tile_must_divide_the_plan_tile():
    assert R._sub(128, {"BM": 64}) == (2, 64)
    assert R._sub(128, {}) == (1, 128)
    with pytest.raises(ValueError):
        R._sub(128, {"BM": 48})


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


def _plain(cfg):
    return {kk: v for kk, v in cfg.items() if kk not in SUBS} | {"up": {kk: v for kk, v in cfg["up"].items() if kk != "BM"}}


@_cuda
def test_small_grid_configs_keep_the_bits_and_match_float64(monkeypatch):
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    T, E, H, I, k = 300, 4, 256, 384, 2
    cfg = R.config(torch.float32, T, k, E, H, I)
    assert all(cfg[kn]["BM"] == 64 for kn in ("up", "down", "dx")) and cfg["da"] == R.DA_TILE, cfg
    a = _args(T, E, H, I, k)
    got = _step(*a)
    assert all(torch.equal(p, q) for p, q in zip(got, _step(*a)))
    plain = _step(*a, cfg=_plain(cfg))
    for nm, p, q in zip(("out", "dx", "dw", "dgu", "ddn"), got, plain):
        assert torch.equal(p, q), nm
    # float64: the same routes, the same kernels' maths in double on the CPU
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
def test_token_bits_do_not_depend_on_whether_its_batch_takes_the_small_grid_rule(monkeypatch):
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    T, E, H, I, k = 8192, 8, 256, 2048, 8
    full_cfg = R.config(torch.float32, T, k, E, H, I)
    assert not any(kn in full_cfg for kn in ("down", "dx")) and full_cfg.get("tw"), full_cfg
    part_cfg = R.config(torch.float32, 512, k, E, H, I)
    assert all(part_cfg[kn]["BM"] == 64 for kn in ("up", "down", "dx")), part_cfg
    x, idx, w, gu, dn, dout = _args(T, E, H, I, k)
    full = _step(x, idx, w, gu, dn, dout)
    for sel in (slice(0, 512), slice(100, 101), slice(3, 3000, 7)):
        part = _step(x[sel].contiguous(), idx[sel].contiguous(), w[sel].contiguous(), gu, dn, dout[sel].contiguous())
        for nm, p, f in zip(("out", "dx", "dw"), part[:3], full[:3]):
            assert torch.equal(p, f[sel]), (nm, sel)
