"""The K block of a half precision tensor core chain (triton_backend.KBLOCK_GRID, same_k_chain): a
tuned pick may take another BK when every K slab is full, and runs only after it gave the default's
bits on seeded operands on this GPU; the default config and its bits are unchanged."""

import pytest
import torch

from truestar import kernel as K
from truestar.kernel import Graph, tune
from truestar.kernel import compiler as KC
from truestar.kernel import triton_backend as tb

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def linear(N, Kd, dtype="bfloat16", rows=None):
    """relu(x @ w.T + b): half precision operands, a float32 bias, a float32 output."""
    g = Graph()
    x = g.input("x", (rows or K.sym("M"), Kd), dtype)
    w = g.input("w", (N, Kd), dtype)
    b = g.input("b", (N,), "float32")
    (_, kern), = g.fuse({"y": g.relu(x @ g.transpose(w, 0, 1) + b)})
    return kern


def data(M, N, Kd, dtype, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    return {"x": torch.randn(M, Kd, device="cuda", generator=gen).to(dt),
            "w": (torch.randn(N, Kd, device="cuda", generator=gen) / Kd ** 0.5).to(dt),
            "b": torch.randn(N, device="cuda", generator=gen)}


def plan_env(ck):
    return ck.art.plan, next(iter(ck._fast.values())).env


@gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("det", [True, False])
def test_every_k_block_of_a_full_slab_chain_gives_the_default_bits(dtype, det):
    """Fails before: order_candidates had no config with another BK (BK was part of the order key
    alone). After: the K block candidates are there, every one is a same_k_chain pair of the
    default, and each gives the default's output bit for bit (K 2048: with deterministic K chunks
    of 1024 in deterministic mode)."""
    M, N, Kd = 512, 256, 2048
    kern, ins = linear(N, Kd, dtype), data(M, N, Kd, dtype)
    probe = K.compile(kern, "cuda", tune=False, deterministic=det)
    ref = probe(**ins)
    p, env = plan_env(probe)
    d = tb.default_config(p, env)
    moved = [c for c in tb.order_candidates(p, env) if c["BK"] != d["BK"]]
    assert len(moved) >= 3, tb.order_candidates(p, env)
    for c in moved:
        assert tb.same_k_chain(p, env, d, c) and tb.same_order(p, env, d, c)
        assert tb.order_key(p, env, c) != tb.order_key(p, env, d)
        assert torch.equal(K.compile(kern, "cuda", _config=c, deterministic=det)(**ins), ref), c
    exact = torch.relu(ins["x"].double() @ ins["w"].double().T + ins["b"].double())
    assert (ref.double() - exact).abs().max() <= 2 ** -7 * exact.abs().max() + 1e-3   # one 16 bit rounding


@gpu
def test_a_chain_with_a_masked_tail_or_float32_operands_keeps_its_k_block(monkeypatch):
    """K 1000 (no BK of the grid fills every slab) and float32 operands tune no BK; neither does
    TRUESTAR_KBLOCK=0."""
    for kern, ins in ((linear(256, 1000), data(256, 256, 1000, "bfloat16")),
                      (linear(256, 2048, "float32"), data(256, 256, 2048, "float32")),):
        ck = K.compile(kern, "cuda", tune=False, deterministic=True)
        ck(**ins)
        p, env = plan_env(ck)
        d = tb.default_config(p, env)
        assert all(c["BK"] == d["BK"] for c in tb.order_candidates(p, env))
        assert not tb.same_k_chain(p, env, d, dict(d, BK=32))
    kern, ins = linear(256, 2048), data(256, 256, 2048, "bfloat16")
    ck = K.compile(kern, "cuda", tune=False, deterministic=True)
    ck(**ins)
    p, env = plan_env(ck)
    d = tb.default_config(p, env)
    assert tb.same_k_chain(p, env, d, dict(d, BK=32))
    monkeypatch.setenv("TRUESTAR_KBLOCK", "0")
    assert not tb.same_k_chain(p, env, d, dict(d, BK=32))
    assert all(c["BK"] == d["BK"] for c in tb.order_candidates(p, env))


@gpu
def test_a_k_block_pick_that_changes_the_bits_is_refused(monkeypatch, tmp_path):
    """The seeded bitwise gate behind a K block pick: a search that picked a moved K block whose
    output differs from the default's keeps the default, and a cached one is refused with TS1790 on
    first use. Every K block of a full slab chain gives the default bits on this GPU (the test
    above), so the difference is planted in the comparison (_same_output reports a mismatch for
    the moved pick); what is checked here is that the gate runs for a K block move and acts on
    its answer."""
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    K.clear_memory_cache()
    kern, ins = linear(256, 2048, rows=4096), data(4096, 256, 2048, "bfloat16")
    probe = K.compile(kern, "cuda", tune=False, deterministic=False)
    ref = probe(**ins)
    p, env = plan_env(probe)
    d = tb.default_config(p, env)
    bad = dict(d, BK=32 if d["BK"] != 32 else 64)
    assert tb.check_config(p, env, bad) is None and tb.moves_kblock(p, env, bad)
    real_same = KC.CompiledKernel._same_output
    asked = []

    def same(self, got, L, ip, a, b, piece=None):
        asked.append(b)
        return False if b.get("BK") != d["BK"] else real_same(self, got, L, ip, a, b, piece)
    monkeypatch.setattr(KC.CompiledKernel, "_same_output", same)
    monkeypatch.setattr(tb, "order_candidates", lambda p, env: [tb.default_config(p, env), bad])
    real = tune.search
    monkeypatch.setattr(tune, "search", lambda make, cands, budget=None: (cands[1], real(make, cands, budget)[1]))
    n = len(tune.stats.log)
    ck = K.compile(kern, "cuda", tune=True, deterministic=False)
    assert torch.equal(ck(**ins), ref)
    assert ck.launch_configs()[0][1] == d
    assert tune.stats.log[n]["order_check"] == "failed: kept the default"
    # a cache entry with that pick: refused on first use
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    monkeypatch.setattr(tune, "load", lambda key, check: bad if check(bad) is None else None)
    with pytest.warns(KC.FoldedTileRefused, match="TS1790"):
        ck = K.compile(kern, "cuda", tune=True, deterministic=False)
        out = ck(**ins)
    assert torch.equal(out, ref)
    K.clear_memory_cache()
