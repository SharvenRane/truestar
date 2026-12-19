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
    triton_backend.KBLOCK off."""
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
    monkeypatch.setattr("truestar.kernel.triton_backend.KBLOCK", False)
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


@gpu
def test_a_refused_pick_falls_to_the_next_fastest_tile_with_the_default_bits(monkeypatch, tmp_path):
    """Fail before / pass after (S1 GPT-124M and ViT-B/16 weight gradients on an L40S, 2026-12-10):
    the search's fastest tile moved the K block and failed the seeded bitwise check, and the launch
    fell to the default although a tile on the default's own K walk had timed faster than it. Now
    the next fastest timed tiles that beat the default are checked the same way and the first that
    gives the default's bits runs (no TS1790 then); the output is the default's bit for bit. The
    mismatch of the moved pick is planted in the comparison, as in the test above."""
    import warnings
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern, ins = linear(256, 2048, rows=4096), data(4096, 256, 2048, "bfloat16")
    probe = K.compile(kern, "cuda", tune=False, deterministic=False)
    ref = probe(**ins)
    p, env = plan_env(probe)
    d = tb.default_config(p, env)
    bad = dict(d, BK=32 if d["BK"] != 32 else 64)
    good = next(c for c in tb.order_candidates(p, env)
                if c != d and c.get("BK") == d["BK"] and tb.order_key(p, env, c) == tb.order_key(p, env, d))
    assert tb.moves_kblock(p, env, bad) and not tb.moves_kblock(p, env, good)
    real_same = KC.CompiledKernel._same_output
    asked = []

    def same(self, got, L, ip, a, b, piece=None):
        asked.append(b)
        return False if b == bad else real_same(self, got, L, ip, a, b, piece)
    monkeypatch.setattr(KC.CompiledKernel, "_same_output", same)
    monkeypatch.setattr(tb, "order_candidates", lambda p, env: [tb.default_config(p, env), bad, good])
    real = tune.search

    def search(make, cands, budget=None):
        rec = real(make, cands, budget)[1]
        # the timing ranks bad first, then good, then the default (planted: timing is not the subject)
        rec["timed"] = [[cands[0], 3.0], [cands[1], 1.0], [cands[2], 2.0]]
        rec["default_ms"], rec["best_ms"] = 3.0, 1.0
        return cands[1], rec
    monkeypatch.setattr(tune, "search", search)
    n = len(tune.stats.log)
    ck = K.compile(kern, "cuda", tune=True, deterministic=False)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = ck(**ins)
    assert torch.equal(out, ref)
    assert ck.launch_configs()[0][1] == good
    assert asked[:2] == [bad, good]
    r = tune.stats.log[n]
    assert r["order_check"].startswith("failed for the fastest tile") and r["kept_ms"] == 2.0
    assert not any(issubclass(w.category, KC.FoldedTileRefused) for w in seen)
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()


@gpu
def test_the_next_tiles_on_the_default_k_walk_are_checked_first(monkeypatch, tmp_path):
    """Fail before / pass after (S1 GPT-124M %d_mul_71 on an L40S, 2026-12-10): after the refused
    pick the three next fastest timed tiles all moved the K block, so the three checks failed and the
    default (0.79 ms) ran although a tile on its own K walk had timed 0.33 ms. Now the tiles on the
    default's K walk are checked first: with four faster K moving tiles planted ahead of the good
    one, the good one is the first checked and runs."""
    import warnings
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern, ins = linear(256, 2048, rows=4096), data(4096, 256, 2048, "bfloat16")
    probe = K.compile(kern, "cuda", tune=False, deterministic=False)
    ref = probe(**ins)
    p, env = plan_env(probe)
    d = tb.default_config(p, env)
    bad = dict(d, BK=32 if d["BK"] != 32 else 64)
    good = next(c for c in tb.order_candidates(p, env)
                if c != d and c.get("BK") == d["BK"] and tb.order_key(p, env, c) == tb.order_key(p, env, d))
    movers = [dict(bad, num_stages=s) for s in (1, 2, 4, 5)]
    assert all(tb.moves_kblock(p, env, c) for c in movers) and not tb.moves_kblock(p, env, good)
    assert KC.FOLDED_NEXT_TRIES < len(movers)
    real_same = KC.CompiledKernel._same_output
    asked = []

    def same(self, got, L, ip, a, b, piece=None):
        asked.append(b)
        return False if b == bad or b in movers else real_same(self, got, L, ip, a, b, piece)
    monkeypatch.setattr(KC.CompiledKernel, "_same_output", same)
    monkeypatch.setattr(tb, "order_candidates", lambda p, env: [tb.default_config(p, env), bad, good])
    real = tune.search

    def search(make, cands, budget=None):
        rec = real(make, cands, budget)[1]
        # planted timing: bad, then the four K moving tiles, then good, then the default
        rec["timed"] = [[cands[0], 3.0], [cands[1], 1.0], [cands[2], 2.0]] + [[c, 1.1 + 0.1 * i]
                                                                               for i, c in enumerate(movers)]
        rec["default_ms"], rec["best_ms"] = 3.0, 1.0
        return cands[1], rec
    monkeypatch.setattr(tune, "search", search)
    n = len(tune.stats.log)
    ck = K.compile(kern, "cuda", tune=True, deterministic=False)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = ck(**ins)
    assert torch.equal(out, ref)
    assert ck.launch_configs()[0][1] == good
    assert asked[:2] == [bad, good]
    r = tune.stats.log[n]
    assert r["kept_ms"] == 2.0 and [c for c, _, _ in r["next_checked"]] == [good]
    assert not any(issubclass(w.category, KC.FoldedTileRefused) for w in seen)
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()


@gpu
def test_no_tile_faster_than_the_default_with_its_bits_keeps_the_default(monkeypatch, tmp_path):
    """The same search where the only other timed tile is slower than the default: nothing more is
    checked, the default runs and TS1790 names the refused pick, as before."""
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern, ins = linear(256, 2048, rows=4096), data(4096, 256, 2048, "bfloat16")
    probe = K.compile(kern, "cuda", tune=False, deterministic=False)
    ref = probe(**ins)
    p, env = plan_env(probe)
    d = tb.default_config(p, env)
    bad = dict(d, BK=32 if d["BK"] != 32 else 64)
    good = next(c for c in tb.order_candidates(p, env)
                if c != d and c.get("BK") == d["BK"] and tb.order_key(p, env, c) == tb.order_key(p, env, d))
    real_same = KC.CompiledKernel._same_output
    asked = []

    def same(self, got, L, ip, a, b, piece=None):
        asked.append(b)
        return False if b == bad else real_same(self, got, L, ip, a, b, piece)
    monkeypatch.setattr(KC.CompiledKernel, "_same_output", same)
    monkeypatch.setattr(tb, "order_candidates", lambda p, env: [tb.default_config(p, env), bad, good])
    real = tune.search

    def search(make, cands, budget=None):
        rec = real(make, cands, budget)[1]
        rec["timed"] = [[cands[0], 2.0], [cands[1], 1.0], [cands[2], 2.5]]
        rec["default_ms"], rec["best_ms"] = 2.0, 1.0
        return cands[1], rec
    monkeypatch.setattr(tune, "search", search)
    ck = K.compile(kern, "cuda", tune=True, deterministic=False)
    with pytest.warns(KC.FoldedTileRefused, match="TS1790"):
        out = ck(**ins)
    assert torch.equal(out, ref)
    assert ck.launch_configs()[0][1] == d
    assert asked == [bad]
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()


def test_bits_equal_is_a_bits_check():
    """A NaN has its own bits (torch.equal calls it unequal to itself); -0 and +0 differ."""
    nan = torch.tensor([float("nan"), 1.0])
    assert not torch.equal(nan, nan.clone()) and KC.bits_equal(nan, nan.clone())
    assert torch.equal(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert not KC.bits_equal(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert not KC.bits_equal(torch.zeros(2), torch.zeros(3))
    assert not KC.bits_equal(torch.zeros(2), torch.zeros(2, dtype=torch.float64))
    assert KC.bits_equal(torch.zeros(0), torch.zeros(0))


def sqrt_linear(N, Kd, rows):
    """sqrt(x @ w.T + b): NaN wherever the product is negative, as a layer norm epilogue that takes
    the square root of a variance read from a seeded check operand."""
    g = Graph()
    x = g.input("x", (rows, Kd), "bfloat16")
    w = g.input("w", (N, Kd), "bfloat16")
    b = g.input("b", (N,), "float32")
    (_, kern), = g.fuse({"y": g.sqrt(x @ g.transpose(w, 0, 1) + b)})
    return kern


@gpu
def test_a_tile_with_the_default_bits_is_kept_where_the_output_holds_nan(monkeypatch, tmp_path):
    """Fail before / pass after (S1 ViT-B/16 %d_mul_66 and GPT-124M %d_mul_71 on an L40S,
    2026-12-10): the config check compared outputs with torch.equal, which calls NaN unequal to
    itself, so an epilogue giving NaN on the seeded operands refused every tile, even one with the
    default's bits, and the default ran (TS1790 for a folded kernel). Now the check compares bits:
    the faster tile on the default's K walk runs and its output equals the default's bit for bit."""
    import warnings
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern, ins = sqrt_linear(256, 2048, 4096), data(4096, 256, 2048, "bfloat16")
    probe = K.compile(kern, "cuda", tune=False, deterministic=False)
    ref = probe(**ins)
    assert torch.isnan(ref).any()
    p, env = plan_env(probe)
    d = tb.default_config(p, env)
    good = next(c for c in tb.order_candidates(p, env)
                if c != d and c.get("BK") == d["BK"] and tb.order_key(p, env, c) == tb.order_key(p, env, d))
    monkeypatch.setattr(tb, "order_candidates", lambda p, env: [tb.default_config(p, env), good])
    real = tune.search

    def search(make, cands, budget=None):
        rec = real(make, cands, budget)[1]
        rec["timed"] = [[cands[0], 2.0], [cands[1], 1.0]]      # planted: good is the faster
        rec["default_ms"], rec["best_ms"] = 2.0, 1.0
        return cands[1], rec
    monkeypatch.setattr(tune, "search", search)
    n = len(tune.stats.log)
    ck = K.compile(kern, "cuda", tune=True, deterministic=False)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = ck(**ins)
    assert ck.launch_configs()[0][1] == good
    assert torch.equal(out.contiguous().view(-1).view(torch.uint8), ref.contiguous().view(-1).view(torch.uint8))
    assert "failed" not in str(tune.stats.log[n].get("order_check"))
    assert not any(issubclass(w.category, KC.FoldedTileRefused) for w in seen)
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
