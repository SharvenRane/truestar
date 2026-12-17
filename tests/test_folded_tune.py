"""Folded contractions (batch axes folded into the rows, most transformer linears) tune their tile
on the frozen K walk and keep a choice only when it gives FOLDED_TILE's bits (TRUESTAR_FOLDED_TUNE)."""

import pytest
import torch

from truestar import kernel as K

from truestar.kernel import Graph, ir, tune
from truestar.kernel import triton_backend as tb

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def folded(dtype="bfloat16", n=2048, k=512):
    g = Graph()
    x = g.input("x", (K.sym("B"), K.sym("T"), k), dtype)
    w = g.input("w", (n, k), dtype)
    (_, kern), = g.fuse({"y": x @ g.transpose(w, 0, 1)})
    return kern


def folded_plan(dtype="bfloat16"):
    return tb.generate(ir.canonicalize(folded(dtype))[0], {"deterministic": True})[1]


def test_folded_candidates_keep_the_walk_and_need_the_switch(monkeypatch):
    p = folded_plan()
    assert p.fold
    env = {"s0": 32, "s1": 256}
    d = tb.default_config(p, env)
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "0")
    assert tb.order_candidates(p, env) == [d]
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    cands = tb.order_candidates(p, env)
    assert cands[0] == d and len(cands) > 1
    for c in cands:
        # order free keys, or another K block of the same tensor core chain (KBLOCK_GRID)
        if c["BK"] != d["BK"]:
            assert tb.same_k_chain(p, env, d, c)
            c = dict(c, BK=d["BK"])
        assert {k for k in c if c[k] != d.get(k)} <= set(tb.ORDER_FREE["contraction"])
        assert tb.order_key(p, env, c) == tb.order_key(p, env, d)


def test_folded_worth_tuning_from_the_folded_threshold(monkeypatch):
    p = folded_plan()
    big, small = {"s0": 8, "s1": 256}, {"s0": 1, "s1": 4}     # 2048 and 4 rows, N 2048, K 512
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    assert tb.work(p, big) >= tb.FOLDED_TUNE_WORK and tb.worth_tuning(p, big)
    assert not tb.worth_tuning(p, small)
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "0")
    assert not tb.worth_tuning(p, big)       # the plain contraction threshold (1 << 32)


@gpu
def test_folded_tuned_tile_gives_the_folded_tile_bits_cuda(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    K.clear_memory_cache()
    kern = folded()
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(16, 256, 512, device="cuda", generator=gen).bfloat16()
    w = torch.randn(2048, 512, device="cuda", generator=gen).bfloat16()
    n = len(tune.stats.log)
    ck = K.compile(kern, "cuda", tune=True, deterministic=True)
    out = ck(x=x, w=w)
    (_, cfg, src), = ck.launch_configs()
    p, env = ck.art.plan, next(iter(ck._fast.values())).env
    d = tb.default_config(p, env)
    assert src in ("order tuned", "cache", "shape cache"), src
    assert tb.same_order(p, env, d, cfg)      # the order class, or another K block of the same chain
    recs = [r for r in tune.stats.log[n:] if r.get("order_check")]
    if cfg != d:
        assert recs and recs[-1]["order_check"] == "bitwise equal to the default"
    ref = K.compile(kern, "cuda", _config=d, deterministic=True)(x=x, w=w)
    assert torch.equal(out, ref)
    # another batch size reuses the choice (the key ignores batch symbols) and every row keeps the
    # bits it has alone in a batch of one
    x2 = x[:3]
    assert torch.equal(ck(x=x2, w=w), ref[:3])
    K.clear_memory_cache()


def _ins_f32():
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(16, 256, 512, device="cuda", generator=gen)
    w = torch.randn(2048, 512, device="cuda", generator=gen)
    return x, w


def _admit_split_plant(monkeypatch):
    """Let a deterministic folded launch sum K in two halves (SPLIT_K 2, refused by check_config in
    deterministic mode) and pass it off as the default's order (order_key ignores SPLIT_K): a tile
    with a really different K order that the tuner's static checks cannot tell apart. Measured on
    the G14 (sm_120): float32 [16, 256, 512] x [2048, 512] differs from FOLDED_TILE by up to 1.2e-4."""
    real_check, real_key = tb.check_config, tb.order_key
    monkeypatch.setattr(tb, "check_config",
                        lambda p, env, c: None if c.get("SPLIT_K", 1) == 2 else real_check(p, env, c))
    monkeypatch.setattr(tb, "order_key",
                        lambda p, env, c: real_key(p, env, {k: v for k, v in c.items() if k != "SPLIT_K"}))


def _plant(p, env):
    return dict(tb.default_config(p, env), SPLIT_K=2)


@gpu
def test_a_tuned_tile_with_another_k_order_is_refused_cuda(monkeypatch, tmp_path):
    """Fail before / pass after: the search is made to pick a tile that sums K in two halves; its
    bits differ, so the tuner keeps FOLDED_TILE, says so with TS1790, and the output is the default's."""
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern = folded("float32")
    x, w = _ins_f32()
    ref = K.compile(kern, "cuda", tune=False, deterministic=True)(x=x, w=w)
    K.clear_memory_cache()
    _admit_split_plant(monkeypatch)
    monkeypatch.setattr(tb, "order_candidates", lambda p, env: [tb.default_config(p, env), _plant(p, env)])
    real = tune.search
    monkeypatch.setattr(tune, "search", lambda make, cands, budget=None: (cands[1], real(make, cands, budget)[1]))
    n = len(tune.stats.log)
    ck = K.compile(kern, "cuda", tune=True, deterministic=True)
    with pytest.warns(KC.FoldedTileRefused, match="TS1790"):
        out = ck(x=x, w=w)
    (_, cfg, _), = ck.launch_configs()
    p, env = ck.art.plan, next(iter(ck._fast.values())).env
    assert cfg == tb.default_config(p, env)
    assert any(r.get("order_check") == "failed: kept the default" for r in tune.stats.log[n:])
    assert torch.equal(out, ref)
    K.clear_memory_cache()


@gpu
def test_a_cached_tile_with_another_k_order_is_refused_on_first_use_cuda(monkeypatch, tmp_path):
    """A cached folded choice is checked bitwise in every process before its first use: a planted
    cache entry that sums K in two halves (passed off as the same order) is refused with TS1790 and
    the launch runs FOLDED_TILE."""
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern = folded("float32")
    x, w = _ins_f32()
    probe = K.compile(kern, "cuda", tune=False, deterministic=True)
    ref = probe(x=x, w=w)
    p, env = probe.art.plan, next(iter(probe._fast.values())).env
    planted = _plant(p, env)
    K.clear_memory_cache()
    _admit_split_plant(monkeypatch)
    monkeypatch.setattr(tune, "load", lambda key, check=None: dict(planted))
    ck = K.compile(kern, "cuda", tune=True, deterministic=True)
    with pytest.warns(KC.FoldedTileRefused, match="TS1790"):
        out = ck(x=x, w=w)
    (_, cfg, src), = ck.launch_configs()
    assert cfg == tb.default_config(p, env) and "folded check failed" in src
    assert torch.equal(out, ref)
    assert any(v is False for v in KC.FOLDED_CHECKED.values())
    K.clear_memory_cache()


def test_folded_keys_carry_driver_and_version():
    from truestar.kernel import compiler as KC
    assert isinstance(tb.driver_version(), int)
    assert KC._truestar_version()


@gpu
def test_a_zero_first_call_cannot_admit_a_tile_with_other_bits_cuda(monkeypatch, tmp_path):
    """(Fail before at a180e6e8, probe 8ee7e9ee): the first call has a
    zero weight (adaLN zero, LoRA B = 0), so on the call's own inputs every tile gives zeros. The
    check runs on seeded operands of the call's shapes, so the split K plant is refused with TS1790
    and the later calls with the real weight keep FOLDED_TILE's bits."""
    import warnings
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern = folded("float32")
    x, w = _ins_f32()
    ref = K.compile(kern, "cuda", tune=False, deterministic=True)(x=x, w=w)
    K.clear_memory_cache()
    _admit_split_plant(monkeypatch)
    monkeypatch.setattr(tb, "order_candidates", lambda p, env: [tb.default_config(p, env), _plant(p, env)])
    real = tune.search
    monkeypatch.setattr(tune, "search", lambda make, cands, budget=None: (cands[1], real(make, cands, budget)[1]))
    ck = K.compile(kern, "cuda", tune=True, deterministic=True)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ck(x=x, w=torch.zeros_like(w))
    assert any("TS1790" in str(r.message) for r in rec)
    (_, cfg, _), = ck.launch_configs()
    p, env = ck.art.plan, next(iter(ck._fast.values())).env
    assert cfg == tb.default_config(p, env)
    assert torch.equal(ck(x=x, w=w), ref)
    K.clear_memory_cache()


@gpu
def test_a_cached_tile_is_refused_even_when_the_first_call_is_zero_cuda(monkeypatch, tmp_path):
    """The per process recheck of a cached choice uses the seeded operands too."""
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern = folded("float32")
    x, w = _ins_f32()
    probe = K.compile(kern, "cuda", tune=False, deterministic=True)
    ref = probe(x=x, w=w)
    p, env = probe.art.plan, next(iter(probe._fast.values())).env
    planted = _plant(p, env)
    K.clear_memory_cache()
    _admit_split_plant(monkeypatch)
    monkeypatch.setattr(tune, "load", lambda key, check=None: dict(planted))
    ck = K.compile(kern, "cuda", tune=True, deterministic=True)
    with pytest.warns(KC.FoldedTileRefused, match="TS1790"):
        ck(x=torch.zeros_like(x), w=w)
    assert torch.equal(ck(x=x, w=w), ref)
    K.clear_memory_cache()


def test_check_operands_are_seeded_and_keep_layout():
    from truestar.kernel.compiler import check_operands
    a = torch.zeros(4, 6).t()                     # a strided float view, all zeros
    idx = torch.arange(5)
    one, two = check_operands([a, idx]), check_operands([a, idx])
    assert one[0].shape == a.shape and one[0].stride() == a.stride() and one[0].dtype == a.dtype
    assert torch.equal(one[0], two[0]) and one[0].abs().sum() > 0     # same seed, never the zeros
    assert one[1] is idx                                               # indices stay the call's
    h = check_operands([torch.zeros(3, 3, dtype=torch.bfloat16)])[0]
    assert h.dtype == torch.bfloat16 and h.abs().sum() > 0


def test_check_operands_keep_broadcast_and_overlapping_strides():
    """(Fail before at 537dc115: copy_ into a stride 0 view raised): a broadcast
    operand keeps its stride 0 and one value along it; an overlapping strided view keeps its strides."""
    from truestar.kernel.compiler import check_operands
    bias = torch.zeros(8).expand(4, 3, 8)               # strides (0, 0, 1)
    rows = torch.zeros(5, 1).expand(5, 6)               # strides (1, 0)
    overlap = torch.zeros(10).as_strided((4, 4), (2, 1))  # rows share elements
    got = check_operands([bias, rows, overlap])
    for a, b in zip((bias, rows, overlap), got):
        assert b.shape == a.shape and b.stride() == a.stride() and b.dtype == a.dtype
        assert b.abs().sum() > 0
    assert torch.equal(got[0][0], got[0][3]) and torch.equal(got[1][:, 0], got[1][:, 5])
    assert torch.equal(got[2][0, 2:], got[2][1, :2])        # the shared elements are one value
    again = check_operands([bias, rows, overlap])
    assert all(torch.equal(x, y) for x, y in zip(got, again))
    assert check_operands([torch.zeros(0, 3)])[0].shape == (0, 3)


def _tight_room(monkeypatch, KC):
    """A GPU room rule that refuses the whole folded check (its seeded operands and both outputs)
    but takes half of it, as a training step's strict rule did for the tel step's linear + relu."""
    from truestar.kernel import verify
    seen = {}
    real = KC.CompiledKernel._same_output_bytes

    def spy(self, got, L, a, b):
        n = real(self, got, L, a, b)
        seen["need"] = n
        return n
    monkeypatch.setattr(KC.CompiledKernel, "_same_output_bytes", spy)
    old = verify.set_gpu_room(lambda nbytes, device: nbytes < seen.get("need", 1 << 62))
    return lambda: verify.set_gpu_room(old)


@gpu
def test_a_cached_tile_without_room_for_the_whole_check_is_checked_a_slice_at_a_time_cuda(monkeypatch, tmp_path):
    """Fail before / pass after (S1 tel, 2026-12-05): a cached folded tile whose check did not fit
    beside a training step ran FOLDED_TILE (16 x 64 rows for M 8192: the linear + relu forward took
    380 us against 160 for the step's other GEMM of its size). The check now runs a slice of the
    folded batch at a time when a slice fits: the cached tile is admitted with the default's bits."""
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern = folded("float32")
    x, w = _ins_f32()
    probe = K.compile(kern, "cuda", tune=False, deterministic=True)
    ref = probe(x=x, w=w)
    p, env = probe.art.plan, next(iter(probe._fast.values())).env
    d = tb.default_config(p, env)
    planted = dict(d, BM=64, BN=128)
    assert planted != d and tb.order_key(p, env, planted) == tb.order_key(p, env, d)
    K.clear_memory_cache()
    monkeypatch.setattr(tune, "load", lambda key, check=None: dict(planted))
    undo = _tight_room(monkeypatch, KC)
    try:
        ck = K.compile(kern, "cuda", tune=True, deterministic=True)
        out = ck(x=x, w=w)
    finally:
        undo()
    (_, cfg, src), = ck.launch_configs()
    assert cfg == planted and "pinned" not in src, (cfg, src)
    assert torch.equal(out, ref)
    K.clear_memory_cache()


@gpu
def test_a_slice_at_a_time_check_still_refuses_a_tile_with_other_bits_cuda(monkeypatch, tmp_path):
    """The sliced check compares every element: the planted split K tile is refused (TS1790)."""
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern = folded("float32")
    x, w = _ins_f32()
    probe = K.compile(kern, "cuda", tune=False, deterministic=True)
    ref = probe(x=x, w=w)
    p, env = probe.art.plan, next(iter(probe._fast.values())).env
    planted = _plant(p, env)
    K.clear_memory_cache()
    _admit_split_plant(monkeypatch)
    monkeypatch.setattr(tune, "load", lambda key, check=None: dict(planted))
    undo = _tight_room(monkeypatch, KC)
    try:
        ck = K.compile(kern, "cuda", tune=True, deterministic=True)
        with pytest.warns(KC.FoldedTileRefused, match="TS1790"):
            out = ck(x=x, w=w)
    finally:
        undo()
    (_, cfg, src), = ck.launch_configs()
    assert cfg == tb.default_config(p, env) and "folded check failed" in src
    assert torch.equal(out, ref)
    K.clear_memory_cache()


def folded_static(dtype="float32", b=16, t=256, n=2048, k=512):
    """The folded contraction a training step compiles: every size fixed, so no axis can be checked
    a slice at a time (_fold_axes finds no symbol)."""
    g = Graph()
    x = g.input("x", (b, t, k), dtype)
    w = g.input("w", (n, k), dtype)
    (_, kern), = g.fuse({"y": x @ g.transpose(w, 0, 1)})
    return kern


def _room_after_the_call(monkeypatch, KC):
    """A GPU room rule like a training step's first call: early in the call the whole folded check
    does not fit (the peak so far is low), at the end of the call it does (the call's peak is known)."""
    from truestar.kernel import verify
    _settle(KC)                                  # nothing left over from another test
    seen = {"late": False}
    real = KC.CompiledKernel._same_output_bytes

    def spy(self, got, L, a, b):
        n = real(self, got, L, a, b)
        seen["need"] = n
        return n
    monkeypatch.setattr(KC.CompiledKernel, "_same_output_bytes", spy)
    old = verify.set_gpu_room(lambda nbytes, device: seen["late"] or nbytes < seen.get("need", 1 << 62))
    return seen, lambda: verify.set_gpu_room(old)


def _settle(KC):
    """The end of the checked call (compiler/runtime.py); before 2026-12-10 there was none."""
    fn = getattr(KC, "settle_folded", None)
    return fn() if fn is not None else 0


@gpu
def test_a_cached_tile_without_room_at_the_launch_is_checked_at_the_end_of_the_call_cuda(monkeypatch, tmp_path):
    """Fail before / pass after (llama1b block B4 on an L40S, 2026-12-10): a training step's
    folded products have fixed sizes, so a cached tile whose whole check did not fit early in the
    first call (and no slice can be checked) ran FOLDED_TILE for the whole process: with a warm
    tune cache the two SwiGLU products took 2.7 ms each instead of 0.85, while a cold cache (whose
    search has no room rule) got the tuned tile. The check now runs again at the end of the call,
    under the same room rule: the cached tile is admitted with the default's bits."""
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern = folded_static()
    x, w = _ins_f32()
    probe = K.compile(kern, "cuda", tune=False, deterministic=True)
    ref = probe(x=x, w=w)
    (L0,) = probe._fast.values()
    assert not probe._fold_axes(L0)          # fixed sizes: no slice at a time check
    p, env = probe.art.plan, L0.env
    d = tb.default_config(p, env)
    planted = dict(d, BM=64, BN=128)
    assert planted != d and tb.order_key(p, env, planted) == tb.order_key(p, env, d)
    K.clear_memory_cache()
    monkeypatch.setattr(tune, "load", lambda key, check=None: dict(planted))
    seen, undo = _room_after_the_call(monkeypatch, KC)
    try:
        ck = K.compile(kern, "cuda", tune=True, deterministic=True)
        out = ck(x=x, w=w)
        (_, cfg, src), = ck.launch_configs()
        assert cfg == d and "no GPU room" in src, (cfg, src)     # the launch itself: no room yet
        seen["late"] = True
        assert _settle(KC) == 1
    finally:
        undo()
    (_, cfg, src), = ck.launch_configs()
    assert cfg == planted and "pinned" not in src, (cfg, src)
    assert torch.equal(out, ref)
    assert torch.equal(ck(x=x, w=w), ref)    # the next call runs the cached tile, FOLDED_TILE's bits
    K.clear_memory_cache()


@gpu
def test_a_check_at_the_end_of_the_call_still_refuses_a_tile_with_other_bits_cuda(monkeypatch, tmp_path):
    """The late check is the same bitwise check: the planted split K tile is refused (TS1790) and
    the launch keeps FOLDED_TILE. Without room at the end either, the default stays and nothing is
    recorded."""
    from truestar.kernel import compiler as KC
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_FOLDED_TUNE", "1")
    K.clear_memory_cache()
    KC.FOLDED_CHECKED.clear()
    kern = folded_static()
    x, w = _ins_f32()
    probe = K.compile(kern, "cuda", tune=False, deterministic=True)
    ref = probe(x=x, w=w)
    (L0,) = probe._fast.values()
    p, env = probe.art.plan, L0.env
    planted = _plant(p, env)
    K.clear_memory_cache()
    _admit_split_plant(monkeypatch)
    monkeypatch.setattr(tune, "load", lambda key, check=None: dict(planted))
    seen, undo = _room_after_the_call(monkeypatch, KC)
    try:
        ck = K.compile(kern, "cuda", tune=True, deterministic=True)
        ck(x=x, w=w)
        assert _settle(KC) == 0                  # still no room at the end: the default stays
        assert not KC.FOLDED_CHECKED             # and nothing is recorded
        (_, cfg, src), = ck.launch_configs()
        assert cfg == tb.default_config(p, env) and "no GPU room" in src, (cfg, src)
        K.clear_memory_cache()
        ck = K.compile(kern, "cuda", tune=True, deterministic=True)
        ck(x=x, w=w)
        seen["late"] = True
        with pytest.warns(KC.FoldedTileRefused, match="TS1790"):
            assert _settle(KC) == 0
    finally:
        undo()
    (_, cfg, src), = ck.launch_configs()
    assert cfg == tb.default_config(p, env) and "folded check failed" in src, (cfg, src)
    assert torch.equal(ck(x=x, w=w), ref)
    K.clear_memory_cache()


@gpu
def test_a_checked_first_call_settles_the_folded_checks_it_left_cuda(monkeypatch):
    """compiler/runtime.py runs settle_folded at the end of a checked first call, under its room
    rule, whenever a launch of the call left a folded check for later (fails before: no such step)."""
    import torch.nn as nn
    from truestar import ir as tir
    from truestar.compiler import compile_program
    from truestar.kernel import compiler as KC
    from truestar.kernel import verify
    calls = []
    monkeypatch.setattr(KC, "folded_later", lambda: 1, raising=False)
    # the room rule of the call is still installed when the checks settle
    monkeypatch.setattr(KC, "settle_folded",
                        lambda: calls.append(getattr(verify._ROOM, "fn", None) is not None) or 0,
                        raising=False)
    m = nn.Linear(64, 32).eval()
    x = torch.randn(4, 64, generator=torch.Generator().manual_seed(1))
    cp = compile_program(tir.import_module(m, (x,), name="lin"), "cuda", "float32")
    cp([x.cuda()])
    assert calls == [True]
    cp([x.cuda()])                               # a later, unchecked call settles nothing
    assert calls == [True]
