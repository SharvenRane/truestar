"""Deterministic autotuning: only parameters that keep the summation order (docs/KERNEL_IR.md 6b, P49)."""

import pytest
import torch

from truestar import kernel as K
from truestar.kernel import Graph, tune
from truestar.kernel import triton_backend as tb

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def attention(dtype="float32", causal=False):
    g = Graph()
    T, N = K.sym("T"), K.sym("N")
    q = g.input("q", (1, 2, T, 64), dtype)
    k, v = (g.input(n, (1, 2, N, 64), dtype) for n in "kv")
    s = (q @ k.T) * 0.125
    if causal:
        s = g.pointwise(lambda s, b, h, i, j: K.where(j <= i, s, K.NEG_INF), s, with_index=True)
    (_, kern), = g.fuse({"o": g.softmax(s) @ v})
    return kern


def softmax(cols=1000):
    g = Graph()
    x = g.input("x", (K.sym("R"), cols), "float32")
    (_, kern), = g.fuse({"y": g.softmax(x)})
    return kern


def plan_env(ck):
    return ck.art.plan, next(iter(ck._fast.values())).env


@gpu
def test_order_candidates_differ_from_the_default_only_in_order_free_parameters():
    for kern, ins in ((attention(), {n: torch.randn(1, 2, 300, 64, device="cuda") for n in "qkv"}),
                      (softmax(), {"x": torch.randn(64, 1000, device="cuda")})):
        ck = K.compile(kern, "cuda", tune=False, deterministic=True)
        ck(**ins)
        p, env = plan_env(ck)
        d = tb.default_config(p, env)
        free = tb.ORDER_FREE[tb.config_kind(p, env)]
        cands = tb.order_candidates(p, env)
        assert cands[0] == d and len(cands) > 1
        for c in cands:
            assert {k for k in c if c[k] != d.get(k)} <= set(free)
            assert tb.order_key(p, env, c) == tb.order_key(p, env, d)


@gpu
@pytest.mark.parametrize("dtype,causal", [("float32", True), ("float16", False)])
def test_order_tuned_attention_gives_the_default_bits(dtype, causal, monkeypatch, tmp_path):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    K.clear_memory_cache()
    kern = attention(dtype, causal)
    gen = torch.Generator(device="cuda").manual_seed(0)
    ins = {n: torch.randn(1, 2, 300, 64, device="cuda", generator=gen).to(getattr(torch, dtype)) for n in "qkv"}
    ck = K.compile(kern, "cuda", tune=True, deterministic=True)
    out = ck(**ins)
    (_, cfg, src), = ck.launch_configs()
    p, env = plan_env(ck)
    d = tb.default_config(p, env)
    assert src == "order tuned" and tb.order_key(p, env, cfg) == tb.order_key(p, env, d)
    assert torch.equal(out, K.compile(kern, "cuda", _config=d, deterministic=True)(**ins))
    # a second process reads the choice back from the tuning cache and keeps the bits
    K.clear_memory_cache()
    again = K.compile(kern, "cuda", tune=True, deterministic=True)
    assert torch.equal(again(**ins), out)
    K.clear_memory_cache()


@gpu
def test_a_choice_that_changes_the_bits_is_refused(monkeypatch, tmp_path):
    """The bitwise check behind the order argument: a search that picked a config with other warps
    (which changes tl.sum's tree) keeps the default instead."""
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    K.clear_memory_cache()
    kern = softmax(1000)
    x = torch.randn(64, 1000, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    probe = K.compile(kern, "cuda", tune=False, deterministic=True)
    ref = probe(x=x)
    p, env = plan_env(probe)
    d = tb.default_config(p, env)
    other = [dict(d, num_warps=w) for w in (2, 4, 8, 16) if w != d["num_warps"]]
    bad = next(c for c in other if not torch.equal(K.compile(kern, "cuda", _config=c)(x=x), ref))
    monkeypatch.setattr(tb, "order_candidates", lambda p, env: [tb.default_config(p, env), bad])
    real = tune.search
    monkeypatch.setattr(tune, "search", lambda make, cands, budget=None: (cands[1], real(make, cands, budget)[1]))
    n = len(tune.stats.log)
    ck = K.compile(kern, "cuda", tune=True, deterministic=True)
    assert torch.equal(ck(x=x), ref)
    assert ck.launch_configs()[0][1] == d
    assert tune.stats.log[n]["order_check"] == "failed: kept the default"
    K.clear_memory_cache()


@gpu
def test_a_cached_config_that_changes_the_order_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    K.clear_memory_cache()
    kern = attention()
    ins = {n: torch.randn(1, 2, 300, 64, device="cuda") for n in "qkv"}
    probe = K.compile(kern, "cuda", tune=False, deterministic=True)
    probe(**ins)
    p, env = plan_env(probe)
    d = tb.default_config(p, env)
    bad = dict(d, BN=64 if d["BN"] != 64 else 32)
    real_load = tune.load
    monkeypatch.setattr(tune, "load", lambda key, check: bad if check(bad) is None else real_load(key, check))
    ck = K.compile(kern, "cuda", tune=True, deterministic=True)
    ck(**ins)
    (_, cfg, src), = ck.launch_configs()
    assert cfg["BN"] == d["BN"] and src == "order tuned"
    K.clear_memory_cache()


# ----------------------------------------------------------------------------- contractions: the K walk


def linear(N, Kd, bias=True):
    """relu(x @ w.T + b) with a symbolic row count: a linear layer."""
    g = Graph()
    x = g.input("x", (K.sym("M"), Kd), "float32")
    w = g.input("w", (N, Kd), "float32")
    b = g.input("b", (N,), "float32")
    y = x @ g.transpose(w, 0, 1)
    (_, kern), = g.fuse({"y": g.relu(y + b) if bias else y})
    return kern


def linear_data(M, N, Kd, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return {"x": torch.randn(M, Kd, device="cuda", generator=gen),
            "w": torch.randn(N, Kd, device="cuda", generator=gen) / Kd ** 0.5,
            "b": torch.randn(N, device="cuda", generator=gen)}


def fit_stages(p, env, c):
    """c with fewer pipeline stages while its operand stages do not fit shared memory. Stages
    change no bit; on 26 SMs the default 16 x 128 tile has 4 stages, so BK 64 needs 110592 bytes
    against 101376."""
    while c["num_stages"] > 1 and "shared memory" in (tb.check_config(p, env, c) or ""):
        c = dict(c, num_stages=c["num_stages"] - 1)
    return c


def test_check_config_refuses_operand_stages_above_shared_memory():
    """No GPU needed: a linear layer on 16 rows (above the small row count rule) with the 16 x
    128 x 32 tile and 4 stages fits the laptop GPU; with BK 64 it keeps 3 stages of 16 x 64 and
    64 x 128 float32 blocks, 110592 bytes, above the 101376 a program may use on sm_120 (Triton
    raised OutOfResources at launch). With 3 stages it fits. The tile is set here rather than taken
    from the default, which the K walk and small row count rules now choose."""
    from truestar.kernel import ir
    p = tb.generate(ir.canonicalize(linear(16, 1064))[0], {"deterministic": False})[1]
    env = {"s0": 16}
    with tb.target_limits(26, 101376, 8 << 30):
        d = dict(tb.default_config(p, env), BM=16, BN=128, BK=32, num_stages=4, SPLIT_K=1)
        assert tb.check_config(p, env, d) is None
        why = tb.check_config(p, env, dict(d, BK=64))
        assert why is not None and "110592" in why and "101376" in why
        assert tb.check_config(p, env, dict(d, BK=64, num_stages=3)) is None
        assert fit_stages(p, env, dict(d, BK=128))["num_stages"] == 2
    with tb.target_limits(70, 101376, 16 << 30):
        d = dict(tb.default_config(p, env), SPLIT_K=1)
        assert all(tb.check_config(p, env, dict(d, BK=bk)) is None for bk in (16, 32, 64, 128))


K_WALK = ("BK", "KTAIL", "SPLIT_K")


def test_a_deterministic_contraction_tunes_its_tile_and_keeps_its_k_walk():
    """No GPU needed: the search space of a deterministic contraction is the tuner's tiles, each
    with the default's BK, KTAIL and SPLIT_K, and a config with another K walk has another order
    key (so the tuning cache cannot hand one back). A folded contraction tunes nothing."""
    from truestar.kernel import ir
    for N, Kd, M in ((16, 64, 8), (512, 64, 256), (1024, 256, 2048), (512, 2048, 64)):
        p = tb.generate(ir.canonicalize(linear(N, Kd))[0], {"deterministic": True})[1]
        env = {p.m.size.name: M}
        assert p.kind == "contraction" and tb.bits_follow_config(p, env)
        d = tb.default_config(p, env)
        cands = tb.order_candidates(p, env)
        assert cands[0] == d and len(cands) > 1, (N, Kd, M)
        for c in cands:
            assert tb.check_config(p, env, c) is None
            assert {k for k in c if c[k] != d[k]} <= set(tb.ORDER_FREE["contraction"])
            assert tb.order_key(p, env, c) == tb.order_key(p, env, d)
        other = [c for c in tb.candidates(p, env) if any(c[k] != d[k] for k in K_WALK)]
        assert all(tb.order_key(p, env, c) != tb.order_key(p, env, d) for c in other)
        if (N, Kd, M) == (512, 64, 256):
            assert other                    # the plain tuner would have timed another BK here
    assert "contraction" not in tb.CONFIG_FREE_KINDS and set(K_WALK).isdisjoint(tb.ORDER_FREE["contraction"])


@gpu
@pytest.mark.parametrize("N,Kd,M", [(16, 64, 8), (48, 100, 17), (16, 1064, 8)])
def test_deterministic_contraction_bits_do_not_follow_the_k_block(N, Kd, M):
    """A linear layer with a bias: with K 64 and N 16, BK 64 gave other bits than BK 32 (one slab
    covers K, and Triton then starts the sum from the bias). Deterministic kernels start from an
    opaque zero, so every K block and tail form gives the same bits; the last case has
    deterministic K chunks (K above 1024) whose short last chunk is one slab or several."""
    kern, ins = linear(N, Kd), linear_data(M, N, Kd)
    probe = K.compile(kern, "cuda", tune=False, deterministic=True)
    ref = probe(**ins)
    p, env = plan_env(probe)
    d = tb.default_config(p, env)
    seen = 0
    for bk in (16, 32, 64, 128):
        for ktail in (True, False):
            c = dict(d, BK=bk, KTAIL=ktail)
            if tb.check_config(p, env, c) is not None:
                continue
            assert torch.equal(K.compile(kern, "cuda", _config=c, deterministic=True)(**ins), ref), c
            seen += 1
    assert seen >= 6
    assert (ref.double() - torch.relu(ins["x"].double() @ ins["w"].double().T + ins["b"].double())).abs().max() < 1e-4


@gpu
@pytest.mark.parametrize("N,Kd,M", [(16, 64, 8), (48, 100, 17), (16, 1064, 8)])
def test_default_contraction_bits_do_not_follow_the_k_block(N, Kd, M):
    """The same in the default mode (codegen version 10): the K sum starts from the opaque zero
    there too, so a tuned K block or tail form cannot move the bits of a linear layer with a bias
    that runs one program along K. The default splits the last case (K 1064, few rows) into 4
    programs along K; a default mode split cuts K at whole K blocks, so there BK moves the cuts and
    the bits, by design. That case is checked with SPLIT_K 1, and its split is shown to follow BK."""
    kern, ins = linear(N, Kd), linear_data(M, N, Kd)
    probe = K.compile(kern, "cuda", tune=False, deterministic=False)
    split_ref = probe(**ins)
    p, env = plan_env(probe)
    split = tb.default_config(p, env)
    d = dict(split, SPLIT_K=1)
    assert tb.check_config(p, env, d) is None
    assert (split["SPLIT_K"] > 1) == (Kd == 1064)
    ref = split_ref if d == split else K.compile(kern, "cuda", _config=d, deterministic=False)(**ins)
    if d != split:      # the split result is another order of the same sum: equal to float64 accuracy only
        assert not torch.equal(split_ref, ref) and (split_ref - ref).abs().max() < 1e-4
    seen = 0
    for bk in (16, 32, 64, 128):
        for ktail in (True, False):
            c = fit_stages(p, env, dict(d, BK=bk, KTAIL=ktail))
            if tb.check_config(p, env, c) is not None:
                continue
            assert torch.equal(K.compile(kern, "cuda", _config=c, deterministic=False)(**ins), ref), c
            seen += 1
    assert seen >= 6
    assert (ref.double() - torch.relu(ins["x"].double() @ ins["w"].double().T + ins["b"].double())).abs().max() < 1e-4


def test_every_contraction_starts_its_k_sum_from_the_opaque_zero():
    """No GPU needed: the generated source of a default and of a deterministic contraction. Only
    the kernel with the dot: the split K epilogue kernel adds stored partial sums, no dot to fold."""
    from truestar.kernel import ir
    for det in (False, True):
        src = tb.generate(ir.canonicalize(linear(16, 64))[0], {"deterministic": det})[0]
        src = src.split("def kern_splitk(")[0]
        assert "tl.dot(" in src
        starts = [ln.strip() for ln in src.splitlines() if ln.strip().startswith("acc = tl.zeros")]
        assert starts and all(ln.endswith("+ pid.to(tl.float32) * 0.0") for ln in starts), (det, starts)


@gpu
def test_deterministic_contraction_rows_do_not_follow_the_batch():
    """The default K block follows the row count (and the SM count); a row's bits must not."""
    kern = linear(2048, 64)
    full = linear_data(300, 2048, 64)
    ck = K.compile(kern, "cuda", tune=False, deterministic=True)
    outs = {m: ck(x=full["x"][:m].contiguous(), w=full["w"], b=full["b"]) for m in (8, 17, 64, 300)}
    for m, o in outs.items():
        assert torch.equal(o[:8], outs[8]), m


@gpu
def test_order_tuned_contraction_keeps_the_default_k_walk_and_bits(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRUESTAR_TUNE", "on")
    K.clear_memory_cache()
    kern, ins = linear(512, 64), linear_data(256, 512, 64)
    ck = K.compile(kern, "cuda", tune=True, deterministic=True)
    out = ck(**ins)
    (_, cfg, src), = ck.launch_configs()
    p, env = plan_env(ck)
    d = tb.default_config(p, env)
    assert [cfg[k] for k in K_WALK] == [d[k] for k in K_WALK]
    if len(tb.order_candidates(p, env)) > 1:       # (always on the 70 SM reference GPU)
        assert src == "order tuned"
    assert torch.equal(out, K.compile(kern, "cuda", _config=d, deterministic=True)(**ins))
    # a cached config with another K block is refused, also by a second process
    bad = dict(d, BK=32 if d["BK"] != 32 else 16)
    assert tb.check_config(p, env, bad) is None
    real_load = tune.load
    monkeypatch.setattr(tune, "load", lambda key, check: bad if check(bad) is None else real_load(key, check))
    K.clear_memory_cache()
    again = K.compile(kern, "cuda", tune=True, deterministic=True)
    assert torch.equal(again(**ins), out)
    assert [again.launch_configs()[0][1][k] for k in K_WALK] == [d[k] for k in K_WALK]
    K.clear_memory_cache()
