"""A default config over the GPU's shared memory (Triton's OutOfResources) never escapes as a raw Triton error
(found on a Tesla T4, sm_75, 64 KiB: the deterministic float32 attention default asked for 120 KiB,
docs/CROSS_CHIP.md). The compiler takes the largest smaller config with the same bits
(triton_backend.same_bits_shrinks: fewer stages, for attention fewer rows per program), else raises TS700 with
the device's limit. On a GPU with room, the T4's limit is simulated at the resource check."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler as kc  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def test_same_bits_shrinks_keep_the_key_block_and_warps():
    att = dict(BM=128, BN=32, num_warps=4, num_stages=3, LPT=True, SPLIT=True, KV_CHUNK=0)
    got = tb.same_bits_shrinks(SimpleNamespace(kind="attention"), att)
    assert got[0] == dict(att, num_stages=2) and got[-1] == dict(att, BM=64, num_stages=1)
    assert all(c["BN"] == 32 and c["num_warps"] == 4 for c in got) and att not in got
    # never fewer rows than 16 x num_warps (the warps would split the key axis: other bits)
    assert min(c["BM"] for c in got) == 64
    wide = dict(att, BM=128, num_warps=8)
    assert {c["BM"] for c in tb.same_bits_shrinks(SimpleNamespace(kind="attention"), wide)} == {128}
    mm = dict(BM=128, BN=128, BK=32, GROUP=8, num_warps=8, num_stages=4, KTAIL=0, SPLIT_K=1)
    got = tb.same_bits_shrinks(SimpleNamespace(kind="contraction"), mm)
    assert [c["num_stages"] for c in got] == [3, 2, 1] and all(dict(c, num_stages=4) == mm for c in got)


def _attention():
    import xvendor_bits as xb
    from truestar.kernel.rocm_cases import cases
    (k, shapes), = [(k, s) for n, k, s, _ in cases() if n == "attention_d64_float32"]
    return k, {n: v.cuda() for n, v in xb.inputs(k, shapes).items()}


def _t4_limit(monkeypatch, fits):
    """check_resources as on a T4: a config that ``fits`` does not loads; others raise Triton's OutOfResources."""
    from triton.runtime.errors import OutOfResources
    real = tb.check_resources

    def check(kernels, cfg=None):
        if cfg is not None and not fits(cfg):
            raise OutOfResources(122880, 65536, "shared memory")
        return real(kernels, cfg)
    monkeypatch.setattr(tb, "check_resources", check)


@pytest.mark.skipif(not _gpu(), reason="needs CUDA and Triton")
def test_attention_over_shared_memory_takes_a_smaller_config_with_the_same_bits(monkeypatch):
    """Fails before (Triton's OutOfResources escaped): the float32 attention default (BM 128, 3 stages) is over
    the simulated 64 KiB; the compiled launch takes a smaller config with the same key block and warps and gives
    the bits of the default config bit for bit."""
    k, xs = _attention()
    kc.clear_memory_cache()
    fn0 = K.compile(k, "cuda", deterministic=True, tune=False)
    want = fn0(**xs)
    default = [c for _, c, _ in fn0.launch_configs() if c]
    _t4_limit(monkeypatch, lambda c: c["BM"] * c["num_stages"] <= 64)
    kc.clear_memory_cache()
    fn = K.compile(k, "cuda", deterministic=True, tune=False)
    got = fn(**xs)
    cfg = [c for _, c, _ in fn.launch_configs() if c][0]
    assert cfg["BM"] * cfg["num_stages"] <= 64 and cfg["BN"] == default[0]["BN"]
    assert cfg["num_warps"] == default[0]["num_warps"] and cfg != default[0]
    assert torch.equal(got, want)


@pytest.mark.skipif(not _gpu(), reason="needs CUDA and Triton")
def test_no_config_fits_raises_ts700_with_the_device_limit(monkeypatch):
    k, xs = _attention()
    _t4_limit(monkeypatch, lambda c: False)
    kc.clear_memory_cache()
    with pytest.raises(tb.ConfigResourceError, match=r"TS700.*122880 bytes of shared memory and this GPU allows 65536"):
        K.compile(k, "cuda", deterministic=True, tune=False)(**xs)


@pytest.mark.skipif(not _gpu(), reason="needs CUDA and Triton")
def test_a_forced_config_over_shared_memory_is_ts700_not_a_triton_error(monkeypatch):
    k, xs = _attention()
    _t4_limit(monkeypatch, lambda c: c["BM"] <= 64)
    kc.clear_memory_cache()
    forced = dict(BM=128, BN=32, num_warps=4, num_stages=3, LPT=True, SPLIT=True, KV_CHUNK=0)
    with pytest.raises(tb.ConfigResourceError, match=r"TS700.*122880 bytes of shared memory.*allows 65536"):
        K.compile(k, "cuda", deterministic=True, tune=False, _config=forced)(**xs)


ATTN_CASES = ["attention_d64_float32", "attention_causal_d64_float16", "attention_causal_d128_float16"]


@pytest.mark.skipif(not _gpu(), reason="needs CUDA and Triton")
@pytest.mark.parametrize("name", ATTN_CASES)
def test_every_shrink_candidate_gives_the_default_configs_bits(name, monkeypatch):
    """a review finding, fails before (BM 32 and 16 were offered: 215882 elements of float32 d64 attention differed):
    each config same_bits_shrinks offers for the default deterministic config, forced, gives the default
    config's output bit for bit on this GPU. The kernel check is off here: the bits are compared directly."""
    import xvendor_bits as xb
    from truestar.kernel.rocm_cases import cases
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    (k, shapes), = [(k, s_) for n, k, s_, _ in cases() if n == name]
    xs = {n: v.cuda() for n, v in xb.inputs(k, shapes).items()}
    kc.clear_memory_cache()
    fn0 = K.compile(k, "cuda", deterministic=True, tune=False)
    try:
        want = fn0(**xs)
    except tb.ConfigResourceError as e:   # a GPU too small for every same bits config (a T4 at d128, 8 warps)
        assert "no config with the same bits fits" in str(e) and "TS700" in str(e)
        return
    (default,) = [c for _, c, _ in fn0.launch_configs() if c]
    shrinks = tb.same_bits_shrinks(SimpleNamespace(kind="attention"), default)
    if not shrinks:
        return     # the launch already runs the smallest same bits config (fitted on this GPU)
    bad = []
    for c in shrinks:
        kc.clear_memory_cache()
        try:
            got = K.compile(k, "cuda", deterministic=True, tune=False, _config=c)(**xs)
        except tb.ConfigResourceError:
            continue       # does not fit this GPU either: never chosen here
        if not torch.equal(got, want):
            bad.append(f"BM {c['BM']} stages {c['num_stages']}: {int((got != want).sum())} elements differ")
    assert not bad, f"{name} default {default}: " + "; ".join(bad)


# ---------------------------------------------------------------------------------------------------------
# A forced config over shared memory drops pipeline stages only (a development branch, 12-02). Found on sm_120
# (RTX 5070 Ti and RTX 5060, 101376 B per block): test_splitkv's float32 split KV decode at head dim 128 forces
# BM 16, BN 64, 4 warps, 2 stages, and with split products (X3_SOURCE) the float16 high and low parts of the
# key and value tiles sit in shared memory beside their float32 loads: 110592 B. The cause is the float32
# operand (an attention block has no BK), and only the default path was fitted (a forced config raised TS700).
# Stages only overlap loads with math: the tile, key block, warps and so the summation order stay as asked.

SM120_SMEM = 101376


def _decode(D, dtype="float32"):
    from truestar.kernel import Graph
    g = Graph()
    T, N = K.sym("T"), K.sym("N")
    q = g.input("q", (2, 4, T, D), dtype)
    k = g.input("k", (2, 4, N, D), dtype)
    v = g.input("v", (2, 4, N, D), dtype)
    (_, kern), = g.fuse({"o": g.softmax((q @ k.T) * (D ** -0.5)) @ v})
    gen = torch.Generator(device="cuda").manual_seed(0)
    xs = {n: torch.randn(2, 4, 1 if n == "q" else 1000, D, device="cuda", generator=gen).to(getattr(torch, dtype))
          for n in ("q", "k", "v")}
    return kern, xs


def _smem_limit(monkeypatch, limit, seen=None):
    """check_resources with ``limit`` bytes of shared memory per block: Triton's own need of every compiled
    kernel of the launch (metadata.shared) above it raises Triton's OutOfResources, as loading it on such a
    GPU does; ``seen`` collects (config, need) of every launch checked."""
    from triton.runtime.errors import OutOfResources
    real = tb.check_resources

    def check(kernels, cfg=None):
        need = max(int(k.metadata.shared) for k in kernels)
        if seen is not None:
            seen.append((dict(cfg or {}), need))
        if need > limit:
            raise OutOfResources(need, limit, "shared memory")
        return real(kernels, cfg)
    monkeypatch.setattr(tb, "check_resources", check)


SPLIT2 = dict(BM=16, BN=64, num_warps=4, num_stages=2, LPT=True, SPLIT=True, KV_CHUNK=256)


def test_a_forced_config_shrinks_stages_only():
    att = dict(BM=128, BN=32, num_warps=4, num_stages=3, LPT=True, SPLIT=True, KV_CHUNK=0)
    got = tb.same_bits_shrinks(SimpleNamespace(kind="attention"), att, stages_only=True)
    assert got == [dict(att, num_stages=2), dict(att, num_stages=1)]
    assert tb.same_bits_shrinks(SimpleNamespace(kind="attention"), dict(SPLIT2, num_stages=1), stages_only=True) == []


@pytest.mark.skipif(not _gpu(), reason="needs CUDA and Triton")
def test_forced_split_decode_d128_fits_101376_bytes_with_fewer_stages(monkeypatch):
    """Fails before (TS700: 110592 B against 101376 on sm_120): under a simulated 101376 B limit the forced
    float32 split decode at head dim 128 runs with one stage and the forced tile, key block and warps, and
    Triton's own need of the planned kernels is within the limit. Where the real GPU holds the 2 stage config
    (sm_80, sm_90: 163 KiB and up), its output without the limit is bit for bit the fitted one."""
    k, xs = _decode(128)
    kc.clear_memory_cache()
    want = None
    try:
        want = K.compile(k, "cuda", tune=False, _config=SPLIT2)(**xs)
    except tb.ConfigResourceError as e:     # sm_120 itself: the 2 stage config does not load here
        assert getattr(e, "shared", None) or "shared memory" in str(e)
    seen = []
    _smem_limit(monkeypatch, SM120_SMEM, seen)
    kc.clear_memory_cache()
    fn = K.compile(k, "cuda", tune=False, _config=SPLIT2)
    got = fn(**xs)
    (_, cfg, src), = [x for x in fn.launch_configs() if x[1]]
    assert cfg == dict(SPLIT2, num_stages=1), cfg
    assert src == "forced, fitted to shared memory (same bits)"
    assert any(c == SPLIT2 and need > SM120_SMEM for c, need in seen), seen     # the 2 stage need, measured
    assert all(need <= SM120_SMEM for c, need in seen if c == cfg), seen
    if want is not None:
        assert torch.equal(got, want)


@pytest.mark.skipif(not _gpu(), reason="needs CUDA and Triton")
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_forced_split_decode_fitted_under_a_limit_gives_the_unconstrained_bits(dtype, monkeypatch):
    """The bits claim on any GPU: head dim 64, where the forced 2 stage config loads on the GPU itself. Its
    unconstrained output first; then a simulated limit one byte under its measured need (between the 1 and 2
    stage needs); the fitted launch (1 stage, same tile) gives the unconstrained output bit for bit."""
    k, xs = _decode(64, dtype)
    seen = []
    _smem_limit(monkeypatch, 1 << 30, seen)
    kc.clear_memory_cache()
    want = K.compile(k, "cuda", tune=False, _config=SPLIT2)(**xs)
    need2 = max(n for c, n in seen if c == SPLIT2)
    seen.clear()
    _smem_limit(monkeypatch, need2 - 1, seen)
    kc.clear_memory_cache()
    fn = K.compile(k, "cuda", tune=False, _config=SPLIT2)
    got = fn(**xs)
    (_, cfg, src), = [x for x in fn.launch_configs() if x[1]]
    assert cfg == dict(SPLIT2, num_stages=1) and src == "forced, fitted to shared memory (same bits)", (cfg, src)
    assert all(n < need2 for c, n in seen if c == cfg), seen
    assert torch.equal(got, want)
