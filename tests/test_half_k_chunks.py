"""Half precision contractions sum K in deterministic chunks (codegen 17), and decode rows run along them.

* det_k_chunk: a float16 or bfloat16 contraction with a constant K above DET_K_MIN sums K in chunks of
  HALF_K_CHUNK (each chunk one tl.dot accumulator chain from zero, chunk sums added left to right),
  whatever the rows, the tile or the GPU. TF32 and K up to DET_K_MIN keep one chain.
* Decode rows (one 16 row tile, up to DECODE_SPLIT_ROWS rows) take programs along those chunks until
  DECODE_SPLIT_PER_SM programs per SM run: a 2048 column bfloat16 weight at batch 1 had 32 programs
  on 70 SMs. The split is a launch choice: every split gives the same bits.
* A twin contraction (gate and up of a SwiGLU decode) splits too: each chunk slot holds one partial
  per sum, and the second pass adds both in the same chunk order.
"""

import os
import sys
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_halfk_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_twin_contraction import swiglu  # noqa: E402

HALF = getattr(tb, "HALF_K_CHUNK", 1024)   # (getattr: the tests also run against code from before it)
PER_SM = getattr(tb, "DECODE_SPLIT_PER_SM", 2)


def _gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu(), reason="needs CUDA and Triton")


def linear(N, Kd, dtype="bfloat16", t=None):
    """x @ w.T with a symbolic row count: [M, K] rows, or [M, t, K] (a decode step's folded rows)."""
    g = Graph()
    shape = (K.sym("M"), Kd) if t is None else (K.sym("M"), t, Kd)
    x = g.input("x", shape, dtype)
    w = g.input("w", (N, Kd), dtype)
    (_, k), = g.fuse({"o": x @ g.transpose(w, 0, 1)})
    return k


def plan(kern, opts=None):
    return tb.generate(ir.canonicalize(kern)[0], dict({"deterministic": True}, **(opts or {})))[1]


@pytest.mark.parametrize("Kd, dtype, opts, want", [
    (1024, "bfloat16", {}, 0),                     # K up to DET_K_MIN: one chain
    (1025, "bfloat16", {}, HALF),
    (2048, "float16", {}, HALF),
    (5632, "bfloat16", {"deterministic": False}, HALF),   # the default mode walks K the same way
    (5632, "float32", {"allow_tf32": True}, 0),
    (5632, "float32", {}, tb.DET_K_CHUNK),
])
def test_half_k_chunk_follows_k_alone(Kd, dtype, opts, want):
    assert plan(linear(256, Kd, dtype), opts).kchunk == want


@pytest.mark.parametrize("sms", [70, 26])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_decode_rows_run_along_the_k_chunks(sms, dtype):
    """Batch 1 and 8 decode rows of the fair bench weights split along K; 32 rows and up do not."""
    with tb.target_limits(sms, 101376, 16 << 30):
        for N, Kd in ((2048, 2048), (5632, 2048), (2048, 5632)):
            for kern in (linear(N, Kd, dtype, t=1), linear(N, Kd, dtype)):
                p = plan(kern)
                nch = -(-Kd // p.kchunk)
                for M in (1, 8):
                    c = tb.default_config(p, {"s0": M})
                    assert tb.check_config(p, {"s0": M}, c) is None, (N, Kd, M, c)
                    tiles = tb._programs(M, N, c["BM"], c["BN"])
                    if tb._decode_tile(p, {"s0": M}) is not None and tiles >= tb.DECODE_TILE_FILL * sms:
                        # the narrow decode tile (DECODE_TILE) alone gives enough programs
                        assert c["SPLIT_K"] == 1, (N, Kd, M, sms, c)
                    elif tiles < PER_SM * sms:         # too few tiles to fill the SMs: run along K
                        assert c["SPLIT_K"] > 1, (N, Kd, M, sms, c)
                        assert c["SPLIT_K"] <= nch and tb.k_slots(p, {"s0": M}, c) == nch
                    # no more programs than the rule asks for, unless one split already gave them
                    assert tiles * c["SPLIT_K"] // 2 < PER_SM * sms or c["SPLIT_K"] == 1
                for M in (32, 512):
                    assert tb.default_config(p, {"s0": M})["SPLIT_K"] == 1


def test_a_decode_product_short_of_one_tile_per_sm_splits_along_k():
    """A 2048 column weight at batch 8 has 128 narrow decode tiles: on an L40S (142 SMs) that is
    under one program per SM, so it also runs along its K chunks (DECODE_TILE_FILL 1.0: o and down
    projections of the S4 gptfast step, 2026-12-16)."""
    with tb.target_limits(142, 101376, 48 << 30):
        for Kd in (2048, 5632):
            p = plan(linear(2048, Kd, "bfloat16", t=1))
            c = tb.default_config(p, {"s0": 8})
            assert tb._programs(8, 2048, c["BM"], c["BN"]) == 128
            assert c["SPLIT_K"] > 1, (Kd, c)


def test_a_twin_splits_along_the_k_chunks_with_a_partial_per_sum(monkeypatch):
    # FOLDED_TILE's 16 x 64 tile, whose few tiles split along K (DECODE_TILE gives enough tiles here)
    monkeypatch.setattr(tb, "DECODE_TILE", None)
    (_, kern), = swiglu(5632, 2048, "bfloat16")
    src, p = tb.generate(ir.canonicalize(kern)[0], {"deterministic": True})
    assert len(p.twins) == 1 and p.kchunk == HALF
    nch = -(-2048 // p.kchunk)
    with tb.target_limits(70, 101376, 16 << 30):
        c = tb.default_config(p, {"s0": 1})
        assert c["SPLIT_K"] > 1 and tb.check_config(p, {"s0": 1}, c) is None
        assert tb.k_slots(p, {"s0": 1}, c) == 2 * nch          # one slot per chunk, two sums in each
        assert tb.launch_workspace_elems(p, {"s0": 1}, c) == 2 * nch * 5632
    main, post = src.split("def kern_splitk(")
    assert main.count("tl.store(p_ws") == 2 and "* 2 + 1)" in main and "* 2 + 0)" in main
    assert "acc1 += tl.load(p_ws" in post and "acc += tl.load(p_ws" in post
    # a twin over K up to DET_K_MIN keeps one chain, so it still has no split
    (_, short), = swiglu(640, 960, "bfloat16")
    q = plan(short)
    assert q.kchunk == 0
    assert "deterministic K chunks" in tb.check_config(q, {"s0": 1}, tb._cfg(16, 64, 128, 4, 3, split=2))


@gpu
@pytest.mark.parametrize("dtype, tol", [("bfloat16", 2e-2), ("float16", 4e-3)])
@pytest.mark.parametrize("M, N, Kd", [(1, 1024, 4096), (8, 2048, 5632), (33, 200, 1500)])
def test_half_chunks_same_bits_for_every_split_tile_batch_and_layout(dtype, tol, M, N, Kd):
    dt = getattr(torch, dtype)
    gen = torch.Generator(device="cuda").manual_seed(M + N + Kd)
    x = torch.randn(M, Kd, device="cuda", generator=gen).to(dt)
    w = (torch.randn(N, Kd, device="cuda", generator=gen) / Kd ** 0.5).to(dt)
    ref = x.double() @ w.double().T
    kern = linear(N, Kd, dtype)
    det = K.compile(kern, "cuda", deterministic=True, tune=False)
    first = det(x=x, w=w).clone()
    assert torch.equal(det(x=x, w=w), first)
    nch = -(-Kd // HALF)
    splits = sorted({1, 2, 1 << (nch.bit_length() - 1)})
    for bm, bn, warps, stages in ((16, 64, 4, 3), (16, 32, 4, 3), (32, 64, 4, 3), (64, 64, 4, 2)):
        for split in splits:
            c = tb._cfg(bm, bn, 128, warps, stages, split=split)
            out = K.compile(kern, "cuda", deterministic=True, tune=False, _config=c)(x=x, w=w)
            assert torch.equal(out, first), (c, split)
    assert torch.equal(det(x=x, w=w.t().contiguous().t()), first)
    for r in sorted({0, M - 1}):
        assert torch.equal(det(x=x[r:r + 1].contiguous(), w=w)[0], first[r])
    err = ((first.double() - ref).abs().max() / ref.abs().max()).item()
    assert err < tol, err


@gpu
@pytest.mark.parametrize("det", [True, False])
def test_a_split_twin_gives_the_bits_of_the_unsplit_twin_for_every_row_count(det):
    dtype, N, Kd = "bfloat16", 640, 2048
    dt = torch.bfloat16
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(64, 1, Kd, device="cuda", generator=gen).to(dt)
    w1 = (torch.randn(N, Kd, device="cuda", generator=gen) / Kd ** 0.5).to(dt)
    w3 = (torch.randn(N, Kd, device="cuda", generator=gen) / Kd ** 0.5).to(dt)
    (_, kern), = swiglu(N, Kd, dtype)
    f = K.compile(kern, "cuda", deterministic=det, tune=False)
    assert len(f.art.plan.twins) == 1 and f.art.plan.kchunk == HALF
    one = K.compile(kern, "cuda", deterministic=det, tune=False,
                    _config=tb._cfg(16, 64, 128, 4, 3, split=1))
    h1 = x.double() @ w1.double().T
    ref = h1 * torch.sigmoid(h1) * (x.double() @ w3.double().T)
    alone = f(x=x[:1].contiguous(), w1=w1, w3=w3)
    for M in (1, 2, 8, 16, 17, 64):
        xs = x[:M].contiguous()
        out = f(x=xs, w1=w1, w3=w3)
        assert torch.equal(out, one(x=xs, w1=w1, w3=w3)), M                   # split = unsplit bits
        assert torch.equal(out[0], alone[0]), M                               # batch invariant
        err = ((out.double() - ref[:M]).abs().max() / ref[:M].abs().max()).item()
        assert err < 4e-2, (M, err)
    if any(lc[1]["SPLIT_K"] > 1 for lc in f.launch_configs()):
        return
    # The GPU's own pick did not split K at these row counts (an L4, 58 SMs, keeps SPLIT_K 1 where an
    # L40S, 142 SMs, splits): the split twin is then forced, so every GPU checks the claim itself.
    two = K.compile(kern, "cuda", deterministic=det, tune=False, _config=tb._cfg(16, 64, 128, 4, 3, split=2))
    for M in (1, 2, 8, 16, 17, 64):
        xs = x[:M].contiguous()
        assert torch.equal(two(x=xs, w1=w1, w3=w3), one(x=xs, w1=w1, w3=w3)), M   # split = unsplit bits
    assert all(lc[1]["SPLIT_K"] == 2 for lc in two.launch_configs()), two.launch_configs()


@pytest.mark.parametrize("opts", [{"portable_tc": True}, {"portable_tc": True, "amd_arch": "gfx1103"}])
def test_portable_tensor_cores_keep_one_k_chain_on_every_vendor(opts):
    """The cross vendor exact blocks (same_bits mode) have committed bits per vendor (docs/cross_chip):
    half precision K chunks never apply to them, on NVIDIA or AMD alike, so those bits do not move."""
    for dtype in ("float16", "bfloat16"):
        p = tb.generate(ir.canonicalize(linear(4096, 4096, dtype))[0], dict(opts))[1]
        assert p.portable and p.kchunk == 0, (dtype, opts)
    assert plan(linear(4096, 4096, "float16")).kchunk == HALF      # the ordinary path does chunk
