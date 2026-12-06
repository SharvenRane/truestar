"""Split KV decode attention: a chunk that is a pure function of the context length, and the chunk
merge fused into the main kernel (one launch per decode).

* Planning (CPU): the chunk is clamp(pow2(ceil(N / 16)), 256, 2048), no split when one chunk holds
  every key, in the default and the deterministic mode, at every batch size and SM count; the
  autotuner's candidates never change it. Before 2026-11-28 the default mode chose the chunk from
  the SM count and the batch (one wave of programs) and the deterministic mode used 256 keys from
  2048 keys of context.
* Bits (GPU): a request decoded alone gives exactly the bits of the same request in a batch of 8,
  in both modes, and matches float64; the fused merge gives the bits of the two kernel merge;
  graph replays and repeated calls keep the tickets at zero.
"""

import os
import tempfile

import pytest
import torch
from torch import nn
import torch.nn.functional as F

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")
TOL = {"float16": 2e-3, "bfloat16": 1.6e-2, "float32": 2e-5}


def gqa_kernel(B, HK, G, T, D, dtype, mask=False):
    """softmax(q k^T / sqrt(D) [+ m]) v, q [B, HK, G, T, D], k, v [B, HK, 1, N, D], N symbolic."""
    g = Graph()
    N = K.sym("N")
    q = g.input("q", (B, HK, G, T, D), dtype)
    k = g.input("k", (B, HK, 1, N, D), dtype)
    v = g.input("v", (B, HK, 1, N, D), dtype)
    s = (q @ k.T) * (D ** -0.5)
    if mask:
        s = s + g.input("m", (B, 1, 1, 1, N), "float32")
    (_, kern), = g.fuse({"o": g.softmax(s) @ v})
    return kern


def plan_of(kern, det=False):
    return tb.generate(ir.canonicalize(kern)[0], {"deterministic": True} if det else {})[1]


# ----------------------------------------------------------------------------- planning (CPU)

RULE = {200: 0, 256: 0, 300: 256, 1000: 256, 1024: 256, 2048: 256, 4096: 256, 5000: 512,
        8192: 512, 16384: 1024, 32768: 2048, 40000: 2048}


def test_rule_values():
    assert {n: tb.decode_kv_chunk(n) for n in RULE} == RULE
    assert tb.decode_kv_chunk(0) == 0 and tb.decode_kv_chunk(1) == 0


@pytest.mark.parametrize("det", [False, True])
def test_chunk_depends_on_the_context_length_only(monkeypatch, det):
    got = {}
    for sms in (26, 70, 170):
        monkeypatch.setattr(tb, "_sm_count", lambda: sms)
        for B in (1, 8, 32):
            for D in (64, 128):
                p = plan_of(gqa_kernel(B, 4, 4, 1, D, "bfloat16"), det)
                for N in RULE:
                    env = {p.j.size.name: N}
                    c = tb.default_config(p, env)
                    # the leaf sets the bits (kv_leaf); the leaves per program follow the batch and
                    # the SMs (a launch choice with the same bits, test_kv_leaves.py)
                    got.setdefault(N, set()).add(tb.kv_leaf(p, env, c))
                    assert not c["KV_CHUNK"] or c["KV_CHUNK"] % RULE[N] == 0
    assert got == {n: {ch} for n, ch in RULE.items()}


def test_candidates_never_change_the_chunk():
    p = plan_of(gqa_kernel(2, 4, 4, 1, 128, "float16"))
    for N in (1000, 4096, 16384):
        env = {p.j.size.name: N}
        assert {tb.kv_leaf(p, env, c) for c in tb.candidates(p, env)} == {RULE[N]}


def test_deterministic_config_check_follows_the_rule():
    p = plan_of(gqa_kernel(1, 4, 4, 1, 128, "float16"), det=True)
    env = {p.j.size.name: 16384}
    d = tb.default_config(p, env)
    assert d["KV_CHUNK"] == 1024 and tb.check_config(p, env, d) is None
    assert "decode_kv_chunk" in tb.check_config(p, env, dict(d, KV_CHUNK=256))


def test_main_kernel_carries_the_fused_merge():
    src, p = tb.generate(ir.canonicalize(gqa_kernel(1, 4, 4, 1, 128, "bfloat16"))[0], {})
    main = src.split("def kern_splitkv")[0]
    assert "tl.atomic_add(tkp" in main and "cache_modifier='.cg'" in main and "FUSE: tl.constexpr" in main
    assert p.fuse_combine
    _, pa = tb.generate(ir.canonicalize(gqa_kernel(1, 4, 4, 1, 128, "bfloat16"))[0], {"amd_arch": "gfx1100"})
    assert not pa.fuse_combine and tb.kv_tickets(pa, {pa.j.size.name: 4096}, dict(KV_CHUNK=256, BM=16)) == 0


@pytest.mark.parametrize("det", [False, True])
def test_the_chunk_merge_spells_its_multiply_adds_in_every_mode(det):
    """The merge is generated inside the main kernel and as kern_splitkv; written as a * b + c the
    two copies differed in the last bit of float32 outputs, so both copies write tl.fma."""
    opts = {"deterministic": True} if det else {}
    src, _ = tb.generate(ir.canonicalize(gqa_kernel(1, 4, 4, 1, 128, "float32"))[0], opts)
    main, second = src.split("def kern_splitkv")
    for part in (main, second):
        assert "l0 = tl.fma(l0, wa0, lc0 * wb0)" in part and "acc0 = tl.fma(acc0, wa0[:, None]" in part
        assert "l0 * wa0 +" not in part and "acc0 * wa0[:, None] +" not in part


def test_the_chunk_merge_runs_as_a_second_kernel_by_default():
    """FUSE_COMBINE is off by default (graphed, the two kernel merge measured faster); the fused merge
    stays generated and selectable, with the same bits (test below)."""
    p = plan_of(gqa_kernel(8, 4, 4, 1, 128, "bfloat16"), True)
    env = {p.j.size.name: 2048}
    c = tb.default_config(p, env)
    assert tb.FUSE_COMBINE is False and tb.kv_leaf(p, env, c) == 256
    assert tb.kv_tickets(p, env, c) == 0     # no tickets: prepare sets FUSE 0, the second kernel merges


# ----------------------------------------------------------------------------- bits (GPU)


def data(B, HK, G, T, N, D, dtype, seed=0):
    dt = getattr(torch, dtype)
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, HK, G, T, D, device="cuda", generator=g).to(dt)
    k = torch.randn(B, HK, 1, N, D, device="cuda", generator=g).to(dt)
    v = torch.randn(B, HK, 1, N, D, device="cuda", generator=g).to(dt)
    return q, k, v


def ref(q, k, v, m=None):
    s = (q.double() @ k.double().transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if m is not None:
        s = s + m.double()
    return torch.softmax(s, -1) @ v.double()


def rel(o, r):
    return ((o.double() - r).abs().max() / r.abs().max()).item()


@gpu
@pytest.mark.parametrize("det", [False, True])
@pytest.mark.parametrize("dtype,D,N", [("bfloat16", 128, 4096), ("bfloat16", 128, 1000),
                                       ("float16", 64, 16384), ("float16", 128, 5000)])
def test_a_request_alone_has_the_bits_it_has_in_a_batch(det, dtype, D, N):
    HK, G, B = 4, 4, 8
    q, k, v = data(B, HK, G, 1, N, D, dtype, seed=N + D)
    full = K.compile(gqa_kernel(B, HK, G, 1, D, dtype), "cuda", tune=False, deterministic=det)
    one = K.compile(gqa_kernel(1, HK, G, 1, D, dtype), "cuda", tune=False, deterministic=det)
    of = full(q=q, k=k, v=v)
    assert rel(of, ref(q, k, v)) < TOL[dtype]
    for r in (0, 5):
        o1 = one(q=q[r:r + 1].contiguous(), k=k[r:r + 1].contiguous(), v=v[r:r + 1].contiguous())
        assert torch.equal(o1, of[r:r + 1]), f"request {r}"
    (Lf,), (Lo,) = full._fast.values(), one._fast.values()
    assert Lf.meta["KV_LEAF"] == Lo.meta["KV_LEAF"] == tb.decode_kv_chunk(N)


@gpu
@pytest.mark.parametrize("det", [False, True])
@pytest.mark.parametrize("dtype,G,T,N", [("bfloat16", 4, 1, 4096), ("float16", 4, 4, 3000),
                                         ("float32", 8, 1, 2500), ("bfloat16", 16, 1, 40000)])
def test_fused_merge_gives_the_bits_of_the_two_kernel_merge(monkeypatch, det, dtype, G, T, N):
    B, HK, D = 2, 4, 128
    q, k, v = data(B, HK, G, T, N, D, dtype, seed=G * T + N)
    outs = []
    for fuse in (True, False):
        monkeypatch.setattr(tb, "FUSE_COMBINE", fuse)
        K.clear_memory_cache()
        ck = K.compile(gqa_kernel(B, HK, G, T, D, dtype), "cuda", tune=False, deterministic=det)
        o = ck(q=q, k=k, v=v)
        L, = ck._fast.values()
        assert (L.post is None) == fuse and bool(L.meta.get("FUSE")) == fuse
        for _ in range(3):                    # tickets back at zero after every launch
            assert torch.equal(ck(q=q, k=k, v=v), o)
        outs.append(o)
    assert torch.equal(outs[0], outs[1])
    assert rel(outs[0], ref(q, k, v)) < TOL[dtype]


@gpu
def test_fused_merge_with_whole_chunks_masked():
    """Keys after 300 masked for batch entry 1 (chunks of 512 over 5000 keys): those chunks store
    max -inf and sum 0 and the fused merge skips them, as the two kernel merge does."""
    B, HK, G, N, D = 2, 4, 4, 5000, 64
    q, k, v = data(B, HK, G, 1, N, D, "float16", seed=7)
    m = torch.zeros(B, 1, 1, 1, N, device="cuda")
    m[1, ..., 300:] = float("-inf")
    ck = K.compile(gqa_kernel(B, HK, G, 1, D, "float16", mask=True), "cuda", tune=False)
    o = ck(q=q, k=k, v=v, m=m)
    L, = ck._fast.values()
    assert L.meta["KV_LEAF"] == 512 and not L.meta["KV_ALL"]
    assert torch.isfinite(o).all() and rel(o, ref(q, k, v, m)) < TOL["float16"]


class DecodeAttn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


@gpu
@pytest.mark.parametrize("det", [None, True])
def test_graph_replays_of_the_fused_decode(det):
    """The sdpa decode as a user compiles it: one kernel, graph replays and ordinary calls give the
    bits of the ungraphed first call (which Truestar checks against float64)."""
    from truestar import ir as tir
    from truestar.compiler import compile_program
    N = 4096
    ex = (torch.randn(1, 16, 1, 128), torch.randn(1, 4, N, 128), torch.randn(1, 4, N, 128))
    cp = compile_program(tir.import_module(DecodeAttn(), ex, name="gqa_decode_fused"), "cuda", "bfloat16",
                         deterministic=det)
    assert len([e for e in cp.report.entries if e["kind"] == "kernel"]) == 1
    g = torch.Generator(device="cuda").manual_seed(5)
    xs = [torch.randn(*t.shape, device="cuda", generator=g).bfloat16() for t in ex]
    first = cp(xs)[0].clone()
    r = F.scaled_dot_product_attention(*[t.double() for t in xs], enable_gqa=True)
    assert rel(first, r) < TOL["bfloat16"]
    gp = cp.graphed()
    for _ in range(5):
        assert torch.equal(gp(xs)[0], first)
        assert torch.equal(cp(xs)[0], first)
