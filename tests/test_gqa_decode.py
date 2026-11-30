"""Grouped query decode attention as one fused kernel (the query heads of one KV head folded into
the rows of a decode program), the split KV combine over column blocks, and adopted inputs of CUDA
graphs (a KV cache read in place instead of copied every call).

* Planning (CPU): q [B, KV, G, T, D] against k, v [B, KV, 1, N, D] (the importer's grouped query
  form) is an attention plan; a decode folds G into the rows, a causal mask or a long query keeps
  G a batch axis. Before 2026-11-27 the planner refused it ("needs one query axis") and the step
  ran as three kernels (scores, softmax, values).
* Bits (GPU): the folded kernel gives exactly the bits of the same attention over K and V repeated
  per query head (the plain multi head kernel, one program per head), split and unsplit, in the
  default and the deterministic mode, and matches float64.
* Adopted inputs (GPU): inputs passed as the same memory on three calls in a row
  is read in place by a second recorded graph, checked bitwise; changed values, and another tensor,
  are still seen.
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


def gqa_kernel(B, HK, G, T, D, dtype, causal=False):
    """softmax(q k^T / sqrt(D)) v with q [B, HK, G, T, D] and k, v [B, HK, 1, N, D], N symbolic."""
    g = Graph()
    N = K.sym("N")
    q = g.input("q", (B, HK, G, T, D), dtype)
    k = g.input("k", (B, HK, 1, N, D), dtype)
    v = g.input("v", (B, HK, 1, N, D), dtype)
    s = (q @ k.T) * (D ** -0.5)
    if causal:
        s = g.pointwise(lambda s, b, h, r, i, j: K.where(j <= i, s, K.NEG_INF), s, with_index=True)
    (_, kern), = g.fuse({"o": g.softmax(s) @ v})
    return kern


def mha_kernel(B, H, T, D, dtype):
    g = Graph()
    N = K.sym("N")
    q = g.input("q", (B, H, T, D), dtype)
    k = g.input("k", (B, H, N, D), dtype)
    v = g.input("v", (B, H, N, D), dtype)
    (_, kern), = g.fuse({"o": g.softmax((q @ k.T) * (D ** -0.5)) @ v})
    return kern


def plan_of(kern, det=False):
    return tb.generate(ir.canonicalize(kern)[0], {"deterministic": True} if det else {})[1]


# ----------------------------------------------------------------------------- planning (CPU)


@pytest.mark.parametrize("G,T", [(4, 1), (8, 1), (4, 4), (16, 1)])
def test_grouped_decode_is_one_attention_with_the_group_folded_into_rows(G, T):
    p = plan_of(gqa_kernel(2, 4, G, T, 128, "bfloat16"))
    assert p.kind == "attention"
    assert [a.size for a in p.fold] == [G] and p.i.size == T
    assert [a.size for a in p.batch] == [2, 4]
    env = {p.j.size.name: 8192}
    assert tb.att_rows(p, env) == G * T
    c = tb.default_config(p, env)
    assert c["BM"] == 16 and c["KV_CHUNK"] > 0           # one 16 row tile, keys split


def test_long_group_or_causal_mask_keeps_the_group_on_the_grid():
    p = plan_of(gqa_kernel(1, 4, 8, 4, 64, "float16"))         # 32 rows: above one decode tile
    assert p.kind == "attention" and not p.fold and [a.size for a in p.batch] == [1, 4, 8]
    p = plan_of(gqa_kernel(1, 4, 4, 64, 64, "float16", causal=True))
    assert p.kind == "attention" and not p.fold and p.i.size == 64 and p.lo_off is None
    assert p.hi_off is not None                                 # the causal bound is on the query axis


def test_metal_plan_unfolds_the_group():
    from truestar.kernel import metal_backend as mb
    kern = ir.canonicalize(gqa_kernel(1, 4, 4, 1, 64, "float32"))[0]
    mp = mb.plan(kern)
    assert not getattr(mp.base, "fold", ()) and len(mp.base.batch) == 3


# ----------------------------------------------------------------------------- bits (GPU)


def data(B, HK, G, T, N, D, dtype, seed=0):
    dt = getattr(torch, dtype)
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, HK, G, T, D, device="cuda", generator=g).to(dt)
    k = torch.randn(B, HK, 1, N, D, device="cuda", generator=g).to(dt)
    v = torch.randn(B, HK, 1, N, D, device="cuda", generator=g).to(dt)
    return q, k, v


def ref(q, k, v):
    s = (q.double() @ k.double().transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    return torch.softmax(s, -1) @ v.double()


def rel(o, r):
    return ((o.double() - r).abs().max() / r.abs().max()).item()


@gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("det", [False, True])
@pytest.mark.parametrize("B,G,T,N", [(1, 4, 1, 3000), (8, 4, 1, 2048), (2, 8, 2, 1000), (1, 4, 1, 300)])
def test_folded_rows_give_the_bits_of_one_program_per_head(dtype, det, B, G, T, N):
    HK, D = 4, 128
    q, k, v = data(B, HK, G, T, N, D, dtype, seed=N + G)
    fold = K.compile(gqa_kernel(B, HK, G, T, D, dtype), "cuda", tune=False, deterministic=det)
    o = fold(q=q, k=k, v=v)
    assert rel(o, ref(q, k, v)) < TOL[dtype]
    cfg = fold.launch_configs()[0][1]
    H = HK * G
    mha = K.compile(mha_kernel(B, H, T, D, dtype), "cuda", tune=False, deterministic=det, _config=cfg)
    om = mha(q=q.reshape(B, H, T, D), k=k.expand(B, HK, G, N, D).reshape(B, H, N, D).contiguous(),
             v=v.expand(B, HK, G, N, D).reshape(B, H, N, D).contiguous())
    assert torch.equal(o.reshape(B, H, T, D), om)


@gpu
@pytest.mark.parametrize("chunk", [64, 256, 1024])
def test_combine_over_column_blocks_matches_float64_and_is_run_to_run_stable(chunk):
    q, k, v = data(2, 4, 4, 1, 5000, 128, "bfloat16", seed=chunk)
    cfg = dict(BM=16, BN=64, num_warps=4, num_stages=3, LPT=True, SPLIT=True, KV_CHUNK=chunk)
    fn = K.compile(gqa_kernel(2, 4, 4, 1, 128, "bfloat16"), "cuda", tune=False, _config=cfg)
    o = fn(q=q, k=k, v=v)
    assert rel(o, ref(q, k, v)) < TOL["bfloat16"]
    for _ in range(3):
        assert torch.equal(fn(q=q, k=k, v=v), o)


class DecodeAttn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def sdpa_program(B, N):
    from truestar import ir as tir
    ex = (torch.randn(B, 16, 1, 128), torch.randn(B, 4, N, 128), torch.randn(B, 4, N, 128))
    return tir.import_module(DecodeAttn(), ex, name="gqa_decode")


@gpu
def test_sdpa_with_enable_gqa_compiles_to_one_kernel():
    from truestar.compiler import compile_program
    cp = compile_program(sdpa_program(1, 2048), "cuda", "bfloat16")
    kernels = [e["name"] for e in cp.report.entries if e["kind"] == "kernel"]
    assert len(kernels) == 1, kernels
    g = torch.Generator(device="cuda").manual_seed(0)
    xs = [torch.randn(*s, device="cuda", generator=g).bfloat16()
          for s in ((1, 16, 1, 128), (1, 4, 2048, 128), (1, 4, 2048, 128))]
    o = cp(xs)[0]                    # checked against float64 on this first call
    r = F.scaled_dot_product_attention(*[t.double() for t in xs], enable_gqa=True)
    assert rel(o, r) < TOL["bfloat16"]


# ----------------------------------------------------------------------------- adopted inputs (GPU)


def kv_inputs(B, N, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(*sh, device="cuda", generator=g).bfloat16()
            for sh in ((B, 16, 1, 128), (B, 4, N, 128), (B, 4, N, 128))]


@gpu
def test_a_kv_cache_passed_again_is_read_in_place_and_changes_are_seen():
    from truestar.compiler import compile_program
    from truestar.compiler.graphs import ADOPT_MAX
    cp = compile_program(sdpa_program(2, 4096), "cuda", "bfloat16")
    off = compile_program(sdpa_program(2, 4096), "cuda", "bfloat16", graphs="off")
    q, k, v = kv_inputs(2, 4096, 1)
    want = off([q, k, v])[0]
    # ordinary, recorded, then replays; the same memory on three replays in a row is adopted
    outs = [cp([q, k, v])[0] for _ in range(7)]
    assert all(torch.equal(o, want) for o in outs)
    gp = cp._auto
    assert gp.adopted == 1 and gp.adopt_refusals == [] and gp._entries[next(iter(gp._entries))].bound.full
    k[:, :, :7].mul_(-2.0)                         # in place: the adopted graph reads the new values
    assert torch.equal(cp([q, k, v])[0], off([q, k, v])[0])
    q2 = kv_inputs(2, 4096, 2)[0]                  # other memory for q: the copying graph runs
    assert torch.equal(cp([q2, k, v])[0], off([q2, k, v])[0])
    k2 = k.clone()
    k2[:, :, 100:110] = 0
    for t in (k2, k, k2, k):                       # alternating caches: always the right values
        assert torch.equal(cp([q2, t, v])[0], off([q2, t, v])[0])
    assert 1 <= gp.adopted <= ADOPT_MAX


@gpu
def test_decode_loop_with_a_fresh_query_adopts_the_cache():
    """A decode loop: a new query tensor every step (held, so each has its own memory), the same
    K and V. After a few steps K and V are read in place; every step's result is the ordinary one."""
    from truestar.compiler import compile_program
    cp = compile_program(sdpa_program(1, 8192), "cuda", "bfloat16")
    off = compile_program(sdpa_program(1, 8192), "cuda", "bfloat16", graphs="off")
    _, k, v = kv_inputs(1, 8192, 3)
    held = []
    for s in range(10):
        q = kv_inputs(1, 8192, 10 + s)[0]
        held.append(q)
        assert torch.equal(cp([q, k, v])[0], off([q, k, v])[0])
    gp = cp._auto
    e = gp._entries[next(iter(gp._entries))]
    assert gp.adopted == 1 and sorted(i for i, _, _ in e.bound.ptrs) == [1, 2]


@gpu
def test_adoption_off_and_graphed_api():
    from truestar.compiler import compile_program
    cp = compile_program(sdpa_program(1, 8192), "cuda", "bfloat16", graphs="off")
    xs = kv_inputs(1, 8192, 4)
    want = cp(xs)[0]
    on, no = cp.graphed(), cp.graphed(adopt=False)
    for _ in range(6):
        assert torch.equal(on(xs)[0], want) and torch.equal(no(xs)[0], want)
    assert on.adopted == 1 and no.adopted == 0
