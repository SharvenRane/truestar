"""Split KV decode attention runs whole leaves per program.

The leaf (kv_leaf: decode_kv_chunk(N), a function of the key count alone) is what sets the bits:
each leaf's partial (running max, sum, accumulator from the leaf's own start) is merged leaf after
leaf in key order, by kern_splitkv or, when one program runs every leaf (KV_ALL), by that program
with the merge's own lines. How many leaves one program runs (KV_CHUNK, a whole number of leaves)
is a launch choice with the same bits, so it may follow the batch and the SM count: a batch whose
rows already fill the GPU runs every leaf in one program (no workspace, no second kernel), batch 1
runs one leaf per program.
"""

import os
import sys
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kvleaf_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from test_decode_split_rule import TOL, data, gqa_kernel, gpu, plan_of, ref, rel  # noqa: E402


def leaf_of(p, env, c):
    """kv_leaf, or the chunk itself on code from before it (the tests also run against that code)."""
    f = getattr(tb, "kv_leaf", None)
    return f(p, env, c) if f else c["KV_CHUNK"]


@pytest.mark.parametrize("det", [False, True])
def test_the_leaves_per_program_follow_the_batch_and_the_leaf_does_not(det):
    with tb.target_limits(70, 101376, 16 << 30):
        for N, B, want in ((16384, 1, 1), (16384, 8, 2), (16384, 64, 16), (2048, 64, 8), (4096, 1, 1)):
            p = plan_of(gqa_kernel(B, 4, 4, 1, 128, "bfloat16"), det)
            env = {p.j.size.name: N}
            c = tb.default_config(p, env)
            leaf = tb.decode_kv_chunk(N)
            assert leaf_of(p, env, c) == leaf, (N, B, c)
            assert c["KV_CHUNK"] == want * leaf, (N, B, c["KV_CHUNK"], leaf)
            assert tb.check_config(p, env, c) is None
            nleaf = -(-N // leaf)
            assert tb.kv_all(p, env, c) == (want >= nleaf)
            if tb.kv_all(p, env, c):     # every leaf in one program: no workspace, no second kernel
                assert tb.kv_workspace_elems(p, env, c) == 0
                assert tb.split_k_epilogue(None, p, env, c) is None
            else:                        # one record per leaf, whatever the leaves per program
                assert tb.kv_workspace_elems(p, env, c) == tb.kv_workspace_elems(p, env, dict(c, KV_CHUNK=leaf))


def test_a_deterministic_program_runs_whole_leaves_only():
    p = plan_of(gqa_kernel(1, 4, 4, 1, 128, "float16"), det=True)
    env = {p.j.size.name: 4096}       # leaves of 256 keys
    d = tb.default_config(p, env)
    for ch in (256, 512, 1024, 4096, 8192):
        assert tb.check_config(p, env, dict(d, KV_CHUNK=ch)) is None, ch
    assert "leaves of 256" in tb.check_config(p, env, dict(d, KV_CHUNK=128))


def test_the_main_kernel_stores_one_record_per_leaf_or_merges_them_itself():
    src, _ = tb.generate(ir.canonicalize(gqa_kernel(1, 4, 4, 1, 128, "float32"))[0], {"deterministic": True})
    main, second = src.split("def kern_splitkv")
    assert "for lf in range(c0, tl.minimum(" in main and "KV_LEAF)" in main
    assert "lf // KV_LEAF" in main and "if KV_ALL:" in main
    # the program's own merge is the merge's lines: spelled multiply adds on the leaf partial
    assert "fl0 = tl.fma(fl0, fga0, l0 * fgb0)" in main and "facc0 = tl.fma(facc0, fga0[:, None]" in main
    assert "nch = tl.cdiv(" in second and "KV_LEAF)" in second


@gpu
@pytest.mark.parametrize("det", [False, True])
@pytest.mark.parametrize("dtype,G,T,N", [("bfloat16", 4, 1, 4096), ("float16", 4, 1, 16384),
                                         ("float32", 8, 1, 2500), ("bfloat16", 4, 4, 3000),
                                         ("float16", 4, 1, 1000)])
def test_every_leaves_per_program_gives_the_same_bits(det, dtype, G, T, N):
    B, HK, D = 3, 4, 128
    q, k, v = data(B, HK, G, T, N, D, dtype, seed=G * T + N)
    kern = gqa_kernel(B, HK, G, T, D, dtype)
    ck = K.compile(kern, "cuda", tune=False, deterministic=det)
    first = ck(q=q, k=k, v=v).clone()
    assert rel(first, ref(q, k, v)) < TOL[dtype]
    p = ck.art.plan
    env = {p.j.size.name: N}
    d = tb.default_config(p, env)
    leaf = tb.decode_kv_chunk(N)
    nleaf = -(-N // leaf)
    spans = sorted({1, 2, 4, 1 << (nleaf - 1).bit_length()})
    for span in spans:
        c = dict(d, KV_CHUNK=leaf * span)
        out = K.compile(kern, "cuda", tune=False, deterministic=det, _config=c)(q=q, k=k, v=v)
        assert torch.equal(out, first), (span, c)
    # a request alone (where the default runs other leaves per program) has the bits of the batch
    one = K.compile(gqa_kernel(1, HK, G, T, D, dtype), "cuda", tune=False, deterministic=det)
    for r in range(B):
        o1 = one(q=q[r:r + 1].contiguous(), k=k[r:r + 1].contiguous(), v=v[r:r + 1].contiguous())
        assert torch.equal(o1, first[r:r + 1]), r


@gpu
def test_a_wide_batch_runs_every_leaf_in_one_program_and_matches_float64():
    # wide: one 16 row tile per (request, KV head), so B * HK programs, at least DECODE_KV_PER_SM per
    # SM (kv_span); 64 requests filled 70 and 108 SMs but not the H100's 132 (2026-12-05)
    HK, G, N, D = 4, 4, 2048, 128
    B = max(64, -(-tb.DECODE_KV_PER_SM * tb.device_limits()[0] // HK))
    q, k, v = data(B, HK, G, 1, N, D, "bfloat16", seed=3)
    ck = K.compile(gqa_kernel(B, HK, G, 1, D, "bfloat16"), "cuda", tune=False, deterministic=True)
    o = ck(q=q, k=k, v=v)
    L, = ck._fast.values()
    assert L.post is None and L.meta["KV_ALL"] == 1 and L.meta["KV_LEAF"] == tb.decode_kv_chunk(N)
    assert rel(o, ref(q, k, v)) < TOL["bfloat16"]
    assert torch.equal(ck(q=q, k=k, v=v), o)
