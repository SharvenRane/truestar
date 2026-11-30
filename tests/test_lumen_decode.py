"""Lumen decode attention (lumen/decode.py, docs/LUMEN.md section 12).

* CPU: the PTX of every pinned config assembles with the pinned ptxas without spills; the split
  rule is a pure function of the context length; the router accepts the grouped query decode plan
  and the plain multi head decode plan and refuses masked, multi term, long query and odd head dim
  plans; nothing routes without the opt in.
* GPU: float64 accuracy at the error level of SDPA; bitwise run to run; batch invariance (a head
  alone, inside a batch of 8, and one query row alone give the same bits); the SDPA decode program
  compiled with TRUESTAR_LUMEN_DECODE=1 runs its attention on Lumen (counted), passes Truestar's
  float64 first call check, and its CUDA graph replays the ordinary call bit for bit.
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
from truestar.lumen import decode  # noqa: E402
from truestar.lumen.gemm import assemble, ptxas  # noqa: E402


def _gpu_ok():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu_ok(), reason="needs CUDA sm_80+ and Triton")
TOL = {"float16": 2e-3, "bfloat16": 1.6e-2}


def gqa_kernel(B, HK, G, T, D, dtype, causal=False, two_terms=False):
    g = Graph()
    N = K.sym("N")
    q = g.input("q", (B, HK, G, T, D), dtype)
    k = g.input("k", (B, HK, 1, N, D), dtype)
    v = g.input("v", (B, HK, 1, N, D), dtype)
    s = (q @ k.T) * (D ** -0.5)
    if causal:
        s = g.pointwise(lambda s, b, h, r, i, j: K.where(j <= i, s, K.NEG_INF), s, with_index=True)
    w = g.softmax(s)
    if two_terms:
        w = w + g.softmax(s * 2.0)
    (_, kern), = g.fuse({"o": w @ v})
    return kern


def mha_kernel(B, H, T, D, dtype):
    g = Graph()
    N = K.sym("N")
    q = g.input("q", (B, H, T, D), dtype)
    k = g.input("k", (B, H, N, D), dtype)
    v = g.input("v", (B, H, N, D), dtype)
    (_, kern), = g.fuse({"o": g.softmax((q @ k.T) * (D ** -0.5)) @ v})
    return kern


def form_of(kern):
    ck = ir.canonicalize(kern)[0]
    return decode.decode_form(ck, tb.plan(ck))


# ----------------------------------------------------------------------------- CPU


@pytest.mark.skipif(ptxas() is None, reason="needs the pinned ptxas (bundled with Triton)")
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("arch", ["sm_80", "sm_89", "sm_120"])
def test_ptx_assembles_without_spills(D, dtype, arch):
    text = decode.generate(D, dtype, decode.CONFIGS[D], arch)
    _, info = assemble(text, arch)
    assert info["spill_stores"] == 0 and info["regs"] <= 255
    # the declared rules of the module: every add, sub and mul rounds explicitly, no ftz anywhere
    for line in text.splitlines():
        op = line.strip().split(" ")[0]
        if op.startswith(("add.f32", "sub.f32", "mul.f32", "fma.f32")) or ".ftz" in op:
            raise AssertionError(f"unrounded or ftz float op: {line.strip()}")
    assert f"mma.sync.aligned.m16n8k16.row.col.f32.{decode.DTYPES[dtype]}" in text


@pytest.mark.parametrize("N", [1, 15, 63, 64, 65, 100, 1000, 1024, 1025, 4096, 16384, 131072])
def test_split_rule_depends_on_the_context_length_only(N):
    C, S = decode.splits(N)
    tile = decode.GROUP * decode.CONFIGS[128].warps
    assert C % tile == 0 and C >= tile and S == -(-N // C) and S <= decode.SPLIT_PARTS
    assert (S - 1) * C < N <= S * C           # every chunk has at least one key
    assert decode.kv_chunk(N) == C            # no device, batch or mode argument exists


def test_router_accepts_decode_plans():
    f, why = form_of(gqa_kernel(2, 4, 4, 1, 128, "bfloat16"))
    assert f is not None, why
    assert f.fold is not None and dict(f.sizes)[f.fold] == 4 and f.D == 128
    assert abs(f.scale - 128 ** -0.5) < 1e-15
    f, why = form_of(mha_kernel(2, 8, 1, 64, "float16"))
    assert f is not None and f.fold is None and f.D == 64, why
    f, why = form_of(gqa_kernel(1, 2, 2, 4, 64, "float16"))      # 8 rows: 2 heads x 4 queries
    assert f is not None and dict(f.sizes)[f.i] == 4, why
    f, why = form_of(gqa_kernel(1, 4, 8, 4, 64, "float16"))      # 32 rows: the group stays a batch axis
    assert f is not None and f.fold is None and len(f.batch) == 3 and dict(f.sizes)[f.i] == 4, why


@pytest.mark.parametrize("kern,reason", [
    (lambda: gqa_kernel(1, 4, 4, 4, 64, "float16", causal=True), "mask"),
    (lambda: gqa_kernel(1, 4, 4, 1, 128, "bfloat16", two_terms=True), "term"),
    (lambda: mha_kernel(1, 4, 1, 96, "float16"), "head dim"),
    (lambda: mha_kernel(1, 4, 1, 64, "float32"), "dtype"),
])
def test_router_refuses_other_plans(kern, reason):
    f, why = form_of(kern())
    assert f is None and why


def test_nothing_routes_without_the_opt_in(monkeypatch):
    monkeypatch.delenv("TRUESTAR_LUMEN_DECODE", raising=False)
    monkeypatch.delenv("TRUESTAR_LUMEN", raising=False)
    assert not decode.decode_enabled()
    kc = K.compile(gqa_kernel(1, 4, 4, 1, 128, "bfloat16"), "cuda", tune=False) \
        if _gpu_ok() else None
    if kc is not None:
        assert not hasattr(kc, "lumen_launches")


# ----------------------------------------------------------------------------- GPU


def ref(q, k, v, scale):
    s = (q.double() @ k.double().transpose(-1, -2)) * scale
    return torch.softmax(s, -1) @ v.double()


def rel(o, r):
    return ((o.double() - r).abs().max() / r.abs().max()).item()


def qkv(B, HK, R, N, D, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    return [torch.randn(B, HK, n, D, device="cuda", generator=g).to(dt) for n in (R, N, N)]


@gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("B,HK,R,N", [(1, 4, 4, 1024), (1, 4, 4, 1), (2, 4, 4, 100), (1, 4, 16, 3000),
                                      (8, 4, 4, 2048), (1, 2, 1, 16384), (1, 4, 4, 65), (3, 2, 7, 777)])
def test_matches_float64_like_sdpa(dtype, D, B, HK, R, N):
    q, k, v = qkv(B, HK, R, N, D, dtype, seed=N + R)
    r = ref(q, k, v, D ** -0.5)
    o = decode.attention(q, k, v)
    e_sdpa = rel(F.scaled_dot_product_attention(q, k, v), r)
    e = rel(o, r)
    assert e < TOL[dtype] and e < 2.5 * e_sdpa + 1e-3, (e, e_sdpa)


@gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("N", [64, 1000, 4096, 16384])
def test_bitwise_run_to_run_and_batch_invariant(dtype, N):
    q, k, v = qkv(8, 4, 4, N, 128, dtype, seed=7 * N)
    o = decode.attention(q, k, v)
    for _ in range(3):
        assert torch.equal(decode.attention(q, k, v), o)
    assert torch.equal(decode.attention(q[3:4], k[3:4], v[3:4]), o[3:4])          # alone
    assert torch.equal(decode.attention(q[:, 2:3], k[:, 2:3], v[:, 2:3]), o[:, 2:3])  # one head
    assert torch.equal(decode.attention(q[:, :, 1:2], k, v), o[:, :, 1:2])         # one query row
    big = torch.cat([q, torch.randn_like(q)], 2)                                    # 8 rows per head
    assert torch.equal(decode.attention(big, k, v)[:, :, :4], o)


@gpu
def test_non_contiguous_query_and_strided_cache():
    """q as a view with a row stride, k and v as the first N keys of a longer cache."""
    qf, kf, vf = qkv(2, 4, 8, 5000, 128, "bfloat16", seed=3)
    q, k, v = qf[:, :, ::2], kf[:, :, :3001], vf[:, :, :3001]
    o = decode.attention(q, k, v)
    assert rel(o, ref(q, k, v, 128 ** -0.5)) < TOL["bfloat16"]
    assert torch.equal(o, decode.attention(q.contiguous(), k.contiguous(), v.contiguous()))


class DecodeAttn(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def sdpa_program(B, N):
    from truestar import ir as tir
    ex = (torch.randn(B, 16, 1, 128), torch.randn(B, 4, N, 128), torch.randn(B, 4, N, 128))
    return tir.import_module(DecodeAttn(), ex, name="lumen_gqa_decode")


@gpu
@pytest.mark.parametrize("det", [None, True])
@pytest.mark.parametrize("B,N", [(1, 1024), (8, 4096)])
def test_compiled_program_routes_to_lumen(monkeypatch, det, B, N):
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_LUMEN_DECODE", "1")
    cp = compile_program(sdpa_program(B, N), "cuda", "bfloat16", deterministic=det)
    g = torch.Generator(device="cuda").manual_seed(B + N)
    xs = [torch.randn(*s, device="cuda", generator=g).bfloat16()
          for s in ((B, 16, 1, 128), (B, 4, N, 128), (B, 4, N, 128))]
    canaries = []
    real_canary = cp._canary

    def counted_canary(*a, **kw):       # a signature keyed compile cache record runs the program once more
        canaries.append(1)
        return real_canary(*a, **kw)
    monkeypatch.setattr(cp, "_canary", counted_canary)
    before = decode.stats["launches"]
    o = cp(xs)[0]                       # Truestar's float64 check of the Lumen output
    # read before this test launches anything itself: the verified run, plus each canary run
    assert decode.stats["launches"] == before + 1 + len(canaries)
    r = F.scaled_dot_product_attention(*[t.double() for t in xs], enable_gqa=True)
    assert rel(o, r) < TOL["bfloat16"]
    o2 = cp(xs)[0].clone()
    gp = cp.graphed()
    og = [gp(xs)[0].clone() for _ in range(3)]
    assert torch.equal(o, o2) and all(torch.equal(x, o) for x in og)
    # the same bits as the explicit API on the grouped view (the program runs the Lumen kernel)
    q4 = xs[0].view(B, 4, 4, 128)
    assert torch.equal(decode.attention(q4, xs[1], xs[2]).view(B, 16, 1, 128), o)


@gpu
def test_later_ordinary_calls_stay_on_the_verified_lumen_kernel(monkeypatch):
    """Fails before: after the verified first call, the kernel step's fast launch (run_args, then its
    bound launch) called the Triton binary directly and skipped the Lumen route, so every later
    graphs off call ran a binary its first call never verified."""
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_LUMEN_DECODE", "1")
    B, N = 1, 1024
    cp = compile_program(sdpa_program(B, N), "cuda", "bfloat16", graphs="off")
    g = torch.Generator(device="cuda").manual_seed(5)
    xs = [torch.randn(*s, device="cuda", generator=g).bfloat16()
          for s in ((B, 16, 1, 128), (B, 4, N, 128), (B, 4, N, 128))]
    o = cp(xs)[0].clone()
    for _ in range(3):
        before = decode.stats["launches"]
        o2 = cp(xs)[0]
        assert decode.stats["launches"] == before + 1
        assert torch.equal(o2, o)
    q4 = xs[0].view(B, 4, 4, 128)
    assert torch.equal(decode.attention(q4, xs[1], xs[2]).view(B, 16, 1, 128), o)


@gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("N", [17, 1000, 4097])
def test_peaked_scores_into_a_nan_filled_output(dtype, D, N):
    """Large scores: the running maximum moves between groups, warps and chunks, so every rescale
    matters (with randn inputs the softmax is nearly flat). Every output element must be written."""
    q, k, v = qkv(2, 4, 4, N, D, dtype, seed=N + D)
    q, k = q * 3, k * 3
    k[:, :, N - 1] = q[:, :, 0]                 # the last key wins row 0
    out = torch.full_like(q, float("nan"))
    decode.attention(q, k, v, out=out)
    assert not out.isnan().any()
    r = ref(q, k, v, D ** -0.5)
    e, e_sdpa = rel(out, r), rel(F.scaled_dot_product_attention(q, k, v), r)
    assert e < 2.5 * e_sdpa + 1e-3, (e, e_sdpa)


@gpu
def test_only_the_rows_asked_for_are_written():
    q, k, v = qkv(1, 4, 8, 2000, 128, "bfloat16", seed=11)
    out = torch.full_like(q, float("nan"))
    decode.attention(q[:, :, :3], k, v, out=out[:, :, :3])
    assert not out[:, :, :3].isnan().any() and out[:, :, 3:].isnan().all()


@gpu
def test_interleaved_shapes_reuse_tickets_and_workspace():
    cases = [qkv(B, 4, 4, N, 128, "bfloat16", seed=N + B) for B, N in ((1, 1024), (8, 1024), (1, 5000), (2, 64))]
    want = [decode.attention(*c) for c in cases]
    for _ in range(50):
        for c, w in zip(cases, want):
            assert torch.equal(decode.attention(*c), w)


@gpu
def test_first_call_check_sees_the_lumen_output(monkeypatch):
    """A wrong scale in the Lumen launch must be refused by Truestar's own float64 check."""
    from truestar.compiler import compile_program
    monkeypatch.setenv("TRUESTAR_LUMEN_DECODE", "1")
    real = decode._prepare_launch

    def wrong(self, got, L, outs):
        P = real(self, got, L, outs)
        P.consts[7] = decode._f32_bits(3.0)           # scale2
        return P
    monkeypatch.setattr(decode, "_prepare_launch", wrong)
    cp = compile_program(sdpa_program(1, 1536), "cuda", "bfloat16")
    g = torch.Generator(device="cuda").manual_seed(5)
    xs = [torch.randn(*s, device="cuda", generator=g).bfloat16()
          for s in ((1, 16, 1, 128), (1, 4, 1536, 128), (1, 4, 1536, 128))]
    with pytest.raises(Exception) as e:
        cp(xs)
    assert "ismatch" in type(e.value).__name__ or "float64" in str(e.value), repr(e.value)[:300]


@gpu
def test_program_without_the_opt_in_never_launches_lumen(monkeypatch):
    from truestar.compiler import compile_program
    monkeypatch.delenv("TRUESTAR_LUMEN_DECODE", raising=False)
    monkeypatch.delenv("TRUESTAR_LUMEN", raising=False)
    cp = compile_program(sdpa_program(1, 1024), "cuda", "bfloat16")
    before = decode.stats["launches"]
    cp([torch.randn(*s, device="cuda").bfloat16() for s in ((1, 16, 1, 128), (1, 4, 1024, 128), (1, 4, 1024, 128))])
    assert decode.stats["launches"] == before


# ----------------------------------------------------------------------------- translation validator (CPU)

from truestar.lumen import decode_validate  # noqa: E402
from truestar.lumen.errors import ValidationError  # noqa: E402


def _ptx(D=64, dtype="bfloat16"):
    return decode.generate(D, dtype, decode.CONFIGS[D], "sm_120")


def _check(text, D=64, dtype="bfloat16", **kw):
    cfg = decode.CONFIGS[D]
    return decode_validate.check(text, D, dtype, cfg.warps, decode._smem_bytes(D, cfg), **kw)


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("R,T", [(5, 1), (6, 2), (16, 1)])
def test_validator_accepts_the_generated_kernel(D, dtype, R, T):
    info = _check(_ptx(D, dtype), D, dtype, R=R, T=T)
    assert info["S"] == 3 and info["outputs"] == R * D


def test_validator_covers_one_chunk_and_many_steps():
    _check(_ptx(), N=150, C=192)                    # S = 1: no workspace, direct store
    _check(_ptx(), N=1000, C=640)                   # S = 2, 10 steps per warp (ring wraps)


def _mutate(text, old, new, count=1):
    assert text.count(old) >= 1, old
    return text.replace(old, new, count)


def _first(text, prefix):
    return next(ln for ln in text.splitlines() if ln.strip().startswith(prefix))


def _rescale_line(t):
    """The first acc *= alpha: a mul.rn.f32 whose factor is not the score scale (the first mul)."""
    muls = [ln for ln in t.splitlines() if ln.strip().startswith("mul.rn.f32")]
    scale = muls[0].rstrip(";").split(",")[-1].strip()
    return next(ln for ln in muls if ln.rstrip(";").split(",")[-1].strip() != scale)


SEEDED = {
    "no warp barrier": lambda t: _mutate(t, "    bar.warp.sync 0xffffffff;\n", ""),
    "one stage less of wait": lambda t: _mutate(t, "LD_LOOP:\n    cp.async.wait_group 1;",
                                                "LD_LOOP:\n    cp.async.wait_group 2;"),
    "no accumulator rescale": lambda t: _mutate(t, _rescale_line(t) + "\n", ""),
    "masked key kept": lambda t: _mutate(t, _first(t, "selp.f32"),
                                         "    mov.f32 " + _first(t, "selp.f32").split()[1] + " "
                                         + _first(t, "selp.f32").split()[2].rstrip(",") + ";"),
    "wrong shuffle partner": lambda t: _mutate(t, ", 2, 31, 0xffffffff;", ", 1, 31, 0xffffffff;"),
    "swizzle off on the copy": lambda t: _mutate(t, _first(t, "xor.b32"),
                                                 _first(t, "xor.b32").replace("xor.b32", "and.b32")),
    "merge weights swapped": lambda t: _mutate(
        t, [ln for ln in t.splitlines() if ln.strip().startswith("fma.rn.f32")][2],
        (lambda p: f"    fma.rn.f32 {p[0]} {p[1]} {p[3].rstrip(';')}, {p[2].rstrip(',')};")(
            [ln for ln in t.splitlines() if ln.strip().startswith("fma.rn.f32")][2].split()[1:])),
    "no ticket reset": lambda t: _mutate(
        t, next(ln for ln in t.splitlines() if "atom.global.exch.b32" in ln) + "\n", ""),
    "unrounded add": lambda t: _mutate(t, "add.rn.f32", "add.f32"),
    "flush to zero exp": lambda t: _mutate(t, "ex2.approx.f32", "ex2.approx.ftz.f32"),
}


@pytest.mark.parametrize("name", list(SEEDED))
def test_validator_rejects_seeded_miscompiles(name):
    bad = SEEDED[name](_ptx())
    assert bad != _ptx()
    with pytest.raises(ValidationError):
        _check(bad)
