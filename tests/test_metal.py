"""The Metal backend (docs/METAL.md): generated Metal Shading Language, run on the MPS device.

Off macOS the tests check the generated source, the plans, the launch arithmetic and the refusals
(TS840 no Metal, TS841 float64, TS842 sentinels). On a Mac with MPS every kernel is compiled and run,
checked against float64 by the kernel layer on its first call (as on CUDA) and again here, run twice
for bitwise determinism, and the compiled executor runs an MLP and a TransformerEncoderLayer end to
end against float64 and against MPS eager.
"""

import math
import os
import tempfile

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import metal_backend as mb  # noqa: E402
from truestar.kernel import reference  # noqa: E402

HAS_METAL = mb.available()
WHY = mb.unavailable_reason() or ""
needs_metal = pytest.mark.skipif(not HAS_METAL, reason=f"needs Metal (macOS with MPS): {WHY}")
without_metal = pytest.mark.skipif(HAS_METAL, reason="checks the refusal on a machine without Metal")

g = torch.Generator().manual_seed(0)


def rnd(*shape, scale=1.0):
    return torch.randn(*shape, generator=g, dtype=torch.float64) * scale


# ----------------------------------------------------------------------------- kernels under test

def k_unary(op, dtype="float32"):
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N), dtype)
    i, j = K.axis("i", M), K.axis("j", N)
    e = kir.Unary(op, x[i, j]) if op != "not" else kir.where(~(x[i, j] > 0.0), 1.0, 0.0)
    return K.kernel(f"u_{op}", [K.output("y", (i, j), e, dtype)])


def k_binary(dtype="float32"):
    M, N = K.sym("M"), K.sym("N")
    x, w = K.buffer("x", (M, N), dtype), K.buffer("w", (N,), dtype)
    i, j = K.axis("i", M), K.axis("j", N)
    e = K.maximum(x[i, j], w[j]) / (x[i, j] + 1.5) - K.minimum(x[i, j], 0.25) * K.index(j)
    e = K.where((K.index(j) <= K.index(i)) & (x[i, j] > -1.0), e, K.NEG_INF)
    return K.kernel("binary", [K.output("y", (i, j), e, dtype)])


def k_softmax(dtype="float32"):
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N), dtype)
    i, j = K.axis("i", M), K.axis("j", N)
    return K.kernel("softmax", [K.output("y", (i, j), K.softmax_weight(x[i, j] * 0.5, over=j), dtype)])


def k_layernorm(n=96, dtype="float32"):
    M = K.sym("M")
    x, w, b = K.buffer("x", (M, n), dtype), K.buffer("w", (n,), dtype), K.buffer("b", (n,), dtype)
    i, j, r, s = K.axis("i", M), K.axis("j", n), K.axis("r", n), K.axis("s", n)
    mean = K.reduce_sum(r, x[i, r]) / n
    var = K.reduce_sum(s, (x[i, s] - mean) * (x[i, s] - mean)) / n
    y = (x[i, j] - mean) * K.rsqrt(var + 1e-5) * w[j] + b[j]
    return K.kernel("layernorm", [K.output("y", (i, j), y, dtype)])


def k_rowstats():
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N))
    i, r1, r2, r3 = K.axis("i", M), K.axis("r1", N), K.axis("r2", N), K.axis("r3", N)
    return K.kernel("rowstats", [K.output("s", (i,), K.reduce_sum(r1, x[i, r1])),
                                 K.output("mx", (i,), K.reduce_max(r2, x[i, r2])),
                                 K.output("mn", (i,), K.reduce_min(r3, x[i, r3]))])


def k_total():
    N = K.sym("N")
    x = K.buffer("x", (N,))
    r = K.axis("r", N)
    return K.kernel("total", [K.output("t", (), K.reduce_sum(r, x[r] * x[r]))])


def k_matmul(M=37, N=45, Kd=29, dtype="float32", batch=False, epilogue=True):
    Ms, Ns = K.sym("M"), K.sym("N")
    if batch:
        Bs = K.sym("B")
        a = K.buffer("a", (Bs, Ms, Kd), dtype)
        b = K.buffer("b", (Bs, Kd, Ns), dtype)
        z = K.axis("z", Bs)
    else:
        a = K.buffer("a", (Ms, Kd), dtype)
        b = K.buffer("b", (Kd, Ns), dtype)
    bias = K.buffer("bias", (Ns,), dtype)
    i, j, r = K.axis("i", Ms), K.axis("j", Ns), K.axis("r", Kd)
    if batch:
        s = K.reduce_sum(r, a[z, i, r] * b[z, r, j])
        axes = (z, i, j)
    else:
        s = K.reduce_sum(r, K.tanh(a[i, r]) * b[r, j])     # a prologue on one factor
        axes = (i, j)
    y = K.relu(s + bias[j]) * 0.5 if epilogue else s
    return K.kernel("matmul", [K.output("y", axes, y, dtype)])


def k_linear3d(dtype="float32"):
    """y[z, i, j] = sum_r x[z, i, r] * w[r, j] + bias[j]: a linear layer on [B, T, C] activations,
    whose batch axis the weight does not depend on (the CUDA plan folds it into the rows)."""
    Bs, Ts, C, N = K.sym("B"), K.sym("T"), 24, 40
    x, w, bias = K.buffer("x", (Bs, Ts, C), dtype), K.buffer("w", (C, N), dtype), K.buffer("bias", (N,), dtype)
    z, i, j, r = K.axis("z", Bs), K.axis("i", Ts), K.axis("j", N), K.axis("r", C)
    y = K.reduce_sum(r, x[z, i, r] * w[r, j]) + bias[j]
    return K.kernel("linear3d", [K.output("y", (z, i, j), y, dtype)])


def k_conv1d():
    """y[n, o, h] = sum_c sum_t x[n, c, 2h + t - 1] * w[o, c, t], zero padding: the conv plan."""
    N, C, O, H, T = 2, 8, 6, 15, 3
    OH = (H + 2 - T) // 2 + 1
    x, w = K.buffer("x", (N, C, H)), K.buffer("w", (O, C, T))
    n, o, h = K.axis("n", N), K.axis("o", O), K.axis("h", OH)
    c, t = K.axis("c", C), K.axis("t", T)
    xs = kir.Load(x, (n, c, K.strided([(h, 2), (t, 1)], -1)), pad=0.0)
    y = K.reduce_sum(c, K.reduce_sum(t, xs * w[o, c, t]))
    return K.kernel("conv1d", [K.output("y", (n, o, h), y)])


def k_maxpool():
    N, H = 3, 17
    OH = (H + 2 - 3) // 2 + 1
    x = K.buffer("x", (N, H))
    n, h, t = K.axis("n", N), K.axis("h", OH), K.axis("t", 3)
    xs = kir.Load(x, (n, K.strided([(h, 2), (t, 1)], -1)), pad=-math.inf)
    return K.kernel("maxpool", [K.output("y", (n, h), K.reduce_max(t, xs))])


def attention_graph(dtype="float32", S=24, D=16, causal=True):
    gr = K.Graph()
    B, H = 2, 2
    q, k, v = (gr.input(n, (B, H, K.sym("S"), D), dtype) for n in "qkv")
    s = (q @ k.T) * D ** -0.5
    if causal:
        s = gr.pointwise(lambda s, b, h, i, j: K.where(j <= i, s, K.NEG_INF), s, with_index=True)
    return gr, {"o": gr.softmax(s) @ v}, (B, H, S, D)


def attention_ref(q, k, v, causal):
    s = (q.double() @ k.double().transpose(-1, -2)) * q.shape[-1] ** -0.5
    if causal:
        n = s.shape[-1]
        s = s.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf"))
    return torch.softmax(s, -1) @ v.double()


def _single(gr, outs):
    parts = gr.fuse(outs, "metal")
    assert len(parts) == 1, [k.name for _, k in parts]
    return parts[0][1]


CASES = {
    "binary": (k_binary, "pointwise", lambda: {"x": rnd(13, 21), "w": rnd(21)}),
    "softmax": (k_softmax, "rows", lambda: {"x": rnd(9, 300, scale=3)}),
    "layernorm": (k_layernorm, "rows", lambda: {"x": rnd(11, 96, scale=2) + 1, "w": rnd(96), "b": rnd(96)}),
    "rowstats": (k_rowstats, "rows", lambda: {"x": rnd(7, 1000)}),
    "total": (k_total, "rows", lambda: {"x": rnd(5000)}),
    "matmul": (k_matmul, "contraction", lambda: {"a": rnd(37, 29), "b": rnd(29, 45), "bias": rnd(45)}),
    "linear3d": (k_linear3d, "contraction",
                 lambda: {"x": rnd(3, 5, 24), "w": rnd(24, 40), "bias": rnd(40)}),
    "bmm": (lambda: k_matmul(batch=True, epilogue=False), "contraction",
            lambda: {"a": rnd(3, 33, 29), "b": rnd(3, 29, 70)}),
    "conv1d": (k_conv1d, "loops", lambda: {"x": rnd(2, 8, 15), "w": rnd(6, 8, 3)}),
    "maxpool": (k_maxpool, "loops", lambda: {"x": rnd(3, 17)}),
}


def _canon(k):
    return kir.canonicalize(k)[0]


# ----------------------------------------------------------------------------- everywhere

@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("simd", [True, False])
def test_source_is_generated_for_every_shape(name, simd):
    build, shape, _ = CASES[name]
    src, p = mb.generate(_canon(build()), {"simdgroup": simd})
    assert p.shape == shape
    assert src.count("{") == src.count("}")
    assert "#pragma METAL fp math_mode(safe)" in src and "kernel void kern(" in src
    assert "double" not in src                       # Metal has no float64
    if shape == "contraction":
        assert ("simdgroup_multiply_accumulate" in src) == simd
    if shape == "rows":
        assert "threadgroup_barrier" in src and "atomic" not in src


@pytest.mark.parametrize("simd", [True, False])
def test_float32_contraction_takes_the_triton_k_walk(simd):
    """A float32 contraction over a constant K above triton_backend.DET_K_MIN sums K in chunks of
    DET_K_CHUNK, each from zero, the chunk sums added left to right (triton_backend.det_k_chunk, the
    rule every CUDA and ROCm contraction follows); K up to DET_K_MIN keeps one chain. Each term is a
    fused multiply add in both paths, as in the SIMD group matrices and Triton's float32 dot."""
    from truestar.kernel import triton_backend as tb
    long_src, _ = mb.generate(_canon(k_matmul(Kd=2 * tb.DET_K_CHUNK + tb.DET_K_MIN, epilogue=False)),
                              {"simdgroup": simd})
    short_src, _ = mb.generate(_canon(k_matmul(Kd=tb.DET_K_MIN, epilogue=False)), {"simdgroup": simd})
    assert f"ts_k0 % {tb.DET_K_CHUNK} == 0" in long_src and "% 512 == 0" not in short_src
    assert ("ts_t0" in long_src) == simd and ("ts_tot" in long_src) == (not simd)
    if not simd:
        assert "fma(ts_av, ts_B[" in long_src and "fma(ts_av, ts_B[" in short_src


def test_conv_chain_is_one_fused_multiply_add_chain():
    """The loops shape of a convolution sums its whole chain (channels and taps) into one accumulator
    with a fused multiply add per term, as Triton's implicit GEMM does (metal_backend._conv_chain);
    nested sums with an accumulator each gave a float32 conv other bits than CUDA and ROCm."""
    src, p = mb.generate(_canon(k_conv1d()), {})
    assert p.shape == "loops" and p.via == "conv"
    assert src.count(" = fma(float(") == 1
    assert src.count("float acc") == 1, src


def test_metal_kernel_keys_carry_the_metal_source_version():
    from truestar.kernel import compiler as kc
    k = k_matmul()
    assert kc.kernel_key(k, "metal") != kc.kernel_key(k, "cpu")
    assert f"metal=v{mb.SOURCE_VERSION}" in kc._key_text(_canon(k), "metal", {})


def _fp_pragmas_lead(src):
    """Safe math, then contraction off, at file scope before the first function or macro."""
    lines = [ln.strip() for ln in src.splitlines()]
    safe, off = "#pragma METAL fp math_mode(safe)", "#pragma METAL fp contract(off)"
    assert lines.count(safe) == 1 and lines.count(off) == 1, (lines.count(safe), lines.count(off))
    i, j = lines.index(safe), lines.index(off)
    first_code = next(n for n, ln in enumerate(lines) if "{" in ln or ln.startswith("#define"))
    assert lines.index("using namespace metal;") < i < j < first_code
    assert not any("contract(on)" in ln or "contract(fast)" in ln or "FP_CONTRACT ON" in ln for ln in lines)


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("simd", [True, False])
def test_source_turns_fp_contraction_off(name, simd):
    """math_mode(safe) leaves the FP contract on (a * b + c may fuse within a statement: Metal
    Shading Language Specification 1.6.3), so every generated source also says contract(off)."""
    src, _ = mb.generate(_canon(CASES[name][0]()), {"simdgroup": simd})
    _fp_pragmas_lead(src)


def test_attention_osum_and_linear_attention_sources_turn_fp_contraction_off():
    gr, outs, _ = attention_graph()
    for opts in ({}, {"simdgroup": False}, {"attention": "loops"}):
        _fp_pragmas_lead(mb.generate(_canon(_single(gr, outs)), opts)[0])
    _fp_pragmas_lead(mb.generate(_canon(k_unary("erf")), {})[0])
    assert mb.HEADER.count(mb.FP_PRAGMAS) == 1
    from truestar.linattn import metal_kernels as lm
    for delta in (False, True):
        _fp_pragmas_lead(lm._source(delta, True, True, 16, 16, 8))


def test_attention_and_unary_ops_generate():
    gr, outs, _ = attention_graph()
    src, p = mb.generate(_canon(_single(gr, outs)), {})
    assert p.shape == "attention_simd" and p.tile == (32, 32) and p.group == 128 and "atomic" not in src
    assert src.count("{") == src.count("}") and "simdgroup_multiply_accumulate" in src
    assert "ts_jhi = min(ts_N, ts_i0 + 32 + (0))" in src      # causal: chunks past the tile skipped
    src, p = mb.generate(_canon(_single(gr, outs)), {"simdgroup": False})
    assert p.shape == "attention"                             # no SIMD group matrices: one row per group
    src, p = mb.generate(_canon(_single(gr, outs)), {"attention": "rows"})
    assert p.shape == "attention" and p.group == mb.ATT_GROUP and src.count("{") == src.count("}")
    src, p = mb.generate(_canon(_single(gr, outs)), {"attention": "loops"})
    assert p.shape == "loops" and p.via == "attention"
    gr, outs, _ = attention_graph(D=300)            # head dim above ATT_MAX_D: the loops shape
    assert mb.generate(_canon(_single(gr, outs)), {})[1].shape == "loops"
    gr, outs, _ = attention_graph(D=240)            # wide heads: smaller SIMD group tiles
    assert mb.generate(_canon(_single(gr, outs)), {})[1].tile == (8, 8)
    gr, outs, _ = attention_graph(D=20)             # not a multiple of 8: no SIMD group shape
    assert mb.generate(_canon(_single(gr, outs)), {})[1].shape == "attention"
    ka = _canon(_single(*attention_graph(S=40)[:2]))
    pa = mb.plan(ka)
    th, grp, work = mb.grid(pa, ka, {"s0": 40})
    assert grp == [pa.group, 1, 1] and th == [2 * 2 * 2 * pa.group, 1, 1]       # 2 query tiles of 32
    pr = mb.plan(ka, attention="rows")
    th, grp, work = mb.grid(pr, ka, {"s0": 40})
    assert grp == [mb.ATT_GROUP, 1, 1] and th == [2 * 2 * 40 * mb.ATT_GROUP, 1, 1]
    for op in ("neg", "exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "abs", "erf", "cos", "sin", "not"):
        src, p = mb.generate(_canon(k_unary(op)), {})
        assert p.shape == "pointwise"
    assert "ts_erf(" in mb.generate(_canon(k_unary("erf")), {})[0]


def test_float64_is_refused_before_any_launch():
    with pytest.raises(mb.MetalUnsupported) as e:
        mb.generate(_canon(k_softmax("float64")), {})
    assert e.value.code == "TS841" and "float64" in str(e.value)


def test_literals_are_float32_and_saturate():
    assert mb._lit(0.5) == "0.5f" and mb._lit(-2.0) == "(-2.0f)"
    assert mb._lit(float("inf")) == "INFINITY" and mb._lit(float("nan")) == "NAN"
    assert mb._lit(-1e300) == "(-3.4028234663852886e+38f)"
    assert mb._lit(True) == "true"
    assert mb._lit(0.1) == "0.10000000149011612f"     # the float32 value, written exactly


def test_launch_grid_and_parameters():
    k = _canon(k_matmul(batch=True, epilogue=False))
    p = mb.plan(k)
    env = {"s0": 3, "s1": 33, "s2": 70}
    th, grp, work = mb.grid(p, k, env)
    assert grp == [128, 1, 1] and th == [3 * 128, 2, 3] and work == 3 * 33 * 70
    lay = mb.param_layout(k)
    assert [x[0] for x in lay][:3] == ["sym"] * 3
    rows = _canon(k_softmax())
    th, grp, work = mb.grid(mb.plan(rows), rows, {"s0": 9, "s1": 300})
    assert grp == [256, 1, 1] and th == [9 * 256, 1, 1] and work == 9
    with pytest.raises(mb.MetalUnsupported) as e:
        mb.params(rows, {"s0": 2 ** 31, "s1": 4}, {"b0": (2 ** 31, 4)}, {"o0": (2 ** 31, 4)})
    assert e.value.code == "TS845"


def test_codes_are_registered():
    from truestar import codes
    for c in ("TS840", "TS841", "TS842", "TS843", "TS844", "TS845"):
        assert c in codes.CODES and codes.slug(c).startswith("metal_")


def test_metal_check_backend_is_a_stack_not_eager_mps():
    """'metal' in truestar check must run Truestar's compiler, never eager MPS under its name."""
    from truestar.check import _STACK_KINDS
    from truestar.stacks import STACKS, StackBackend, TruestarRunner
    assert STACKS["metal"][0] in _STACK_KINDS
    b = StackBackend(name="metal", device="mps", description="", kind="truestar", option="metal")
    assert isinstance(b.make_runner(), TruestarRunner)


@without_metal
def test_no_metal_no_fallback():
    from truestar.backends import BackendUnavailable, resolve_backends
    from truestar.compiler import CompiledExecutor
    with pytest.raises(mb.MetalUnavailable) as e:
        K.compile(k_softmax(), "metal")
    assert "[TS840]" in str(e.value) and "never falls back" in str(e.value)
    with pytest.raises(mb.MetalUnavailable):
        CompiledExecutor("metal")
    with pytest.raises(BackendUnavailable) as e:
        resolve_backends(["metal"], allow_stacks=True)
    assert "metal" in str(e.value)


# ----------------------------------------------------------------------------- on a Mac

def _mps(inputs, k):
    dts = {b.name: getattr(torch, b.dtype) for b in k.inputs}
    return {n: v.to(dts[n]).to("mps") for n, v in inputs.items()}


def _reference(k, inputs, dtype):
    """float64 reference on the inputs as the kernel sees them (rounded to its dtype)."""
    import numpy as np
    np_in = {n: v.to(getattr(torch, dtype)).double().numpy() for n, v in inputs.items()}
    return reference.run_reference(k, np_in)


def _run_twice(ck, ins):
    a = ck(**ins)
    b = ck(**ins)
    a = a if isinstance(a, dict) else {"_": a}
    b = b if isinstance(b, dict) else {"_": b}
    for n in a:
        assert a[n].device.type == "mps"
        assert torch.equal(a[n].cpu().view(-1).view(torch.int16 if a[n].element_size() == 2 else torch.int32),
                           b[n].cpu().view(-1).view(torch.int16 if b[n].element_size() == 2 else torch.int32)), \
            f"{n} not bitwise reproducible"
    return a


@needs_metal
def test_big_metal_kernel_is_checked_by_the_threaded_float64_interpreter(monkeypatch):
    """MPS has no float64, so a Metal kernel's first call check runs on the host. A big one takes the
    torch float64 interpreter there (BLAS, threads), as a CPU kernel or a CUDA check that left the GPU
    does, not the NumPy one row at a time (a 4096 square float16 linear took over 20 minutes in it on
    the M1)."""
    k = k_matmul(M=256, N=256, Kd=256, epilogue=False)
    ck = K.compile(k, "metal")

    def numpy_ref(*a, **kw):
        raise AssertionError("the NumPy reference checked a big Metal kernel")
    monkeypatch.setattr(reference, "run_reference", numpy_ref)
    ins = {"a": rnd(256, 256), "b": rnd(256, 256)}
    y = ck(**_mps(ins, k))
    want = torch.tanh(ins["a"].float().double()) @ ins["b"].float().double()     # k_matmul: tanh prologue
    assert (y.cpu().double() - want).abs().max().item() < 1e-4 * want.abs().max().item()


@needs_metal
@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("simd", ["1", "0"])
def test_kernel_runs_and_matches_float64(name, simd, monkeypatch):
    monkeypatch.setenv("TRUESTAR_METAL_SIMDGROUP", simd)
    build, shape, make = CASES[name]
    k = build()
    ck = K.compile(k, "metal")
    assert ck.backend == "metal" and ck.plan_kind in ("tile", "contraction", "loops")
    inputs = make()
    outs = _run_twice(ck, _mps(inputs, k))      # the first call is checked against float64 inside
    assert ck.launch_configs()[0][1]["shape"] == shape


@needs_metal
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("name", ["softmax", "layernorm", "matmul"])
def test_half_precision_kernels(name, dtype):
    build = {"softmax": k_softmax, "layernorm": k_layernorm, "matmul": k_matmul}[name]
    k = build(dtype=dtype)
    ck = K.compile(k, "metal")
    _run_twice(ck, _mps(CASES[name][2](), k))


@needs_metal
@pytest.mark.parametrize("op", ["neg", "exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "abs", "erf",
                                "cos", "sin", "not"])
def test_unary_ops_with_special_values(op):
    k = k_unary(op)
    ck = K.compile(k, "metal")
    x = torch.cat([torch.linspace(-7, 7, 401, dtype=torch.float64),
                   torch.tensor([0.0, -0.0, 1e-7, -1e-7, 30.0, -30.0, 80.0, float("inf"), float("-inf"),
                                 float("nan")], dtype=torch.float64)]).reshape(1, -1)
    y = ck(x=x.float().to("mps"))          # checked inside: NaN and inf at the same places
    ref = _reference(k, {"x": x}, "float32")["y"]
    import numpy as np
    got = y.cpu().double().numpy()
    assert np.array_equal(np.isnan(got), np.isnan(ref))


@needs_metal
def test_attention_kernel_runs():
    gr, outs, (B, H, S, D) = attention_graph()
    fn = gr.compile(outs, "metal")
    q, k, v = (rnd(B, H, S, D).float().to("mps") for _ in range(3))
    o = fn(q=q, k=k, v=v)["o"]
    assert o.device.type == "mps" and torch.isfinite(o.cpu()).all()


@needs_metal
@pytest.mark.parametrize("S,D,causal", [(24, 16, True), (100, 32, True), (200, 80, False), (1, 64, False),
                                        (129, 128, True)])
@pytest.mark.parametrize("group", ["auto", "simd16", "rows", "loops", "32", "256"])
def test_attention_shape_matches_float64(S, D, causal, group, monkeypatch):
    """Chunks of keys (S above and below the chunk size, a partial last chunk and query tile), head
    dims above the group size (several accumulators per thread), causal and full; bitwise equal run
    to run."""
    monkeypatch.delenv("TRUESTAR_METAL_ATTENTION", raising=False)
    monkeypatch.setattr("truestar.kernel.metal_backend.ATT_GROUP_PICK", None)
    if group == "simd16":
        monkeypatch.setenv("TRUESTAR_METAL_ATTENTION", "simd")
        monkeypatch.setattr("truestar.kernel.metal_backend.ATT_TILE_PICK", 16)
    elif group in ("loops", "auto", "rows"):
        monkeypatch.setenv("TRUESTAR_METAL_ATTENTION", group)
    else:
        monkeypatch.setattr("truestar.kernel.metal_backend.ATT_GROUP_PICK", int(group))
    gr, outs, (B, H, _, _) = attention_graph(S=S, D=D, causal=causal)
    fn = gr.compile(outs, "metal")
    q, k, v = (rnd(B, H, S, D) for _ in range(3))
    o1 = fn(q=q.float().to("mps"), k=k.float().to("mps"), v=v.float().to("mps"))["o"].cpu()
    o2 = fn(q=q.float().to("mps"), k=k.float().to("mps"), v=v.float().to("mps"))["o"].cpu()
    ref = attention_ref(q, k, v, causal)
    err = float((o1.double() - ref).abs().max() / ref.abs().max())
    assert err < 2e-6, err
    assert torch.equal(o1, o2)
    shapes = {ck.plan_kind for _, ck in fn.kernels}
    assert shapes == {"loops" if group == "loops" else "attention"}, shapes
    metal_shape = {ck.art.plan.shape for _, ck in fn.kernels}
    simd = "attention_simd" if mb.simdgroup_enabled() and D % 8 == 0 else "attention"   # S is symbolic
    want = {"auto": simd, "simd16": simd, "loops": "loops"}.get(group, "attention")
    assert metal_shape == {want}, metal_shape


@needs_metal
@pytest.mark.parametrize("mode", ["auto", "rows"])
def test_attention_rows_have_the_same_bits_in_any_batch(mode, monkeypatch):
    """A query row's output bits do not depend on the other rows or batch entries computed with it."""
    monkeypatch.setenv("TRUESTAR_METAL_ATTENTION", mode)
    gr = K.Graph()
    q, k, v = (gr.input(n, (K.sym("B"), 2, K.sym("S"), 32), "float32") for n in "qkv")
    s = gr.pointwise(lambda s, b, h, i, j: K.where(j <= i, s, K.NEG_INF), (q @ k.T) * 32 ** -0.5, with_index=True)
    fn = gr.compile({"o": gr.softmax(s) @ v}, "metal")
    q, k, v = (rnd(3, 2, 75, 32).float() for _ in range(3))
    full = fn(q=q.to("mps"), k=k.to("mps"), v=v.to("mps"))["o"].cpu()
    one = fn(q=q[1:2].to("mps"), k=k[1:2].to("mps"), v=v[1:2].to("mps"))["o"].cpu()
    assert torch.equal(full[1:2], one)



@needs_metal
def test_broken_codegen_is_caught_on_first_call():
    k = k_unary("exp")
    ck = K.compile(k, "metal", _break={"exp": lambda x: f"(precise::exp({x}) * 1.01f)"})
    with pytest.raises(K.KernelMismatchError) as e:
        ck(x=rnd(4, 50).float().to("mps"))
    assert "metal" in str(e.value)


@needs_metal
def test_simdgroup_probe_reports():
    ok, why = mb.simdgroup_probe()
    print(f"simdgroup matrices usable: {ok} {why}")
    assert ok or why


@needs_metal
def test_sentinels_refused_on_metal():
    with pytest.raises(mb.MetalUnsupported) as e:
        K.compile(k_softmax(), "metal", checks="nan")
    assert e.value.code == "TS842"


# ----------------------------------------------------------------------------- compiled executor

def _import(model, example):
    from truestar import ir
    B = torch.export.Dim("B", min=1, max=64)
    return ir.import_module(model.eval(), (example,), dynamic_shapes=({0: B},))


def _rel(out, ref):
    out, ref = out.detach().cpu().double(), ref.detach().cpu().double()
    return (out - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)


TOL = {"float32": 2e-4, "float16": 3e-2}


@needs_metal
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_mlp_end_to_end(dtype):
    from truestar.compiler import compile_program
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 24), nn.ReLU(), nn.Linear(24, 8),
                          nn.Softmax(-1)).eval()
    prog = _import(model, torch.randn(2, 16))
    cp = compile_program(prog, "metal", dtype)
    for batch in (5, 1, 9):
        x = torch.randn(batch, 16)
        y = cp([x])[0]
        assert y.device.type == "mps" and y.dtype == getattr(torch, dtype)
        ref = model.double()(x.double())
        model.float()
        eager = model.to("mps").to(getattr(torch, dtype))(x.to(getattr(torch, dtype)).to("mps"))
        model.float().cpu()
        e_metal, e_mps = _rel(y, ref), _rel(eager, ref)
        print(f"mlp {dtype} batch {batch}: metal {e_metal:.2e}, mps eager {e_mps:.2e}")
        assert e_metal < TOL[dtype]
    rep = cp.report
    assert rep.fallbacks == [] and rep.library == []
    assert [k["shape"] for k in rep.kernels][:3] == ["contraction"] * 3


@needs_metal
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("variant", ["relu_post", "gelu_pre"])
def test_transformer_layer_end_to_end(dtype, variant):
    from truestar.compiler import compile_program
    torch.manual_seed(1)
    layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True,
                                       activation="relu" if variant == "relu_post" else "gelu",
                                       norm_first=variant == "gelu_pre").eval()
    prog = _import(layer, torch.randn(2, 5, 32))
    cp = compile_program(prog, "metal", dtype)
    for batch in (3, 1):
        x = torch.randn(batch, 5, 32)
        y = cp([x])[0]
        ref = layer.double()(x.double())
        layer.float()
        with torch.no_grad():
            eager = layer.to("mps").to(getattr(torch, dtype))(x.to(getattr(torch, dtype)).to("mps"))
        layer.float().cpu()
        e_metal, e_mps = _rel(y, ref), _rel(eager, ref)
        print(f"transformer {variant} {dtype} batch {batch}: metal {e_metal:.2e}, mps eager {e_mps:.2e}")
        assert e_metal < TOL[dtype]
    rep = cp.report
    assert rep.fallbacks == [] and rep.library == []
    for op in ("linear", "attention", "layer_norm"):
        assert op in rep.kernel_ops()


def test_output_strides_follow_the_stored_dim_order():
    from truestar.kernel.compiler import _OShape
    assert mb._contiguous((3, 4, 5, 8)) == [160, 40, 8, 1]
    # stored [5, B, 4, 8] (the order the encoder layer's out projection views without a copy)
    assert mb._contiguous(_OShape((3, 4, 5, 8), (2, 0, 1, 3))) == [32, 8, 96, 1]


@needs_metal
def test_attention_output_in_another_dim_order_end_to_end():
    # the attention output is stored [S, B, H, D] for the permute and reshape of the out projection
    # (layout_chain.choose_source_orders); the Metal kernel wrote it through row major [B, H, S, D]
    # strides, 464 of 480 entries wrong in the torch encoder layer (B=3, 4 heads, 5 keys, D=8)
    from truestar import ir
    from truestar.compiler import compile_program
    import torch.nn.functional as F

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(32, 8)

        def forward(self, q, k, v):
            return self.l(F.scaled_dot_product_attention(q, k, v).permute(2, 0, 1, 3).reshape(-1, 32))

    torch.manual_seed(0)
    m = M().eval()
    B = torch.export.Dim("B", min=1, max=64)
    prog = ir.import_module(m, tuple(torch.randn(2, 4, 5, 8) for _ in range(3)), dynamic_shapes=({0: B},) * 3)
    cp = compile_program(prog, "metal", "float32")
    for batch in (3, 1):
        q, k, v = (torch.randn(batch, 4, 5, 8) for _ in range(3))
        y = cp([q, k, v])[0]
        ref = m.double()(q.double(), k.double(), v.double())
        m.float()
        assert _rel(y, ref) < TOL["float32"]
    assert "attention" in cp.report.kernel_ops()


@needs_metal
def test_check_backend_metal():
    from truestar.check import check
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 4)).eval()
    rep = check(model, torch.randn(8, 16), backends=["cpu", "metal"])
    res = {r.backend.name: r for r in rep.results}
    assert res["metal"].status == "ok", res["metal"].as_dict() if hasattr(res["metal"], "as_dict") else res["metal"]
    assert res["metal"].stack is not None and res["metal"].stack["kind"] == "truestar"


def _cli(*args):
    import json
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src"))
    p = subprocess.run([sys.executable, "-m", "truestar", "check", *args, "--format", "agent", "--no-repro"],
                       capture_output=True, text=True, env=env, timeout=600)
    return p.returncode, json.loads(p.stdout)


@needs_metal
def test_cli_check_metal_clean_model(tmp_path):
    f = tmp_path / "mlp.py"
    f.write_text("import torch\nfrom torch import nn\n"
                 "def get_model():\n    torch.manual_seed(0)\n"
                 "    return nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8), nn.Softmax(-1)).eval()\n"
                 "def get_inputs():\n    return torch.randn(4, 16)\n")
    code, doc = _cli(str(f), "--backends", "cpu,metal")
    b = {x["name"]: x for x in doc["backends"]}
    print("cli metal clean:", code, b["metal"]["status"], b["metal"].get("codes"))
    assert code == 0 and b["metal"]["status"] == "ok"


@needs_metal
def test_cli_check_metal_reports_the_float32_cancellation_as_divergent():
    """examples/check_model.py loses its digits in any float32 run. The compiled executor accepts
    the output within the bound derived from the program (TS784, as the CPU executor does,
    tests/test_derived_accept_named.py); `truestar check` compares it with float64 and reports metal
    as divergent (TS010) and blames norm, never ok. Until the derived bound ran on host copies its
    crash on MPS (TS1655) left the fixed bar, which refused the run (TS002): a false alarm."""
    ex = os.path.join(os.path.dirname(__file__), "..", "examples", "check_model.py")
    code, doc = _cli(ex, "--backends", "cpu,metal")
    b = {x["name"]: x for x in doc["backends"]}
    m = b["metal"]
    msgs = [i["message"] for i in doc["issues"] if i.get("backend") == "metal"]
    print("cli metal example:", code, m["status"], m.get("codes"), [x[:300] for x in msgs])
    assert code == 1 and m["status"] == "divergent" and "TS010" in m["codes"] and "TS002" not in m["codes"]
    assert b["cpu"]["blamed_module"]["name"] == "norm" and m["blamed_module"]["name"] == "norm"
    assert not any("TS1655" in x for x in msgs)


def test_no_combined_float64_copy_off_a_device():
    """MPS to("cpu", torch.float64) in one call returns zeros on torch 2.14.1 and raises on 2.15
    (docs/METAL.md); x.double().cpu() raises on MPS. Every copy off a device goes to the CPU first
    (kernel.verify.to_host_f64 is the one place that handles it)."""
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "truestar"
    bad = re.compile(r"""\.to\(\s*["']cpu["']\s*,\s*(dtype=)?torch\.(float64|double)\)|\.double\(\)\.cpu\(\)|"""
                     r"""\.to\(torch\.float64\)\.cpu\(\)""")
    hits = []
    for p in root.rglob("*.py"):
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if bad.search(code) and not (p.name == "verify.py" and p.parent.name == "kernel"):
                hits.append(f"{p.relative_to(root)}:{n}: {line.strip()}")
    assert not hits, "\n".join(hits)


@needs_metal
def test_random_draws_on_mps_have_the_host_bits():
    """MPS has no float64: rng.generate_torch and generate_batch on MPS drew in float64 on the
    device and raised TypeError, so every Metal program with rand, randn, normal or dropout failed
    at its first call. The draw now runs on the host and is copied: the CPU bits, on MPS."""
    from truestar import rng
    for dist, dt, kw in (("uniform", torch.float32, {}), ("normal", torch.float32, {}),
                         ("uniform", torch.float16, {}), ("bernoulli", torch.bool, {"p": 0.3}),
                         ("randint", torch.int64, {"low": -5, "high": 9})):
        cpu = rng.generate(dist, (3, 37), dt, 11, "s", [2], device="cpu", backend="torch", **kw)
        mps = rng.generate(dist, (3, 37), dt, 11, "s", [2], device="mps", backend="torch", **kw)
        assert mps.device.type == "mps" and mps.dtype == dt and torch.equal(mps.cpu(), cpu), dist
        cb = rng.generate_batch(dist, (4, 5), dt, 11, "s", [2], device="cpu", **kw)
        mb_ = rng.generate_batch(dist, (4, 5), dt, 11, "s", [2], device="mps", **kw)
        assert mb_.device.type == "mps" and torch.equal(mb_.cpu(), cb), dist
        keys = torch.tensor([3, -7, 1 << 40, 0], dtype=torch.int64)
        kb = rng.generate_batch(dist, (4, 5), dt, keys, "s", device="cpu", **kw)
        assert torch.equal(rng.generate_batch(dist, (4, 5), dt, keys.to("mps"), "s", device="mps", **kw).cpu(), kb)


@needs_metal
def test_compiled_random_and_dropout_run_on_metal():
    """A compiled program with randn, rand (a float64 draw too) and dropout on Metal returns the
    CPU executor's draws."""
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor

    def f(x):
        return (ops.randn([64], "f32", key=5, name="z") * 0.5 + x, ops.rand([16], "f32", key=3, name="u"),
                ops.rand([16], "f64", key=4, name="w"),     # a float64 draw rounded to the working float32
                ops.dropout(x, 0.5, key=9, name="d"))
    f.__annotations__ = {"x": Tensor[(64, "f32")]}
    x = torch.linspace(-1, 1, 64)
    cpu = truestar.native(executor=CompiledExecutor("cpu", "float32"))(f)(x)
    met = truestar.native(executor=CompiledExecutor("metal", "float32"))(f)(x)
    for c, m in zip(cpu, met):
        assert m.device.type == "mps" and torch.equal(m.cpu(), c)


@needs_metal
def test_quant_linear_on_metal_is_the_host_reference_rounded_once():
    """quant.native.run on an MPS tensor converted it to float64 on the device (TypeError). The
    float64 reference now runs on host copies and is rounded once: the CPU bits, on MPS."""
    from truestar.quant import formats as F
    from truestar.quant import native as QN
    w = rnd(24, 64).float()
    qw = F.quantize_weight(w, "int8")
    x, b = rnd(5, 64).float(), rnd(24).float()
    want = QN.run(x, qw, b)
    got = QN.run(x.to("mps"), qw.to("mps"), b.to("mps"))
    assert got.device.type == "mps" and got.dtype == torch.float32 and torch.equal(got.cpu(), want)
    assert torch.equal(want, QN.reference(x, qw, b).float())


@needs_metal
def test_derived_bound_runs_on_host_copies_for_metal():
    """An output over the fixed end to end bar is judged by the bound derived from the program. On
    Metal that derivation ran on the MPS tensors, crashed converting them to float64 (TS1655) and
    the fixed bar refused a correct cancellation: a false alarm. It now runs on host copies and
    accepts the output within its derived bound (TS784), as on the CPU executor."""
    import warnings
    import truestar
    from truestar import Tensor
    from truestar.compiler import CompiledExecutor

    def f(x):
        return (x + 3.0e5) - 3.0e5
    f.__annotations__ = {"x": Tensor[(4, "f32")]}
    x = torch.tensor([0.1234567, 0.7654321, -0.3333333, 0.9876543])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = truestar.native(executor=CompiledExecutor("metal", "float32"))(f)(x)
    msgs = [str(m.message) for m in w]
    assert not any("TS1655" in m for m in msgs), msgs
    assert any("TS784" in m for m in msgs), msgs
    assert torch.equal(got.cpu(), (x + 3.0e5) - 3.0e5)


@needs_metal
def test_close_report_takes_an_mps_output():
    """tolerance._check_one widened an MPS output to float64 in one combined copy, which raises on
    torch 2.15: the output is copied first, then widened on the host."""
    from truestar import tolerance as TL
    x = rnd(8, 8).float()
    out = torch.tanh(x.to("mps")) * 2.0
    rep = TL.close_report(lambda t: torch.tanh(t) * 2.0, x, out)
    assert rep.ok
    rep = TL.close_report(lambda t: torch.tanh(t) * 2.0, x.to("mps"), out)    # inputs on MPS too
    assert rep.ok
    bad = out.clone()
    bad[3, 4] += 0.01
    assert not TL.close_report(lambda t: torch.tanh(t) * 2.0, x.to("mps"), bad).ok


@needs_metal
def test_float_to_integer_and_bool_casts_on_metal_are_the_reference_conversion():
    """A cast step on MPS saturated out of range values (3e9 to int32 gave 2^31 - 1, 128.0 to int8
    gave 127) and flushed a float32 subnormal in x != 0 (bool(2^-149) False), so the first call
    check refused every program with such a cast. The step now widens the float32 values on the
    host and casts them with the reference implementation: the reference interpreter's values."""
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor
    inf, nan = float("inf"), float("nan")
    x = torch.tensor([0.0, -0.0, 2.7, -2.7, -0.5, 127.9, 128.0, 255.5, -129.0, 3e9, -3e9, 1e20, inf, -inf, nan,
                      0.1, 3.0e38])
    x = torch.cat([x, torch.tensor([1, 0x7fffff, -2147483647], dtype=torch.int32).view(torch.float32)])

    def f(x):
        return (ops.cast(x, "i32"), ops.cast(x, "i64"), ops.cast(x, "bool"), ops.cast(x, torch.int8),
                ops.cast(x, torch.uint8), ops.cast(x, "i16"))
    f.__annotations__ = {"x": Tensor[(x.numel(), "f32")]}
    ref = truestar.native(f)(x)
    got = truestar.native(executor=CompiledExecutor("metal", "float32"))(f)(x)
    for g_, r in zip(got, ref):
        assert g_.device.type == "mps" and g_.dtype == r.dtype and torch.equal(g_.cpu(), r), r.dtype
    assert got[2].cpu()[-3:].tolist() == [True, True, True]          # subnormals are not 0


@needs_metal
@pytest.mark.parametrize("op", ["log", "sqrt", "rsqrt"])
def test_log_sqrt_rsqrt_of_float32_subnormals(op):
    """The M1 GPU reads a float32 subnormal as 0 in compares and arithmetic, so log(2^-149) gave -inf
    (float64 -103.28), sqrt of a subnormal 0 and rsqrt inf (the first call check refused the log
    kernel). Classified on the bits, each result is within 2 float32 ulps of float64 (normal
    results) and a negative subnormal gives NaN; other values take the earlier expressions."""
    import numpy as np
    k = k_unary(op)
    ck = K.compile(k, "metal")
    mags = torch.tensor([1, 2, 3, 0x1234, 0x400000, 0x7ffffe, 0x7fffff], dtype=torch.int32)
    sub = torch.cat([mags, mags | torch.tensor(-2 ** 31, dtype=torch.int32)]).view(torch.float32)
    x = torch.cat([sub, torch.tensor([0.0, -0.0, 1.17549435e-38, 2.5, -2.5, float("inf"), float("nan")])])
    y = ck(x=x.reshape(1, -1).to("mps")).cpu().reshape(-1)
    f = {"log": np.log, "sqrt": np.sqrt, "rsqrt": lambda v: 1.0 / np.sqrt(v)}[op]
    with np.errstate(all="ignore"):
        want = torch.from_numpy(f(x.double().numpy()))
    w32 = want.float()
    assert torch.equal(torch.isnan(y), torch.isnan(w32)), (y, w32)
    assert bool(torch.isnan(y[7:14]).all())                          # negative subnormals
    fin = torch.isfinite(w32)
    assert torch.equal(y[~fin & ~torch.isnan(w32)], w32[~fin & ~torch.isnan(w32)])
    ulp = (torch.nextafter(w32[fin].abs(), torch.tensor(math.inf)) - w32[fin].abs()).double()
    err = ((y[fin].double() - want[fin]).abs() / ulp)
    assert err.max().item() <= 2.0, err


@needs_metal
def test_compares_max_and_min_see_float32_subnormals():
    """The M1 GPU reads a float32 subnormal as 0 in a float compare, so x != 0 was False for
    2^-149 (any() of a row of subnormals False), relu(2^-149) gave 0 and max(0, 2^-149) gave 0.
    Compares, max and min now order the bits: every output equals the float64 reference rounded to
    float32, bit for bit, on subnormals, zeros of both signs, normals, infinities and NaN."""
    import numpy as np
    M, N = K.sym("M"), K.sym("N")
    x, w = K.buffer("x", (M, N), "float32"), K.buffer("w", (M, N), "float32")
    i, j = K.axis("i", M), K.axis("j", N)
    a, b = x[i, j], w[i, j]
    outs = [K.output(f"c_{op}", (i, j), K.where(kir.Binary(op, a, b), 1.0, 0.0), "float32")
            for op in ("lt", "le", "gt", "ge", "eq", "ne")]
    outs += [K.output("mx", (i, j), K.maximum(a, b), "float32"), K.output("mn", (i, j), K.minimum(a, b), "float32"),
             K.output("relu", (i, j), kir.relu(a), "float32")]
    ck = K.compile(K.kernel("cmp_sub", outs), "metal")
    bits = [1, 2, 0x7fffff, 0x80000001, 0x807fffff, 0, 0x80000000, 0x00800000, 0x3f800000, 0xbf800000,
            0x7f800000, 0xff800000, 0x7fc00000]
    vals = torch.tensor([v - (1 << 32) if v >= 1 << 31 else v for v in bits], dtype=torch.int32).view(torch.float32)
    xs, ws = torch.meshgrid(vals, vals, indexing="ij")
    xs, ws = xs.reshape(1, -1).contiguous(), ws.reshape(1, -1).contiguous()
    got = ck(x=xs.to("mps"), w=ws.to("mps"))
    got = [got[o.name].cpu().reshape(-1) for o in outs]
    X, W = xs.reshape(-1).double().numpy(), ws.reshape(-1).double().numpy()
    with np.errstate(invalid="ignore"):
        cmp = [np.less, np.less_equal, np.greater, np.greater_equal, np.equal, np.not_equal]
        want = [torch.from_numpy(f(X, W).astype(np.float32)) for f in cmp]
    for k, (g_, w_) in enumerate(zip(got[:6], want)):
        assert torch.equal(g_, w_), k
    xr, wr = xs.reshape(-1), ws.reshape(-1)
    for g_, big in ((got[6], True), (got[7], False)):
        for e, (p, q) in enumerate(zip(xr.tolist(), wr.tolist())):
            if math.isnan(p) or math.isnan(q):
                assert math.isnan(g_[e].item())
                continue
            if p == q == 0.0:      # -0 < +0
                sp, sq = math.copysign(1, p), math.copysign(1, q)
                want_bits = (p if (sp > sq) == big else q) if sp != sq else p
            else:
                want_bits = max(p, q) if big else min(p, q)
            assert torch.tensor(want_bits, dtype=torch.float32).view(torch.int32) == g_[e].view(torch.int32), (p, q)
    relu = got[8]
    want_relu = torch.where(xr > 0, xr, torch.zeros(()))
    want_relu = torch.where(torch.isnan(xr), xr, want_relu)
    assert torch.equal(torch.isnan(relu), torch.isnan(want_relu))
    fin = ~torch.isnan(xr)
    assert torch.equal(relu[fin].view(torch.int32), want_relu[fin].view(torch.int32))


@needs_metal
def test_sort_and_topk_on_metal_order_subnormals_as_the_reference():
    """torch.sort on MPS ties +-2^-149 with +-0 (the GPU reads subnormals as 0 in a float compare),
    so a stable sort put a subnormal among the zeros (a corpus row of order [5, 1, 2, 3, 0, 4] gave [5, 0, 1, 2,
    3, 4]) and the first call check refused the program. The sort step on MPS sorts an integer key
    of the bits: the reference interpreter's values and indices, NaN payloads kept."""
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor

    def f(x):
        va, ia = ops.sort(x, dim=-1)
        vd, idd = ops.sort(x, dim=-1, descending=True)
        tl, til = ops.topk(x, 3, dim=-1)
        ts, tis = ops.topk(x, 3, dim=-1, largest=False)
        return va, ia, vd, idd, tl, til, ts, tis
    sub = torch.tensor([1, -2147483647, 0x7fffff, 0x7fc00123, 0xffc00456 - (1 << 32)], dtype=torch.int32).view(torch.float32)
    rows = torch.tensor([[2.0 ** -149, -0.0, 0.0, -2.0 ** -149, 1.0, -1.0],
                         [0.0, 2.0 ** -149, -0.0, 0.0, -2.0 ** -149, 0.0],
                         [float("nan"), 3.0, float("inf"), -float("inf"), 0.0, 2.0 ** -149]])
    x = torch.cat([rows, torch.cat([sub, torch.tensor([0.0])]).reshape(1, -1)])
    f.__annotations__ = {"x": Tensor[(4, 6, "f32")]}
    ref = truestar.native(f)(x)
    got = truestar.native(executor=CompiledExecutor("metal", "float32"))(f)(x)
    for k, (g_, r) in enumerate(zip(got, ref)):
        g_ = g_.cpu()
        if r.is_floating_point():
            assert torch.equal(g_.view(torch.int32), r.float().view(torch.int32)), k
        else:
            assert torch.equal(g_, r), k
