"""Lumen float32 contractions on a GPU: device bits equal the CPU spec emulator of the declared
order and epilogue for every default schedule (so every schedule gives the same bits), repeated
runs are bitwise identical, results pass Truestar's float64 tolerance check under the strict and
the TF32 policy, TF32 runs only when named, and the contraction library route reaches Lumen only
under TRUESTAR_LUMEN=1. Skipped without CUDA."""
import numpy as np
import pytest
import torch

from truestar.lumen import driver, gemm_f32 as g32
from truestar.lumen.errors import LumenError, Unsupported

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not driver.available(),
                                reason="needs CUDA and the CUDA driver library")

CONFIGS = {"fma": g32.SCONFIGS, "tf32": g32.TCONFIGS}
PREC = {"fma": "strict", "tf32": "tf32"}
SHAPES = [(256, 256, 256), (77, 136, 200), (1, 64, 64), (130, 520, 996), (64, 8, 24), (5, 12, 4)]


def _bits(t):
    return t.contiguous().cpu().view(torch.int32).numpy()


def _operands(M, N, K, seed=0, epi=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(M, K, device="cuda", generator=g)
    b = torch.randn(K, N, device="cuda", generator=g)
    bias = torch.randn(N, device="cuda", generator=g) if epi else None
    res = torch.randn(M, N, device="cuda", generator=g) if epi else None
    return a, b, bias, res


def _want(a, b, kind, bias=None, res=None, relu=False):
    n = lambda t: None if t is None else t.cpu().numpy()   # noqa: E731
    w = g32.spec(n(a), n(b), kind, driver.arch(0), "kn", n(bias), n(res), relu)
    return torch.from_numpy(w).view(torch.int32).numpy()


def _run(a, b, bl, kind, cfg, bias=None, res=None, relu=False):
    bb = b if bl == "kn" else b.t().contiguous()
    out = torch.full((a.shape[0], b.shape[1]), float("nan"), device="cuda")   # never a stale pass
    c = g32.matmul(a, bb, b_layout=bl, precision=PREC[kind], bias=bias, residual=res, relu=relu,
                   config=cfg, out=out)
    torch.cuda.synchronize()
    return c


@pytest.mark.parametrize("kind", ["fma", "tf32"])
@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_device_equals_spec_for_every_schedule(kind, bl):
    for M, N, K in SHAPES:
        a, b, _, _ = _operands(M, N, K, seed=M + N + K)
        want = _want(a, b, kind)
        for name, cfg in CONFIGS[kind].items():
            assert np.array_equal(_bits(_run(a, b, bl, kind, cfg)), want), (name, M, N, K)


@pytest.mark.parametrize("kind", ["fma", "tf32"])
@pytest.mark.parametrize("epi", [(True, False, False), (True, False, True), (False, True, False),
                                 (True, True, False), (True, True, True), (False, False, True)])
def test_epilogue_device_equals_spec(kind, epi):
    use_b, use_r, relu = epi
    for (M, N, K), name, bl in (((77, 136, 200), "large", "kn"), ((130, 520, 996), "mid", "nk"),
                                ((3, 64, 68), "decode", "kn")):
        a, b, bias, res = _operands(M, N, K, seed=3 * M + K, epi=True)
        bias, res = (bias if use_b else None), (res if use_r else None)
        want = _want(a, b, kind, bias, res, relu)
        got = _run(a, b, bl, kind, CONFIGS[kind][name], bias, res, relu)
        assert np.array_equal(_bits(got), want), (name, M, N, K)
        if relu:
            assert (got >= 0).all() and (got == 0).any()


@pytest.mark.parametrize("kind", ["fma", "tf32"])
def test_strided_operands_and_outputs(kind):
    """Row strides wider than the row (a view into a larger buffer) for A, B, the residual and
    the output."""
    M, N, K = 70, 72, 100
    g = torch.Generator(device="cuda").manual_seed(5)
    A = torch.randn(M, K + 12, device="cuda", generator=g)[:, :K]
    B = torch.randn(K, N + 8, device="cuda", generator=g)[:, :N]
    R = torch.randn(M, N + 4, device="cuda", generator=g)[:, :N]
    out = torch.full((M, N + 20), float("nan"), device="cuda")
    c = g32.matmul(A, B, precision=PREC[kind], residual=R, out=out[:, :N])
    assert np.array_equal(_bits(c), _want(A, B, kind, res=R))
    assert torch.isnan(out[:, N:]).all()                 # nothing written past the row


def test_repeated_runs_and_every_schedule_are_bitwise_identical():
    a, b, bias, _ = _operands(300, 512, 2048, seed=7, epi=True)
    for kind in ("fma", "tf32"):
        ref = _bits(_run(a, b, "kn", kind, CONFIGS[kind]["large"], bias, None, True))
        for _ in range(3):
            for cfg in CONFIGS[kind].values():
                for bl in ("kn", "nk"):
                    assert np.array_equal(_bits(_run(a, b, bl, kind, cfg, bias, None, True)), ref)


def test_rows_do_not_depend_on_the_batch():
    """The order names K only: a row computed alone has the bits it has inside a large batch."""
    a, b, _, _ = _operands(512, 256, 1024, seed=9)
    for kind in ("fma", "tf32"):
        full = _bits(g32.matmul(a, b, precision=PREC[kind]))
        for rows in (1, 8, 33):
            part = _bits(g32.matmul(a[:rows].contiguous(), b, precision=PREC[kind]))
            assert np.array_equal(part, full[:rows])


def test_float64_agreement_under_the_checker_policy():
    """Truestar's own tolerance check (docs/TOLERANCE.md): the strict kernel under the strict
    float32 policy, the TF32 kernel under the TF32 policy, and the strict kernel is no farther
    from float64 than cuBLAS's strict SGEMM."""
    from truestar import tolerance
    M, N, K = 96, 128, 4096
    a, b, bias, res = _operands(M, N, K, seed=11, epi=True)
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        strict = g32.matmul(a, b)
        tolerance.assert_close(lambda x, y: x @ y, (a, b), strict, tf32=False)
        fused = g32.matmul(a, b, bias=bias, residual=res, relu=True)
        tolerance.assert_close(lambda x, y, v, r: torch.relu(torch.addmm(v, x, y) + r),
                               (a, b, bias, res), fused, tf32=False)
        tf = g32.matmul(a, b, precision="tf32")
        tolerance.assert_close(lambda x, y: x @ y, (a, b), tf, tf32=True)
        with pytest.raises(AssertionError):      # TF32 bits are not a strict float32 result
            tolerance.assert_close(lambda x, y: x @ y, (a, b), tf, tf32=False)
        exact = a.double() @ b.double()
        absum = a.double().abs() @ b.double().abs()
        assert torch.all((strict.double() - exact).abs() <= K * 2.0 ** -24 * absum)
        e_ours = ((strict.double() - exact).norm() / exact.norm()).item()
        e_cub = ((torch.matmul(a, b).double() - exact).norm() / exact.norm()).item()
        assert e_ours <= 8.0 * e_cub       # one sequential chain against cuBLAS's blocked sums
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def test_special_values_and_zero_sizes():
    for kind in ("fma", "tf32"):
        p = PREC[kind]
        a = torch.zeros(5, 32, device="cuda")
        b = torch.zeros(32, 16, device="cuda")
        assert not _bits(g32.matmul(a, b, precision=p)).any()           # +0.0, never -0.0
        a[0, 0], b[0, 0] = float("inf"), 1.0
        a[1, 3], b[3, 2] = float("nan"), 1.0
        c = g32.matmul(a, b, precision=p, relu=True)
        assert torch.isinf(c[0, 0]) and c[0, 0] > 0
        assert torch.isnan(c[1, 2])                                     # relu keeps a NaN
        assert g32.matmul(torch.empty(0, 32, device="cuda"), b, precision=p).shape == (0, 16)
        bias = torch.arange(16.0, device="cuda") - 8
        k0 = g32.matmul(torch.empty(3, 0, device="cuda"), torch.empty(0, 16, device="cuda"),
                        precision=p, bias=bias, relu=True)              # K = 0: relu(bias)
        assert torch.equal(k0, torch.relu(bias).expand(3, 16))


def test_record_refusals_and_tf32_only_by_name():
    from truestar import lumen
    a, b, _, _ = _operands(64, 64, 64)
    before = g32.stats["launches"]
    c = lumen.matmul(a, b)                                    # float32 dispatch: strict
    assert g32.stats["launches"] == before + 1
    assert np.array_equal(_bits(c), _want(a, b, "fma"))
    assert not np.array_equal(_bits(c), _bits(lumen.matmul(a, b, precision="tf32")))
    k = g32.compile_gemm32(g32.pick_config("fma", 64, 64, 64), "fma", "kn")
    r = k.record
    assert r["order"] == str(g32.ORDER_FMA) and r["sem"] == "ieee_fma_chain"
    assert r["validated"] and r["validator"]["chain_nodes"] > 0
    assert r["assembler"] == "ptxas" and r["flags"] == "-O3 --fmad=false" and r["ptxas"]
    kt = g32.compile_gemm32(g32.TCONFIGS["mid"], "tf32", "kn", g32.Epilogue(bias=True))
    assert kt.record["order"] == str(g32.ORDER_TF32) and kt.record["arch"] in kt.record["same_bits_archs"]
    assert kt.record["epilogue"] == "(acc + bias[j])"
    for bad_a, bad_b in ((torch.zeros(4, 6, device="cuda"), torch.zeros(6, 8, device="cuda")),
                         (torch.zeros(4, 8, device="cuda"), torch.zeros(8, 6, device="cuda")),
                         (torch.zeros(4, 16, device="cuda")[:, ::2], torch.zeros(8, 8, device="cuda")),
                         (torch.zeros(4, 8, device="cuda", dtype=torch.float64),
                          torch.zeros(8, 8, device="cuda", dtype=torch.float64))):
        with pytest.raises(Unsupported):
            g32.matmul(bad_a, bad_b)
    with pytest.raises(Unsupported):
        g32.matmul(a, b, bias=torch.zeros(60, device="cuda"))


def _form(bias=None, res=None, relu=False):
    from truestar.kernel import library
    return library.LibForm("a", (), "b", (), (), None, None, bias, res, relu)


def test_the_library_route_is_lumen(monkeypatch):
    """Every library form runs on Lumen's GEMM whatever TRUESTAR_LUMEN says; operands Lumen does
    not take return None (the caller runs the Triton launch), never a torch call."""
    from truestar.kernel import library
    a, b, bias, res = _operands(96, 64, 128, seed=13, epi=True)
    canon = {"bias": bias, "res": res}
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        monkeypatch.delenv("TRUESTAR_LUMEN", raising=False)
        _no_float32_torch_matmul(monkeypatch)
        before = g32.stats["launches"]
        cases = [((None, None, False), {}), (("bias", None, False), {"bias": bias}),
                 (("bias", None, True), {"bias": bias, "relu": True}),
                 ((None, "res", False), {"res": res}), (("bias", "res", False), {"bias": bias, "res": res})]
        for n, (args, kw) in enumerate(cases):
            out = torch.full((96, 64), float("nan"), device="cuda")
            library.run(_form(*args), canon, out, (a, b))
            assert g32.stats["launches"] == before + n + 1
            assert np.array_equal(_bits(out), _want(a, b, "fma", **kw))
        # a weight stored [N, K] reaches the kernel as the nk layout, same bits
        out = torch.empty(96, 64, device="cuda")
        library.run(_form(), canon, out, (a, b.t().contiguous().t()))
        assert np.array_equal(_bits(out), _want(a, b, "fma"))
        # operands the kernels do not take (N not a multiple of 4): None, the output untouched
        launches = g32.stats["launches"]
        o2 = torch.full((96, 62), float("nan"), device="cuda")
        assert library.run(_form(), canon, o2, (a, b[:, :62].contiguous())) is None
        assert g32.stats["launches"] == launches and torch.isnan(o2).all()
        # TF32 only when PyTorch's float32 matmul precision (which callers match to the
        # program's) is TF32
        torch.backends.cuda.matmul.allow_tf32 = True
        if library.torch_precision_is(True):
            out = torch.empty(96, 64, device="cuda")
            library.run(_form(), canon, out, (a, b))
            assert np.array_equal(_bits(out), _want(a, b, "tf32"))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


# ----------------------------------------------------------------------------- the Lumen only slot


def _no_float32_torch_matmul(monkeypatch):
    """Any float32 torch matmul (the cuBLAS route) raises; float64 (the reference) still runs."""
    for name in ("mm", "addmm", "_addmm_activation", "matmul"):
        real = getattr(torch, name)

        def guard(*args, _real=real, _name=name, **kw):
            if any(isinstance(t, torch.Tensor) and t.dtype == torch.float32 for t in args):
                raise AssertionError(f"torch.{_name} on float32: the cuBLAS route ran")
            return _real(*args, **kw)
        monkeypatch.setattr(torch, name, guard)


def test_lumen_only_run_never_calls_torch(monkeypatch):
    """Lumen where it takes the operands, else None with the output untouched; never torch."""
    from truestar.kernel import library
    a, b, bias, res = _operands(96, 64, 128, seed=21, epi=True)
    canon = {"bias": bias, "res": res}
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setenv("TRUESTAR_LUMEN", "1")
    _no_float32_torch_matmul(monkeypatch)
    out = torch.full((96, 64), float("nan"), device="cuda")
    assert library.run(_form("bias"), canon, out, (a, b)) is out
    assert np.array_equal(_bits(out), _want(a, b, "fma", bias=bias))
    o2 = torch.full((96, 62), float("nan"), device="cuda")        # N not a multiple of 4
    assert library.run(_form(), canon, o2, (a, b[:, :62].contiguous())) is None
    assert torch.isnan(o2).all()
    gelu = library.LibForm("a", (), "b", (), (), None, None, "bias", None, False, True)
    o3 = torch.full((96, 64), float("nan"), device="cuda")        # GELU_TANH epilogue (wt/gemm32)
    assert library.run(gelu, canon, o3, (a, b)) is o3
    want = g32.spec(a.cpu().numpy(), b.cpu().numpy(), "fma", driver.arch(0), "kn", bias.cpu().numpy(), gelu=True)
    assert np.array_equal(_bits(o3), want.view(np.int32))


def _gelu_linear():
    from truestar import kernel as K
    from truestar.kernel import ir as kir
    x, w, bias = kir.buffer("x", (K.sym("M"), 64)), kir.buffer("w", (48, 64)), kir.buffer("bias", (48,))
    m, n, k = K.axis("m", K.sym("M")), K.axis("n", 48), K.axis("k", 64)
    h = kir.reduce_sum(k, x[m, k] * w[n, k]) + bias[n]
    e = h * 0.5 * (1.0 + kir.tanh((h + h * h * h * 0.044715) * 0.7978845608028654))
    return kir.kernel("lin_gelu", [kir.output("y", (m, n), e)])


def test_a_gelu_form_under_lumen_keeps_its_gelu(monkeypatch):
    """Before: under TRUESTAR_LUMEN=1 the library call of a GELU form ran Lumen's GEMM without the
    GELU (its epilogue has none), and the first call check refused it."""
    from truestar import kernel as K
    from truestar.kernel import ir as kir, library, triton_backend as tb
    kern = _gelu_linear()
    ck, _, _ = kir.canonicalize(kern)
    assert library.library_form(ck, tb.plan(ck)).gelu
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setenv("TRUESTAR_LUMEN", "1")
    x, w, b = (torch.randn(40, 64, device="cuda"), torch.randn(48, 64, device="cuda"),
               torch.randn(48, device="cuda"))
    y = K.compile(kern, "cuda", _config={"LIB": 1})(x=x, w=w, bias=b)        # verified
    h = x.double() @ w.double().T + b.double()
    ref = 0.5 * h * (1 + torch.tanh(0.7978845608028654 * (h + 0.044715 * h ** 3)))
    assert torch.allclose(y.double(), ref, rtol=1e-5, atol=1e-5)


def test_lumen_alone_reaches_the_library_slot_and_never_cublas(monkeypatch, tmp_path):
    """By default (no switch): a compiled float32 MLP's contractions duel Lumen against Triton (a
    library duel is recorded), no float32 torch matmul runs, every call is verified or replays a
    verified launch, and a chosen library launch is Lumen's."""
    import torch.nn as nn
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.kernel import tune
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))          # duel afresh
    monkeypatch.delenv("TRUESTAR_LUMEN", raising=False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 256)).eval()
    prog = ir.import_module(m, (torch.randn(4, 256),),
                            dynamic_shapes=({0: torch.export.Dim("B", min=1, max=4096)},))
    x = torch.randn(1024, 256)
    with torch.no_grad():
        ref = m.double()(x.double())
    n0 = len(tune.stats.log)
    _no_float32_torch_matmul(monkeypatch)
    cp = compile_program(prog, "cuda", "float32", graphs="off")
    for _ in range(3):
        y = cp([x.cuda()])[0]
        assert torch.allclose(y.double().cpu(), ref, rtol=1e-4, atol=1e-5)
    duels = [r for r in tune.stats.log[n0:] if r.get("plan") == "contraction library"]
    assert duels, "the library slot was not reached by default"
    srcs = {src for _, s in cp.plan.all_steps() if s.kind == "kernel"
            for _, c, src in s.ck.launch_configs() if c and c.get("LIB")}
    assert srcs <= {"library (Lumen only)"}


# ---------------------------------------------------------------------------- v2 body, GELU epilogue

V2 = [g32.SgemmConfig(128, 128, 16, 8, 8, 2, body="v2"), g32.SgemmConfig(64, 64, 32, 4, 8, 3, body="v2"),
      g32.SgemmConfig(128, 64, 16, 8, 4, 2, body="v2"), g32.SgemmConfig(32, 64, 16, 4, 4, 2, body="v2")]


@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_v2_and_every_tuned_schedule_equal_the_spec(bl):
    for M, N, K in SHAPES:
        a, b, _, _ = _operands(M, N, K, seed=M + 2 * N + K)
        want = _want(a, b, "fma")
        for cfg in V2:
            assert np.array_equal(_bits(_run(a, b, bl, "fma", cfg)), want), (str(cfg), M, N, K)
        ran = 0
        for cfg in g32.tune_space(bl, M, N, K):
            try:
                got = _bits(_run(a, b, bl, "fma", cfg))
            except LumenError as e:        # a schedule ptxas spills is refused (TS1605), never run
                assert "TS1605" in str(e), (str(cfg), str(e))
                continue
            ran += 1
            assert np.array_equal(got, want), (str(cfg), M, N, K)
        assert ran >= len(g32.tune_space(bl, M, N, K)) // 2


def test_gelu_epilogue_equals_the_spec_on_a_million_values():
    """acc = x exactly (B picks column 0 of A), so the outputs are GELU_TANH(x + bias) for 2^20
    values of x over the whole float32 range; device bits equal the CPU replay."""
    g = torch.Generator(device="cuda").manual_seed(5)
    n = 1 << 18
    x = torch.cat([torch.randn(n // 2, device="cuda", generator=g) * 4,
                   torch.randn(n // 4, device="cuda", generator=g) * 40,
                   (torch.randint(0, 2 ** 31 - 1, (n // 4,), device="cuda", generator=g)
                    .to(torch.int32) | torch.randint(0, 2, (n // 4,), device="cuda", generator=g)
                    .to(torch.int32) << 31).view(torch.float32)])
    x[:9] = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1e30, -1e30, -20.0, 88.0])
    a = torch.zeros(n, 4, device="cuda")
    a[:, 0] = x
    b = torch.zeros(4, 4, device="cuda")
    b[0, :] = 1.0
    bias = torch.tensor([0.0, -0.0, 0.5, -3.0], device="cuda")
    for cfg in V2[:2] + [g32.SCONFIGS["large"]]:
        for bl in ("kn", "nk"):
            out = torch.full((n, 4), float("nan"), device="cuda")
            c = g32.matmul(a, b if bl == "kn" else b.t().contiguous(), b_layout=bl, bias=bias,
                           gelu=True, config=cfg, out=out)
            torch.cuda.synchronize()
            want = g32.spec(a.cpu().numpy(), b.cpu().numpy(), "fma", driver.arch(0), "kn",
                            bias.cpu().numpy(), gelu=True)
            got = _bits(c)
            same = (got == want.view(np.int32)) | (np.isnan(want) & np.isnan(c.cpu().numpy()))
            assert same.all(), (str(cfg), bl, int((~same).sum()))


def test_gelu_matmul_passes_the_float64_check_and_rows_do_not_depend_on_the_batch():
    from truestar import tolerance
    a, b, bias, _ = _operands(384, 512, 1024, seed=21, epi=True)
    full = g32.matmul(a, b, bias=bias, gelu=True)
    tolerance.assert_close(lambda x, y, v: torch.nn.functional.gelu(torch.addmm(v, x, y), approximate="tanh"),
                           (a, b, bias), full, tf32=False)
    for rows in (1, 7, 129):
        part = g32.matmul(a[:rows].contiguous(), b, bias=bias, gelu=True)
        assert np.array_equal(_bits(part), _bits(full)[:rows])


def test_library_route_computes_the_gelu_form_on_lumen(monkeypatch):
    from truestar.kernel import library
    a, b, bias, _ = _operands(96, 64, 128, seed=17, epi=True)
    monkeypatch.setenv("TRUESTAR_LUMEN", "1")
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        form = library.LibForm("a", (), "b", (), (), None, None, "bias", None, False, True)
        out = torch.full((96, 64), float("nan"), device="cuda")
        before = g32.stats["launches"]
        library.run(form, {"bias": bias}, out, (a, b))
        assert g32.stats["launches"] == before + 1
        want = g32.spec(a.cpu().numpy(), b.cpu().numpy(), "fma", driver.arch(0), "kn",
                        bias.cpu().numpy(), gelu=True)
        assert np.array_equal(_bits(out), want.view(np.int32))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def test_autotune_picks_a_schedule_never_the_bits(monkeypatch):
    """The first call of a shape times AUTO and keeps the fastest; the result equals the spec and
    every fixed schedule; an in place residual (out is res) is not disturbed by the timing; under
    TRUESTAR_TUNE=off the untimed default runs, same bits."""
    a, b, bias, res = _operands(200, 136, 520, seed=31, epi=True)
    want = _want(a, b, "fma")
    g32._tuned.clear()
    n0 = g32.stats.get("autotunes", 0)
    got = g32.matmul(a, b)
    assert g32.stats["autotunes"] == n0 + 1 and ("fma", 200, 136, 520, "kn", "mk", g32.PLAIN) in g32._tuned
    assert np.array_equal(_bits(got), want)
    g32.matmul(a, b)
    assert g32.stats["autotunes"] == n0 + 1                         # kept for the process
    acc = res.clone()
    g32.matmul(a, b, residual=acc, out=acc)                         # acc = a @ b + res, in place
    assert np.array_equal(_bits(acc), _want(a, b, "fma", res=res))
    monkeypatch.setenv("TRUESTAR_TUNE", "off")
    g32._tuned.clear()
    assert np.array_equal(_bits(g32.matmul(a, b)), want)
    assert g32._tuned[("fma", 200, 136, 520, "kn", "mk", g32.PLAIN)] == g32.default_v2(200, 136, driver.sm_count(0))


def _km(K, M, N, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    at = torch.randn(K, M, device="cuda", generator=g)            # [K, M]
    b = torch.randn(K, N, device="cuda", generator=g)
    return at.t(), b                                              # a [M, K] with a unit m stride


def _want_km(a, b, **kw):
    n = lambda t: None if t is None else t.cpu().numpy()          # noqa: E731
    w = g32.spec(a.contiguous().cpu().numpy(), b.cpu().numpy(), "fma", driver.arch(0), "kn",
                 n(kw.get("bias")), n(kw.get("res")), kw.get("relu", False), kw.get("gelu", False), a_layout="km")
    return w.view(np.int32)


def test_a_transposed_a_up_to_one_chunk_has_the_unsplit_bits():
    """A stored [K, M] (dy.T of a weight gradient) is read in place; K <= SPLIT_KM is one chunk,
    so the bits are ORDER_FMA's, the same as a contiguous copy's."""
    a, b = _km(g32.SPLIT_KM, 256, 200, 41)
    assert a.stride(1) != 1
    ours = g32.matmul(a, b)
    assert np.array_equal(_bits(ours), _bits(g32.matmul(a.contiguous(), b)))
    assert np.array_equal(_bits(ours), _want(a.contiguous(), b, "fma"))


@pytest.mark.parametrize("K", [260, 1032, 2048])
def test_the_split_order_of_a_weight_gradient(K):
    """K > SPLIT_KM with A stored [K, M]: fixed chunks of SPLIT_KM, partials added left to right;
    device bits equal the CPU replay for every schedule, rows do not depend on how many other rows
    there are, the fused epilogue (bias, residual in place as a dw accumulation) follows the
    combine, and the result passes the float64 check."""
    from truestar import tolerance
    a, b = _km(K, 256, 200, K)
    want = _want_km(a, b)
    for cfg in g32.AUTO:
        if cfg.TM % 4 == 0:
            got = _bits(g32.matmul(a, b, config=cfg))
            assert np.array_equal(got, want), str(cfg)
    assert np.array_equal(_bits(g32.matmul(a, b)), want)               # autotuned
    part = g32.matmul(a[:64], b)                                        # 64 rows: a [K, 64] view
    assert np.array_equal(_bits(part), want[:64])
    bias = torch.randn(200, device="cuda")
    acc = torch.randn(256, 200, device="cuda")
    r0 = acc.clone()
    g32.matmul(a, b, bias=bias, residual=acc, out=acc)
    assert np.array_equal(_bits(acc), _want_km(a, b, bias=bias, res=r0))
    tolerance.assert_close(lambda x, y: x @ y, (a.contiguous(), b), g32.matmul(a, b), tf32=False)
