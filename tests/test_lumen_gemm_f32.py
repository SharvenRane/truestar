"""Lumen float32 contractions on the CPU: the PTX of every default schedule of the strict SGEMM
and of the TF32 GEMM passes the translation validator for both B layouts and every epilogue; the
validator rejects seeded miscompiles (k order, missing wait or barrier, wrong operand address, an
unrounded or split FMA, a float op outside the chain, wrong accumulator init, missing bounds
predicate, no zero fill, a dropped step, a missing or altered epilogue step, the wrong MMA); the
declared orders name no schedule parameter; the spec emulator agrees with float64 within the
order's bound; the epilogue has the declared special value behaviour; nothing routes here unless
asked."""
import re

import numpy as np
import pytest

from truestar.lumen import gemm, gemm_f32 as g32, gemm_validate
from truestar.lumen.errors import Unsupported, ValidationError

FULL = g32.Epilogue(True, True, True)
EPIS = [g32.PLAIN, g32.Epilogue(bias=True), g32.Epilogue(bias=True, relu=True),
        g32.Epilogue(residual=True), g32.Epilogue(bias=True, residual=True), FULL]
CONFIGS = {"fma": g32.SCONFIGS, "tf32": g32.TCONFIGS}
CASES = [(kind, name) for kind in ("fma", "tf32") for name in sorted(CONFIGS[kind])]


def _ptx(kind="fma", name="large", bl="kn", epi=FULL, arch="sm_120"):
    cfg = CONFIGS[kind][name]
    return cfg, g32.generate(cfg, kind, bl, epi, arch)


@pytest.mark.parametrize("kind,name", CASES)
@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_every_default_schedule_validates(kind, name, bl):
    for epi in (g32.PLAIN, FULL):
        cfg, t = _ptx(kind, name, bl, epi)
        info = gemm_validate.check32(t, cfg, kind, bl, epi)
        assert info["chain_nodes"] > 0


@pytest.mark.parametrize("kind", ["fma", "tf32"])
@pytest.mark.parametrize("epi", EPIS, ids=str)
def test_every_epilogue_validates_on_sm89_and_sm120(kind, epi):
    for arch, bl in (("sm_89", "kn"), ("sm_120", "nk")):
        cfg, t = _ptx(kind, "mid", bl, epi, arch)
        gemm_validate.check32(t, cfg, kind, bl, epi)
        assert f"declared epilogue: {epi}" in t


@pytest.mark.parametrize("kind,name", [("fma", "large"), ("fma", "decode"), ("tf32", "large"),
                                       ("tf32", "decode")])
def test_other_ctas_ragged_grids_and_k_edges(kind, name):
    cfg, t = _ptx(kind, name, "kn", FULL)
    M, N, K = 2 * cfg.BM + 5, 3 * cfg.BN - 12, cfg.BK + 4
    grid = -(-M // cfg.BM) * -(-N // cfg.BN)
    for cta in (1, grid - 1):
        gemm_validate.check32(t, cfg, kind, "kn", FULL, sizes=(M, N, K), ctaid=cta)
    # K = 0: every output is the epilogue of the +0.0 accumulator; whole tiles: no tail; K = 4:
    # one chunk (a TF32 step padded with 4 zeros)
    for K in (0, 3 * cfg.BK, 4):
        gemm_validate.check32(t, cfg, kind, "kn", FULL, sizes=(cfg.BM, cfg.BN, K))


# ---------------------------------------------------------------------------- seeded miscompiles

def _swap_imm(t, needle):
    """Exchange the offsets of the first two loads of `needle` kind that share a base register."""
    lines = t.splitlines()
    idx = [i for i, l in enumerate(lines) if needle in l and re.search(r"\[%r\d+\+\d+\]", l)]
    a = idx[0]
    ra = re.search(r"\[(%r\d+)\+(\d+)\]", lines[a]).groups()
    b = next(i for i in idx[1:] if re.search(r"\[(%r\d+)\+(\d+)\]", lines[i]).group(1) == ra[0]
             and re.search(r"\[(%r\d+)\+(\d+)\]", lines[i]).group(2) != ra[1])
    rb = re.search(r"\[(%r\d+)\+(\d+)\]", lines[b]).groups()
    lines[a] = lines[a].replace(f"+{ra[1]}]", f"+{rb[1]}]")
    lines[b] = lines[b].replace(f"+{rb[1]}]", f"+{ra[1]}]")
    return "\n".join(lines)


def _mut_wait(t):
    return re.sub(r"cp\.async\.wait_group (\d+);\n(\s+bar\.sync)",
                  lambda m: f"cp.async.wait_group {int(m.group(1)) + 1};\n{m.group(2)}", t, count=1)


def _mut_zerofill(t):
    t = re.sub(r"selp\.u32 (%r\d+), 16, 0, %p\d+;", r"mov.u32 \1, 16;", t)
    return re.sub(r"selp\.b64 (%rd\d+), (%rd\d+), %rd\d+, %p\d+;", r"mov.b64 \1, \2;", t)


def _drop(t, start):
    lines = t.splitlines()
    i = next(i for i, l in enumerate(lines) if l.strip().startswith(start))
    del lines[i]
    return "\n".join(lines)


COMMON = {
    "wait": _mut_wait,
    "barrier": lambda t: t.replace("    bar.sync 0;\n", "", 1),
    "fp": lambda t: t.replace("    ret;", "    add.f32 %f1, %f1, %f2;\n    ret;"),
    "init": lambda t: t.replace("0f00000000;", "0f3F800000;", 1),
    "bounds": lambda t: re.sub(r"@%p\d+ (st\.global)", r"\1", t),
    "zerofill": _mut_zerofill,
    "no_bias": lambda t: re.sub(r"add\.rn\.f32 (%f\d+), (%f\d+), %f\d+;", r"mov.f32 \1, \2;", t,
                                count=1),
    "relu_swapped": lambda t: re.sub(r"selp\.f32 (%f\d+), 0f00000000, (%f\d+),",
                                     r"selp.f32 \1, \2, 0f00000000,", t, count=1),
    "relu_other_value": lambda t: re.sub(r"setp\.le\.f32 (%p\d+), %f\d+,", r"setp.le.f32 \1, %f1,",
                                         t, count=1),
    "relu_as_max": lambda t: re.sub(r"selp\.f32 (%f\d+), 0f00000000, (%f\d+), %p\d+;",
                                    r"max.f32 \1, \2, 0f00000000;", t, count=1),
}
MUTS = {
    "fma": dict(COMMON,
                kswap=lambda t: _swap_imm(t, "ld.shared.f32"),
                addr=lambda t: re.sub(r"(ld\.shared\.f32 %f\d+, \[%r\d+\+)(\d+)\]",
                                      lambda m: f"{m.group(1)}{int(m.group(2)) + 4}]", t, count=1),
                unrounded=lambda t: t.replace("    fma.rn.f32", "    fma.f32", 1),
                split=lambda t: re.sub(
                    r"fma\.rn\.f32 (%f\d+), (%f\d+), (%f\d+), (%f\d+);",
                    r"mul.rn.f32 \2, \2, \3;\n    add.rn.f32 \1, \2, \4;", t, count=1),
                drop_step=lambda t: _drop(t, "fma.rn.f32"),
                tf32_step=lambda t: re.sub(r"fma\.rn\.f32 (%f\d+), (%f\d+), (%f\d+), (%f\d+);",
                                           g32.MMA_TF32 + r" {\1, \1, \1, \1}, {\2, \2, \2, \2}, "
                                           r"{\3, \3}, {\4, \4, \4, \4};", t, count=1)),
    "tf32": dict(COMMON,
                 rowswap=lambda t: _swap_imm(t, "ld.shared.b32"),
                 addr=lambda t: re.sub(r"(ld\.shared\.b32 %r\d+, \[%r\d+\+)(\d+)\]",
                                       lambda m: f"{m.group(1)}{int(m.group(2)) + 4}]", t, count=1),
                 instr=lambda t: t.replace("    " + g32.MMA_TF32,
                                           "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32", 1),
                 drop_step=lambda t: _drop(t, "mma.sync"),
                 fma_step=lambda t: t.replace("    ret;", "    fma.rn.f32 %f1, %f1, %f2, %f3;\n"
                                                             "    ret;")),
}


@pytest.mark.parametrize("kind,mut", [(k, m) for k in MUTS for m in sorted(MUTS[k])])
def test_validator_catches_seeded_miscompiles(kind, mut):
    bl = "kn" if kind == "fma" else "nk"
    cfg, t = _ptx(kind, "mid", bl, FULL)
    gemm_validate.check32(t, cfg, kind, bl, FULL)
    bad = MUTS[kind][mut](t)
    assert bad != t
    with pytest.raises(ValidationError):
        gemm_validate.check32(bad, cfg, kind, bl, FULL)


def test_an_undeclared_epilogue_step_is_rejected():
    """A kernel that adds a bias the caller did not declare (or omits a declared one) fails."""
    cfg, t = _ptx("fma", "small", "kn", g32.Epilogue(bias=True))
    with pytest.raises(ValidationError):
        gemm_validate.check32(t, cfg, "fma", "kn", g32.PLAIN)
    cfg, t = _ptx("fma", "small", "kn", g32.PLAIN)
    with pytest.raises(ValidationError):
        gemm_validate.check32(t, cfg, "fma", "kn", g32.Epilogue(relu=True))


# ---------------------------------------------------------------------------- declarations

def test_unsupported_configs_raise():
    bad = [("fma", g32.SgemmConfig(128, 128, 16, 8, 6, 2)),      # BN not divisible
           ("fma", g32.SgemmConfig(48, 48, 16, 8, 8, 2)),        # 36 threads: not whole warps
           ("fma", g32.SgemmConfig(128, 128, 8, 8, 8, 2)),       # BK 8: no swizzle
           ("fma", g32.SgemmConfig(128, 128, 16, 8, 8, 1)),      # one stage
           ("fma", g32.SgemmConfig(16, 256, 16, 2, 8, 2)),       # threads without an A chunk
           ("fma", gemm.GemmConfig()),
           ("tf32", gemm.GemmConfig(128, 128, 24, 2, 2, 3)),
           ("tf32", gemm.GemmConfig(96, 128, 16, 4, 2, 3)),      # warp tile 24 rows
           ("tf32", gemm.GemmConfig(64, 48, 16, 2, 2, 3)),       # kn B needs BN % 32
           ("tf32", g32.SgemmConfig()),
           ("f16", gemm.GemmConfig())]
    for kind, cfg in bad:
        with pytest.raises(Unsupported):
            g32.generate(cfg, kind, "kn")
    with pytest.raises(Unsupported):
        g32.generate(g32.SCONFIGS["large"], "fma", "nn")


def test_orders_are_not_schedule_parameters():
    assert str(g32.ORDER_FMA) == "fma_chain(k=ascending, init=+0, pad=none, split_k=1)"
    assert str(g32.ORDER_TF32) == ("mma_chain(kstep=8, k=ascending, init=+0, pad=zeros, "
                                   "split_k=1, operand=tf32_rz)")
    for kind in ("fma", "tf32"):
        for cfg in CONFIGS[kind].values():
            for field in ("BM", "BN", "BK", "stages", "group_m"):
                assert field not in str(g32.ORDERS[kind])
            t = g32.generate(cfg, kind, "kn", g32.PLAIN, "sm_120")
            assert f"declared order: {g32.ORDERS[kind]}" in t
    assert str(FULL) == "relu(((acc + bias[j]) + res[i, j]))"


def test_strict_kernel_has_only_rounded_fma_and_declared_ops():
    """The strict SGEMM's float ops are fma.rn.f32 and the epilogue: no bare multiply or add for
    an assembler to fuse or not, no approximate op, no flush to zero."""
    _, t = _ptx("fma", "large", "kn", FULL)
    ops = {l.split()[0] if not l.strip().startswith("@") else l.split()[1]
           for l in t.splitlines() if re.search(r"\.f32\b", l) and not l.strip().startswith(("//", "."))}
    assert ops == {"mov.f32", "ld.shared.v4.f32", "ld.shared.f32", "fma.rn.f32", "ld.global.f32",
                   "add.rn.f32", "setp.le.f32", "selp.f32", "st.global.f32"}
    _, t = _ptx("tf32", "large", "kn", g32.PLAIN)
    assert "fma" not in t and "add.rn" not in t and g32.MMA_TF32 in t


# ---------------------------------------------------------------------------- spec

def _data(M, N, K, seed):
    r = np.random.default_rng(seed)
    return (r.standard_normal((M, K)).astype(np.float32),
            r.standard_normal((K, N)).astype(np.float32))


def test_fma_spec_is_the_sequential_fma_chain_within_its_bound():
    M, N, K = 9, 12, 200
    a, b = _data(M, N, K, 1)
    c = g32.spec(a, b, "fma")
    assert c.dtype == np.float32
    exact = a.astype(np.float64) @ b.astype(np.float64)
    absum = np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64))
    assert np.all(np.abs(c - exact) <= K * 2.0 ** -24 * absum)
    # an independent replay of the declared order with exact rational arithmetic
    from fractions import Fraction
    for i, j in ((0, 0), (3, 7), (8, 11)):
        acc = np.float32(0.0)
        for k in range(K):
            v = Fraction(float(a[i, k])) * Fraction(float(b[k, j])) + Fraction(float(acc))
            acc = _round32(v)
        assert acc.tobytes() == c[i, j].tobytes()
    # the nk layout is the same order on the transposed storage
    assert np.array_equal(g32.spec(a, b.T.copy(), "fma", b_layout="nk").view(np.uint32),
                          c.view(np.uint32))


def _round32(v):
    """A Fraction rounded to nearest even float32 (through its two float32 neighbours)."""
    from fractions import Fraction
    x = np.float32(float(v))                   # within one float32 ulp of v
    lo = x if Fraction(float(x)) <= v else np.nextafter(x, np.float32(-np.inf))
    hi = lo if Fraction(float(lo)) == v else np.nextafter(lo, np.float32(np.inf))
    dl, dh = v - Fraction(float(lo)), Fraction(float(hi)) - v
    if dl != dh:
        return lo if dl < dh else hi
    return lo if (lo.view(np.uint32) & 1) == 0 else hi


@pytest.mark.parametrize("arch", ["sm_89", "sm_120"])
def test_tf32_spec_truncates_operands_and_stays_within_its_bound(arch):
    M, N, K = 6, 8, 100                        # K % 8 == 4: one padded step
    a, b = _data(M, N, K, 2)
    c = g32.spec(a, b, "tf32", arch)
    at, bt = g32.tf32_rz(a), g32.tf32_rz(b)
    assert np.all(at.view(np.uint32) & 0x1FFF == 0) and np.all(np.abs(at) <= np.abs(a))
    exact_t = at.astype(np.float64) @ bt.astype(np.float64)
    absum = np.abs(a.astype(np.float64)) @ np.abs(b.astype(np.float64))
    steps = -(-K // 8)
    assert np.all(np.abs(c - exact_t) <= steps * 2.0 ** -21 * absum)        # accumulation
    exact = a.astype(np.float64) @ b.astype(np.float64)
    assert np.all(np.abs(c - exact) <= (2.0 ** -9 + steps * 2.0 ** -21) * absum)   # with operands
    # truncation, not rounding: on positive data the result leans below the exact product
    ap, bp = np.abs(a), np.abs(b)
    assert np.all(g32.spec(ap, bp, "tf32", arch) <= ap.astype(np.float64) @ bp.astype(np.float64))


def test_epilogue_spec_order_and_special_values():
    a = np.array([[1.0, 2.0, 0.0, 0.0]], dtype=np.float32)
    b = np.array([[1.0, -1.0, 0.0, 0.0], [1.0, -1.0, 0.0, 0.0], [0, 0, 0, 0], [0, 0, 0, 0]],
                 dtype=np.float32)
    bias = np.array([0.5, 0.5, np.nan, -0.0], dtype=np.float32)
    res = np.array([[1.0, 1.0, 0.0, -0.0]], dtype=np.float32)
    plain = g32.spec(a, b, "fma")
    assert plain.tolist() == [[3.0, -3.0, 0.0, 0.0]]
    out = g32.spec(a, b, "fma", bias=bias, residual=res, relu=True)
    assert out[0, 0] == 4.5 and out[0, 1] == 0.0 and np.isnan(out[0, 2])
    # relu gives +0.0 for anything <= 0, including -0.0; without relu (+0 + -0) + -0 is +0
    assert np.signbit(out[0, :2]).tolist() == [False, False] and not np.signbit(out[0, 3])
    # (acc + bias) + res in float32, each add rounded: not acc + (bias + res)
    big = np.float32(2.0 ** 24)
    o = g32.spec(np.full((1, 4), 1.0, np.float32), np.full((4, 4), big / 4, np.float32), "fma",
                 bias=np.full(4, 1.0, np.float32), residual=np.full((1, 4), 1.0, np.float32))
    assert o[0, 0] == big                      # (2^24 + 1) rounds to 2^24, twice


# ---------------------------------------------------------------------------- assembling, routing

def test_default_schedules_assemble_without_register_spills():
    if gemm.ptxas() is None:
        pytest.skip("no pinned ptxas on this machine")
    for kind in ("fma", "tf32"):
        for name, cfg in CONFIGS[kind].items():
            for bl in ("kn", "nk"):
                _, info = gemm.assemble(g32.generate(cfg, kind, bl, FULL, "sm_120"), "sm_120")
                assert info["spill_stores"] == 0 and info["flags"] == "-O3 --fmad=false", (kind, name)


def test_nothing_routes_here_unless_asked(monkeypatch):
    import torch
    from truestar import lumen
    from truestar.kernel import library
    monkeypatch.delenv("TRUESTAR_LUMEN", raising=False)
    a, b = torch.zeros(4, 8), torch.zeros(8, 8)
    out = torch.empty(4, 8)
    before = dict(g32.stats)
    assert library._lumen(a, b, out, None, None, False) is False
    monkeypatch.setenv("TRUESTAR_LUMEN", "1")
    assert library._lumen(a, b, out, None, None, False) is False      # CPU tensors: torch runs
    with pytest.raises(Unsupported):
        lumen.matmul(a, b)                                            # float32 on the CPU
    with pytest.raises(ValueError):
        g32.matmul(a, b, precision="fast")
    assert g32.stats == before


# ---------------------------------------------------------------------------- v2 body, GELU epilogue

V2 = [g32.SgemmConfig(128, 128, 16, 8, 8, 2, body="v2"), g32.SgemmConfig(64, 64, 32, 4, 8, 3, body="v2"),
      g32.SgemmConfig(128, 64, 16, 8, 4, 2, body="v2"), g32.SgemmConfig(32, 64, 16, 4, 4, 2, body="v2")]
GELU = g32.Epilogue(bias=True, gelu=True)


@pytest.mark.parametrize("cfg", V2, ids=str)
@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_v2_schedules_validate_with_every_epilogue(cfg, bl):
    for epi in EPIS[:-1] + [GELU, g32.Epilogue(bias=True, residual=True, gelu=True)]:
        gemm_validate.check32(g32.generate(cfg, "fma", bl, epi, "sm_120"), cfg, "fma", bl, epi)
    M, N = cfg.BM * 2 + 3, cfg.BN + 4
    for K in (4, cfg.BK, cfg.BK + 4, cfg.BK * (cfg.stages + 2) + 12):
        ptx = g32.generate(cfg, "fma", bl, GELU, "sm_120")
        gemm_validate.check32(ptx, cfg, "fma", bl, GELU, sizes=(M, N, K), ctaid=1)


def test_v2_reads_are_vector_loads_at_fixed_offsets():
    """The point of v2: the k loop has no address arithmetic, every shared read is one v4."""
    for bl in ("kn", "nk"):
        ptx = g32.generate(V2[0], "fma", bl, g32.PLAIN, "sm_120")
        loop = ptx.split("LUMEN_LOOP:")[1].split("LUMEN_TAIL:")[0]
        reads = re.findall(r"ld\.shared\.\S+", loop)
        assert reads and set(reads) == {"ld.shared.v4.f32"}
        assert len(re.findall(r"^\s+(xor|mad)", loop, re.M)) == 0


def test_gelu_epilogue_is_checked_by_the_validator():
    cfg = V2[0]
    ptx = g32.generate(cfg, "fma", "kn", GELU, "sm_120")
    assert ptx.count("call.uni") == cfg.TM * cfg.TN and g32.GELU_FUNC in ptx
    gemm_validate.check32(ptx, cfg, "fma", "kn", GELU)
    bad = {
        "a coefficient changed": ptx.replace(g32.GELU_C[3], "0f3E2AAAAB"),
        "the Cody and Waite low part dropped": ptx.replace("    fma.rn.f32 %g6, %g5, 0fB5BFBE8E, %g6;\n", ""),
        "a call dropped": re.sub(r"\n\s*call\.uni \((%f\d+)\), lumen_gelu_tanh, \((%f\d+)\);",
                                 r"\n    mov.b32 \1, \2;", ptx, count=1),
        "no function after the kernel": ptx.replace(g32.GELU_FUNC, ""),
    }
    for what, text in bad.items():
        assert text != ptx, what
        with pytest.raises(ValidationError):
            gemm_validate.check32(text, cfg, "fma", "kn", GELU)
    plain = g32.generate(cfg, "fma", "kn", g32.Epilogue(bias=True), "sm_120")
    with pytest.raises(ValidationError):          # GELU where the declared epilogue has none
        gemm_validate.check32(ptx, cfg, "fma", "kn", g32.Epilogue(bias=True))
    with pytest.raises(ValidationError):          # declared GELU, kernel without it
        gemm_validate.check32(plain, cfg, "fma", "kn", GELU)
    with pytest.raises(Unsupported):
        g32.generate(cfg, "fma", "kn", g32.Epilogue(bias=True, relu=True, gelu=True), "sm_120")


def test_fma32_is_the_correctly_rounded_fma():
    from fractions import Fraction
    rng = np.random.default_rng(3)
    a = rng.standard_normal(3000).astype(np.float32)
    b = rng.standard_normal(3000).astype(np.float32)
    c = (-(a.astype(np.float64) * b) * (1 + rng.standard_normal(3000) * 1e-7)).astype(np.float32)
    # midpoint cases: a * b exactly half an ulp of c past c, plus a tiny remainder from a third term
    c2 = np.float32(1.0) + np.float32(2.0 ** -23) * np.arange(1, 200, dtype=np.float32)
    a2 = np.full(199, np.float32(2.0 ** -24) * (1 + np.float32(2.0 ** -23)), np.float32)
    b2 = np.ones(199, np.float32)
    A, B, C = (np.concatenate(v) for v in ((a, a2, -a2), (b, b2, b2), (c, c2, c2)))
    got = g32.fma32(A, B, C)
    for x, y, z, r in zip(A.tolist(), B.tolist(), C.tolist(), got.tolist()):
        exact = Fraction(x) * Fraction(y) + Fraction(z)
        lo = np.float32(float(exact))
        cand = [lo, np.nextafter(lo, np.float32(np.inf)), np.nextafter(lo, np.float32(-np.inf))]
        best = min(cand, key=lambda v: (abs(Fraction(float(v)) - exact),
                                        int(np.array([v], np.float32).view(np.uint32)[0]) & 1))
        assert r == best, (x, y, z, r, best)


def _gelu64(x):
    xd = np.asarray(x, np.float64)
    with np.errstate(over="ignore"):
        return xd / (1 + np.exp(-2 * np.sqrt(2 / np.pi) * (xd + 0.044715 * xd ** 3)))


def test_gelu_spec_accuracy_special_values_and_a_planted_error():
    x = np.linspace(-9, 9, 400001).astype(np.float32)
    ulp_x = np.spacing(np.maximum(np.abs(x), np.float32(1e-30)))
    err = np.abs(g32.gelu_tanh_spec(x).astype(np.float64) - _gelu64(x)) / ulp_x
    assert err.max() <= 4.0                       # measured 1.58 ulp of |x|
    mid = (x >= -3) & (np.abs(x) > 1e-3)
    r = _gelu64(x[mid])

    def ulps_of_result(y):
        return (np.abs(y.astype(np.float64) - r) / np.spacing(np.abs(r).astype(np.float32))).max()
    assert ulps_of_result(g32.gelu_tanh_spec(x[mid])) <= 20.0    # measured 15.6 (at x near -3)
    pos = x > 0.5
    rp = _gelu64(x[pos])
    assert (np.abs(g32.gelu_tanh_spec(x[pos]) - rp) / np.spacing(rp.astype(np.float32))).max() <= 4.0
    sp = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e30, -1e30, -20.0, 88.0], np.float32)
    y = g32.gelu_tanh_spec(sp)
    bits = y.view(np.uint32)
    assert bits[0] == 0 and bits[1] == 0x80000000 and y[2] == np.inf
    assert np.isnan(y[3]) and np.isnan(y[4])      # as 0.5 x (1 + tanh(u)) at -inf: -inf * 0
    assert y[5] == np.float32(1e30) and bits[6] == 0x80000000 and bits[7] == 0x80000000
    assert y[8] == np.float32(88.0)
    # planted: the low part of ln 2 left out (a Cody and Waite slip) must break the bar
    old = g32.gelu_tanh_spec
    src = g32.fma32

    def no_lo(xv):
        xv = np.asarray(xv, np.float32)
        calls = {"n": 0}

        def f(a_, b_, c_):
            calls["n"] += 1
            return c_ if calls["n"] == 3 else src(a_, b_, c_)    # skip fma(n, -ln2_lo, r)
        g32.fma32 = f
        try:
            return old(xv)
        finally:
            g32.fma32 = src
    assert ulps_of_result(no_lo(x[mid])) > 20.0


@pytest.mark.parametrize("cfg", [g32.SgemmConfig(64, 64, 16, 8, 4, 2, body="v2"),
                                 g32.SgemmConfig(32, 32, 32, 4, 4, 2, body="v2")], ids=str)
@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_split_chunk_kernels_validate_per_chunk(cfg, bl):
    S = g32.SPLIT_KM
    ptx = g32.generate(cfg, "fma", bl, g32.PLAIN, "sm_120", "km", S)
    sz = (cfg.BM - 4, cfg.BN, S + cfg.BK * (cfg.stages + 1) - 4)
    for chunk in (0, 1):
        gemm_validate.check32(ptx, cfg, "fma", bl, g32.PLAIN, sizes=sz, a_layout="km", split=S, chunk=chunk)
    with pytest.raises(ValidationError):           # the chunk kernel is not the unsplit order
        gemm_validate.check32(ptx, cfg, "fma", bl, g32.PLAIN, sizes=sz, a_layout="km")
    bad = ptx.replace(f"mul.lo.u32 %r", "mul.lo.u32 %r", 1).replace(f", {S};", f", {S - 4};", 1)
    assert bad != ptx
    with pytest.raises(ValidationError):           # a chunk size other than the declared one
        gemm_validate.check32(bad, cfg, "fma", bl, g32.PLAIN, sizes=sz, a_layout="km", split=S, chunk=1)
    with pytest.raises(Unsupported):
        g32.generate(cfg, "fma", bl, g32.Epilogue(bias=True), "sm_120", "km", S)


def test_split_spec_is_chunk_chains_added_left_to_right():
    rng = np.random.default_rng(8)
    S = g32.SPLIT_KM
    a = rng.standard_normal((9, 2 * S + 40)).astype(np.float32)
    b = rng.standard_normal((2 * S + 40, 5)).astype(np.float32)
    got = g32.spec(a, b, a_layout="km")
    parts = [g32.spec(a[:, k:k + S], b[k:k + S]) for k in range(0, a.shape[1], S)]
    want = ((parts[0] + parts[1]).astype(np.float32) + parts[2]).astype(np.float32)
    assert np.array_equal(got.view(np.int32), want.view(np.int32))
    assert np.array_equal(g32.spec(a[:, :S], b[:S], a_layout="km"), g32.spec(a[:, :S], b[:S]))
    exact = a.astype(np.float64) @ b.astype(np.float64)
    bound = a.shape[1] * 2.0 ** -24 * (np.abs(a).astype(np.float64) @ np.abs(b))
    assert (np.abs(got - exact) <= bound).all()
    assert "split_k(chunk=256" in g32.order_of("km", 2 * S) and g32.order_of("km", S) == str(g32.ORDER_FMA)


COMBINE_EPIS = [g32.PLAIN, g32.Epilogue(bias=True), g32.Epilogue(residual=True),
                g32.Epilogue(bias=True, residual=True), g32.Epilogue(bias=True, relu=True),
                g32.Epilogue(bias=True, gelu=True)]


@pytest.mark.parametrize("epi", COMBINE_EPIS, ids=str)
def test_split_combine_kernel_validates(epi):
    ptx = g32.generate_combine(epi)
    for sizes in ((3, 92, 3), (1, 4, 1), (5, 100, 2)):       # ragged last CTA, one slab, two slabs
        gemm_validate.check_combine(ptx, epi, sizes)


def test_split_combine_validator_rejects_seeded_miscompiles():
    epi = g32.Epilogue(bias=True, residual=True)
    ptx = g32.generate_combine(epi)
    gemm_validate.check_combine(ptx, epi)
    add_line = next(ln for ln in ptx.splitlines() if "add.rn.f32" in ln and "LUMEN" not in ln)
    dst, a, b = [t.strip(" ;") for t in add_line.split("add.rn.f32")[1].split(",")]
    bad = {
        "the partials added in the other order": ptx.replace(add_line, f"    add.rn.f32 {dst}, {b}, {a};", 1),
        "the loop starts at slab 0 (slab 0 twice)": ptx.replace(", 1;\nLUMEN_SUM:", ", 0;\nLUMEN_SUM:"),
        "slab 1 skipped": ptx.replace(", 1;\nLUMEN_SUM:", ", 2;\nLUMEN_SUM:"),
        "no bias add": ptx.replace("    add.rn.f32", "    mov.f32", 2).replace("    mov.f32", "    add.rn.f32", 1),
        "the bounds branch removed": "\n".join(ln for ln in ptx.splitlines() if "bra LUMEN_DONE" not in ln),
        "a float op outside the whitelist": ptx.replace("add.rn.f32", "add.rz.f32", 1),
        "an undeclared relu": g32.generate_combine(g32.Epilogue(bias=True, residual=True, relu=True)),
    }
    for what, text in bad.items():
        assert text != ptx, what
        with pytest.raises(ValidationError):
            gemm_validate.check_combine(text, epi)
    with pytest.raises(ValidationError):       # GELU declared, kernel without it
        gemm_validate.check_combine(ptx, g32.Epilogue(bias=True, residual=True, gelu=True))
