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


def test_sm90_kernels_ask_for_the_full_register_budget_and_others_are_unchanged():
    # ptxas held the tf32 mid schedule (bias plus residual) to 128 registers on sm_90 and spilled
    # 4 bytes: TS1605 on the H100 (2026-12-05). Only sm_90 names .maxnreg 255; a set maxreg still wins
    for kind in ("fma", "tf32"):
        for name, cfg in CONFIGS[kind].items():
            for bl in ("kn", "nk"):
                lines = g32.generate(cfg, kind, bl, FULL, "sm_90").splitlines()
                i = lines.index(f".maxntid {cfg.threads}, 1, 1")
                assert lines[i + 1] == ".maxnreg 255", (kind, name, bl)
                for arch in ("sm_80", "sm_89", "sm_120"):
                    assert ".maxnreg" not in g32.generate(cfg, kind, bl, FULL, arch), (kind, name, bl, arch)
    own = g32.SgemmConfig(64, 64, 16, 4, 4, 2, maxreg=128)
    text = g32.generate(own, "fma", "kn", FULL, "sm_90")
    assert re.findall(r"^\.maxnreg \d+$", text, re.M) == [".maxnreg 128"]


def test_the_tf32_mid_schedule_assembles_without_spills_on_sm90():
    if gemm.ptxas() is None:
        pytest.skip("no pinned ptxas on this machine")
    for bl in ("kn", "nk"):
        _, info = gemm.assemble(g32.generate(g32.TCONFIGS["mid"], "tf32", bl, g32.Epilogue(bias=True, residual=True),
                                             "sm_90"), "sm_90")
        assert info["spill_stores"] == 0, bl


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


# ---------------------------------------------------------------------------- small M schedules

@pytest.mark.parametrize("cfg", list(getattr(g32, "AUTO_SMALL", ())) or [None], ids=str)
@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_small_m_schedules_validate_with_every_epilogue(cfg, bl):
    """The decode schedules (8 row blocks, M <= SMALL_M) are the validated kernel family: the
    declared ORDER_FMA chain and epilogue for M = 1 .. 8, ragged K and a second block of N."""
    assert cfg is not None, "no small M schedules (AUTO_SMALL)"
    assert cfg.BM == g32.SMALL_M and g32.default_v2(1, 4096, 70) == g32.AUTO_SMALL[0]
    try:
        cfg.check(bl)
    except Unsupported as e:        # a layout the schedule's body does not read (the timing loop skips it)
        assert cfg != g32.AUTO_SMALL[0] and bl == "kn" and "groups of 4 columns" in str(e), str(e)
        cfg.check("nk")
        return
    assert g32.default_v2(9, 4096, 70) != g32.AUTO_SMALL[0] and g32.default_v2(4, 4096, 70, "km").TM % 4 == 0
    for epi in EPIS[:-1] + [GELU]:
        gemm_validate.check32(g32.generate(cfg, "fma", bl, epi, "sm_120"), cfg, "fma", bl, epi)
    for M in (1, 3, 8):
        for K in (4, cfg.BK + 4, cfg.BK * (cfg.stages + 2) + 12):
            ptx = g32.generate(cfg, "fma", bl, EPIS[2], "sm_120")
            gemm_validate.check32(ptx, cfg, "fma", bl, EPIS[2], sizes=(M, cfg.BN + 4, K), ctaid=1)


# ---------------------------------------------------------------------------- the GEMV (M <= 8)

@pytest.mark.parametrize("bl", ["kn", "nk"])
@pytest.mark.parametrize("mr", [1, 2, 3, 5, 8])
def test_gemv_validates_with_every_epilogue(mr, bl):
    """The one thread per column GEMV is the declared ORDER_FMA chain and epilogue on every thread
    of two blocks (the second ragged), for the main loop, the tail and both together."""
    from truestar.lumen import gemv_f32 as gv
    cfg = gv.GemvConfig(mr)
    for epi in EPIS:
        gv.check(gv.generate(cfg, bl, epi), cfg, bl, epi)
    ptx = gv.generate(cfg, bl, FULL)
    for K in (4, 16, 20, 64, 76):
        gv.check(ptx, cfg, bl, FULL, sizes=(cfg.threads + 4, K))


def test_gemv_validator_catches_planted_errors():
    """Real bug sizes: two fused multiply adds of a chain swapped (k order), a +1 start, a k group
    read from the wrong offset, a missing relu, an unrounded multiply then add: each refused."""
    from truestar.lumen import gemv_f32 as gv
    cfg = gv.GemvConfig(2)
    good = gv.generate(cfg, "nk", FULL)
    gv.check(good, cfg, "nk", FULL)
    lines = good.splitlines()
    fm = [i for i, s in enumerate(lines) if "fma.rn.f32" in s and lines[i].split()[1].rstrip(",") == "%f1"]
    swapped = list(lines)
    swapped[fm[0]], swapped[fm[1]] = lines[fm[1]], lines[fm[0]]
    bads = ["\n".join(swapped),
            good.replace("mov.f32 %f1, 0f00000000;", "mov.f32 %f1, 0f3F800000;", 1),
            good.replace("+32];", "+48];", 1),
            good.replace("selp.f32", "mov.f32", 1),
            good.replace("    fma.rn.f32", "    fma.rz.f32", 1)]
    for bad in bads:
        assert bad != good
        with pytest.raises((ValidationError, KeyError)):
            gv.check(bad, cfg, "nk", FULL)
    with pytest.raises(Unsupported):
        gv.generate(cfg, "nk", g32.Epilogue(bias=True, gelu=True))
    with pytest.raises(Unsupported):
        gv.GemvConfig(9).check()


# ---------------------------------------------------------------------------- TF32 fragment pipeline

FRAGPIPE = [gemm.GemmConfig(64, 128, 32, 2, 2, 4, fragpipe=True), gemm.GemmConfig(16, 64, 32, 1, 2, 4, fragpipe=True),
            gemm.GemmConfig(128, 128, 16, 2, 2, 4, fragpipe=True), gemm.GemmConfig(16, 64, 64, 1, 2, 4, fragpipe=True)]


def _mma_lines(t):
    return [l.strip() for l in t.split("\n") if l.strip().startswith(g32.MMA_TF32)]


@pytest.mark.parametrize("cfg", FRAGPIPE, ids=str)
@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_tf32_fragpipe_validates(cfg, bl):
    for epi in (g32.PLAIN, g32.Epilogue(bias=True, relu=True), FULL):
        t = g32.generate(cfg, "tf32", bl, epi, "sm_89")
        assert gemm_validate.check32(t, cfg, "tf32", bl, epi)["chain_nodes"] > 0
    # other CTAs of a ragged grid; K = 0 (the pre-loop barrier only), whole tiles (no tail), one chunk
    M, N = 2 * cfg.BM + 5, 3 * cfg.BN - 12
    gemm_validate.check32(t, cfg, "tf32", bl, FULL, sizes=(M, N, cfg.BK + 4), ctaid=-(-M // cfg.BM) * -(-N // cfg.BN) - 1)
    for K in (0, 3 * cfg.BK, 4):
        gemm_validate.check32(t, cfg, "tf32", bl, FULL, sizes=(cfg.BM, cfg.BN, K))
    # a schedule change only: the mmas of fragpipe off, in its order, on the same accumulators (the
    # odd steps of a full tile read the second fragment set; the ragged tail reads set 0, as off)
    plain = g32.generate(gemm.GemmConfig(cfg.BM, cfg.BN, cfg.BK, cfg.WM, cfg.WN, cfg.stages), "tf32", bl, FULL, "sm_89")
    on, off = _mma_lines(t), _mma_lines(plain)
    assert [l.split("}")[0] for l in on] == [l.split("}")[0] for l in off]
    assert on[len(on) // 2:] == off[len(off) // 2:] and on[len(on) // 2:] != on[:len(on) // 2]
    assert "_F" in t.split("\n")[4]


def test_tf32_fragpipe_rejects_a_missing_barrier_or_wait():
    cfg = FRAGPIPE[0]
    t = g32.generate(cfg, "tf32", "kn", g32.PLAIN, "sm_89")
    L = t.split("\n")
    loop = L.index("LUMEN_LOOP:")
    bars = [i for i, l in enumerate(L) if l.strip() == "bar.sync 0;"]
    wait = [i for i, l in enumerate(L) if l.strip() == f"cp.async.wait_group {cfg.stages - 2};" and i > loop][0]
    pre, inl = [i for i in bars if i < loop][-1], [i for i in bars if i > loop][0]
    loose = list(L)
    loose[wait] = f"    cp.async.wait_group {cfg.stages - 1};"
    for bad, msg in (([l for i, l in enumerate(L) if i != pre], "same barrier epoch"),
                     ([l for i, l in enumerate(L) if i != inl], "same barrier epoch"),
                     (loose, "before its cp.async was waited for")):
        with pytest.raises(ValidationError, match=msg):
            gemm_validate.check32("\n".join(bad), cfg, "tf32", "kn", g32.PLAIN)


def test_tf32_fragpipe_off_keeps_the_loop_shape():
    for name, cfg in g32.TCONFIGS.items():
        if cfg.fragpipe:            # the pipelined defaults (12-04) have their own loop shape
            continue
        for bl in ("kn", "nk"):
            L = [l.strip() for l in g32.generate(cfg, "tf32", bl, FULL, "sm_89").split("\n")]
            i = L.index("LUMEN_LOOP:")
            # wait, barrier, then the copies of the next tile; one barrier in the loop, one in the tail
            assert L[i + 1:i + 3] == [f"cp.async.wait_group {cfg.stages - 2};", "bar.sync 0;"], name
            assert L[:i].count("bar.sync 0;") == 0 and L.count("bar.sync 0;") == 2, name
    on = gemm.GemmConfig(64, 64, 16, 2, 2, 4, fragpipe=True)
    L = [l.strip() for l in g32.generate(on, "tf32", "kn", FULL, "sm_89").split("\n")]
    i = L.index("LUMEN_LOOP:")
    assert L[:i].count("bar.sync 0;") == 1 and L[i + 1] != f"cp.async.wait_group {on.stages - 2};"


def test_tf32_fragpipe_refuses_the_spilling_warp_tile():
    for cfg in (gemm.GemmConfig(128, 128, 32, 2, 2, 3, fragpipe=True), gemm.GemmConfig(128, 256, 32, 2, 4, 3, fragpipe=True)):
        with pytest.raises(Unsupported, match="spills registers"):
            g32.generate(cfg, "tf32", "kn")
    g32.generate(gemm.GemmConfig(128, 128, 32, 2, 2, 3), "tf32", "kn")      # fragpipe off: unchanged


def test_tf32_fragpipe_assembles_without_register_spills():
    if gemm.ptxas() is None:
        pytest.skip("no pinned ptxas on this machine")
    for cfg in FRAGPIPE:
        for bl in ("kn", "nk"):
            _, info = gemm.assemble(g32.generate(cfg, "tf32", bl, FULL, "sm_89"), "sm_89")
            assert info["spill_stores"] == 0, (str(cfg), bl)


def test_tf32_decode_default_keeps_enough_k_in_flight():
    """A 16 row TF32 GEMM is memory bound: its speed follows the K a block keeps in flight. The
    default before 12-05 held 32 x 4 = 128 (0.90x cuBLAS at M = 1, N 11008, K 4096 on the L40S); now
    at least 512 (0.99x), and it still validates in both layouts with an epilogue."""
    d = g32.TCONFIGS["decode"]
    assert d.BM == 16 and d.BK * d.stages >= 512
    assert g32.pick_config("tf32", 1, 11008, 4096) == d
    for bl in ("kn", "nk"):
        g32.check_tf32(d, bl)
        ptx = g32.generate(d, "tf32", bl, g32.Epilogue(bias=True, relu=True), "sm_89")
        gemm_validate.check32(ptx, d, "tf32", bl, g32.Epilogue(bias=True, relu=True))


@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_small_m_list_has_the_deep_k_blocks_and_they_validate(bl):
    """M <= SMALL_M rows are memory bound: AUTO_SMALL (the autotune's list there) holds 8 row blocks
    with 256 K in flight (12-05: 0.999x cuBLAS at M = 1, N 11008, K 4096 against 0.949x). Same bits:
    validated like every schedule."""
    deep = [c for c in g32.AUTO_SMALL if c.BK * c.stages >= 384]
    assert deep
    for c in deep:
        try:
            c.check(bl)
        except Unsupported:
            continue
        ptx = g32.generate(c, "fma", bl, g32.Epilogue(bias=True, relu=True), "sm_89")
        gemm_validate.check32(ptx, c, "fma", bl, g32.Epilogue(bias=True, relu=True))


@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_mid_m_shapes_time_the_deep_k_blocks_and_they_validate(bl):
    """SMALL_M < M <= MID_M rows (batch 64 through the launch rows' MLP) are bound by the weight's
    reads: autotune times AUTO_MID (16 and 32 row blocks, 64 to 256 K in flight) before AUTO, and
    every one is the validated family (same bits), refused only where its body cannot read the layout."""
    mid = getattr(g32, "AUTO_MID", ())
    assert mid and all(c in g32.auto_list(64, 2048, 2048) for c in mid)
    assert g32.auto_list(g32.MID_M + 1, 2048, 2048) == g32.AUTO
    assert any(c.BK * c.stages >= 256 for c in mid)
    for c in mid:
        try:
            c.check(bl)
        except Unsupported as e:
            assert bl == "kn" and "groups of 4 columns" in str(e), str(e)
            continue
        for epi in (g32.PLAIN, g32.Epilogue(bias=True, relu=True)):
            ptx = g32.generate(c, "fma", bl, epi, "sm_89")
            gemm_validate.check32(ptx, c, "fma", bl, epi)


def test_small_m_split_order_is_off_by_default_and_follows_the_shape_only(monkeypatch):
    """TRUESTAR_LUMEN_SPLIT_SMALL_M: off (the default) keeps ORDER_FMA for an A stored [M, K]; on,
    9 to 128 rows, at most SPLIT_SMALL_OUT outputs and K > SPLIT_KM take the split order, ceil(K / SPLIT_KM)
    chunks, a function of M, N, K and the layout of A alone. The decode rows (M <= 8), larger M, more
    outputs (the decode product 16 x 11008) and K up to one chunk never split."""
    S = g32.SPLIT_KM
    monkeypatch.delenv(g32.SPLIT_SMALL_SWITCH, raising=False)
    assert g32.split_count(64, 2048, 2048, "mk") == 1 and g32.split_workspace_elems(64, 2048, 2048, "mk") == 0
    assert g32.order_of("mk", 2048, 64, 1000) == str(g32.ORDER_FMA)
    assert g32.split_count(64, 2048, 2048, "km") == 8                         # the weight gradient order, unchanged
    monkeypatch.setenv(g32.SPLIT_SMALL_SWITCH, "on")
    assert [g32.split_count(m, 1024, 2048, "mk") for m in (1, 8, 9, 64, 128, 129, 512)] == [1, 1, 8, 8, 8, 1, 1]
    mn = ((64, 2048), (64, 2049), (16, 11008), (32, 4096))
    assert [g32.split_count(m, n, 4096, "mk") for m, n in mn] == [16, 1, 1, 16]
    assert [g32.split_count(64, 1000, k, "mk") for k in (S, S + 1, 1024, 4096)] == [1, 2, 4, 16]
    assert g32.split_workspace_elems(64, 1000, 2048, "mk") == 8 * 64 * 1000
    assert g32.order_of("mk", 2048, 64, 1000) == g32.order_of("km", 2048)
    assert g32._tune_key(64, 2048, 2048, "nk", "mk", g32.PLAIN) != ("fma", 64, 2048, 2048, "nk", "mk", g32.PLAIN)
    rng = np.random.default_rng(9)
    a = rng.standard_normal((12, 2 * S + 40)).astype(np.float32)
    b = rng.standard_normal((2 * S + 40, 5)).astype(np.float32)
    assert np.array_equal(g32.spec(a, b).view(np.int32), g32.spec(a, b, a_layout="km").view(np.int32))
    monkeypatch.setenv(g32.SPLIT_SMALL_SWITCH, "off")
    assert g32.split_count(64, 2048, 2048, "mk") == 1
    monkeypatch.setenv(g32.SPLIT_SMALL_SWITCH, "maybe")
    with pytest.raises(Unsupported):
        g32.split_count(64, 2048, 2048, "mk")


@pytest.mark.parametrize("cfg", [g32.SgemmConfig(32, 32, 32, 4, 4, 2, body="v2"),
                                 g32.SgemmConfig(32, 32, 16, 4, 4, 2)], ids=str)
@pytest.mark.parametrize("bl", ["kn", "nk"])
def test_register_chunk_kernels_validate_and_reject_another_order(cfg, bl):
    """generate(rchunk=R): the split order summed in registers. check32(rchunk=R) passes it at K below
    one chunk, at one chunk and at two chunks plus a ragged third, with and without an epilogue, and
    refuses the same kernel with the last add's operands swapped (p[S - 1] + rest), with a chunk not
    restarted at +0.0 (one chain across the boundary), or read as the plain chain."""
    R = 64
    for epi in (g32.PLAIN, g32.Epilogue(bias=True, relu=True)):
        ptx = g32.generate(cfg, "fma", bl, epi, "sm_120", "mk", 0, R)
        for K in (2 * R + 12, R, R - 4):
            gemm_validate.check32(ptx, cfg, "fma", bl, epi, sizes=(cfg.BM - 1, cfg.BN, K), rchunk=R)
    ptx = g32.generate(cfg, "fma", bl, g32.PLAIN, "sm_120", "mk", 0, R)
    sz = (cfg.BM - 1, cfg.BN, 2 * R + 12)
    with pytest.raises(ValidationError):           # not the plain chain
        gemm_validate.check32(ptx, cfg, "fma", bl, g32.PLAIN, sizes=sz)
    i0, i1 = ptx.index("LUMEN_EPI:"), ptx.index("LUMEN_FINMOV:")
    seg = re.sub(r"add\.rn\.f32 (%f\d+), (%f\d+), \1;", r"add.rn.f32 \1, \1, \2;", ptx[i0:i1], count=1)
    bad = ptx[:i0] + seg + ptx[i1:]
    assert bad != ptx
    with pytest.raises(ValidationError):
        gemm_validate.check32(bad, cfg, "fma", bl, g32.PLAIN, sizes=sz, rchunk=R)
    zero = ptx.split("LUMEN_FOLDZERO:")[1].split("LUMEN_NOFOLD:")[0]
    first = zero.strip().splitlines()[0]
    bad = ptx.replace("LUMEN_FOLDZERO:" + zero, "LUMEN_FOLDZERO:" + zero.replace(first, "", 1), 1)
    assert bad != ptx
    with pytest.raises(ValidationError):
        gemm_validate.check32(bad, cfg, "fma", bl, g32.PLAIN, sizes=sz, rchunk=R)
    with pytest.raises(Unsupported):
        g32.generate(cfg, "fma", bl, g32.PLAIN, "sm_120", "mk", 0, R + 4)


@pytest.mark.parametrize("cfg", [g32.SgemmConfig(32, 32, 32, 4, 4, 2, body="v2", fold="loc"),
                                 g32.SgemmConfig(32, 32, 16, 4, 4, 2, fold="loc"),
                                 g32.SgemmConfig(32, 32, 64, 2, 1, 2, fold="loc")], ids=str)
@pytest.mark.parametrize("bl", ["nk", "kn"])
def test_local_chunk_kernels_validate_and_reject_another_order(cfg, bl):
    """fold "loc": the split order with the running chunk total in per thread memory. check32 passes it
    at K below one chunk, at one chunk and at two chunks plus a ragged third, with and without an
    epilogue, and refuses the same kernel with the last add's operands swapped, with a chunk not
    restarted at +0.0, with a fold that stores one word to the wrong place, or read as the plain chain;
    run refuses per thread memory in a kernel that does not declare chunk adds."""
    if bl == "kn" and cfg.TN % 4 and cfg.body == "v2":
        pytest.skip("the v2 kn body reads B in groups of 4 columns")
    R = 64
    for epi in (g32.PLAIN, g32.Epilogue(bias=True, relu=True)):
        ptx = g32.generate(cfg, "fma", bl, epi, "sm_120", "mk", 0, R)
        assert ".local .align 16 .b8 lumen_tot[" in ptx and "st.local" in ptx
        for K in (2 * R + 12, R, R - 4):
            gemm_validate.check32(ptx, cfg, "fma", bl, epi, sizes=(cfg.BM - 1, cfg.BN, K), rchunk=R)
    ptx = g32.generate(cfg, "fma", bl, g32.PLAIN, "sm_120", "mk", 0, R)
    sz = (cfg.BM - 1, cfg.BN, 2 * R + 12)
    with pytest.raises(ValidationError):           # not the plain chain
        gemm_validate.check32(ptx, cfg, "fma", bl, g32.PLAIN, sizes=sz)
    with pytest.raises(ValidationError):           # per thread memory without declared chunk adds
        gemm_validate.run(ptx, cfg.threads, {"M": sz[0], "N": sz[1], "K": sz[2]}, 1 << 16, bl, "f32",
                          kind="fma", epi=g32.PLAIN)
    i0, i1 = ptx.index("LUMEN_EPI:"), ptx.index("LUMEN_FINMOV:")
    seg = re.sub(r"add\.rn\.f32 (%f\d+), (%f\d+), (%f\d+);", r"add.rn.f32 \1, \3, \2;", ptx[i0:i1], count=1)
    bad = ptx[:i0] + seg + ptx[i1:]
    assert bad != ptx
    with pytest.raises(ValidationError):
        gemm_validate.check32(bad, cfg, "fma", bl, g32.PLAIN, sizes=sz, rchunk=R)
    zero = ptx.split("LUMEN_FOLDZERO:")[1].split("LUMEN_NOFOLD:")[0]
    first = zero.strip().splitlines()[0]
    bad = ptx.replace("LUMEN_FOLDZERO:" + zero, "LUMEN_FOLDZERO:" + zero.replace(first, "", 1), 1)
    assert bad != ptx
    with pytest.raises(ValidationError):
        gemm_validate.check32(bad, cfg, "fma", bl, g32.PLAIN, sizes=sz, rchunk=R)
    add = ptx.split("LUMEN_FOLDADD:")[1].split("LUMEN_FOLDZERO:")[0]
    st = [ln for ln in add.splitlines() if "st.local" in ln][-1]
    moved = re.sub(r"\[lumen_tot\+(\d+)\]", lambda mm: f"[lumen_tot+{int(mm.group(1)) ^ 4 * (4 if '.v4.' in st else 1)}]", st)
    bad = ptx.replace("LUMEN_FOLDADD:" + add, "LUMEN_FOLDADD:" + add.replace(st, moved, 1), 1)
    assert bad != ptx
    with pytest.raises(ValidationError):
        gemm_validate.check32(bad, cfg, "fma", bl, g32.PLAIN, sizes=sz, rchunk=R)


def test_split_all_m_is_off_by_default_and_splits_every_row_count(monkeypatch):
    """TRUESTAR_LUMEN_SPLIT_ALL_M: off keeps ORDER_FMA; on, every product with K > SPLIT_KM takes the
    split order whatever M and N (batch invariant), an ordinary launch in registers, a small product
    in a graph capture in parallel; the workspace covers the parallel form only where it can run."""
    monkeypatch.delenv(g32.SPLIT_ALL_SWITCH, raising=False)
    monkeypatch.delenv(g32.SPLIT_SMALL_SWITCH, raising=False)
    assert g32.split_count(4096, 4096, 4096, "mk") == 1 and g32.order_of("mk", 4096) == str(g32.ORDER_FMA)
    monkeypatch.setenv(g32.SPLIT_ALL_SWITCH, "on")
    assert [g32.split_count(m, 11008, 4096, "mk") for m in (1, 8, 16, 64, 4096)] == [16] * 5
    assert g32.split_count(64, 64, 256, "mk") == 1
    assert g32.order_of("mk", 4096) == g32.order_of("km", 4096)
    c = g32.SgemmConfig(32, 32, 64, 4, 4, 2, body="v2")
    # the form follows the schedule's fold (no fold: registers); km and plain products as before
    assert g32.split_form(c, 64, 2048, 2048, "mk") == "reg"
    assert [g32.split_form(g32.replace(c, fold=f), 64, 2048, 2048, "mk") for f in ("par", "reg", "loc")] == \
        ["par", "reg", "loc"]
    assert g32.split_form(g32.replace(c, fold="loc"), 64, 2048, 2048, "km") == "par"
    assert g32.split_form(c, 64, 2048, 256, "mk") == "" and g32.with_form(c, 64, 2048, 256, "mk") is c
    assert g32.with_form(c, 64, 2048, 2048, "mk").fold == "reg"
    assert g32._forms_timed(64, 2048, "mk") == ("reg", "loc", "par")
    assert g32._forms_timed(4096, 4096, "mk") == ("reg", "loc")
    timed = g32._timed_list(64, 2048, 2048, "mk")
    assert {x.fold for x in timed} == {"reg", "loc", "par"} and all(isinstance(x, g32.SgemmConfig) for x in timed)
    assert g32.split_workspace_elems(64, 2048, 2048, "mk") == 8 * 64 * 2048
    assert g32.split_workspace_elems(4096, 4096, 4096, "mk") == 0
    assert g32._tune_key(64, 2048, 2048, "nk", "mk", g32.PLAIN)[-1] == ("split", 8, "forms")
    assert repr(g32.replace(c, fold="loc")).endswith("fold='loc')") and "fold" not in repr(c)
    rng = np.random.default_rng(10)
    a = rng.standard_normal((3, 600)).astype(np.float32)
    b = rng.standard_normal((600, 5)).astype(np.float32)
    assert np.array_equal(g32.spec(a, b).view(np.int32), g32.spec(a, b, a_layout="km").view(np.int32))
