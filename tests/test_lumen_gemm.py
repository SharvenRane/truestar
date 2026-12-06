"""Lumen E2 contraction backend on the CPU: the generated PTX passes the translation validator
for every default schedule, layout and output dtype; the validator rejects seeded miscompiles
(k order, missing wait, missing barrier, wrong operand address, float ops outside the mma chain,
wrong accumulator init, wrong instruction, missing bounds predicate, no zero fill); the order is
config independent by construction; and the spec emulator of the order agrees with float64 within
the chain's bound."""
import re

import numpy as np
import pytest

from truestar.lumen import gemm, gemm_validate, mma
from truestar.lumen.errors import Unsupported, ValidationError


def _ptx(name="large", bl="kn", od="float16", dt="float16", arch="sm_89"):
    cfg = gemm.CONFIGS[name]
    return cfg, gemm.generate(cfg, dt, bl, od, arch)


@pytest.mark.parametrize("name", sorted(gemm.CONFIGS))
@pytest.mark.parametrize("bl", ["kn", "nk"])
@pytest.mark.parametrize("od", ["float16", "float32"])
def test_every_default_schedule_validates(name, bl, od):
    cfg, t = _ptx(name, bl, od)
    info = gemm_validate.check(t, cfg, "float16", bl, od)
    assert info["mma_nodes"] > 0


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
def test_bf16_and_sm120_validate(dt):
    cfg, t = _ptx("mid", "nk", dt, dt, "sm_120")
    gemm_validate.check(t, cfg, dt, "nk", dt)


@pytest.mark.parametrize("name", ["large", "decode"])
def test_other_ctas_and_ragged_grids(name):
    """A CTA other than the first, on a grid with ragged last tiles (raster groups included)."""
    cfg, t = _ptx(name, "kn")
    M, N = 3 * cfg.BM - 5, 2 * cfg.BN
    npm = -(-M // cfg.BM)
    for pid in (1, npm + 1, 2 * npm - 1):
        gemm_validate.check(t, cfg, "float16", "kn", "float16", sizes=(M, N, 2 * cfg.BK + 24),
                            ctaid=pid)


def test_k_zero_short_k_and_whole_tiles():
    cfg, t = _ptx("small", "kn")
    gemm_validate.check(t, cfg, "float16", "kn", "float16", sizes=(cfg.BM, cfg.BN, 8))
    # K = 0: zero steps, every output is the +0.0 accumulator; K a multiple of BK: no tail
    gemm_validate.check(t, cfg, "float16", "kn", "float16", sizes=(cfg.BM, cfg.BN, 0))
    gemm_validate.check(t, cfg, "float16", "kn", "float16", sizes=(cfg.BM, cfg.BN, 3 * cfg.BK))


def _mut_kswap(t):
    # exchange the k offsets of two B fragment loads of the same warp column (k steps 0 and 1)
    lines = t.splitlines()
    idx = [i for i, l in enumerate(lines) if "ldmatrix" in l and ".trans" in l]
    a, b = idx[0], idx[1]
    ra = re.search(r"\[(%r\d+)\+(\d+)\]", lines[a]).groups()
    rb_lines = [i for i in idx if re.search(r"\[(%r\d+)\+(\d+)\]", lines[i]).group(1) == ra[0]
                and i != a]
    b = rb_lines[0]
    rb = re.search(r"\[(%r\d+)\+(\d+)\]", lines[b]).groups()
    lines[a] = lines[a].replace(f"+{ra[1]}]", f"+{rb[1]}]")
    lines[b] = lines[b].replace(f"+{rb[1]}]", f"+{ra[1]}]")
    return "\n".join(lines)


def _mut_wait(t):
    return re.sub(r"cp\.async\.wait_group (\d+);\n(\s+bar\.sync)",
                  lambda m: f"cp.async.wait_group {int(m.group(1)) + 1};\n{m.group(2)}", t, count=1)


def _mut_barrier(t):
    return t.replace("    bar.sync 0;\n", "", 1)


def _mut_addr(t):
    return re.sub(r"(ldmatrix\.sync\.aligned\.m8n8\.x4\.shared\.b16 \{[^}]*\}, \[%r\d+\+)(\d+)\]",
                  lambda m: f"{m.group(1)}{int(m.group(2)) + 16}]", t, count=1)


def _mut_fp(t):
    return t.replace("    ret;", "    add.f32 %f1, %f1, %f2;\n    ret;")


def _mut_init(t):
    return t.replace("0f00000000", "0f3F800000", 1)


def _mut_instr(t):
    return t.replace("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
                     "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", 1)


def _mut_bounds(t):
    return re.sub(r"@%p\d+ (st\.global)", r"\1", t)


def _mut_zerofill(t):
    # no zero fill past K: full copies from the unclamped pointer read outside the operand
    t = re.sub(r"selp\.u32 (%r\d+), 16, 0, %p\d+;", r"mov.u32 \1, 16;", t)
    return re.sub(r"selp\.b64 (%rd\d+), (%rd\d+), %rd\d+, %p\d+;", r"mov.b64 \1, \2;", t)


def _mut_drop_mma(t):
    lines = t.splitlines()
    i = next(i for i, l in enumerate(lines) if l.strip().startswith("mma.sync"))
    del lines[i]
    return "\n".join(lines)


MUTS = {"kswap": _mut_kswap, "wait": _mut_wait, "barrier": _mut_barrier, "addr": _mut_addr,
        "fp": _mut_fp, "init": _mut_init, "instr": _mut_instr, "bounds": _mut_bounds,
        "zerofill": _mut_zerofill, "drop_mma": _mut_drop_mma}


@pytest.mark.parametrize("mut", sorted(MUTS))
def test_validator_catches_seeded_miscompiles(mut):
    cfg, t = _ptx("large", "kn")
    bad = MUTS[mut](t)
    assert bad != t
    with pytest.raises(ValidationError):
        gemm_validate.check(bad, cfg, "float16", "kn", "float16")


def test_unsupported_configs_raise():
    with pytest.raises(Unsupported):
        gemm.generate(gemm.GemmConfig(128, 128, 16, 2, 2, 3), "float16", "kn", "float16", "sm_89")
    with pytest.raises(Unsupported):
        gemm.generate(gemm.GemmConfig(128, 48, 32, 2, 1, 3), "float16", "kn", "float16", "sm_89")
    with pytest.raises(Unsupported):
        gemm.generate(gemm.CONFIGS["large"], "float32", "kn", "float32", "sm_89")


def test_order_is_not_a_schedule_parameter():
    """Nothing in ORDER names a schedule parameter, and the declared order text in the PTX is the
    same for every config (the validator checks each config against this one order)."""
    texts = set()
    for cfg in gemm.CONFIGS.values():
        t = gemm.generate(cfg, "float16", "kn", "float16", "sm_89")
        texts.add(re.search(r"// declared order: (.*)", t).group(1))
    assert len(texts) == 1
    assert "BM" not in str(gemm.ORDER) and "stages" not in str(gemm.ORDER)


@pytest.mark.parametrize("arch,dt", [("sm_89", "float16"), ("sm_120", "float16"),
                                     ("sm_89", "bfloat16"), ("sm_120", "bfloat16")])
def test_spec_within_float64_bound(arch, dt):
    """The spec bits of ORDER against the float64 product: |spec - exact| <= the chain bound
    (one float32 rounding per k step plus the unit's alignment loss, a loose 2^-21 per step of
    the step's absolute sum)."""
    from truestar.lumen.types import round_to
    rng = np.random.default_rng(3)
    fmt = gemm.DTYPES[dt]
    M, N, K = 7, 9, 200
    a = round_to(fmt, rng.standard_normal((M, K)), "rne")
    b = round_to(fmt, rng.standard_normal((K, N)), "rne")
    got = gemm.spec(a, b, arch, dt, "kn", "float32")
    exact = a @ b
    absum = np.abs(a) @ np.abs(b)
    steps = -(-K // 16)
    assert np.all(np.abs(got - exact) <= steps * 2.0 ** -21 * absum + 1e-30)
    # nk layout is the same product
    got2 = gemm.spec(a, b.T.copy(), arch, dt, "nk", "float32")
    assert np.array_equal(got, got2)


def test_record_names_the_chips_with_same_bits():
    assert "sm_89" in mma.same_bits_archs("sm_80", "f16")
    assert "sm_120" in mma.same_bits_archs("sm_90", "bf16")


# ---------------------------------------------------------------- the fragment pipeline (12-04)

FRAGPIPE = [gemm.GemmConfig(128, 128, 32, 2, 2, 3, fragpipe=True), gemm.GemmConfig(64, 64, 64, 2, 2, 2, fragpipe=True),
            gemm.GemmConfig(16, 64, 64, 1, 2, 4, fragpipe=True)]


@pytest.mark.parametrize("cfg", FRAGPIPE, ids=str)
@pytest.mark.parametrize("bl", ["kn", "nk"])
@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
def test_fragment_pipeline_validates(cfg, bl, dt):
    """Fragments of step kk + 1 read before the mmas of kk, the next tile's barrier before the last
    step: the same declared chain (validator, ragged K, the K < BK tail path too)."""
    ptx = gemm.generate(cfg, dt, bl, dt, "sm_89")
    gemm_validate.check(ptx, cfg, dt, bl, dt)
    gemm_validate.check(ptx, cfg, dt, bl, dt, sizes=(cfg.BM, cfg.BN, cfg.BK - 8))


def _drop_line(ptx, i):
    lines = ptx.split("\n")
    return "\n".join(x for j, x in enumerate(lines) if j != i)


@pytest.mark.parametrize("what", ["first barrier", "loop barrier", "loop wait"])
def test_fragment_pipeline_miscompiles_are_rejected(what):
    cfg = FRAGPIPE[0]
    ptx = gemm.generate(cfg, "float16", "nk", "float16", "sm_89")
    lines = ptx.split("\n")
    bars = [i for i, x in enumerate(lines) if "bar.sync" in x]
    waits = [i for i, x in enumerate(lines) if f"cp.async.wait_group {cfg.stages - 2};" in x]
    if what == "first barrier":
        bad = _drop_line(ptx, bars[0])
    elif what == "loop barrier":
        bad = _drop_line(ptx, bars[1])
    else:
        bad = "\n".join(x.replace(f"wait_group {cfg.stages - 2}", f"wait_group {cfg.stages - 1}") if j == waits[1]
                        else x for j, x in enumerate(lines))
    with pytest.raises(ValidationError):
        gemm_validate.check(bad, cfg, "float16", "nk", "float16")


def test_fragment_pipeline_off_keeps_the_kernel_and_its_keys():
    """fragpipe defaults off: the PTX, str and repr of every existing schedule are unchanged (they key
    the disk caches and the autotune records)."""
    c = gemm.GemmConfig(128, 128, 32, 2, 2, 4)
    assert repr(c) == "GemmConfig(BM=128, BN=128, BK=32, WM=2, WN=2, stages=4, group_m=8)"
    assert str(c) == "BM128_BN128_BK32_W2x2_S4_G8"
    on = gemm.GemmConfig(128, 128, 32, 2, 2, 4, fragpipe=True)
    assert str(on).endswith("_F") and "fragpipe=True" in repr(on)
    ptx = gemm.generate(c, "float16", "kn", "float16", "sm_89")
    loop = ptx.split("LUMEN_LOOP:")[1].split("\n")
    assert "cp.async.wait_group 2;" in loop[1] and "bar.sync 0;" in loop[2]
    assert ptx.count("bar.sync") == 2
    with pytest.raises(Unsupported):
        gemm.GemmConfig(64, 64, 48, 2, 2, 3, fragpipe=True).check("nk")
