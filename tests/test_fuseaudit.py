"""lumen.fuseaudit (roadmap 05-35): the machine code of a Lumen kernel keeps only the fused multiply
adds its PTX spelled.

Unit tests on written PTX and disassembly text run everywhere. The assembler tests need a ptxas and
nvdisasm (or cuobjdump) but no GPU: a kernel whose multiply and add the assembler is allowed to
contract (no .rn, --fmad=true) is refused (the planted contraction), the same kernel with .rn and
--fmad=false passes, an explicit fma passes with its count, and a looping strict fma chain is judged
through its split copy."""

import os
import re
import subprocess
import tempfile

import pytest

from truestar.lumen import fuseaudit as FA
from truestar.lumen.errors import LumenError

HEAD = ".version 7.8\n.target sm_80\n.address_size 64\n"


def _kernel(body: str, regs: str = "") -> str:
    return (HEAD + ".visible .entry k(.param .u64 p)\n{\n  .reg .f32 %f<8>;\n  .reg .b64 %rd<4>;\n"
            "  .reg .pred %p<2>;\n  .reg .b32 %r<4>;\n" + regs +
            "  ld.param.u64 %rd1, [p];\n  cvta.to.global.u64 %rd2, %rd1;\n"
            "  ld.global.f32 %f1, [%rd2];\n  ld.global.f32 %f2, [%rd2+4];\n  ld.global.f32 %f3, [%rd2+8];\n"
            + body + "  st.global.f32 [%rd2+12], %f4;\n  ret;\n}\n")


MULADD = "  mul.f32 %f5, %f1, %f2;\n  add.f32 %f4, %f5, %f3;\n"
MULADD_RN = "  mul.rn.f32 %f5, %f1, %f2;\n  add.rn.f32 %f4, %f5, %f3;\n"
FMA = "  fma.rn.f32 %f4, %f1, %f2, %f3;\n"
LOOP = ("  mov.u32 %r1, 0;\n  mov.f32 %f4, %f3;\n$L_top:\n  fma.rn.f32 %f4, %f1, %f2, %f4;\n"
        "  add.u32 %r1, %r1, 1;\n  setp.lt.u32 %p1, %r1, 64;\n  @%p1 bra $L_top;\n")


# ------------------------------------------------------------------ PTX and SASS counting

def test_ptx_census_counts_float_fused_ops_by_kind_and_ignores_integer_mad_and_comments():
    t = ("  fma.rn.f32 %f1, %f2, %f3, %f4;\n  fma.rn.ftz.f32 %f1, %f2, %f3, %f4;\n"
         "  fma.rn.f32x2 %rd1, %rd2, %rd3, %rd1;\n  mad.rn.f64 %fd1, %fd2, %fd3, %fd4;\n"
         "  fma.rn.f16x2 %r1, %r2, %r3, %r4;\n  fma.rn.bf16 %h1, %h2, %h3, %h4;\n"
         "  mad.lo.s32 %r1, %r2, %r3, %r4;\n  // fma.rn.f32 %f1, %f2, %f3, %f4;\n"
         "  /* fma.rn.f64 %fd1, %fd2, %fd3, %fd4; */\n")
    c = FA.ptx_census(t)
    assert c["fused"] == {"f32": 4, "f16": 2, "f64": 1}
    assert c["expand"] == [] and c["loops"] is False


def test_ptx_census_marks_expanding_ops_and_back_branches():
    c = FA.ptx_census("  div.rn.f32 %f1, %f2, %f3;\n  rsqrt.approx.ftz.f32 %f1, %f2;\n  div.u32 %r1, %r2, %r3;\n")
    assert c["expand"] == ["f32"]
    assert FA.ptx_census("  rsqrt.approx.ftz.f32 %f1, %f2;\n  sqrt.rn.f64 %fd1, %fd2;\n")["expand"] == ["f64"]
    assert FA.ptx_census(LOOP)["loops"] is True
    assert FA.ptx_census("  @%p1 bra $L_end;\n  add.rn.f32 %f1, %f1, %f2;\n$L_end:\n")["loops"] is False


SASS = """
        /*0040*/                   FFMA R5, R2, R3, R4 ;
        /*0050*/              @!P0 FFMA.FTZ R6, R2, R3, R4 ;
        /*0060*/                   HFMA2.MMA R7, -RZ, RZ, 1.875, 0 ;
        /*0070*/                   HFMA2 R8, R2, R3, R4 ;
        /*0080*/                   FFMA2 R10, R2.F32x2.HI_LO, R4.F32, R6.F32x2.HI_LO ;
        /*0090*/                   DFMA R12, R2, R4, R6 ;
        /*00a0*/                   IMAD R1, R2, R3, R4 ;
        /*00b0*/                   FMUL R1, R2, R3 ;
"""


def test_sass_census_counts_lanes_and_skips_constant_writes():
    assert FA.sass_census(SASS) == {"f32": 4, "f16": 1, "f64": 1}


@pytest.mark.parametrize("ptx,sass,loops,expand,want", [
    (0, 1, False, [], "unexplained"),      # nothing in the PTX can make it
    (0, 1, True, [], "unexplained"),       # loops do not explain a fused op the PTX never spells
    (1, 2, False, [], "unexplained"),      # straight line: more than spelled
    (2, 1, False, [], "ok"),               # one folded away
    (1, 4, True, [], "uncounted"),         # may be unrolled, no split copy given
    (0, 3, False, ["f32"], "uncounted"),   # division or square root sequences
])
def test_verdict_rules(ptx, sass, loops, expand, want):
    p = {"fused": {"f32": ptx, "f16": 0, "f64": 0}, "expand": expand, "loops": loops}
    s = {"f32": sass, "f16": 0, "f64": 0}
    assert FA.verdict(p, s)["f32"] == want


def test_verdict_judges_a_looping_kind_through_the_split_copy():
    p = {"fused": {"f32": 1, "f16": 0, "f64": 0}, "expand": [], "loops": True}
    s = {"f32": 4, "f16": 0, "f64": 0}
    assert FA.verdict(p, s, {"f32": 0, "f16": 0, "f64": 0})["f32"] == "ok"
    assert FA.verdict(p, s, {"f32": 1, "f16": 0, "f64": 0})["f32"] == "unexplained"


def test_split_fused_writes_every_rn_fma_as_mul_plus_add_and_keeps_predicates():
    t = ("  fma.rn.f32 %f4, %f1, 0f3F800000, %f4;\n  @%p1 mad.rn.f64 %fd1, %fd2, %fd3, %fd4;\n"
         "  fma.rn.f32x2 %rd1, %rd2, %rd3, %rd1;\n  fma.rn.f16 %h1, %h2, %h3, %h4;\n")
    out = FA.split_fused(t)
    assert FA.ptx_census(out)["fused"] == {"f32": 0, "f16": 1, "f64": 0}
    assert "mul.rn.f32 %fa_t, %f1, 0f3F800000; add.rn.f32 %f4, %fa_t, %f4;" in out
    assert "@%p1 mul.rn.f64 %fa_t, %fd2, %fd3; @%p1 add.rn.f64 %fd1, %fa_t, %fd4;" in out
    assert ".reg .b64 %fa_t; mul.rn.f32x2" in out


# ------------------------------------------------------------------ with a real assembler (no GPU)

def _ptxas():
    if os.environ.get("TRUESTAR_PTXAS") and os.path.isfile(os.environ["TRUESTAR_PTXAS"]):
        return os.environ["TRUESTAR_PTXAS"]
    from truestar.lumen import gemm
    pa = gemm.ptxas()
    if pa is not None:
        return pa[0]
    c = FA._candidates("ptxas")
    return c[0] if c else None


def _cubin(ptx: str, *flags: str, arch: str = "sm_80") -> bytes:
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "k.ptx"), os.path.join(d, "k.cubin")
        with open(src, "w") as f:
            f.write(ptx)
        subprocess.run([_ptxas(), f"-arch={arch}", *flags, src, "-o", dst], check=True, capture_output=True)
        with open(dst, "rb") as f:
            return f.read()


tools = pytest.mark.skipif(not (_ptxas() and FA.disassembler()), reason="needs ptxas and nvdisasm or cuobjdump")


@tools
def test_a_contraction_the_ptx_did_not_spell_is_refused():
    """Planted: a plain mul and add (no .rn) under --fmad=true, which the assembler contracts into
    one FFMA. Fails before 05-35 (nothing looked at the machine code)."""
    text = _kernel(MULADD)
    img = _cubin(text, "-O3", "--fmad=true")
    rec = FA.audit(text, img)
    assert rec["sass"]["f32"] == 1 and rec["ptx"]["f32"] == 0 and rec["unexplained"] == ["f32"]
    with pytest.raises(LumenError) as e:
        FA.check(text, img, "planted")
    assert e.value.code == "TS1605" and "1 fused multiply add lanes of kind f32" in str(e.value)


@tools
def test_rn_and_fmad_false_keep_the_multiply_and_add_apart():
    text = _kernel(MULADD_RN)
    rec = FA.check(text, _cubin(text, "-O3", "--fmad=false"))
    assert rec["sass"]["f32"] == 0 and rec["verdict"]["f32"] == "ok"


@tools
def test_an_explicit_fma_is_explained_by_its_count():
    text = _kernel(FMA)
    rec = FA.check(text, _cubin(text, "-O3", "--fmad=false"))
    assert rec["ptx"]["f32"] == 1 and rec["sass"]["f32"] == 1 and rec["verdict"]["f32"] == "ok"


@tools
def test_a_looping_fma_chain_is_judged_through_its_split_copy():
    text = _kernel(LOOP)
    good = lambda t: _cubin(t, "-O3", "--fmad=false")           # noqa: E731
    rec = FA.check(text, good(text), reassemble=good)
    assert rec["loops"] and rec["split_sass"]["f32"] == 0 and rec["verdict"]["f32"] == "ok"
    assert FA.audit(text, good(text))["verdict"]["f32"] == "uncounted"     # without the copy
    # an assembler that contracts .rn ops (planted: the copy assembled with --fmad=true and no .rn)
    bad = lambda t: _cubin(t.replace("mul.rn.f32", "mul.f32").replace("add.rn.f32", "add.f32"),  # noqa: E731
                           "-O3", "--fmad=true")
    rec = FA.audit(text, good(text), reassemble=bad)
    assert rec["split_sass"]["f32"] > 0 and rec["unexplained"] == ["f32"]


PACKED = (".version 8.7\n.target sm_120\n.address_size 64\n.visible .entry k(.param .u64 p)\n{\n"
          "  .reg .b64 %rd<12>;\n  ld.param.u64 %rd1, [p];\n  cvta.to.global.u64 %rd2, %rd1;\n"
          "  ld.global.b64 %rd3, [%rd2];\n  ld.global.b64 %rd4, [%rd2+8];\n  ld.global.b64 %rd5, [%rd2+16];\n"
          "  ld.global.b64 %rd6, [%rd2+24];\n  mul.rn.f32x2 %rd7, %rd3, %rd4;\n  mul.rn.f32x2 %rd8, %rd5, %rd6;\n"
          "  add.rn.f32x2 %rd9, %rd7, %rd8;\n  st.global.b64 [%rd2+32], %rd9;\n  ret;\n}\n")


@tools
def test_the_packed_contraction_of_real_assemblers_is_refused():
    """Not planted: the measured assembler fault (fpstrict.py, ptxas 12.8.93 to 13.0.88 on sm_100 and
    later) contracts a packed .rn multiply into the packed .rn add that reads it, under --fmad=false.
    Whatever this machine's ptxas does, the audit's verdict follows the machine code: a contraction
    is refused, none passes."""
    try:
        img = _cubin(PACKED, "-O3", "--fmad=false", arch="sm_120")
    except subprocess.CalledProcessError:
        pytest.skip("this ptxas does not assemble sm_120 packed float32")
    rec = FA.audit(PACKED, img)
    assert rec["ptx"]["f32"] == 0
    out = subprocess.run([_ptxas(), "--version"], capture_output=True, text=True).stdout
    m = re.search(r"V(\d+)\.(\d+)\.(\d+)", out)
    if m and (12, 8, 93) <= tuple(int(x) for x in m.groups()) <= (13, 0, 88):
        # measured 2026-12-16 with ptxas 12.9.86 (Triton 3.9.0's), no GPU: FMUL R13, R8, R10 then
        # FFMA R4, R4, R6, R13 for each half
        assert rec["sass"]["f32"] == 2, rec
    if rec["sass"]["f32"]:
        assert rec["unexplained"] == ["f32"]
        with pytest.raises(LumenError):
            FA.check(PACKED, img)
    else:
        assert rec["verdict"]["f32"] == "ok"


@tools
def test_lumen_assemble_records_the_audit(monkeypatch):
    from truestar.lumen import gemm
    monkeypatch.setenv("TRUESTAR_LUMEN_DISK_CACHE", "0")
    monkeypatch.setattr(gemm, "_PTXAS", (_ptxas(), "test"))
    img, info = gemm._assemble(_kernel(MULADD_RN), "sm_80", gemm.ptxas())
    assert info["fma_audit"] == "f32:ok,f16:ok,f64:ok"
