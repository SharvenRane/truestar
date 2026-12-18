"""Lumen on AMD, P0 (ROADMAP 06-05 and 06-06), all on the CPU: Kiln's IR text is deterministic, keeps
the IR rules, and computes the spec emulator's bits when interpreted (irsim, wave32 and wave64);
with the pinned ROCm LLVM present it compiles for CDNA3, CDNA4, RDNA3 and RDNA4 targets, the kernel
descriptors carry IEEE denormals, round to nearest and the IEEE mode bit, and the ISA sieve passes the
emitted code and catches each seeded violation. Nothing runs on an AMD GPU."""

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

from truestar import kernel as K
from truestar.lumen import ptx, spec
from truestar.lumen.amd import corpus, elfread, hip, irsim, kiln, sieve, toolchain
from truestar.lumen.errors import LumenError, Unsupported

TS = ptx.TileSchedule


# ------------------------------------------------------------------ programs (truestar.lumen.amd.corpus)

# The case set, the inputs, the launch record and the device rule spec live in corpus.py, so the CPU
# tests, the corpus builder and the device check read one list.
_prog = corpus.prog
_mn = corpus._mn
case_affine, case_copy, case_transposed = corpus.case_affine, corpus.case_copy, corpus.case_transposed
case_rowreduce, case_layernorm, case_rmsnorm = corpus.case_rowreduce, corpus.case_layernorm, corpus.case_rmsnorm
case_rows3, case_softmax = corpus.case_rows3, corpus.case_softmax
CASES = corpus.CASES
TARGETS = corpus.TARGETS
ESIZE_NP = corpus.ESIZE_NP
_inputs = corpus.make_inputs
_to_bits, _from_bits = corpus.to_bits, corpus.from_bits
run_ir = corpus.run_ir
_unit_spec = corpus.unit_spec
_same_bits = corpus.same_bits
_case_env = corpus.case_env
_PtxMaxMinNumpy = corpus.PtxMaxMinNumpy
_round_keeping_zero_sign = corpus.round_keeping_zero_sign


@pytest.fixture
def device_rule_spec():
    """The spec emulator with the two device rules (max/min signed zeros, narrow zero signs)."""
    with corpus.device_rule_spec() as s:
        yield s


# ------------------------------------------------------------------ IR text


def test_native_approximations_are_refused():
    P = case_softmax()
    S = TS("single", 2, 128, 4, 1)
    with pytest.raises(Unsupported, match="TS1601"):
        kiln.emit(P, S, "gfx942")


def test_unknown_target_is_refused():
    with pytest.raises(Unsupported, match="TS1600"):
        kiln.emit(case_copy("float32"), TS("pointwise", 8, 64, 2, 2), "gfx906")


@pytest.mark.parametrize("name,build,S,sizes", CASES, ids=[c[0] for c in CASES])
def test_ir_is_deterministic_and_keeps_the_ir_rules(name, build, S, sizes):
    for gfx in TARGETS:
        a = kiln.emit(build(), S, gfx, _unit_spec(build()))
        b = kiln.emit(build(), S, gfx, _unit_spec(build()))
        assert a == b
        assert sieve.check_ir(a, gfx) == []
        assert "fptrunc" not in a and "fmuladd" not in a and "!fpmath" not in a
        assert ("amdgpu-ieee" in a) == kiln.target(gfx).ieee_bits


def test_ir_is_the_same_across_processes_and_hash_seeds():
    """The text depends on nothing a process varies (hash seed, ids): two fresh interpreters with
    different hash seeds print the same digest for every case and target."""
    code = ("import hashlib, sys; sys.path.insert(0, %r); import test_lumen_amd as t\n"
            "h = hashlib.sha256()\n"
            "for name, build, S, sizes in t.CASES:\n"
            "    for g in t.TARGETS:\n"
            "        h.update(t.kiln.emit(build(), S, g, t._unit_spec(build())).encode())\n"
            "print(h.hexdigest())") % os.path.dirname(os.path.abspath(__file__))
    outs = set()
    for seed in ("1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        outs.add(p.stdout.strip())
    assert len(outs) == 1 and len(outs.pop()) == 64


def test_ir_layer_catches_seeded_violations():
    name, build, S, sizes = CASES[0]
    text = kiln.emit(build(), S, "gfx942", _unit_spec(build()))
    assert sieve.check_ir(text, "gfx942") == []
    seeds = {
        "fast-math-flag": text.replace("= fadd float", "= fadd contract float", 1),
        "fpmath-metadata": text.replace("\n  ret void", "\n  %zz = fdiv float 1.0, 3.0, !fpmath !0\n  ret void", 1)
        + "!0 = !{float 2.5}\n",
        "approximate-or-target-math": text.replace(
            "\n  ret void", "\n  %zz = call float @llvm.exp2.f32(float 1.0)\n  ret void", 1),
        "atomic": text.replace(
            "\n  ret void", "\n  %zz = atomicrmw fadd ptr addrspace(1) %p_o0, float 1.0 monotonic\n  ret void", 1),
        "fptrunc": text.replace("\n  ret void", "\n  %zz = fptrunc float 1.0 to half\n  ret void", 1),
        "denormal-mode": text.replace("denormal_fpenv(ieee|ieee, float: ieee|ieee)",
                                      "denormal_fpenv(ieee|ieee, float: preservesign|preservesign)"),
        "ieee-mode": text.replace(' "amdgpu-ieee"="true"', ""),
        "unsafe-function-attribute": text.replace('"uniform-work-group-size"="true"',
                                                  '"uniform-work-group-size"="true" "unsafe-fp-math"="true"'),
    }
    for rule, bad in seeds.items():
        assert bad != text, rule
        got = {f.rule for f in sieve.check_ir(bad, "gfx942")}
        assert rule in got, (rule, got)
    # the older string attributes are read too
    old = text.replace("denormal_fpenv(ieee|ieee, float: ieee|ieee)", kiln.denormal_attr("strings"))
    assert sieve.check_ir(old, "gfx942") == []
    assert {f.rule for f in sieve.check_ir(old.replace('"denormal-fp-math-f32"="ieee,ieee"',
                                                       '"denormal-fp-math-f32"="preserve-sign,preserve-sign"'),
                                           "gfx942")} == {"denormal-mode"}


def test_ir_asks_counts_only_flagless_forms():
    assert sieve.ir_asks("%a = fdiv float %x, %y\n%b = call float @llvm.sqrt.f32(float %a)") == {"fdiv", "sqrt"}
    assert sieve.ir_asks("%a = fdiv arcp float %x, %y\n%b = call afn float @llvm.sqrt.f32(float %a)") == set()
    assert sieve.ir_asks("%c = call float @llvm.fma.f32(float %a, float %b, float %c)") == {"fma"}
    assert sieve.ir_asks("%q = sdiv i32 %r, %S_s1") == {"idiv"}
    assert sieve.ir_asks("%q = sdiv i32 %r, 4") == set()
    # an fma form with only a division asked needs the division expansion beside it
    assert {f.rule for f in sieve.check_isa("\tv_fma_f32 v0, v1, v2, v3\n", "gfx942", {"fdiv"})} == {"fused-multiply-add"}
    assert sieve.check_isa("\tv_fma_f32 v0, v1, v2, v3\n\tv_div_fixup_f32 v0, v1, v2, v3\n", "gfx942", {"fdiv"}) == []


# ------------------------------------------------------------------ the IR computes the spec bits


@pytest.mark.parametrize("wave", [32, 64])
@pytest.mark.parametrize("name,build,S,sizes", CASES, ids=[c[0] for c in CASES])
def test_ir_computes_the_spec_emulator_bits(name, build, S, sizes, wave, device_rule_spec):
    P = build()
    text = kiln.emit(P, S, "gfx1103" if wave == 32 else "gfx942", _unit_spec(P))
    env = _case_env(P, sizes)
    rng = np.random.default_rng(abs(hash(name)) % 1000 + wave)
    inputs = _inputs(P, env, rng, nan_frac=0.01 if "max" in name or "min" in name else 0.0)
    want, exact = spec.emulate(P, inputs, env)     # emit set the schedule's tree on P
    assert exact
    got = run_ir(P, S, text, env, inputs, wave)
    for o in P.outputs:
        ok, bad = _same_bits(got[o.name], want[o.name])
        assert ok, f"{name} wave{wave}: {bad} of {got[o.name].size} outputs differ from spec.emulate"


def test_transposed_buffer_uses_its_strides(device_rule_spec):
    """No unit stride specialization: every stride is a kernel argument (the transposed case reads
    the lane axis with stride M)."""
    name, build, S, sizes = next(c for c in CASES if c[0] == "transposed")
    P = build()
    text = kiln.emit(P, S, "gfx942", {})
    assert "%st_b0_0" in text and "%st_b0_1" in text
    env = _case_env(P, sizes)
    inputs = _inputs(P, env, np.random.default_rng(7))
    want, _ = spec.emulate(P, inputs, env)
    got = run_ir(P, S, text, env, inputs, 64)
    for o in P.outputs:
        assert _same_bits(got[o.name], want[o.name])[0]


def test_max_and_min_keep_nan_and_order_signed_zeros():
    """Kiln's max and min are the PTX max.NaN / min.NaN rule: NaN in, NaN out, and +0.0 above -0.0
    in either operand order."""
    M, N, i, j, _ = _mn()
    a = K.buffer("a", (M, N)); b = K.buffer("b", (M, N))
    P = _prog(K.kernel("mm", [K.output("hi", (i, j), K.maximum(a[i, j], b[i, j])),
                              K.output("lo", (i, j), K.minimum(a[i, j], b[i, j]))]))
    S = TS("pointwise", 1, 32, 1, 1)
    text = kiln.emit(P, S, "gfx942", _unit_spec(P))
    av = np.array([[0.0, -0.0, np.nan, 1.0, np.nan, -np.inf, 2.0, -0.0]], np.float32)
    bv = np.array([[-0.0, 0.0, 1.0, np.nan, np.nan, 3.0, 2.0, -0.0]], np.float32)
    names = [n for n, _, _ in P.inputs]
    env = _case_env(P, {"M": 1, "N": 8})
    got = run_ir(P, S, text, env, dict(zip(names, (av, bv))), 64)
    hi, lo = (got[o.name][0] for o in P.outputs)
    np.testing.assert_array_equal(np.signbit(hi[:2]), [False, False])
    np.testing.assert_array_equal(np.signbit(lo[:2]), [True, True])
    assert np.isnan(hi[2:5]).all() and np.isnan(lo[2:5]).all()
    assert hi[5] == 3.0 and lo[5] == -np.inf and hi[6] == 2.0 and np.signbit(hi[7]) and np.signbit(lo[7])


def _rounding_patterns(rng, n):
    """Every exponent with mantissas at and around each rounding boundary of float16 and bfloat16,
    all specials, and n random bit patterns."""
    e = np.arange(256, dtype=np.uint32) << 23
    m = np.array([0, 1, 2, 0xFFF, 0x1000, 0x1001, 0x1FFF, 0x2000, 0x3000, 0x7FFF, 0x8000, 0x8001, 0xFFFF,
                  0x10000, 0x18000, 0x7FE000, 0x7FEFFF, 0x7FF000, 0x7FF001, 0x7FFFFF, 0x400000, 0x200000],
                 dtype=np.uint32)
    for k in range(1, 23):          # every tie position of a subnormal float16 result
        m = np.concatenate([m, np.array([1 << k, (1 << k) - 1, (1 << k) + 1, 3 << (k - 1)], np.uint32) & 0x7FFFFF])
    grid = (e[:, None] | m[None, :]).reshape(-1)
    pats = np.concatenate([grid, grid | 0x80000000, rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32)])
    return pats


def _round_check(dt, pats):
    P = case_copy(dt)
    S = TS("pointwise", 8, 64, 2, 2)
    text = kiln.emit(P, S, "gfx942", _unit_spec(P))
    N = 1024
    M = -(-pats.size // N)
    x = np.zeros(M * N, np.uint32)
    x[:pats.size] = pats
    xf = x.view(np.float32).reshape(M, N)
    env = _case_env(P, {"M": M, "N": N})
    got = run_ir(P, S, text, env, {P.inputs[0][0]: xf}, 64)[P.outputs[0].name].reshape(-1)
    want, _ = spec.emulate(P, {P.inputs[0][0]: xf}, env)
    want = want[P.outputs[0].name].reshape(-1)
    ok, bad = _same_bits(got, want)
    assert ok, f"{dt}: {bad} patterns round differently from numpy / types.round_to"
    with np.errstate(all="ignore"):
        if dt == "float16":           # independent of the spec: numpy's own float32 -> float16
            ref = xf.reshape(-1).astype(np.float16).astype(np.float64)
            assert _same_bits(got, ref)[0]


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
def test_integer_rounding_of_narrow_stores(dt, device_rule_spec):
    _round_check(dt, _rounding_patterns(np.random.default_rng(11), 1 << 18))


@pytest.mark.skipif(os.environ.get("TRUESTAR_KILN_FULL_SWEEP") != "1", reason="all 2^32 patterns: TRUESTAR_KILN_FULL_SWEEP=1")
@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
def test_integer_rounding_full_sweep(dt, device_rule_spec):
    step = 1 << 24
    for lo in range(0, 1 << 32, step):
        _round_check(dt, np.arange(lo, lo + step, dtype=np.uint64).astype(np.uint32))


def test_integer_widening_of_every_float16():
    """All 65536 float16 patterns load through Kiln's integer widening (no fpext) and store as float32
    equal to numpy's exact float16 -> float32 conversion (NaNs as NaNs)."""
    M, N, i, j, _ = _mn()
    x = K.buffer("x", (M, N), "float16")
    P = _prog(K.kernel("wd", [K.output("y", (i, j), x[i, j] * 1.0)]))
    S = TS("pointwise", 8, 64, 2, 2)
    text = kiln.emit(P, S, "gfx942", _unit_spec(P))
    assert "fpext" not in text
    xs = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.float16).reshape(64, 1024)
    env = _case_env(P, {"M": 64, "N": 1024})
    got = run_ir(P, S, text, env, {P.inputs[0][0]: xs}, 64)[P.outputs[0].name]
    assert _same_bits(got, xs.astype(np.float64))[0]


def test_isa_layer_fails_closed_on_unlisted_float_ops():
    dis = "\tv_med3_f32 v0, v1, v2, v3\n\tv_fma_mix_f32 v0, v1, v2, v3 op_sel_hi:[1,0,0]\n\tv_add_f32_e32 v0, v1, v2\n"
    rules = {f.rule: f.text for f in sieve.check_isa(dis, "gfx942", {"fma", "fdiv", "sqrt"})}
    assert rules == {"unlisted-float-op": "v_med3_f32", "mixed-precision-fma": "v_fma_mix_f32"}
    # scalar ALU float forms (GFX12) take the vector rules
    rules = {f.rule: f.text for f in sieve.check_isa("\tv_s_exp_f32 s0, s1\n\ts_fmac_f32 s0, s1, s2\n\ts_add_f32 s0, s1, s2\n",
                                                     "gfx1201", set())}
    assert rules == {"approximate-transcendental": "v_s_exp_f32", "fused-multiply-add": rules.get("fused-multiply-add")}
    assert rules["fused-multiply-add"].startswith("s_fmac_f32")
    # VOPD pairs are split into their single issue names
    assert sieve.mnemonics("\tv_dual_fmac_f32 v0, v1, v2 :: v_dual_mov_b32 v3, v4\n") == ["v_fmac_f32", "v_mov_b32"]
    assert {f.rule for f in sieve.check_isa("\tv_dual_fmac_f32 v0, v1, v2 :: v_dual_mov_b32 v3, v4\n", "gfx1103",
                                            set())} == {"fused-multiply-add"}


def test_irsim_refuses_divergence_outside_masked_stores():
    text = kiln.emit(case_copy("float32"), TS("pointwise", 1, 32, 1, 1), "gfx942")
    bad = text.replace("br i1 %t", "br i1 %t", 1)
    fn = irsim.parse(bad)
    first = next(b for b in fn.order if b.startswith("st"))
    fn.blocks[first].insert(0, "%zz = fadd float 1.0, 2.0")
    with pytest.raises(irsim.SimError, match="masked store"):
        M_ = irsim.Machine(fn, {"p_b0": np.zeros(64, np.uint32), "p_o0": np.zeros(64, np.uint32),
                                "st_b0_0": 32, "st_b0_1": 1, "st_o0_0": 32, "st_o0_1": 1, "S_s0": 2, "S_s1": 20,
                                "ROWS": 2, "LANES": 20}, (2, 1), 64)
        M_.run()


# ------------------------------------------------------------------ compiled with the pinned ROCm LLVM


def _toolchain():
    try:
        return toolchain.find(strict=True)
    except LumenError as e:
        pytest.skip(f"pinned ROCm LLVM not here: {e}")


def test_toolchain_is_the_pin():
    tc = _toolchain()
    assert toolchain.PIN.llvm_commit in tc.version_text
    assert toolchain.major_version(tc) == 24
    assert all(len(h) == 64 for h in tc.hashes.values())
    if tc.codegen == "clang":       # backend only: no middle end passes, no device library linked in
        cmd = tc._codegen_cmd("gfx942", "k.ll", "k.o", False)
        assert {"-nogpulib", "--no-default-config", "-disable-llvm-passes"} <= set(cmd)


@pytest.mark.parametrize("gfx", TARGETS)
def test_every_case_compiles_and_passes_the_sieve(gfx):
    tc = _toolchain()
    t = kiln.target(gfx)
    for name, build, S, sizes in CASES:
        P = build()
        text = kiln.emit(P, S, gfx, _unit_spec(P))
        b = tc.build(text, gfx)
        f = sieve.check_build(b)
        assert sieve.errors(f) == [], (name, gfx, [str(x) for x in f])
        (kd,) = b.descriptors.values()
        assert (kd.denorm_mode_32, kd.denorm_mode_16_64, kd.round_mode_32, kd.round_mode_16_64) == (3, 3, 0, 0)
        assert kd.ieee_mode == (1 if t.ieee_bits else 0) and kd.fp16_ovfl == 0
        assert kd.wave32 == (1 if t.wave == 32 else 0)
        # llvm-objdump's own decoding of the descriptor agrees with elfread
        assert ".amdhsa_float_denorm_mode_32 3" in b.kd_disasm
        assert ".amdhsa_float_denorm_mode_16_64 3" in b.kd_disasm
        assert ".amdhsa_float_round_mode_32 0" in b.kd_disasm
        if t.ieee_bits:
            assert ".amdhsa_ieee_mode 1" in b.kd_disasm
        if t.wave == 32:
            assert ".amdhsa_wavefront_size32 1" in b.kd_disasm
        mn = set(sieve.mnemonics(b.disasm))
        assert not any(m.startswith(("v_mad_f32", "v_mac_f32", "v_fma_mix", "v_cvt_f16_f32", "v_exp", "v_log"))
                       for m in mn), (name, gfx)
        if "fma" not in sieve.ir_asks(text) and not ({"fdiv", "sqrt"} & sieve.ir_asks(text)):
            assert not any(m.startswith(("v_fma", "v_fmac", "v_pk_fma")) for m in mn), (name, gfx)


def test_compiled_bytes_are_deterministic():
    tc = _toolchain()
    name, build, S, sizes = CASES[0]
    for gfx in ("gfx942", "gfx1103"):
        text = kiln.emit(build(), S, gfx, _unit_spec(build()))
        a, b = tc.build(text, gfx), tc.build(text, gfx)
        assert hashlib.sha256(a.hsaco).hexdigest() == hashlib.sha256(b.hsaco).hexdigest()


_SEED_HEAD = 'target triple = "amdgcn-amd-amdhsa"\n\n'
_SEED_ATTR = ('attributes #0 = {{ "amdgpu-flat-work-group-size"="64,64" {den}{ieee} }}\n')


def _seed(body, decls="", den="denormal_fpenv(ieee|ieee, float: ieee|ieee)", ieee=' "amdgpu-ieee"="true"', extra=""):
    return (_SEED_HEAD + "define amdgpu_kernel void @seeded(ptr addrspace(1) %p, float %a, float %b, float %c) #0 {\n"
            "entry:\n  %i = call i32 @llvm.amdgcn.workitem.id.x()\n"
            "  %q = getelementptr float, ptr addrspace(1) %p, i32 %i\n"
            "  %x = load float, ptr addrspace(1) %q, align 4\n" + body +
            "  store float %r, ptr addrspace(1) %q, align 4\n  ret void\n}\n\n"
            "declare i32 @llvm.amdgcn.workitem.id.x()\n" + decls + "\n" +
            _SEED_ATTR.format(den=den, ieee=ieee + extra))


SEEDED_ISA = {
    # a contracted multiply add the IR did not ask for as an fma
    "fused-multiply-add": _seed("  %m = fmul contract float %x, %a\n  %r = fadd contract float %m, %b\n"),
    # a float32 product narrowed to half folds into a mixed precision fma (no flag needed)
    "mixed-or-narrowing": _seed("  %m = fmul float %x, %a\n  %h = fptrunc float %m to half\n"
                                "  %e = fpext half %h to float\n  %r = fadd float %e, %b\n"),
    "approximate-transcendental": _seed("  %r = call float @llvm.exp2.f32(float %x)\n",
                                        "declare float @llvm.exp2.f32(float)\n"),
    "sqrt-in-expansion": _seed("  %r = call afn float @llvm.sqrt.f32(float %x)\n", "declare float @llvm.sqrt.f32(float)\n"),
    "reciprocal-in-division": _seed("  %r = fdiv arcp afn float %a, %x\n"),
    "atomic": _seed("  %o = atomicrmw fadd ptr addrspace(1) %p, float %x monotonic, align 4\n  %r = fadd float %o, %a\n"),
    "float_denorm_mode_32": _seed("  %r = fmul float %x, %a\n", den="denormal_fpenv(ieee|ieee, float: preservesign|preservesign)"),
    "ieee_mode": _seed("  %r = fmul float %x, %a\n", ieee=' "amdgpu-ieee"="false"'),
}


@pytest.mark.parametrize("gfx", ["gfx942", "gfx1103"])
@pytest.mark.parametrize("rule", sorted(SEEDED_ISA))
def test_sieve_catches_seeded_code_objects(rule, gfx):
    """Each seeded kernel compiles; the ISA and descriptor layers alone (given the seed's own IR asks)
    find the violation in the code object."""
    tc = _toolchain()
    text = SEEDED_ISA[rule]
    b = tc.build(text, gfx)
    found = sieve.check_isa(b.disasm, gfx, sieve.ir_asks(text))
    for k, d in b.descriptors.items():
        found += sieve.check_descriptor(d, gfx, k)
    rules = {f.rule for f in sieve.errors(found)}
    if rule == "mixed-or-narrowing":
        assert rules & {"mixed-precision-fma", "narrowing-conversion"}, [str(f) for f in found]
    elif rule == "ieee_mode" and gfx == "gfx1103":
        assert rule in rules or "ieee_mode" in rules
    else:
        assert rule in rules, (rule, gfx, [str(f) for f in found], sorted(set(sieve.mnemonics(b.disasm))))


def test_sieve_passes_a_clean_seed_kernel():
    tc = _toolchain()
    clean = _seed("  %m = fmul float %x, %a\n  %r = fadd float %m, %b\n")
    for gfx in ("gfx942", "gfx1103"):
        assert sieve.errors(sieve.check_build(tc.build(clean, gfx))) == []
    fused = _seed("  %r = call float @llvm.fma.f32(float %x, float %a, float %b)\n",
                  "declare float @llvm.fma.f32(float, float, float)\n")
    for gfx in ("gfx942", "gfx1103"):
        b = tc.build(fused, gfx)
        assert sieve.errors(sieve.check_build(b)) == []
        assert any(m.startswith(("v_fma", "v_fmac")) for m in sieve.mnemonics(b.disasm))


def test_elfread_rejects_other_files():
    with pytest.raises(LumenError, match="TS1613"):
        elfread.Elf(b"not an elf at all" * 8)


# ------------------------------------------------------------------ the HIP loader and the corpus (06-05 bring up)


class _FakeHip:
    """A stand in for the HIP runtime: device memory is a dict of bytearrays, and the "kernel" copies
    its first pointer argument's buffer to its second and records every launch."""

    def __init__(self):
        self.mem, self.next, self.launches, self.unloaded, self.freed = {}, 0x1000, [], 0, 0

    def hipInit(self, flags):
        return 0

    def hipSetDevice(self, d):
        return 0

    def hipGetErrorString(self, rc):
        return b"fake error"

    def hipModuleLoadData(self, mod, image):
        mod._obj.value = 0xAB
        return 0

    def hipModuleGetFunction(self, fn, mod, name):
        fn._obj.value = 0xCD if name == b"lumen_kern" else 0
        return 0 if name == b"lumen_kern" else 500

    def hipMalloc(self, p, n):
        p._obj.value = self.next
        self.mem[self.next] = bytearray(n)
        self.next += 0x1000
        return 0

    def hipMemcpy(self, dst, src, n, kind):
        import ctypes
        if kind == hip.H2D:
            self.mem[dst.value][:n] = ctypes.string_at(src.value, n)
        else:
            ctypes.memmove(dst.value, bytes(self.mem[src.value][:n]), n)
        return 0

    def hipModuleLaunchKernel(self, fn, gx, gy, gz, bx, by, bz, shm, stream, params, extra):
        import ctypes
        a0 = ctypes.cast(params[0], ctypes.POINTER(ctypes.c_void_p)).contents.value
        a1 = ctypes.cast(params[1], ctypes.POINTER(ctypes.c_void_p)).contents.value
        i2 = ctypes.cast(params[2], ctypes.POINTER(ctypes.c_int32)).contents.value
        self.launches.append((fn.value, (gx, gy, gz), (bx, by, bz), i2, extra))
        self.mem[a1][:len(self.mem[a0])] = self.mem[a0]
        return 0

    def hipDeviceSynchronize(self):
        return 0

    def hipFree(self, p):
        self.freed += 1
        return 0

    def hipModuleUnload(self, m):
        self.unloaded += 1
        return 0


def test_hip_launch_passes_buffers_and_integers_in_parameter_order():
    fake = _FakeHip()
    h = hip.Hip(fake)
    x = np.arange(10, dtype=np.uint32)
    y = np.full(10, 7, np.uint32)
    out = h.run(b"\x7fELF code", "lumen_kern", [["p_x", "ptr", None], ["p_y", "ptr", None], ["ROWS", "i32", 37]],
                {"p_x": x, "p_y": y}, [3, 2], 128)
    np.testing.assert_array_equal(out["p_y"], x)          # device memory came back
    np.testing.assert_array_equal(out["p_x"], x)
    assert fake.launches == [(0xCD, (3, 2, 1), (128, 1, 1), 37, None)]
    assert fake.freed == 2 and fake.unloaded == 1
    with pytest.raises(LumenError, match="TS1613.*hipModuleGetFunction"):
        h.run(b"\x7fELF", "other", [], {}, [1, 1], 32)
    assert fake.unloaded == 2                                # unloaded on the error path too


class _TimedFakeHip(_FakeHip):
    """_FakeHip with HIP events: every launch adds 0.5 ms to a fake clock."""

    def __init__(self):
        super().__init__()
        self.clock, self.events, self.destroyed = 0.0, {}, 0

    def hipModuleLaunchKernel(self, *a):
        self.clock += 0.5
        return super().hipModuleLaunchKernel(*a)

    def hipEventCreate(self, e):
        e._obj.value = 0x100 + len(self.events)
        self.events[e._obj.value] = None
        return 0

    def hipEventRecord(self, e, stream):
        self.events[e.value] = self.clock
        return 0

    def hipEventSynchronize(self, e):
        return 0

    def hipEventElapsedTime(self, ms, e0, e1):
        ms._obj.value = self.events[e1.value] - self.events[e0.value]
        return 0

    def hipEventDestroy(self, e):
        self.destroyed += 1
        return 0


def test_hip_run_times_back_to_back_launches_between_events():
    fake = _TimedFakeHip()
    h = hip.Hip(fake)
    x = np.arange(10, dtype=np.uint32)
    out = h.run(b"\x7fELF", "lumen_kern", [["p_x", "ptr", None], ["p_y", "ptr", None], ["ROWS", "i32", 1]],
                {"p_x": x, "p_y": np.zeros(10, np.uint32)}, [1, 1], 64, reps=8, warmup=2)
    assert out["__us__"] == pytest.approx(500.0)              # 0.5 ms per launch, in microseconds
    assert len(fake.launches) == 1 + 2 + 8                     # the checked launch, warm up, timed
    assert fake.destroyed == 2
    np.testing.assert_array_equal(out["p_y"], x)
    assert "__us__" not in h.run(b"\x7fELF", "lumen_kern", [["p_x", "ptr", None], ["p_y", "ptr", None],
                                                            ["ROWS", "i32", 1]],
                                 {"p_x": x, "p_y": np.zeros(10, np.uint32)}, [1, 1], 64)


def test_hip_reports_a_missing_runtime(monkeypatch):
    monkeypatch.setenv("TRUESTAR_HIP_LIB", "/nonexistent/amdhip64_none")
    with pytest.raises(LumenError, match="TS1613"):
        hip.load_library("/nonexistent/amdhip64_none")


def test_launch_record_follows_the_kernel_signature():
    """The launch record lists the IR signature's parameters in order, with a value for every
    integer, and every pointer names a buffer of the right element count."""
    import re
    for name, build, S, sizes in CASES:
        P = build()
        text = kiln.emit(P, S, "gfx1103", _unit_spec(P))
        env = _case_env(P, sizes)
        rec = corpus.launch_record(P, S, env, _inputs(P, env, np.random.default_rng(1)))
        sig = re.search(r"define amdgpu_kernel void @\w+\((.*)\) #0", text).group(1)
        names = re.findall(r"%(\w+)", sig)
        assert names == [a[0] for a in rec["args"]], name
        for n, ty, v in rec["args"]:
            assert (v is None) == (ty == "ptr"), (name, n)
            if ty == "ptr":
                assert rec["bits"][n].size == rec["buffers"][n]["size"], (name, n)
        assert rec["threads"] == S.W * 32


def test_family_cases_cover_the_layer_norm_family():
    names = {c[0] for c in CASES}
    assert {"layernorm_f16_in_out", "layernorm_plain", "layernorm_looped_unaligned", "rmsnorm_single",
            "rmsnorm_looped_f16", "rmsnorm_bf16_out"} <= names
    assert len(names) == len(CASES)


def _irsim_runner(corpus_dir, arch, flip=None):
    """A run_kernel that interprets the corpus's own IR text for ``arch`` (what the device should do)."""
    import json as _json

    def run(code, kernel, args, buffers, grid, threads):
        case = next(c for c in os.listdir(corpus_dir) if os.path.isdir(os.path.join(corpus_dir, c)) and
                    open(os.path.join(corpus_dir, c, f"{arch}.hsaco"), "rb").read() == code)
        with open(os.path.join(corpus_dir, case, f"{arch}.ll")) as f:
            text = f.read()
        with open(os.path.join(corpus_dir, case, "case.json")) as f:
            wave = _json.load(f)["objects"][arch]["wave"]
        a = {n: (buffers[n] if ty == "ptr" else v) for n, ty, v in args}
        mem = irsim.launch(text, a, tuple(grid), wave)
        out = {k: np.asarray(mem[k]).copy() for k in buffers}
        if flip and case == flip:
            o = [k for k, b in json_bufs(corpus_dir, case).items() if b["role"] == "out"][0]
            out[o][0] ^= 1
        return out
    return run


def json_bufs(corpus_dir, case):
    import json as _json
    with open(os.path.join(corpus_dir, case, "case.json")) as f:
        return _json.load(f)["buffers"]


def test_corpus_builds_deterministically_and_checks_bit_for_bit(tmp_path):
    """Two builds of the same cases write the same manifest digest; every code object passed the
    sieve; the check path (manifest hashes, launch record, compare) gives equal for a runner that
    executes the stored IR, and names the case and index when one bit differs."""
    tc = _toolchain()
    pick = [c for c in CASES if c[0] in ("affine_f16_bf16", "rmsnorm_single", "layernorm_looped")]
    a = corpus.build(str(tmp_path / "a"), ["gfx1103", "gfx942"], tc, pick, commit="test")
    b = corpus.build(str(tmp_path / "b"), ["gfx1103", "gfx942"], tc, pick, commit="test")
    assert a["digest"] == b["digest"] and len(a["files"]) == 3 * 6
    assert corpus.verify_files(str(tmp_path / "a")) == []
    rb = corpus.rebuild_compare(str(tmp_path / "a"), tc)
    assert rb["same"] == rb["total"] == 6 and rb["differ"] == [] and rb["sieve"] == []
    for arch in ("gfx1103", "gfx942"):
        rep = corpus.check(str(tmp_path / "a"), arch, _irsim_runner(str(tmp_path / "a"), arch))
        assert rep["equal"] == rep["total"] == 3 and rep["files_bad"] == [], rep
    rep = corpus.check(str(tmp_path / "a"), "gfx1103", _irsim_runner(str(tmp_path / "a"), "gfx1103", flip="rmsnorm_single"))
    bad = rep["cases"]["rmsnorm_single"]
    assert not bad["equal"] and bad["differ"] == 1 and bad["first"][0][1] == 0
    assert corpus.check(str(tmp_path / "a"), "gfx950", None)["cases"]["rmsnorm_single"]["error"].startswith("no code")
    with open(tmp_path / "a" / "rmsnorm_single" / "gfx942.hsaco", "ab") as f:
        f.write(b"\0")
    assert corpus.verify_files(str(tmp_path / "a")) == ["rmsnorm_single/gfx942.hsaco: sha256 differs"]


def test_toolchain_finds_windows_exe_names(tmp_path):
    """The Windows tarball of the pinned release names its tools clang.exe, ld.lld.exe, llvm-objdump.exe."""
    from truestar.lumen.amd.toolchain import _exe
    (tmp_path / "ld.lld.exe").write_bytes(b"")
    (tmp_path / "clang").write_bytes(b"")
    assert _exe(str(tmp_path / "ld.lld")) == str(tmp_path / "ld.lld.exe")
    assert _exe(str(tmp_path / "clang")) == str(tmp_path / "clang")
    assert _exe(str(tmp_path / "llc")) == str(tmp_path / "llc")


def test_g0_kernels_are_in_the_case_set():
    names = {c[0] for c in CASES}
    assert {"ln_stats_single", "ln_stats_looped", "ln_dmean_single", "ln_dmean_looped", "ln_dx_single"} <= names


@pytest.mark.parametrize("fold", ["seq", "pairwise"])
def test_routed_cases_compute_the_spec_bits(fold):
    """Every case as Lumen's routing schedules it (Triton's default config, the Triton version's thread
    fold): Kiln emits it, and irsim gives the spec bits in wave32 and wave64."""
    routed = corpus.routed_cases(fold)
    assert len(routed) >= 20, [r[0] for r in routed]
    with corpus.device_rule_spec():
        for name, build, S, sizes in routed:
            assert S.fold == fold
            P, env, inputs, want = corpus.reference(name, build, S, sizes)
            for gfx, wave in (("gfx1103", 32), ("gfx942", 64)):
                text = kiln.emit(P, S, gfx, _unit_spec(P))
                got = run_ir(P, S, text, env, inputs, wave)
                for o in P.outputs:
                    ok, bad = _same_bits(got[o.name], want[o.name])
                    assert ok, f"{name} wave{wave}: {bad} differ"
    assert corpus.builder_of(routed[0][0]) is not None and corpus.builder_of("nope") is None


def test_triton_check_runs_the_kernel_through_k_compile(tmp_path):
    """The Triton side of the G0 bits half, run here on the CPU backend for its plumbing (names, dtypes,
    output order): every case gives a result of the right size and no error."""
    tc = _toolchain()
    pick = [c for c in CASES if c[0] in ("affine_bf16_f16", "ln_stats_single")]
    corpus.build(str(tmp_path / "c"), ["gfx1103"], tc, pick, check_irsim=False)
    rep = corpus.triton_check(str(tmp_path / "c"), device="cpu")
    assert rep["total"] == 2
    for name, c in rep["cases"].items():
        assert "error" not in c, (name, c)
        assert c["of"] == {"affine_bf16_f16": 5 * 70, "ln_stats_single": 2 * 9}[name]
