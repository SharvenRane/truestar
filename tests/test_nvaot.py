"""Ahead of time builds for NVIDIA sm_80 and sm_90 (kernel/nvaot.py), no such GPU needed: target
table and parsing, the PTX target guard, every default Lumen GEMM schedule assembled by the pinned
ptxas for both targets, and a few Triton cases compiled by Triton's NVIDIA backend."""
import pytest

from truestar.kernel import nvaot, rocm_cases


def test_targets_carry_the_programming_guide_limits():
    a, h = nvaot.target("sm_80"), nvaot.target("sm90")
    assert (a.cc, a.sms, a.smem) == (80, 108, 163 * 1024)
    assert (h.cc, h.sms, h.smem) == (90, 132, 227 * 1024)
    with pytest.raises(ValueError, match="TS887"):
        nvaot.target("sm_75")


def test_ptx_for_another_chip_is_refused():
    if nvaot.ptxas() is None:
        pytest.skip("no ptxas")
    ptx = ".version 8.0\n.target sm_90a\n.address_size 64\n"
    with pytest.raises(nvaot.NvCompileError, match="targets sm_90a, not sm_80"):
        nvaot.ptxas_usage(ptx, "sm_80")


def test_hopper_arch_specific_ptx_assembles_for_sm_90():
    if nvaot.ptxas() is None:
        pytest.skip("no ptxas")
    ptx = (".version 8.0\n.target sm_90a\n.address_size 64\n"
           ".visible .entry k(.param .u64 p)\n{\n ret;\n}\n")
    info = nvaot.ptxas_usage(ptx, "sm_90")
    assert info["spill_stores"] == 0 and info["cubin_bytes"] > 0


@pytest.mark.parametrize("arch", ["sm_80", "sm_90"])
def test_every_lumen_default_schedule_builds(arch):
    if nvaot.ptxas() is None:
        pytest.skip("no ptxas")
    cases = nvaot.lumen_cases()
    # 72 when this test was written (6850d405: 6 mma schedules x 8, 6 FMA x 2, 6 TF32 x 2); f4aee9a6
    # (12-04, Lumen GEMM speed on the L40S) added the "huge" 256 x 128 schedule to the mma and TF32
    # defaults: 7 x 8 + 6 x 2 + 7 x 2 = 82. Each one is built and checked below for spills and smem.
    assert len(cases) == 82
    for name, fam, cfg, kw in cases:
        r = nvaot.lumen_build(fam, cfg, kw, arch)
        assert r["spill_stores"] == 0, name
        assert r["smem"] <= nvaot.target(arch).smem, name


@pytest.mark.parametrize("arch", ["sm_80", "sm_90", "sm_100"])
@pytest.mark.parametrize("case", [c[0] for c in rocm_cases.cases()])
def test_triton_cases_build(arch, case):
    ok, why = nvaot.compile_available()
    if not ok:
        pytest.skip(why)
    name, k, shapes, kw = next(c for c in rocm_cases.cases() if c[0] == case)
    b = nvaot.build(k, arch, shapes, **kw)
    print(arch, case, [(f.name, f.num_warps, f.shared, f.regs, f.spill_stores) for f in b.functions])
    assert b.functions and all(f.shared <= nvaot.target(arch).smem for f in b.functions)
    if b.plan_kind == "contraction":
        # K chunks fixed by K (the frozen K walk of every contraction, b7fed79e): the ordered combine
        # pass exists exactly when the config splits
        assert len(b.functions) == (2 if b.config["SPLIT_K"] > 1 else 1), (case, b.config)


def test_a_forced_config_over_the_shared_memory_limit_is_ts888():
    ok, why = nvaot.compile_available()
    if not ok:
        pytest.skip(why)
    name, k, shapes, kw = next(c for c in rocm_cases.cases() if c[0] == "linear_1024_float32")
    cfg = dict(BM=256, BN=256, BK=128, GROUP=8, num_warps=8, num_stages=4, KTAIL=True, SPLIT_K=1)
    with pytest.raises(nvaot.NvSmemError, match=r"\[TS888\]"):
        nvaot.build(k, "sm_80", shapes, config=cfg)


# ---- the NVIDIA spill relief ladder (TS890)

SPILLERS = {"sm_80": ["linear_1024_float32", "attention_causal_d64_float16", "attention_causal_d128_float16",
                      "attention_d64_float32", "conv3x3_float32"],
            "sm_90": ["linear_1024_float32", "attention_d64_float32"]}


def _triton_at_least(major, minor):
    try:
        import triton
        return tuple(int(x) for x in triton.__version__.split(".")[:2]) >= (major, minor)
    except Exception:  # noqa: BLE001
        return False


if _triton_at_least(3, 8):
    # Triton 3.8.0 and 3.9.0 compile the float32 3 x 3 convolution's default (64 x 64, BK 16, 4 warps,
    # 2 stages) for sm_80 with 0 bytes of local memory (ptxas -v, 2026-12-09), so it is no longer a
    # spilling default there; the ladder stays checked on the four sm_80 cases that still spill
    SPILLERS["sm_80"].remove("conv3x3_float32")


def _plan_env(case):
    """The plan nvaot.build compiles for the case. It was the IEEE plan (options {}) here while build
    has compiled a float32 attention as split products (f32_x3) since 09c76884: the x3 plan's default
    is 64 x 32 at head dim 64, the IEEE plan's 128 x 32, so the ladder test compared build's
    relieved x3 config with the IEEE default and failed on BM (attention_d64_float32, sm_80 and sm_90)."""
    pytest.importorskip("triton")      # the plan builder imports Triton; the default OVH venv has none
    from truestar.kernel import triton_backend as tb
    name, k, shapes, kw = next(c for c in rocm_cases.cases() if c[0] == case)
    p, env = nvaot.plan_env(k, shapes, **kw)
    return p, env, tb


def test_the_ladder_never_touches_the_order_of_a_sum():
    for case in ("linear_1024_float32", "attention_d64_float32", "conv3x3_float32"):
        p, env, tb = _plan_env(case)
        cfg = tb.default_config(p, env)
        lad = nvaot.relief_ladder(p, env, cfg)
        assert lad, case
        fixed = [k_ for k_ in ("BK", "SPLIT_K", "KTAIL", "KV_CHUNK", "SPLIT", "LPT", "GROUP", "BN") if k_ in cfg]
        if p.kind != "attention" and "BN" in fixed:
            fixed.remove("BN")      # a contraction's or convolution's BN is a tile side, not a K walk
        if p.kind == "attention":
            fixed += ["BM", "num_warps"]     # an attention's rows per program and warps set its bits
        for c in lad:
            assert all(c[k_] == cfg[k_] for k_ in fixed), (case, cfg, c)
            assert tb.check_config(p, env, c) is None
        assert lad == nvaot.relief_ladder(p, env, dict(cfg))          # a pure function of the config


def test_tile_and_window_kernels_have_no_ladder():
    p, env, tb = _plan_env("softmax_float32")
    assert nvaot.relief_ladder(p, env, tb.default_config(p, env)) == []


@pytest.mark.parametrize("arch", ["sm_80", "sm_90"])
def test_the_ladder_cuts_the_local_memory_of_every_spilling_default(arch):
    ok, why = nvaot.compile_available()
    if not ok:
        pytest.skip(why)
    for case in SPILLERS[arch]:
        name, k, shapes, kw = next(c for c in rocm_cases.cases() if c[0] == case)
        default = nvaot.build(k, arch, shapes, config=_default_cfg(case, arch), **kw)
        got = nvaot.build(k, arch, shapes, **kw)
        before, after = nvaot._local(default.functions), nvaot._local(got.functions)
        print(arch, case, before, "->", after, got.config)
        assert before > 0, case
        if "attention" in case:     # stages only (order neutral); may stay spilling, with the TS890 note
            assert after <= before, case
            assert all(got.config[x] == default.config[x] for x in ("BM", "BN", "num_warps")), (case, got.config)
        else:
            assert after < before, case
        assert any(n.startswith("[TS890]") for n in got.notes), case
        assert nvaot.build(k, arch, shapes, **kw).config == got.config      # deterministic


def _default_cfg(case, arch):
    from truestar.kernel import triton_backend as tb
    p, env, _ = _plan_env(case)
    t = nvaot.target(arch)
    with tb.target_limits(t.sms, t.smem, t.memory, nvidia=True, cc=divmod(t.cc, 10)):   # as build plans
        return tb.default_config(p, env)


def test_the_ladder_is_for_the_data_center_targets_only():
    assert nvaot.ladder_applies((8, 0)) and nvaot.ladder_applies((9, 0))
    assert not nvaot.ladder_applies((12, 0)) and not nvaot.ladder_applies((8, 9)) and not nvaot.ladder_applies((7, 5))


def test_b200_target_and_assembler():
    b = nvaot.target("sm_100")
    assert (b.cc, b.sms, b.smem) == (100, 148, 227 * 1024)
    pa = nvaot.ptxas()
    if pa is None:
        pytest.skip("no ptxas")
    # Triton's PTX for sm_100 names an ISA the 12.8 ptxas refuses: Triton's own choice, its
    # bundled ptxas-blackwell, assembles it (TS887 on all 19 loop shapes before, 2026-11-30)
    assert nvaot.triton_ptxas(80) == pa
    import os
    if os.path.exists(os.path.join(os.path.dirname(pa[0]), "ptxas-blackwell")) and not os.environ.get("TRUESTAR_PTXAS"):
        assert nvaot.triton_ptxas(100)[0].endswith("ptxas-blackwell")


@pytest.mark.parametrize("cc", [80, 89, 90, 100, 120])
def test_the_assembler_is_the_one_the_installed_triton_picks(cc):
    # Triton 3.9 assembles sm_90 with ptxas-blackwell and writes PTX .version 9.4 the 12.9 ptxas
    # refuses (TS887 on the H100 for every float32 attention plan, 2026-12-05); 3.6 picks it from 100
    import os
    pa = nvaot.ptxas()
    if pa is None or os.environ.get("TRUESTAR_PTXAS"):
        pytest.skip("no bundled ptxas, or TRUESTAR_PTXAS pins one")
    if not os.path.exists(os.path.join(os.path.dirname(pa[0]), "ptxas-blackwell")):
        pytest.skip("this Triton bundles no ptxas-blackwell")
    get_ptxas = pytest.importorskip("triton.backends.nvidia.compiler").get_ptxas
    assert os.path.basename(nvaot.triton_ptxas(cc)[0]) == os.path.basename(get_ptxas(cc).path)


@pytest.mark.parametrize("first", [90, 100])
def test_the_assembler_follows_tritons_choice_not_a_fixed_rule(monkeypatch, first):
    import os
    import types
    pa = nvaot.ptxas()
    if pa is None or os.environ.get("TRUESTAR_PTXAS"):
        pytest.skip("no bundled ptxas, or TRUESTAR_PTXAS pins one")
    bw = os.path.join(os.path.dirname(pa[0]), "ptxas-blackwell")
    if not os.path.exists(bw):
        pytest.skip("this Triton bundles no ptxas-blackwell")
    comp = pytest.importorskip("triton.backends.nvidia.compiler")
    monkeypatch.setattr(comp, "get_ptxas", lambda arch: types.SimpleNamespace(
        path=bw if arch >= first else pa[0], version="12.9"))
    for cc in (80, 89, 90, 100, 120):
        assert nvaot.triton_ptxas(cc)[0] == (bw if cc >= first else pa[0]), cc
