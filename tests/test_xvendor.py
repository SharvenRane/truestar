"""The cross vendor mode (docs/CROSS_VENDOR.md): the same bits on AMD and NVIDIA GPUs.

``K.compile(k, backend, deterministic=True, math="round_once", order_free=True,
portable_tensor_cores=True)``. Three groups:

* always (CPU): what the generated source does (round once attention, the int8 engine on AMD), the
  TF32 meaning kept on AMD, and that no relief ladder moves a block whose rounding follows it;
* compile only (Triton with the AMD and NVIDIA backends, no GPU): every case of
  kernel/rocm_cases.py builds in this mode for gfx942 (MI300X), gfx1103 (780M), sm_80 (A100) and
  sm_90 (H100);
* on a GPU: every case's bits equal the other vendor's committed hashes (docs/cross_chip/xvendor_rtx5060.json
  and xvendor_radeon780m.json, equal for all 19 cases, 2026-11-29).
"""

import json
import os
import pathlib
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ir, nvaot, reference, rocm, rocm_cases, tcexact  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = {name: (k, shapes, kw) for name, k, shapes, kw in rocm_cases.cases()}
SAME = dict(deterministic=True, math="round_once", order_free=True, portable_tensor_cores=True)
AMD_OK, AMD_WHY = rocm.compile_available()
NV_OK, NV_WHY = nvaot.compile_available()


def _plan(name, opts):
    k, shapes, _ = CASES[name]
    ck, in_map, _ = ir.canonicalize(k)
    user = reference.bind_sizes(k, shapes)
    env = {}
    for b in k.inputs:
        cb = next(x for x in ck.inputs if x.name == in_map[b.name])
        for su, sc in zip(b.shape, cb.shape):
            if isinstance(sc, ir.Sym):
                env[sc.name] = user[su.name]
    src, p = tb.generate(ck, opts)
    return src, p, env


RO_ATT = {"deterministic": True, "math": "round_once", "portable_tc": True}


# ----------------------------------------------------------------------------- always

def test_amd_source_runs_every_k_block_on_the_int8_engine():
    nv, amd = tcexact.triton_source(), tcexact.triton_source(hip=True)
    assert "KB >= 32)" in nv and "KB >= 16)" not in nv
    assert "KB >= 16)" in amd and "KB >= 32)" not in amd
    src, _, _ = _plan("linear_1024_float16", dict(RO_ATT, amd_arch="gfx1103"))
    assert "_tsx_xdot_e(a, b, TF32, KB >= 16)" in src


@pytest.mark.parametrize("name", ["attention_causal_d64_float16", "attention_d64_float32"])
@pytest.mark.parametrize("amd", [False, True])
def test_round_once_attention_uses_no_vendor_math(name, amd):
    opts = dict(RO_ATT, amd_arch="gfx1103") if amd else dict(RO_ATT)
    src, p, _ = _plan(name, opts)
    kern = src[src.index("def kern("):]
    assert "TS_FP_FUSION = False" in src
    assert "_ro_exp(" in kern and "_ts_psum(pr0)" in kern and "tl.math.div_rn(1.0, l0)" in kern
    for native in ("tl.exp(", "tl.exp2(", "tl.sum(pr0", "libdevice."):
        assert native not in kern, native
    assert p.round_once and tb.bits_pinned(p)
    # the default mode is unchanged: native exp2 and a tree row sum
    src0, p0, _ = _plan(name, {"deterministic": True})
    assert "tl.exp2(" in src0 and "tl.sum(pr0, axis=1)" in src0 and not tb.bits_pinned(p0)


def test_portable_keeps_tf32_on_an_amd_arch_without_it():
    t = rocm.target("gfx1103")
    o, notes = rocm.kernel_opts(t, {"allow_tf32": True})
    assert "allow_tf32" not in o and notes and notes[0].startswith("[TS884]")
    o, notes = rocm.kernel_opts(t, {"allow_tf32": True, "portable_tc": True})
    assert o["allow_tf32"] and notes == []


@pytest.mark.parametrize("name, key", [("linear_1024_float16", "BK"), ("conv3x3_float16", "BK"),
                                       ("attention_causal_d64_float16", "BN")])
def test_amd_relief_ladder_never_moves_a_pinned_block(name, key):
    """Fail before: without the mode the ladder does halve BK (contraction) and BN (attention),
    which changes an exact block's or the online softmax's rounding. With it, never."""
    t = rocm.target("gfx1103")
    _, p0, env = _plan(name, {"deterministic": True, "amd_arch": "gfx1103"})
    _, p1, _ = _plan(name, dict(RO_ATT, amd_arch="gfx1103"))
    with tb.target_limits(t.cus, t.lds, t.memory):
        d = tb.portable_pin(p1, tb.default_config(p1, env))
        moved0 = [c for c in rocm.relief_ladder(p0, env, d, t) if c[key] != d[key]]
        moved1 = [c for c in rocm.relief_ladder(p1, env, d, t) if c[key] != d[key]]
    assert moved0, f"the plain ladder should halve {key} somewhere"
    assert moved1 == []


def test_check_device_accepts_amd(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "10.2.0", raising=False)
    tcexact.check_device()       # no TS1331 on AMD any more


# ----------------------------------------------------------------------------- compile only

def _matrix_targets():
    out = []
    for arch in ("gfx942", "gfx1103"):
        out.append(pytest.param("amd", arch, marks=pytest.mark.skipif(not AMD_OK, reason=f"AMD compile path: {AMD_WHY}")))
    for arch in ("sm_80", "sm_90"):
        out.append(pytest.param("nv", arch, marks=pytest.mark.skipif(not NV_OK, reason=f"NVIDIA compile path: {NV_WHY}")))
    return out


@pytest.mark.skipif(torch.cuda.is_available(), reason="compile only: runs on the CPU server (OVH venv-triton); on a GPU box ptxas for sm_80 hung past the 900 s timeout (G14, 2026-11-29)")
@pytest.mark.parametrize("vendor, arch", _matrix_targets())
@pytest.mark.parametrize("name", sorted(CASES))
def test_same_bits_mode_builds_for_day_one_targets(vendor, arch, name):
    if (arch, name) == ("gfx942", "attention_causal_d64_float16"):
        # known, open (reports/xvendor.md): Triton 3.7.1's AMD backend fails to translate the exact
        # QK block of this attention to LLVM IR for gfx942 at 1, 2 and 3 stages (TS881). Reported as
        # xfail without building; remove this line once the build passes.
        pytest.xfail("gfx942 d64 float16 exact attention: TS881 in Triton's AMD backend (open)")
    k, shapes, kw = CASES[name]
    kw = {a: b for a, b in kw.items() if a == "allow_tf32"}
    if vendor == "amd":
        b = rocm.build(k, arch, shapes, same_bits=True, **kw)
        assert all(f.hsaco_bytes > 0 for f in b.functions)
        # spills (scratch) are a speed matter, reported by scripts/xvendor_targets.py, not refused
    else:
        b = nvaot.build(k, arch, shapes, same_bits=True, **kw)
        assert b.functions
    if b.plan_kind == "attention" and hasattr(b, "source"):
        assert "_ts_psum(" in b.source and "_ro_exp(" in b.source


# ----------------------------------------------------------------------------- on a GPU

GPU = torch.cuda.is_available()
# the other vendor's committed run: an AMD GPU is checked against the RTX 5060, an NVIDIA one against the 780M
EXPECTED = ROOT / "docs" / "cross_chip" / ("xvendor_rtx5060.json" if getattr(torch.version, "hip", None) else "xvendor_radeon780m.json")


@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm GPU")
@pytest.mark.parametrize("name", sorted(CASES))
def test_same_bits_as_the_other_vendor(name):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import xvendor_bits
    want = json.loads(EXPECTED.read_text())["cases"][name]
    got = xvendor_bits.run(os.path.join(tempfile.mkdtemp(), "xv.json"), {name})["cases"][name]
    assert got["inputs"] == want["inputs"], "other inputs: the portable draw changed"
    assert "sha" in got["same_bits"], got["same_bits"]
    assert got["same_bits"]["run_to_run"]
    assert got["same_bits"]["sha"] == want["same_bits"]["sha"], (name, got["same_bits"], want["same_bits"])


# ----------------------------------------------------------------------------- half conversions

def _f16_twin(x):
    """NumPy twin of triton_backend's _ts_to_f16 (the same integer steps), as uint16 bits."""
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.int32).astype(np.int64)
    sgn = (u >> 16) & 32768
    a = u & 2147483647
    rem = a & 8191
    h = (a >> 13) - 114688
    h = h + ((rem > 4096) | ((rem == 4096) & ((h & 1) == 1)))
    with np.errstate(over="ignore"):
        q = (np.abs(x) * np.float32(16777216.0)).astype(np.float32)
        q = ((q + np.float32(12582912.0)).astype(np.float32) - np.float32(12582912.0)).astype(np.float32)
    hs = q.astype(np.int64)
    h = np.where(a < 947912704, hs, h)
    h = np.where(a >= 1199566848, 31744, h)
    h = np.where(a > 2139095040, 32256, h | sgn)
    return (h & 65535).astype(np.uint16)


def _hard_f32():
    """Every float16 value, every midpoint between neighbours (the ties), both one float32 ulp off,
    the overflow edge, and 2**22 random float32 bit patterns."""
    import numpy as np
    h = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.float16)
    h = h[np.isfinite(h)].astype(np.float32)
    h = np.unique(h)
    mids = ((h[:-1].astype(np.float64) + h[1:]) / 2).astype(np.float32)   # exact in float32
    up = np.nextafter(mids, np.float32(np.inf))
    dn = np.nextafter(mids, np.float32(-np.inf))
    edge = np.array([65504, 65519.996, 65520, 65536, 2 ** -24, 2 ** -25, 2 ** -26, 3 * 2 ** -26,
                     np.inf, -np.inf, 1e-45, -0.0, 0.0], dtype=np.float32)
    rnd = np.random.default_rng(0).integers(0, 2 ** 32, 2 ** 22, dtype=np.uint64).astype(np.uint32).view(np.float32)
    return np.concatenate([h, mids, up, dn, edge, -edge, rnd]).astype(np.float32)


def test_f16_conversion_twin_is_ieee_nearest_even():
    import numpy as np
    x = _hard_f32()
    want = x.astype(np.float16).view(np.uint16)
    nan = np.isnan(x)
    got = _f16_twin(x)
    assert (got[~nan] == want[~nan]).all()
    assert (got[nan] == 0x7E00).all()
    # planted: ties toward zero (what the 780M's conversion did) is caught on the midpoints
    a = x.view(np.int32) & 0x7FFFFFFF
    tie = ((a & 8191) == 4096) & (a >= 947912704) & (a < 1199566848)
    bad = got.copy()
    trunc = ((a >> 13) - 114688) | ((x.view(np.int32) >> 16) & 32768)
    bad[tie] = (trunc[tie] & 65535).astype(np.uint16)
    assert (bad[~nan] != want[~nan]).sum() > 1000


@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm GPU")
def test_half_helpers_on_this_gpu_give_ieee_bits():
    """_ts_to_f16 and _ts_to_bf16 on the device against NumPy's nearest even conversion."""
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_loader("ts_half_probe", loader=None)
    mod = importlib.util.module_from_spec(spec)
    src = ("import triton\nimport triton.language as tl\n\n\n" + tb.HALF_SOURCE + "\n\n\n"
           "@triton.jit\ndef probe(px, ph, pb, n, B: tl.constexpr):\n"
           "    i = tl.program_id(0) * B + tl.arange(0, B)\n    m = i < n\n"
           "    x = tl.load(px + i, mask=m)\n"
           "    tl.store(ph + i, _ts_to_f16(x), mask=m)\n    tl.store(pb + i, _ts_to_bf16(x), mask=m)\n")
    path = pathlib.Path(tempfile.mkdtemp()) / "ts_half_probe.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("ts_half_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    x = _hard_f32()
    xt = torch.from_numpy(x).cuda()
    h = torch.empty(x.size, dtype=torch.float16, device="cuda")
    b = torch.empty(x.size, dtype=torch.bfloat16, device="cuda")
    mod.probe[(triton_cdiv(x.size, 1024),)](xt, h, b, x.size, B=1024)
    nan = np.isnan(x)
    gh = h.cpu().view(torch.int16).numpy().view(np.uint16)
    assert (gh[~nan] == x.astype(np.float16).view(np.uint16)[~nan]).all()
    assert (gh[nan] == 0x7E00).all()
    want_b = torch.from_numpy(x).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    gb = b.cpu().view(torch.int16).numpy().view(np.uint16)
    assert (gb[~nan] == want_b[~nan]).all()
    assert (gb[nan] == 0x7FC0).all()


def triton_cdiv(a, b):
    return (a + b - 1) // b


# ----------------------------------------------------------------------------- whole programs

def test_program_same_bits_options(monkeypatch):
    """compile_program(same_bits=True): portable tensor cores and deterministic, and every kernel
    compiled with round once math and order free sums; refused off the GPU (TS1330)."""
    from truestar.compiler.executor import _options
    from truestar.compiler.lower import Options
    from truestar.kernel.tcexact import PortableTensorCoreError
    assert Options().kernel_mode() == {}
    assert Options(same_bits=True).kernel_mode() == {"math": "round_once", "order_free": True}
    import truestar.deps
    monkeypatch.setattr(truestar.deps, "require", lambda *a, **k: None)   # numba need not be installed here
    with pytest.raises(PortableTensorCoreError) as e:
        _options("cpu", "float32", None, {}, same_bits=True)
    assert e.value.code == "TS1330"


def test_program_portable_tensor_cores_accepted_on_amd(monkeypatch):
    """Fail before: TS1331 for any ROCm torch. Now an AMD GPU takes them (the int8 engine)."""
    from truestar.compiler import executor
    monkeypatch.setattr(torch.version, "hip", "10.2.0", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    o = executor._options("cuda", "float16", None, {}, same_bits=True)
    assert o.platform == "rocm" and o.portable_tensor_cores and o.deterministic and o.same_bits


PROG_EXPECTED = ROOT / "docs" / "cross_chip" / ("xvendor_programs_rtx5060.json" if getattr(torch.version, "hip", None)
                                                else "xvendor_programs_radeon780m.json")


@pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm GPU")
@pytest.mark.parametrize("name", ["mlp", "transformer"])
def test_program_same_bits_as_the_other_vendor(name):
    import sys
    if not PROG_EXPECTED.exists():
        pytest.skip(f"{PROG_EXPECTED.name} not committed yet")
    sys.path.insert(0, str(ROOT / "scripts"))
    import xvendor_programs
    want = json.loads(PROG_EXPECTED.read_text())["cases"]
    got = xvendor_programs.run(os.path.join(tempfile.mkdtemp(), "p.json"), reps=1, only={name})["cases"]
    for key, rec in got.items():
        assert (rec["weights"], rec["inputs"]) == (want[key]["weights"], want[key]["inputs"]), key
        assert rec["same_bits"]["run_to_run"], key
        assert rec["same_bits"]["sha"] == want[key]["same_bits"]["sha"], (key, rec["same_bits"], want[key]["same_bits"])
