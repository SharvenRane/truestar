"""kernel/cpu_vexp.erf64_lane: cpu_math.erf64 branch free, so the fallback passes of erf1p32 (the
GELU backward) and gelu32 (the GELU) run as vectorized loops instead of a scalar erf call per lane.

erf64_lane must give erf64's bits on every argument that is not a NaN: every float32 argument in
the range the fallback passes see (a dense stride over [-8, 8] plus every float32 next to the form
edges 0.5 and 6 and to 0), float64 arguments over every binade from 2^-1074 to 2^1023 of both
signs, infinities and zeros. erf1p32 and gelu32 must keep the scalar expression's bits on rows
where most lanes take the fallback (GELU arguments of a training row, NaN payloads among them), and
pass 2's loop must be vectorized (the reason it exists)."""

from __future__ import annotations

import math

import pytest

numba = pytest.importorskip("numba")
np = pytest.importorskip("numpy")

from truestar.kernel import cpu_backend as CB  # noqa: E402
from truestar.kernel import cpu_math as CM  # noqa: E402

pytestmark = pytest.mark.skipif(not CB._VEXP_PLATFORM,
                                reason="vector exp runs on 64 bit x86 and arm machines only")


def _vx():
    from truestar.kernel import cpu_vexp
    return cpu_vexp


@numba.njit(cache=False)
def _erf_scalar(xs, out):
    for i in range(xs.size):
        out[i] = CM.erf64(xs[i])


def _same64(xs):
    V = _vx()
    ref = np.empty_like(xs)
    got = np.empty_like(xs)
    _erf_scalar(xs, ref)
    V.erf64_rows(xs, got, xs.size)
    bad = np.flatnonzero(ref.view(np.uint64) != got.view(np.uint64))[:5]
    assert bad.size == 0, [(repr(xs[i]), ref[i].hex(), got[i].hex()) for i in bad]


def test_erf64_lane_every_float32_argument_stride():
    """A stride of 7 over every float32 bit pattern of [-8, 8] (about 3.1e8 / 7), widened."""
    top = np.float32(8.0).view(np.uint32)
    for sign in (0, 0x80000000):
        for start in range(0, int(top), 1 << 24):
            b = np.arange(start, min(int(top), start + (1 << 24)), 7, dtype=np.uint32) | np.uint32(sign)
            _same64(b.view(np.float32).astype(np.float64))


def test_erf64_lane_form_edges_and_zero():
    """Every float32 within 2^16 of 0.5, 6.0, the table's interval edges, and the 2^16 smallest
    magnitudes; float64 neighbours of the same points."""
    parts = []
    for c in [0.5, 6.0, 1e-45] + [0.5 + 0.25 * i for i in range(1, 22)]:
        b = np.int64(np.float32(c).view(np.uint32))
        u = (b + np.arange(-(1 << 16), 1 << 16)).clip(0, 0x7F7FFFFF).astype(np.uint32)
        f = u.view(np.float32).astype(np.float64)
        parts += [f, -f]
        d = np.int64(np.float64(c).view(np.uint64))
        g = (d + np.arange(-4096, 4096)).clip(0).astype(np.uint64).view(np.float64)
        parts += [g, -g]
    _same64(np.concatenate(parts))


def test_erf64_lane_every_binade_float64():
    rng = np.random.default_rng(5)
    e = rng.integers(-1074, 1024, 2_000_000)
    m = rng.random(2_000_000) + 1.0
    x = np.ldexp(m, e) * np.where(rng.random(2_000_000) < 0.5, -1.0, 1.0)
    x = x[np.isfinite(x)]
    special = np.array([0.0, -0.0, math.inf, -math.inf, 5e-324, -5e-324, 1.7976931348623157e308,
                        -1.7976931348623157e308, 0.49999999999999994, 5.999999999999999])
    _same64(np.concatenate([x, special, rng.standard_normal(1_000_000) * 3.0]))


@numba.njit(cache=False)
def _erf1p_scalar(a, out):
    for i in range(a.size):
        out[i] = np.float32(1.0 + np.float32(CM.erf64(np.float64(a[i]))))


@numba.njit(cache=False)
def _gelu_scalar(a, out):
    for i in range(a.size):
        x = a[i]
        out[i] = np.float32((0.5 * x) * (1.0 + CM.erf64(np.float64(x) * 0.7071067811865475)))


def _fallback_heavy_rows():
    rng = np.random.default_rng(11)
    rows = [(rng.standard_normal(1 << 16) * s).astype(np.float32) for s in (0.5, 1.0, 2.0, 4.0, 8.0)]
    nanp = np.array([0x7FC00001, 0xFFC12345, 0x7F800001, 0xFF800002], np.uint32).view(np.float32)
    sp = np.array([math.inf, -math.inf, 0.0, -0.0, 1e-45, -1e-45, 3.4028235e38, -3.4028235e38,
                   -3.0, -3.0000002, 1e-30, -1e-30], np.float32)
    mixed = rows[2].copy()
    mixed[rng.choice(mixed.size, 64, replace=False)] = np.resize(np.concatenate([nanp, sp]), 64)
    return rows + [mixed]


def test_erf1p32_and_gelu32_fallback_lists_keep_the_scalar_bits():
    V = _vx()
    for a in _fallback_heavy_rows():
        for vec, scal in ((V.erf1p32, _erf1p_scalar), (V.gelu32, _gelu_scalar)):
            ref, got = np.empty_like(a), np.empty_like(a)
            scal(a, ref)
            vec(a, got, a.size)
            # bit for bit, NaN payloads included (both sides compute a NaN lane with the scalar erf)
            bad = np.flatnonzero(ref.view(np.uint32) != got.view(np.uint32))[:5]
            assert bad.size == 0, (vec.__name__, [(repr(a[i]), hex(ref.view(np.uint32)[i]),
                                                   hex(got.view(np.uint32)[i])) for i in bad])


def test_fallback_pass_is_vectorized():
    """The fallback list's form loops compile to vector code (8 lanes per instruction on AVX-512,
    4 on AVX2): the series form and the erfc form of one table interval, whose 24 coefficients are
    loop invariant. With a scalar erf64 call per lane this was the GELU backward's main cost (S7
    training row: 27 to 60 percent of its lanes, about 24 ns each on the Xeon 8488C), and with
    both forms and per lane table gathers in one loop still 19 ns."""
    V = _vx()
    xs = np.linspace(-7.0, 7.0, 1000)
    es = np.empty(1000)
    # compiled again without the disk cache (numba inspects no cached code), same options
    f = numba.njit(fastmath=False, boundscheck=False, error_model="numpy")(V._erf_list.py_func)
    f(xs, es, 1000)
    ir_text = "\n".join(f.inspect_llvm().values())
    # arm64 holds 2 doubles per NEON register, or a scalable SVE vector of 2 x vscale (LLVM's <vscale x 2 x
    # double>, Graviton3); x86_64
    # AVX2 4 and AVX-512 8, where 2 would mean the loop was not widened to the machine. The vector type
    # names follow: v2f64 or nxv2f64 for arm64 (0.6 J4)
    import platform
    widths = (2,) if platform.machine().lower() in ("arm64", "aarch64") else (4, 8)
    vec = [w for w in widths if f"<{w} x double>" in ir_text or f"<vscale x {w} x double>" in ir_text]
    assert vec, "no vector loop"
    assert "erf64" not in ir_text, "a scalar erf call is left"
    # the erfc loop: a vector fused multiply add with a broadcast coefficient, no gather of the table
    w = vec[-1]
    assert f"@llvm.fma.v{w}f64" in ir_text or f"@llvm.fma.nxv{w}f64" in ir_text
    calls = [ln for ln in ir_text.splitlines() if "call" in ln and "llvm.masked.gather" in ln and "declare" not in ln]
    assert len(calls) <= 2, calls     # exp's two table reads only (T_HI, T_LO)
