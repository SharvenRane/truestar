"""kernel/cpu_vexp.py: the vectorized exp of the generated CPU kernels returns the C library's bits.

vexp (float64) and vexp32 (float32) are compared with numba's math.exp (the C library's exp and
expf) bit for bit: about 1.2 million float64 and 1 million float32 inputs here, 12 million float64
inputs and every one of the 2^32 float32 inputs in the slow tier. The inputs cover the whole range
(uniform, and log uniform in magnitude), dense sweeps around the fast range's ends and the overflow,
underflow and subnormal thresholds, the neighbours of 0, integers and halves, and NaN (with payloads
and sign), infinities, zeros, subnormals and the largest doubles. The fallback fraction (lanes that
went to math.exp) is printed and bounded.

gelu32 (torch's erf GELU of a float32 value, rounded to float32) is compared with the scalar
expression through the C library's erf on 1.0e6 float32 inputs, and on every float32 input in the
slow tier.

Then the generated kernels: with vector math on, a flat loop computes exp through vexp / vexp32,
the GELU through gelu32, erf in a loop of its own and stores branch free, and gives the bits of
the scalar loop (TRUESTAR_CPU_VEXP=0), NaN and infinities included.
"""

from __future__ import annotations

import math

import pytest

numba = pytest.importorskip("numba")
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import cpu_backend as CB  # noqa: E402
from truestar.kernel import ir  # noqa: E402

pytestmark = pytest.mark.skipif(not CB._VEXP_PLATFORM,
                                reason="vector exp is validated on Linux x86_64 glibc 2.28+ only")


def _vx():
    from truestar.kernel import cpu_vexp
    return cpu_vexp


@numba.njit(cache=False)
def _scalar(a, out):
    for i in range(a.size):
        out[i] = math.exp(a[i])


def _inputs64(n_random: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = [
        rng.uniform(-750.0, 750.0, n_random),                                   # whole range
        rng.uniform(-30.0, 5.0, n_random // 2),                                 # softmax, SiLU
        np.copysign(np.exp2(rng.uniform(-1080.0, 10.0, n_random // 2)),
                    rng.uniform(-1, 1, n_random // 2)),                          # log uniform
        -(rng.standard_normal(n_random // 4) ** 2) * 0.5,                        # GELU backward
    ]
    per = max(2000, n_random // 100)
    for c in (_vx().LO, _vx().HI, 709.782712893384, -708.3964185322641, -745.1332191019411,
              -744.44007192138122, 0.0, 1.0, -1.0, math.log(2.0) / 256, -math.log(2.0) / 256):
        # dense around the threshold: the next doubles on both sides, and a window of 1e-6
        ulps = np.nextafter(np.full(per // 2, c), np.inf if c >= 0 else -np.inf)
        steps = np.arange(-(per // 4), per // 4, dtype=np.float64)
        sweep = c + steps * max(abs(c), 1e-300) * 2.0 ** -52
        parts += [sweep, c + rng.uniform(-1e-6, 1e-6, per // 2), ulps]
    parts.append(np.arange(-750.0, 750.5, 0.5))                                # integers, halves
    parts.append(np.arange(-1, 1, 2.0 ** -10))
    k = np.arange(1, 1075, dtype=np.float64)
    parts += [np.exp2(-k), -np.exp2(-k)]                                       # down to subnormal x
    nan_bits = np.array([0x7FF8000000000000, 0xFFF8000000000000, 0x7FF0000000000001,
                         0x7FF8DEADBEEF0000, 0xFFF0000000000001], dtype=np.uint64).view(np.float64)
    parts.append(nan_bits)
    parts.append(np.array([math.inf, -math.inf, 0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308,
                           -2.2250738585072014e-308, 1.7976931348623157e308, -1.7976931348623157e308]))
    return np.concatenate(parts).astype(np.float64)


def _compare64(xs: np.ndarray):
    V = _vx()
    ref, got, fast = np.empty_like(xs), np.empty_like(xs), np.empty_like(xs)
    _scalar(xs, ref)
    V.vexp(xs, got, xs.size)
    V.vexp_fast_only(xs, fast, xs.size)
    same = ref.view(np.uint64) == got.view(np.uint64)
    bad = np.flatnonzero(~same)[:5]
    assert same.all(), [(repr(xs[i]), ref[i].hex(), got[i].hex()) for i in bad]
    inside = (xs >= V.LO) & (xs <= V.HI)
    frac = float(np.isnan(fast[inside]).mean())
    print(f"vexp: {xs.size} inputs, all bits equal; fallback {frac:.4f} of {int(inside.sum())} in range")
    # the fast lanes are what the test proves: every one equals the C library's value
    lanes = ~np.isnan(fast)
    assert (fast[lanes].view(np.uint64) == ref[lanes].view(np.uint64)).all()
    return frac


def test_vexp_float64_bits_1m():
    # the fallback here is large by design: a quarter of the inputs are tiny (exp(x) next to 1,
    # inside the window of uncertainty) or sit on the sweeps; real arguments: the test below
    _compare64(_inputs64(420_000, 1))


@pytest.mark.slow
def test_vexp_float64_bits_12m():
    for seed in (2, 3, 4):
        _compare64(_inputs64(1_600_000, seed))


def test_vexp_softmax_range_fallback_is_small():
    V = _vx()
    xs = np.random.default_rng(5).uniform(-20.0, 0.0, 1 << 18)
    fast = np.empty_like(xs)
    V.vexp_fast_only(xs, fast, xs.size)
    assert float(np.isnan(fast).mean()) < 0.06      # about 2 (E - 1/2) = 4 percent



def test_vexp_masked_scores_take_no_fallback():
    """A masked softmax score is -inf: exp(-inf) is +0 in the C library (C99 F.9.3.1), so the fast
    pass gives it (no math.exp call) in both widths, bit for bit the C library's, while NaN, +inf
    and the other values outside the fast range still fall back."""
    V = _vx()
    xs = np.random.default_rng(6).uniform(-8.0, 0.0, 256)
    xs[64:] = -math.inf
    xs[3], xs[5], xs[7], xs[9] = math.nan, math.inf, -0.0, -800.0
    for dt, fast_fn, full in ((np.float64, V.vexp_fast_only, V.vexp), (np.float32, V.vexp32_fast_only, V.vexp32)):
        a = xs.astype(dt)
        fast, got, ref = np.empty_like(a), np.empty_like(a), np.empty_like(a)
        fast_fn(a, fast, a.size)
        lanes = np.isnan(fast)
        assert not lanes[64:].any()
        assert (fast[64:].view(np.uint64 if dt is np.float64 else np.uint32) == 0).all()   # +0, not -0
        assert lanes[3] and lanes[5] and lanes[9]
        full(a, got, a.size)
        _scalar(a, ref)
        u = np.uint64 if dt is np.float64 else np.uint32
        assert (got.view(u) == ref.view(u)).all()

def _compare32(xs: np.ndarray):
    V = _vx()
    ref, got, fast = np.empty_like(xs), np.empty_like(xs), np.empty_like(xs)
    _scalar(xs, ref)                       # numba: expf for a float32 array
    V.vexp32(xs, got, xs.size)
    V.vexp32_fast_only(xs, fast, xs.size)
    same = ref.view(np.uint32) == got.view(np.uint32)
    bad = np.flatnonzero(~same)[:5]
    assert same.all(), [(repr(xs[i]), hex(ref.view(np.uint32)[i]), hex(got.view(np.uint32)[i])) for i in bad]
    return np.isnan(fast), (xs >= V.LO32) & (xs <= V.HI32)


def test_vexp32_bits_1m():
    rng = np.random.default_rng(6)
    parts = [rng.integers(0, 1 << 32, 600_000, dtype=np.uint64).astype(np.uint32).view(np.float32),
             rng.uniform(-100, 100, 200_000).astype(np.float32),
             (-(rng.standard_normal(200_000) ** 2) * 0.5).astype(np.float32)]
    for c in (-87.0, 88.0, 88.72283, -87.33654, -103.97208, 0.0):
        b = np.float32(c).view(np.uint32).astype(np.int64)
        parts.append((b + np.arange(-3000, 3000)).astype(np.uint32).view(np.float32))
    parts.append(np.array([math.nan, -math.nan, math.inf, -math.inf, 0.0, -0.0, 1e-45, -1e-45,
                           3.4028235e38, -3.4028235e38], dtype=np.float32))
    xs = np.concatenate(parts)
    fb, inside = _compare32(xs)
    print(f"vexp32: {xs.size} inputs, all bits equal; fallback {float(fb[inside].mean()):.4f} in range")
    assert float(np.isnan(_fast32(parts[2])).mean()) < 0.04      # GELU backward arguments: 2 percent


def _fast32(xs):
    out = np.empty_like(xs)
    _vx().vexp32_fast_only(xs, out, xs.size)
    return out


@pytest.mark.slow
def test_vexp32_every_float32():
    """All 2^32 float32 inputs, in chunks of 2^26."""
    total_fb = total_in = 0
    for start in range(0, 1 << 32, 1 << 26):
        xs = np.arange(start, start + (1 << 26), dtype=np.uint64).astype(np.uint32).view(np.float32)
        fb, inside = _compare32(xs)
        total_fb += int((fb & inside).sum())
        total_in += int(inside.sum())
    print(f"vexp32: every float32 input, all bits equal; fallback {total_fb / total_in:.4f} in range")


# ----------------------------------------------------------------------------- the erf GELU

@numba.njit(cache=False)
def _gelu_scalar(a, out):
    for i in range(a.size):
        x = a[i]
        out[i] = np.float32((0.5 * x) * (1.0 + math.erf(x * 0.7071067811865475)))


def _compare_gelu(xs):
    V = _vx()
    ref, got, fast = np.empty_like(xs), np.empty_like(xs), np.empty_like(xs)
    _gelu_scalar(xs, ref)
    V.gelu32(xs, got, xs.size)
    V.gelu32_fast_only(xs, fast, xs.size)
    same = ref.view(np.uint32) == got.view(np.uint32)
    bad = np.flatnonzero(~same)[:5]
    assert same.all(), [(repr(xs[i]), hex(ref.view(np.uint32)[i]), hex(got.view(np.uint32)[i])) for i in bad]
    return np.isnan(fast)


def test_gelu32_bits_1m():
    rng = np.random.default_rng(7)
    normal = rng.standard_normal(300_000).astype(np.float32)
    parts = [rng.integers(0, 1 << 32, 500_000, dtype=np.uint64).astype(np.uint32).view(np.float32), normal,
             rng.uniform(-3.5, 10, 200_000).astype(np.float32)]
    for c in (-3.0, 0.0, 9.19, 2.0 ** -100, -(2.0 ** -100), 2.0 ** 100):
        b = np.float32(c).view(np.uint32).astype(np.int64)
        parts.append((b + np.arange(-3000, 3000)).astype(np.uint32).view(np.float32))
    parts.append(np.array([math.nan, -math.nan, math.inf, -math.inf, 0.0, -0.0, 1e-45, -1e-45,
                           3.4028235e38, -3.4028235e38], dtype=np.float32))
    fb = _compare_gelu(np.concatenate(parts))
    frac = float(np.isnan(_gelu_fast(normal)).mean())
    print(f"gelu32: {fb.size} inputs, all bits equal; fallback {frac:.4f} on N(0, 1) inputs")
    assert frac < 0.01          # x < -3 (0.13 percent of N(0, 1)) and the window


def test_gelu32_skips_pass_2_on_a_row_without_fallback_lanes():
    """gelu32 returns how many elements its scalar pass computed: 0 on a row of a linear layer's
    usual outputs (pass 2 skipped), the count of x < -3, NaN and tiny lanes otherwise, and every
    row keeps the scalar expression's bits, the planted lanes at the start, middle or end."""
    V = _vx()
    rng = np.random.default_rng(11)
    row = (rng.standard_normal(1024) * 0.5).clip(-2.5, 2.5).astype(np.float32)
    ref, got = np.empty_like(row), np.full_like(row, 5.0)
    _gelu_scalar(row, ref)
    assert V.gelu32(row, got, row.size) == 0
    assert np.array_equal(ref.view(np.uint32), got.view(np.uint32))
    for at in ((0,), (511,), (1023,), (3, 700, 1022)):
        for planted in (-3.5, math.nan, -math.nan, 1e-40, -math.inf):
            r = row.copy()
            r[list(at)] = planted
            want, out = np.empty_like(r), np.full_like(r, 5.0)
            _gelu_scalar(r, want)
            assert V.gelu32(r, out, r.size) == len(at), (at, planted)
            assert np.array_equal(want.view(np.uint32), out.view(np.uint32)), (at, planted)
    for n in (0, 1, 7, 17):         # short rows and the empty row
        out = np.full(max(n, 1), 5.0, np.float32)
        assert V.gelu32(row[:n], out, n) == 0
        assert np.array_equal(ref[:n].view(np.uint32), out[:n].view(np.uint32))


def test_gelu32_polynomial_is_fused():
    """The fast lane evaluates erfc's polynomial in fused multiply adds only (the multiply then add
    form had 8 more multiplies and 8 more adds in the lane's IR): faster, and every float32 input
    keeps the scalar expression's bits (test_gelu32_every_float32, slow tier; 1e6 inputs above)."""
    import re
    V = _vx()

    @numba.njit(cache=False, error_model="numpy")
    def lane(x):
        return V._gelu_lane(x, V.T_HI)

    lane(np.float32(0.5))
    ir = list(lane.inspect_llvm().values())[0]
    fmul, fadd = len(re.findall(r"= fmul ", ir)), len(re.findall(r"= fadd ", ir))
    assert fmul <= 14 and fadd <= 4, (fmul, fadd)
    xs = np.linspace(-3.0, 7.0, 4001).astype(np.float32)
    ref = np.empty_like(xs)
    _gelu_scalar(xs, ref)
    got = np.array([lane(x) for x in xs], dtype=np.float32)
    kept = ~np.isnan(got)
    assert kept.mean() > 0.99
    assert np.array_equal(got[kept].view(np.uint32), ref[kept].view(np.uint32))


def _mid_distance(w):
    """The exact distance from the float64 w to the nearest float32 rounding midpoint (Fractions)."""
    from fractions import Fraction
    f = np.float32(w)
    mids = [(Fraction(float(f)) + Fraction(float(np.nextafter(f, np.float32(s))))) / 2 for s in (-np.inf, np.inf)]
    return min(abs(Fraction(w) - m) for m in mids)


def test_gelu32_midpoint_test_is_on_the_bits():
    """Fails before (no _far_from_mid32): the fast lane's certainty test is integer operations on
    w's bits, and it is sound: whenever it keeps w, w is farther than GELU_TOL |w| from every
    float32 midpoint (the bound the error analysis needs), checked exactly with Fractions near the
    midpoints, near powers of two from both sides, for both signs and over the binades a GELU
    takes; and it keeps w once that distance is 2^17 ulps of w (at most 4 times the bound)."""
    from fractions import Fraction
    import re
    V = _vx()

    @numba.njit(cache=False)
    def far(w):
        return V._far_from_mid32(w)

    rng = np.random.default_rng(13)
    ws = []
    for e in (-101, -60, -24, -9, -1, 0, 1, 3, 30, 99):
        for base in (1.0, 1.5, 1.9999999):
            f = np.float32(math.ldexp(base, e))
            for g in (np.nextafter(f, np.float32(-np.inf)), f):
                mid = (float(g) + float(np.nextafter(g, np.float32(np.inf)))) / 2
                u = math.ulp(mid)
                for d in list(range(-140000, 140001, 1997)) + [-65537, -65536, -65535, 65535, 65536, 65537]:
                    ws.append(mid + d * u)
        p = math.ldexp(1.0, e)                                  # around a power of two
        for d in rng.integers(-1 << 30, 1 << 30, 200):
            ws.append(p + int(d) * (math.ulp(p) if d >= 0 else math.ulp(p) / 2))
    ws += list(rng.standard_normal(3000))
    kept = 0
    for w in ws:
        for sw in (w, -w):
            dist = _mid_distance(sw)
            if far(sw):
                kept += 1
                assert dist > Fraction(abs(sw)) * Fraction(V.GELU_TOL), sw
            else:
                assert dist <= 2 ** 17 * Fraction(math.ulp(sw)), sw
    assert kept > len(ws)
    ir = list(far.inspect_llvm().values())[0]
    assert not re.search(r"= (fsub|fmul|fadd|fcmp) ", ir[ir.index("define"):])


def _gelu_fast(xs):
    out = np.empty_like(xs)
    _vx().gelu32_fast_only(xs, out, xs.size)
    return out


@pytest.mark.slow
def test_gelu32_every_float32():
    for start in range(0, 1 << 32, 1 << 26):
        xs = np.arange(start, start + (1 << 26), dtype=np.uint64).astype(np.uint32).view(np.float32)
        _compare_gelu(xs)


# ----------------------------------------------------------------------------- generated kernels

def _both(k, monkeypatch):
    fs = []
    for on in ("0", "1"):
        monkeypatch.setenv("TRUESTAR_CPU_VEXP", on)
        fs.append(K.compile(k, "cpu"))
    monkeypatch.delenv("TRUESTAR_CPU_VEXP")
    return fs


def _rows(shape, seed, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    t = (torch.randn(*shape, generator=g) * 4).to(dtype)
    flat = t.view(-1)
    flat[:12] = torch.tensor([math.nan, math.inf, -math.inf, 0.0, -0.0, 100.0, -100.0, 720.0,
                              -760.0, 1e-30, 88.5, -88.0], dtype=dtype)
    return t


def _bits(t):
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.int64)


def test_flat_loop_exp_uses_vexp_same_bits(monkeypatch):
    """Softmax over 300 columns (float32 input, float64 exp argument: x - max) and exp of a
    float64 buffer: vexp before the loop, a branch free store, the bits of the scalar loop."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N = K.sym("M"), 300
    x = K.buffer("x", (M, N))
    z = K.buffer("z", (M, N), "float64")
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", N)
    mx = K.reduce_max(r, x[i, r])
    den = K.reduce_sum(r, K.exp(x[i, r] - mx))
    k = K.kernel("sm", [K.output("y", (i, j), K.exp(x[i, j] - mx) / den),
                        K.output("e", (i, j), K.exp(z[i, j] * 0.5), "float64")])
    old, new = _both(k, monkeypatch)
    assert "_vx.vexp(" not in old.art.source and "_vx.nan_bits" not in old.art.source
    assert "_vx.vexp(" in new.art.source and "_vx.nan_bits32(" in new.art.source, new.art.source
    assert "_vx.nan_bits64(" in new.art.source
    for m in (1, 7):
        ins = {"x": _rows((m, N), m), "z": _rows((m, N), m + 10, torch.float64) * 60}
        a, b = old(**ins), new(**ins)
        for n in ("y", "e"):
            assert torch.equal(_bits(a[n]), _bits(b[n])), n


def test_flat_loop_gelu_backward_uses_vexp32_same_bits(monkeypatch):
    """The GELU backward of a float32 MLP: exp of a float32 argument (expf) through vexp32 and
    erf in its own loop, so the loop itself has no call left; the bits of the scalar loop."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N = K.sym("M"), 1024
    g, x = K.buffer("g", (M, N)), K.buffer("x", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    xv = x[i, j]
    cdf = ir.round32(ir.round32(1.0 + ir.round32(ir.erf(ir.round32(xv * 0.7071067811865475)))) * 0.5)
    pdf = ir.round32(ir.round32(ir.exp(ir.round32(ir.round32(xv * xv) * -0.5))) * 0.3989422804014327)
    k = K.kernel("gelu_bwd", [K.output("y", (i, j), g[i, j] * ir.round32(cdf + ir.round32(xv * pdf)))])
    old, new = _both(k, monkeypatch)
    assert "math.exp(" in old.art.source and "_vx." not in old.art.source
    src = new.art.source
    assert "_vx.vexp32(" in src and "math.erf(_vx.as32(" in src and "_vx.nan_bits32(" in src, src
    body = src[src.index("def kern"):]
    assert "math.exp(" not in body
    for m in (1, 5):
        ins = {"g": _rows((m, N), 20 + m), "x": _rows((m, N), 30 + m)}
        a, b = old(**ins), new(**ins)
        assert torch.equal(_bits(a), _bits(b))


def test_vexp_switch_restores_the_old_key(monkeypatch):
    M = K.sym("M")
    x = K.buffer("x", (M, 256))
    i, j = K.axis("i", M), K.axis("j", 256)
    k = K.kernel("e", [K.output("y", (i, j), K.exp(x[i, j] * 2.0))])
    monkeypatch.setenv("TRUESTAR_CPU_VEXP", "0")
    key_old = K.kernel_key(k, "cpu")
    monkeypatch.delenv("TRUESTAR_CPU_VEXP")
    assert key_old != K.kernel_key(k, "cpu")


def test_wrong_type_inference_is_a_compile_error():
    """as32 / as64 never convert: a float64 value where float32 was inferred is a typing error."""
    V = _vx()

    @numba.njit
    def f(a):
        return V.as32(a[0] * 2.0)

    with pytest.raises((TypeError, numba.core.errors.TypingError)):
        f(np.ones(2, np.float32))


def test_flat_loop_gelu_uses_gelu32_same_bits(monkeypatch):
    """torch's erf GELU of a float32 value, stored as float32 and rounded inside a product
    (round32): cpu_vexp.gelu32 before the loop, the bits of the scalar loop."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N = K.sym("M"), 512
    x, w = K.buffer("x", (M, N)), K.buffer("w", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    xv = ir.round32(x[i, j] * 3.0)

    def gelu(v):
        return (0.5 * v) * (1.0 + ir.erf(v * 0.7071067811865475))

    # one output per kernel: a flat loop each (a kernel with several outputs on the same axes is one
    # fused loop nest, cpu_backend.emit_fused, which keeps math.erf: checked for its bits below)
    ky = K.kernel("gelu_y", [K.output("y", (i, j), gelu(xv))])
    kz = K.kernel("gelu_z", [K.output("z", (i, j), ir.round32(gelu(xv)) * w[i, j])])
    for k, n in ((ky, "y"), (kz, "z")):
        old, new = _both(k, monkeypatch)
        assert "math.erf(" in old.art.source and "_vx." not in old.art.source
        src = new.art.source
        assert src.count("_vx.gelu32(") == 1, src
        body = src[src.index("def kern"):]
        assert "math.erf(" not in body
        for m in (1, 6):
            ins = {"x": _rows((m, N), 40 + m), "w": _rows((m, N), 50 + m)}
            ins = {name: v for name, v in ins.items() if name in {t.name for t in k.inputs}}
            a, b = old(**ins), new(**ins)      # one output: the tensor itself
            assert torch.equal(_bits(a), _bits(b)), n
    k2 = K.kernel("gelu_yz", [K.output("y", (i, j), gelu(xv)),
                              K.output("z", (i, j), ir.round32(gelu(xv)) * w[i, j])])
    old, new = _both(k2, monkeypatch)
    for m in (1, 6):
        ins = {"x": _rows((m, N), 40 + m), "w": _rows((m, N), 50 + m)}
        a, b = old(**ins), new(**ins)
        for n in ("y", "z"):
            assert torch.equal(_bits(a[n]), _bits(b[n])), n


def test_flat_loop_sigmoid_uses_vexp_same_bits(monkeypatch):
    """SiLU over 300 columns in float32 (vexp32 of -|x|) and float64 (vexp), and the SiLU of a
    linear layer's float32 rounded sums (the gate of decode's MLP, a shared contraction kernel):
    the exp of each sigmoid runs in cpu_vexp before the loop and the loop gives the bits of the
    scalar _sigmoid (TRUESTAR_CPU_VEXP=0), NaN, infinities, -0 and saturated values included."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N, R = K.sym("M"), 300, 64
    x = K.buffer("x", (M, N))
    z = K.buffer("z", (M, N), "float64")
    a, w = K.buffer("a", (M, R)), K.buffer("w", (N, R))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", R)
    h = ir.Unary("round32", K.reduce_sum(r, a[i, r] * w[j, r]))
    k = K.kernel("silu", [K.output("y", (i, j), x[i, j] * K.sigmoid(x[i, j]))])
    k64 = K.kernel("silu64", [K.output("e", (i, j), z[i, j] * K.sigmoid(z[i, j]), "float64")])
    kl = K.kernel("lin_silu", [K.output("y", (i, j), h * K.sigmoid(h))])
    for kk, names in ((k, ("y",)), (k64, ("e",)), (kl, ("y",))):
        old, new = _both(kk, monkeypatch)
        body_old, body_new = (f.art.source.split("def kern(")[1] for f in (old, new))
        assert "_sigmoid_e(" not in body_old and "_sigmoid(" in body_old
        assert "_sigmoid_e(" in body_new and "_vx.vexp" in body_new, body_new
        for m in (1, 5):
            ins = {"x": _rows((m, N), m), "z": _rows((m, N), m + 10, torch.float64) * 60,
                   "a": _rows((m, R), m + 20) * 0.1, "w": _rows((N, R), m + 30) * 0.1}
            ins = {nm: v for nm, v in ins.items() if nm in {b.name for b in kk.inputs}}
            ra, rb = old(**ins), new(**ins)
            if not isinstance(ra, dict):
                ra, rb = {names[0]: ra}, {names[0]: rb}
            for n in names:
                assert torch.equal(_bits(ra[n]), _bits(rb[n])), n


def test_softmax_row_computes_its_exp_once(monkeypatch):
    """A softmax row's sum and its output take exp of the same values: the row's vexp buffer of the
    sum is read back by the output loop (one vexp call per row, not two), with the scalar loop's bits;
    masked rows (-inf scores, the decode step's empty cache slots) included."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    M, N = K.sym("M"), 256
    x = K.buffer("x", (M, N))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", N)
    mx = K.reduce_max(r, x[i, r])
    den = K.reduce_sum(r, K.exp(x[i, r] - mx))
    k = K.kernel("sm1", [K.output("y", (i, j), K.exp(x[i, j] - mx) / den)])
    old, new = _both(k, monkeypatch)
    body = new.art.source.split("def kern(")[1]
    assert body.count("_vx.vexp(") == 1, body
    for m in (1, 8):
        xs = _rows((m, N), m + 3)
        xs[:, 64:] = -math.inf
        assert torch.equal(_bits(old(x=xs)), _bits(new(x=xs))), m
