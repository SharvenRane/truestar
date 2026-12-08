"""The NumPy mirror of the round once Triton helpers (kernel/pairmirror.py, docs/ROUND_ONCE.md
"Derived bounds"): its exact float32 fused multiply add, and the generated source executed on the CPU
against the float64 sequence and against Fraction arithmetic."""
import math
from fractions import Fraction as F

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from truestar.kernel import pairbound as B  # noqa: E402
from truestar.kernel import pairmirror as M  # noqa: E402
from truestar.kernel import roundonce as R  # noqa: E402

ALL = ("exp", "log", "erf", "tanh", "rsqrt", "sigmoid")


def _rn32(q: F) -> float:
    """q rounded to nearest even float32, with subnormals and overflow, by integer arithmetic."""
    if q == 0:
        return 0.0
    s = -1 if q < 0 else 1
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if F(2) ** e > a:
        e -= 1
    g = F(2) ** (max(e, -126) - 23)
    n, r = divmod(a, g)
    n, r = int(n), F(r)
    if 2 * r > g or (2 * r == g and n % 2 == 1):
        n += 1
    v = n * g
    return s * math.inf if v >= F(2) ** 128 else s * float(v)


def _operands(rng, n):
    """Random bit patterns, scaled normals, products cancelled by the addend, subnormals, zeros."""
    out = []
    b = rng.integers(0, 1 << 32, (3, n), dtype=np.uint64).astype(np.uint32).view(np.float32)
    out.append(b)
    out.append((rng.standard_normal((3, n)) * rng.choice([1e-38, 1e-20, 1e-3, 1.0, 1e3, 1e20], (3, n))).astype(np.float32))
    c = b.copy()
    with np.errstate(all="ignore"):
        c[2] = (-(c[0].astype(np.float64) * c[1].astype(np.float64))).astype(np.float32)
    out.append(c)
    d = rng.standard_normal((3, n)).astype(np.float32)
    d[0, : n // 3] = (rng.integers(1, 1 << 23, n // 3)).astype(np.uint32).view(np.float32)   # subnormal
    d[2, n // 3: 2 * n // 3] = np.float32(-0.0)
    d[1, 2 * n // 3:] = np.float32(0.0)
    out.append(d)
    return out


@pytest.mark.parametrize("impl", ["fma32", "fma32_numpy"])
def test_fma32_is_the_exact_fused_multiply_add(impl):
    """Against Fraction arithmetic rounded by integers: every finite case, the sign of an exact 0."""
    fn = getattr(M, impl)
    rng = np.random.default_rng(11)
    bad = []
    for a, b, c in _operands(rng, 3000):
        with np.errstate(all="ignore"):
            y = fn(a, b, c)
        for i in range(a.size):
            if not (np.isfinite(a[i]) and np.isfinite(b[i]) and np.isfinite(c[i])):
                continue
            exact = F(float(a[i])) * F(float(b[i])) + F(float(c[i]))
            want = _rn32(exact)
            if exact == 0:     # IEEE: x*y + z exactly 0 is +0 unless both a*b and c are -0 ... or -0
                pa = math.copysign(1.0, float(a[i])) * math.copysign(1.0, float(b[i]))
                want = -0.0 if (pa < 0 and math.copysign(1.0, float(c[i])) < 0) else 0.0
            got = float(y[i])
            if got != want or math.copysign(1.0, got) != math.copysign(1.0, want):
                bad.append((float(a[i]), float(b[i]), float(c[i]), got, want))
    assert not bad, bad[:5]


def test_fma32_specials_follow_ieee():
    inf, nan = np.float32(np.inf), np.float32(np.nan)
    a = np.array([inf, 0.0, inf, 1.0, nan, 3e38], np.float32)
    b = np.array([0.0, inf, 1.0, 1.0, 1.0, 10.0], np.float32)
    c = np.array([1.0, 1.0, -inf, nan, 1.0, 0.0], np.float32)
    with np.errstate(all="ignore"):
        y = M.fma32(a, b, c)
    assert np.isnan(y[:5]).all() and y[5] == np.inf


def _inputs(name, n=1 << 16, seed=5):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(np.uint32).view(np.float32)
    normals = (rng.standard_normal(n) * 6).astype(np.float32)
    edges = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 2.0 ** -126, 2.0 ** -149, 3.4028235e38,
                      -87.0, 88.5, -104.0, 89.0, 32.0, 32.000004, -87.00001, 2.0 ** -26, 2.0 ** -14,
                      -(2.0 ** -14), 2.0 ** -40, 0.75, 4.0, 10.0, 0.25, 1.4142135, 0.70710677,
                      float.fromhex("-0x1.250c02p-10")], np.float32)
    near = (edges.view(np.int32)[:, None] + np.arange(-8, 9, dtype=np.int32)[None, :]).reshape(-1).view(np.float32)
    return np.concatenate([bits, normals, np.abs(normals), near])


@pytest.mark.parametrize("name", ALL)
def test_mirror_gives_the_float64_sequence_bits(name):
    """The generated Triton source of the fast form (pair, certificate, special values, fallback),
    executed by the mirror, gives the torch evaluator's bits (the definition): random bit patterns,
    normals and the neighbours of every threshold. rsqrt and sigmoid are the opt in pairs."""
    ns = M.module([name], functions=ALL)
    x = _inputs(name)
    y = M.call(ns, f"_ro_{name}", x)
    want = R.apply(name, torch.from_numpy(x.copy()), torch.float32).numpy()
    same = (np.asarray(y).view(np.int32) == want.view(np.int32)) | ((np.asarray(y) == 0) & (want == 0))
    assert same.all(), [hex(v) for v in x.view(np.uint32)[~same][:8]]
    # and the pair certified most of the certified range (the threshold neighbours hold a few hard
    # cases: rsqrt of 4^j (4 - 2^-21) lies 2^-48 from a float32 midpoint)
    out = M.call(ns, f"_ro_{name}_pair", x)
    live = np.asarray(out[-1]).astype(bool)
    ok = live & np.asarray(ns["_ro_sure"](M._arr(np.asarray(out[0])), M._arr(np.asarray(out[1])),
                                          R.fast_bound(name))).astype(bool)
    assert live.sum() > 1000 and ok.sum() >= live.sum() * (1 - 1e-4)


def test_mirror_follows_the_generator(monkeypatch):
    """The mirror is the generated source: a changed generator changes the mirror's results."""
    x = np.linspace(-3, 3, 1001).astype(np.float32)
    base = np.asarray(M.call(M.module(["exp"]), "_ro_exp_pair", x)[0])
    orig = R._fast_triton
    monkeypatch.setattr(R, "_fast_triton", lambda n: orig(n).replace("    h = ah + al\n", "    h = ah + al * 2.0\n"))
    pert = np.asarray(M.call(M.module(["exp"]), "_ro_exp_pair", x)[0])
    assert not np.array_equal(base.view(np.int32), pert.view(np.int32))


# ----------------------------------------------------------------------------- against Fractions

def _truth(name, x: float, extra) -> B.Iv:
    """An enclosure of the pair's target, f(x) times the pair's scale, from rational arithmetic."""
    Q = F
    if name == "exp":
        return B._exp_iv(Q(x) - int(extra) * B.LN2)
    if name == "log":
        m, e = math.frexp(x)                      # x = m 2^e, m in [1/2, 1)
        m, e = Q(m) * 2, e - 1
        if m > Q(1.4142135381698608):
            m, e = m / 2, e + 1
        s = (m - 1) / (m + 1)
        acc, p = Q(0), s
        for n in range(40):
            acc += p / (2 * n + 1)
            p *= s * s
        tail = abs(p) / (1 - s * s)
        return Q(e) * B.LN2 + B.Iv(2 * acc - 2 * tail, 2 * acc + 2 * tail)
    if name == "erf":
        return B._erf_point(abs(Q(x)))
    if name == "tanh":
        e = B._exp_neg(2 * abs(Q(x)))
        return B.Iv((1 - e.hi) / (1 + e.hi), (1 - e.lo) / (1 + e.lo))
    if name == "rsqrt":
        j = int(extra)
        return B._sqrt_iv(B.Iv(Q(x) / Q(4) ** j)).recip()
    if name == "sigmoid":
        k = int(extra)
        e = B._exp_neg(Q(x))
        return B.Iv(Q(2) ** k / (1 + e.hi), Q(2) ** k / (1 + e.lo))
    raise ValueError(name)


def _live_sample(name, n, seed):
    rng = np.random.default_rng(seed)
    lo, hi = {"exp": (-87.0, 88.5), "log": (1e-37, 3e38), "erf": (2.0 ** -40, 3.9999998),
              "tanh": (2.0 ** -40, 9.999999), "rsqrt": (1.2e-38, 3e38), "sigmoid": (-87.0, 32.0)}[name]
    if name in ("log", "rsqrt", "erf", "tanh"):
        x = np.exp(rng.uniform(math.log(lo), math.log(hi), n))       # every binade
    else:
        x = rng.uniform(lo, hi, n)
    return x.astype(np.float32)


@pytest.mark.parametrize("name", ALL)
def test_pair_error_is_within_the_derived_bound_against_fractions(name):
    """|h + l - f(x)| <= DERIVED bound |f(x)| on random inputs of the certified range, f(x) enclosed
    by exact rational arithmetic (series with remainders, decimal exp and sqrt widened). The check
    counts the enclosure's width against the pair."""
    ns = M.module([name], functions=ALL)
    x = _live_sample(name, 600, 3)
    out = M.call(ns, f"_ro_{name}_pair", x)
    h, l, live = np.asarray(out[0]), np.asarray(out[1]), np.asarray(out[-1]).astype(bool)
    extra = np.asarray(out[2]) if len(out) == 4 else np.zeros(x.shape)
    bound = F(B.RECORDED[name]["bound"])
    worst = F(0)
    n = 0
    for i in range(x.size):
        if not live[i]:
            continue
        t = _truth(name, float(x[i]), extra[i])
        v = F(float(h[i])) + F(float(l[i]))
        dev = max(abs(v - t.lo), abs(v - t.hi)) / t.mig()
        worst = max(worst, dev)
        n += 1
    assert n > 300
    assert worst <= bound, (name, math.log2(worst), B.RECORDED[name]["bound_log2"])
    assert worst > bound / 64         # the enclosures are tight enough to see the pair's own error


@pytest.mark.parametrize("fmt", ["float16", "bfloat16"])
def test_narrow_certificate_gives_the_float64_sequence_narrow_bits(fmt):
    """pairmirror.narrow_certified: where it certifies, the stored narrow value equals the float64
    sequence's float32 result rounded to the narrow format; it refuses rsqrt of 0x587ffffe, whose
    result lies just above 2^-25, float16's rounding point between 0 and its smallest subnormal (the
    one input of every certified range it leaves, docs/ROUND_ONCE.md "Narrow outputs")."""
    for name in ("exp", "log", "rsqrt", "sigmoid"):
        ns = M.module([name], functions=ALL)
        x = _live_sample(name, 1 << 14, 7)
        if name == "rsqrt":
            x = np.concatenate([x, np.array([0x587FFFFE], np.uint32).view(np.float32)])
        out = M.call(ns, f"_ro_{name}_pair", x)
        h, l, live = np.asarray(out[0]), np.asarray(out[1]), np.asarray(out[-1]).astype(bool)
        sc = np.asarray(out[2]).astype(np.int64) if len(out) == 4 else np.zeros(x.shape, np.int64)
        if name in ("rsqrt", "sigmoid"):     # these return the exponent to subtract
            sc = -sc
        ok, bits = M.narrow_certified(h, l, sc, R.DERIVED_CERT[name], fmt)
        ok = ok & live
        _, r32 = M.ref_values(name, x)
        assert ok.sum() > live.sum() * 0.99, name
        assert (bits[ok] == M.narrow_bits(r32, fmt)[ok]).all(), name
        if name == "rsqrt" and fmt == "float16":
            assert live[-1] and not ok[-1]


def test_minimum_and_maximum_give_the_number_beside_a_nan():
    """tl.minimum and tl.maximum do not propagate NaN by default (the GPU min and max instructions
    give the other operand), so the mirror does the same: the erf pair clamps a NaN input to 0.75."""
    nan = np.float32("nan")
    a = np.array([nan, 1.0, nan], np.float32)
    b = np.array([0.75, nan, nan], np.float32)
    assert np.array_equal(np.asarray(M._TL.maximum(a, b))[:2], np.float32([0.75, 1.0]))
    assert np.array_equal(np.asarray(M._TL.minimum(a, b))[:2], np.float32([0.75, 1.0]))
    assert np.isnan(np.asarray(M._TL.maximum(a, b))[2])
    ns = M.module(["erf"], functions=ALL)
    x = np.array([nan, 0.5, 2.0], np.float32)         # 0.5 and 2.0 are live: both branches run
    h, l, live = (np.asarray(v) for v in M.call(ns, "_ro_erf_pair", x))
    h75, l75, _ = (np.asarray(v) for v in M.call(ns, "_ro_erf_pair", np.array([0.75, 0.5, 2.0], np.float32)))
    assert not live[0] and h[0] == h75[0] and l[0] == l75[0]


def test_call_in_blocks_runs_the_branches_per_block():
    """A block with no live element skips the pair's branches: with block=4 the dead elements of a
    block of subnormals keep zeros, while as one block (live 0.1 elsewhere in the array) they get the
    branch's values. Live elements and the final values are the same either way."""
    ns = M.module(["tanh"], functions=ALL)
    x = np.array([1e-45, 2e-45, 3e-45, 4e-45, 0.1, 0.2, 0.3, 0.4], np.float32)
    whole = [np.asarray(v) for v in M.call(ns, "_ro_tanh_pair", x)]
    blocked = [np.asarray(v) for v in M.call(ns, "_ro_tanh_pair", x, block=4)]
    assert np.array_equal(whole[-1], blocked[-1]) and not whole[-1][:4].any() and whole[-1][4:].all()
    assert (blocked[0][:4] == 0).all() and (whole[0][:4] != 0).all()
    assert np.array_equal(whole[0][4:].view(np.int32), blocked[0][4:].view(np.int32))
    assert np.array_equal(np.asarray(M.call(ns, "_ro_tanh", x)).view(np.int32),
                          np.asarray(M.call(ns, "_ro_tanh", x, block=4)).view(np.int32))
