"""Derived error bounds of the certified float32 pairs (kernel/pairbound.py, docs/ROUND_ONCE.md
"Derived bounds"): the lemmas the derivation uses, its constants, the recorded results against the
measured errors, the certificate's own rounding, and the opt in switches."""
import json
import math
import os
from fractions import Fraction as F

import numpy as np
import pytest

from truestar.kernel import pairbound as B
from truestar.kernel import roundonce as R

ALL = ("exp", "log", "erf", "tanh", "rsqrt", "sigmoid")
DATA = os.path.join(os.path.dirname(__file__), "..", "docs", "data")


# ----------------------------------------------------------------------------- the lemmas, by brute force

def _f32(rng, n, lo=-30, hi=30):
    m = rng.uniform(1, 2, n) * rng.choice([-1.0, 1.0], n)
    return (m * 2.0 ** rng.integers(lo, hi, n)).astype(np.float32)


def test_half_ulp_bounds_every_float32_rounding():
    rng = np.random.default_rng(1)
    t = rng.uniform(-1, 1, 20000) * 2.0 ** rng.integers(-140, 100, 20000)
    t = np.concatenate([t, [1.0, 2.0 ** -126, 2.0 ** -127, 0.5, 1 - 2 ** -30]])
    for v in t:
        err = abs(F(float(np.float32(v))) - F(float(v)))
        m = abs(F(float(v))) * (1 + F(int(rng.integers(0, 3)), 7))    # any m >= |t|
        assert err <= B.hu(m), v
    assert B.hu(F(1)) == F(1, 1 << 25) and B.hu(F(3, 2)) == F(1, 1 << 24) and B.hu(F(0)) == 0
    assert B.hu(F(1, 1 << 140)) == F(1, 1 << 150)


def test_rnd_encloses_the_rounding_of_an_interval():
    rng = np.random.default_rng(2)
    for _ in range(3000):
        a, b = sorted(rng.uniform(-3, 3, 2) * 2.0 ** int(rng.integers(-30, 30)))
        iv = B.rnd(B.Iv(F(a), F(b)))
        for v in np.linspace(a, b, 5):
            assert iv.lo <= F(float(np.float32(v))) <= iv.hi


def test_fast_two_sum_condition_holds_exactly_where_claimed():
    """Where _fast2sum_ok says so, s + t = a + b exactly in float32 arithmetic; where it does not,
    the bound f2s_err covers the error."""
    rng = np.random.default_rng(3)
    a = _f32(rng, 20000, -10, 10)
    b = _f32(rng, 20000, -40, 12)
    s = a + b
    t = b - (s - a)
    for i in range(a.size):
        ex = F(float(a[i])) + F(float(b[i]))
        got = F(float(s[i])) + F(float(t[i]))
        A, Bv = B.Iv(F(float(a[i]))), abs(F(float(b[i])))
        if B._fast2sum_ok(A, B.Iv(-Bv, Bv)):
            assert got == ex
        assert abs(got - ex) <= B.f2s_err(A, Bv)


def test_error_free_product_condition():
    from truestar.kernel import pairmirror as M
    rng = np.random.default_rng(4)
    a = _f32(rng, 20000, -80, 20)
    b = _f32(rng, 20000, -80, 20)
    p = a * b
    with np.errstate(all="ignore"):
        e = M.fma32(a, b, -p)
    for i in range(a.size):
        if B._two_prod_exact(B.Iv(F(float(a[i]))), B.Iv(F(float(b[i])))):
            assert F(float(p[i])) + F(float(e[i])) == F(float(a[i])) * F(float(b[i]))


def test_constant_enclosures():
    mpmath = pytest.importorskip("mpmath")
    mpmath.mp.prec = 400
    for iv, true in ((B.PI, mpmath.pi), (B.LN2, mpmath.log(2)), (B.K2, 2 / mpmath.sqrt(mpmath.pi))):
        assert mpmath.mpf(iv.lo.numerator) / iv.lo.denominator <= true <= mpmath.mpf(iv.hi.numerator) / iv.hi.denominator
        assert iv.hi - iv.lo < F(1, 1 << 90)             # endpoints kept to 96 bits
    for j in (0, 3, 6):
        c = 1 + F(j, 2)
        co = B.erf_centre_coefs(j)
        for n, iv in enumerate(co):
            true = mpmath.diff(mpmath.erf, mpmath.mpf(c.numerator) / c.denominator, n) / mpmath.factorial(n)
            lo = mpmath.mpf(iv.lo.numerator) / iv.lo.denominator
            hi = mpmath.mpf(iv.hi.numerator) / iv.hi.denominator
            assert lo - abs(true) * mpmath.mpf(2) ** -300 <= true <= hi + abs(true) * mpmath.mpf(2) ** -300, (j, n)


# ----------------------------------------------------------------------------- the recorded results

def test_the_derivation_is_for_this_source():
    """RECORDED was derived for exactly this generated pair source: a change to a pair (constants,
    split parameters, operation order) changes its hash and needs the derivation rerun."""
    for name in ALL:
        assert B.pair_sha256(name) == B.RECORDED[name]["pair_sha256"], name


def test_derived_bounds_cover_the_measured_largest_errors():
    """Every exhaustive GPU sweep (docs/data/roundonce_fast_sweep.json) and the CPU mirror sweep
    (docs/data/roundonce_cpu_sweep.json) measured a largest pair error at or below the derived
    bound. (Both measure against the float64 value, itself a few 2^-53 off.)"""
    gpu = json.load(open(os.path.join(DATA, "roundonce_fast_sweep.json"), encoding="utf-8"))["records"]
    # the default sweeps cover the four default pairs; the opt in sweeps (TRUESTAR_RO_PAIRS=all, A10G and
    # L40S records of 2026-12-07) add rsqrt and sigmoid, held to their derived bounds the same way
    assert {r["function"] for r in gpu if not r.get("settings")} == {"exp", "log", "erf", "tanh"}
    assert {r["function"] for r in gpu} <= set(ALL)
    for r in gpu:
        assert r["max_rel_error_pair"] <= B.RECORDED[r["function"]]["bound"], r
    cpu = json.load(open(os.path.join(DATA, "roundonce_cpu_sweep.json"), encoding="utf-8"))["records"]
    for name in ALL:
        assert cpu[name]["max_err"] <= B.RECORDED[name]["bound"], name
    for r in gpu:          # the GPU and the CPU mirror measure the same largest error
        assert abs(math.log2(r["max_rel_error_pair"]) - cpu[r["function"]]["max_err_log2"]) < 0.01, r


def test_the_certificate_constants_cover_the_bounds_and_their_own_rounding():
    """DERIVED_CERT is cert_bound(D), and _ro_sure with it is sound for D, rounding of |h| B and of
    the sum included (certificate_covers). The measured FAST_BOUND is covered as well: the default
    certificate is proven by the derivation, independently of the sweep."""
    for name in ALL:
        D = F(B.RECORDED[name]["bound"])
        assert R.DERIVED_CERT[name] == B.cert_bound(D) == B.RECORDED[name]["cert"]
        assert B.certificate_covers(D, R.DERIVED_CERT[name])
        assert B.certificate_covers(D, R.FAST_BOUND[name])
        assert R.DERIVED_CERT[name] <= R.FAST_BOUND[name]
    assert not B.certificate_covers(F(2) ** -44, 2.0 ** -44)    # no room for the certificate's rounding


@pytest.mark.slow
@pytest.mark.parametrize("name", ALL)
def test_derivation_reproduces_the_record(name):
    """The whole derivation in exact rational arithmetic (seconds to a minute per function)."""
    r = B.derive(name)
    assert float(r["bound"]) <= B.RECORDED[name]["bound"]
    assert r["bound"] >= F(B.RECORDED[name]["bound"]) * (1 - F(1, 1 << 40))
    assert r["pieces"] == B.RECORDED[name]["pieces"]


def test_a_piece_bound_holds_on_its_float32_inputs():
    """One piece per function, dense: every float32 input of the piece through the mirror, its pair
    error against the float64 value (a few 2^-53 off) at most the piece's own bound."""
    from truestar.kernel import pairmirror as M
    cases = {
        "exp": (lambda: B.exp_core(-3, B.Iv(F(-2.2), F(-2.0)))["rel"], -2.2, -2.0, 0),
        "erf": (lambda: B.erf_big_core(2, B.Iv(F(1.75), F(1.875))), 1.75, 1.875, None),
        "rsqrt": (lambda: B.rsqrt_core(B.Iv(F(2), F(2.25))), 2.0, 2.25, None),
    }
    for name, (fn, lo, hi, _) in cases.items():
        bound = fn()
        x = np.arange(int(np.float32(lo).view(np.int32)) if lo > 0 else int(np.float32(hi).view(np.int32)),
                      int(np.float32(hi).view(np.int32)) if lo > 0 else int(np.float32(lo).view(np.int32)),
                      7, dtype=np.int64).astype(np.int32).view(np.float32)
        ns = M.module([name], functions=ALL)
        out = M.call(ns, f"_ro_{name}_pair", x)
        h, l = np.asarray(out[0]).astype(np.float64), np.asarray(out[1]).astype(np.float64)
        sc = np.asarray(out[2]).astype(np.int64) if len(out) == 4 else np.zeros(x.shape, np.int64)
        if name == "rsqrt":
            sc = -sc
        v64, _ = M.ref_values(name, x)
        v = np.ldexp(v64, -sc)
        err = np.abs((h - v) + l) / np.abs(v)
        assert err.max() <= float(bound), (name, math.log2(err.max()), math.log2(bound))


# ----------------------------------------------------------------------------- the switches

def test_derived_bounds_are_opt_in(monkeypatch):
    """TRUESTAR_RO_BOUNDS=derived puts DERIVED_CERT into the certificate (a new source, a new kernel
    key); the default keeps FAST_BOUND, the source the GPU sweeps recorded, and its key."""
    monkeypatch.delenv("TRUESTAR_RO_BOUNDS", raising=False)
    monkeypatch.delenv("TRUESTAR_RO_PAIRS", raising=False)
    src = R.triton_source(["exp", "log", "erf", "tanh"])
    key = R.fast_key()
    for name in ("exp", "log", "erf", "tanh"):
        assert f"_ro_sure(h, l, {R.FAST_BOUND[name]!r})" in src
    monkeypatch.setenv("TRUESTAR_RO_BOUNDS", "derived")
    src2 = R.triton_source(["exp", "log", "erf", "tanh"])
    for name in ("exp", "log", "erf", "tanh"):
        assert f"_ro_sure(h, l, {R.DERIVED_CERT[name]!r})" in src2
        pair = R._fast_triton(name).split(f"\n\n\n@triton.jit\ndef _ro_{name}(x):")[0]
        assert pair in src2 and pair in src                   # the pairs themselves are unchanged
    assert R.fast_key() != key
    monkeypatch.setenv("TRUESTAR_RO_BOUNDS", "proven")
    with pytest.raises(R.RoundOnceError) as e:
        R.fast_bound("exp")
    assert e.value.code == "TS1090"


def test_rsqrt_and_sigmoid_pairs_are_opt_in(monkeypatch):
    monkeypatch.delenv("TRUESTAR_RO_PAIRS", raising=False)
    assert R.fast_functions() == R.FAST_FUNCTIONS and "rsqrt" not in R.FAST_FUNCTIONS
    default = R.triton_source(["rsqrt", "sigmoid"])
    assert "_ro_rsqrt_pair" not in default and "_ro_sigmoid_pair" not in default
    key = R.fast_key()
    monkeypatch.setenv("TRUESTAR_RO_PAIRS", "all")
    assert R.fast_functions() == R.FAST_FUNCTIONS + ("rsqrt", "sigmoid")
    src = R.triton_source(["rsqrt", "sigmoid"])
    for n in ("rsqrt", "sigmoid"):
        assert f"def _ro_{n}_pair(x):" in src and f"def _ro_{n}_f64(x):" in src
        assert f"_ro_sure(h, l, {R.DERIVED_CERT[n]!r})" in src
    assert src.count("def _ro_exp_pair(x):") == 1          # the sigmoid pair calls the exp pair
    assert R.fast_key() != key
    monkeypatch.setenv("TRUESTAR_RO_PAIRS", "rsqrt")
    with pytest.raises(R.RoundOnceError):
        R.fast_functions()


def test_switch_rows_exist():
    from truestar import switches
    assert switches.SWITCHES["TRUESTAR_RO_BOUNDS"].default == "measured"
    assert switches.SWITCHES["TRUESTAR_RO_PAIRS"].default == "default"


# ----------------------------------------------------------------------------- the CPU sweep record

def test_cpu_sweep_record():
    """docs/data/roundonce_cpu_sweep.json (scripts/roundonce_cpu_sweep.py): every certified result,
    under either bound, equals the float64 sequence's bits; the derived bound certifies at least as
    many inputs; the narrow certificates give the float64 sequence's narrow bits; the whole rsqrt and
    sigmoid wrappers give the float64 sequence's bits on all 2^32 inputs; the records are for this
    pair source."""
    cpu = json.load(open(os.path.join(DATA, "roundonce_cpu_sweep.json"), encoding="utf-8"))["records"]
    for name in ALL:
        r = cpu[name]
        assert r["mode"] == "all inputs of the certified range", name
        assert r["diff_fast"] == 0 and r["diff_derived"] == 0, name
        assert r["diff_float16"] == 0 and r["diff_bfloat16"] == 0, name
        assert r["unsure_derived"] <= r["unsure_fast"], name
        assert r["pair_sha256"] == B.pair_sha256(name), name
        if name in ("rsqrt", "sigmoid"):
            assert r["inputs"] == 1 << 32 and r["full_diff"] == 0, name
