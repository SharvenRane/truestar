"""Error certificates (docs/CERTIFICATES.md): every shipped certificate checks against the code; wrong
certificates and planted code changes are refused; the lemmas the checker trusts hold on exhaustive and
random exact (Fraction) rounding in small formats."""

import copy
import json
import math
import os
import random
from fractions import Fraction

import pytest

from truestar.certs import checker as C
from truestar.certs import links as L
from truestar.certs.forms import CertError, Form, evaluate, gamma, ln2_enclosure

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CERTS = os.path.join(ROOT, "proofs", "certs")


def _doc(name, **grid):
    d = C.load(os.path.join(CERTS, name + ".json"))
    if grid:
        d = copy.deepcopy(d)
        d["grid"] = {k: v for k, v in grid.items()}
    return d


def _step(doc, sid):
    return next(s for s in doc["steps"] if s["id"] == sid)


# ----------------------------------------------------------------------------- the shipped set

def test_every_shipped_certificate_checks():
    res = C.check_dir(CERTS)
    bad = [(r.id, r.failure) for r in res if not r.ok]
    assert not bad, bad
    ids = {r.id for r in res}
    assert {"acc16_sum_float16", "acc16_sum_bfloat16", "gemm_any_order", "gemm_cpu_f64", "opbounds_matmul",
            "opbounds_sum", "opbounds_mean", "unit_roundoff", "ts_exp", "magnitude_mul", "magnitude_add",
            "magnitude_sub", "ibp_sum", "ro_pairs"} <= ids
    # distinct code bounds certified (the links): at least 6
    assert len({r.link for r in res}) >= 6
    assert all(r.points >= 1 for r in res)
    assert sum(r.points for r in res) > 40000


SHIPPED = os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "data")


def test_the_package_ships_the_same_certificates():
    """The wheel carries a copy (truestar/certs/data, package data) so `truestar certs check` works from an
    installed wheel, where proofs/certs is absent; it must be the repository's set, byte for byte."""
    def files(d):
        return sorted(f for f in os.listdir(d) if f.endswith(".json"))
    assert files(SHIPPED) == files(CERTS)
    for f in files(CERTS):
        with open(os.path.join(CERTS, f), "rb") as a, open(os.path.join(SHIPPED, f), "rb") as b:
            assert a.read().replace(b"\r\n", b"\n") == b.read().replace(b"\r\n", b"\n"), f
    assert all(r.ok for r in C.check_dir(SHIPPED))


def test_default_dir_falls_back_to_the_shipped_copy(monkeypatch):
    real = os.path.isdir
    monkeypatch.setattr(C.os.path, "isdir", lambda p: False if p.endswith(os.path.join("proofs", "certs"))
                        else real(p))
    assert C.default_dir() == SHIPPED


def test_cli_check_exit_codes_and_agent_json(tmp_path, capsys):
    from truestar.cli import main
    assert main(["certs", "check", "--id", "unit_roundoff", "--format", "agent"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["command"] == "certs check" and doc["status"] == "ok"
    assert doc["certificates"][0]["id"] == "unit_roundoff" and doc["certificates"][0]["ok"]
    bad = _doc("unit_roundoff")
    _step(bad, "rnd")["bound"] = {"X": "pow2(-p - 1)"}
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    assert main(["certs", "check", "--dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "TS221" in out and "FAIL" in out
    assert main(["certs", "check", "--dir", str(tmp_path / "missing")]) == 2


# ----------------------------------------------------------------------------- planted wrong certificates

def _fails(doc, code, where=None):
    r = C.check(doc)
    assert not r.ok, "a wrong certificate was accepted"
    assert r.failure["code"] == code, r.failure
    if where is not None:
        assert where in r.failure["where"], r.failure
    return r.failure


def test_a_step_claiming_too_small_a_bound_is_refused():
    d = _doc("acc16_sum_float16", case=["float16_float16_load"], K=[1000])
    assert C.check(d).ok
    _step(d, "acc")["bound"] = {"S": "g / 2"}
    f = _fails(d, "TS221", "step acc")
    assert "too small" in f["message"]


def test_a_conclusion_below_the_proof_is_refused():
    d = _doc("acc16_sum_float16", case=["float16_float16_load"], K=[1000])
    _step(d, "o_ref")["bound"] = {"R": "uo", "S": "g"}
    _fails(d, "TS221", "step o_ref")


def test_a_failed_side_condition_is_refused():
    d = _doc("gemm_any_order", K=[2 ** 22], bias=[0])
    assert C.check(d).ok
    d["model"][1]["n"] = "4 * n"                     # the accumulator rounds each term 2^24 times: n u = 1
    f = _fails(d, "TS221", "step err")
    assert "side condition" in f["message"]


def test_a_step_on_the_wrong_value_or_a_missing_fact_is_refused():
    d = _doc("acc16_sum_float16", case=["float16_float16_load"], K=[64])
    _step(d, "store")["uses"] = ["abs_s"]            # bounds |s|, the rounding is of s_hat
    _fails(d, "TS221", "step store")
    d = _doc("acc16_sum_float16", case=["float16_float16_load"], K=[64])
    _step(d, "o_s")["uses"] = ["store", "nowhere"]
    _fails(d, "TS221", "step o_s")
    d = _doc("acc16_sum_float16", case=["float16_float16_load"], K=[64])
    _step(d, "o_ref")["args"]["via"] = "s_hat"        # the chain does not meet
    _fails(d, "TS221", "step o_ref")
    d = _doc("ts_exp")
    _step(d, "id_two")["args"]["b"] = "xL"           # p + t1 is x (L_HI + L_LO), not x log2 e
    _fails(d, "TS221", "step id_two")


def test_a_conclusion_that_is_not_what_the_proof_ends_with_is_refused():
    d = _doc("acc16_sum_float16", case=["float16_float16_load"], K=[64])
    d["conclusion"]["step"] = "o_s"
    _fails(d, "TS221", "conclusion")


def test_malformed_certificates_are_refused(tmp_path):
    d = _doc("unit_roundoff")
    _step(d, "rnd")["rule"] = "trust_me"
    _fails(d, "TS223")
    d = _doc("unit_roundoff")
    _step(d, "rnd")["bound"] = {"X": "__import__('os')"}
    _fails(d, "TS223")
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema": "other", "version": 1}))
    with pytest.raises(CertError) as e:
        C.load(str(p))
    assert e.value.code == "TS223"


def test_a_step_may_claim_more_than_its_rule_gives():
    d = _doc("acc16_sum_float16", case=["float16_float16_load"], K=[64])
    _step(d, "acc")["bound"] = {"S": "g * 2"}
    # the larger claim then fails further down only where it no longer fits the later claims
    r = C.check(d)
    assert not r.ok and r.failure["where"].startswith("step abs_shat")


# ----------------------------------------------------------------------------- planted code changes

def test_a_smaller_acc_margin_in_the_code_fails_its_certificate(monkeypatch):
    from truestar.kernel import verify
    d = _doc("acc16_sum_float16", case=["float16_float16_load"], K=[1, 64, 4096])
    assert C.check(d).ok
    monkeypatch.setattr(verify, "ACC_MARGIN", 1.0)
    _fails(d, "TS222", "conclusion")


def test_a_smaller_acc_ulp_in_the_code_fails_its_certificate(monkeypatch):
    from truestar.kernel import verify
    monkeypatch.setattr(verify, "ACC_ULP", 2.0 ** -24)
    _fails(_doc("acc16_sum_bfloat16", case=["bfloat16_bfloat16_mul"], K=[4096]), "TS222")


def test_gemm_safety_and_constants_are_held(monkeypatch):
    from truestar import gemmbound
    d = _doc("gemm_any_order", K=[7, 4096], bias=[0, 1])
    assert C.check(d).ok
    monkeypatch.setattr(gemmbound, "SAFETY", 1.0)
    _fails(d, "TS222")
    monkeypatch.undo()
    real = gemmbound.constants

    def low(K, model="any_order_float32", bias=False):        # gamma_{n-1} instead of gamma_n
        return real(K - 1, model, bias) if K > 1 else real(K, model, bias)
    monkeypatch.setattr(gemmbound, "constants", low)
    _fails(_doc("gemm_cpu_f64", K=[4096], bias=[0]), "TS222")


def test_the_exp_coefficient_is_held(monkeypatch):
    from truestar.kernel import verify
    d = _doc("ts_exp")
    assert C.check(d).ok
    monkeypatch.setattr(verify, "_LOG2E_REL", 0.0)
    monkeypatch.setattr(verify, "_U", 2.0 ** -25)
    _fails(d, "TS222")


def test_a_smaller_unit_roundoff_in_a_table_fails(monkeypatch):
    from truestar import opbounds
    monkeypatch.setitem(opbounds.UNIT_ROUNDOFF, "bfloat16", 2.0 ** -9)
    f = _fails(_doc("unit_roundoff"), "TS222")
    assert f["at"]["case"] == "opbounds:bfloat16"


def test_the_magnitude_rules_are_held(monkeypatch):
    from truestar.kernel import verify
    real = verify._magnitude_of

    def half(e, tol, dev=None, sum_scale=None):
        from truestar.kernel import ir
        m = real(e, tol, dev, sum_scale)
        return None if m is None else m * ir.Const(0.5)
    monkeypatch.setattr(verify, "_magnitude_of", half)
    _fails(_doc("magnitude_mul"), "TS222")
    _fails(_doc("magnitude_add"), "TS222")


def test_the_opbounds_worst_case_before_2026_12_09_is_below_its_proof(monkeypatch):
    """The 0.4 formula: gamma_n S + u_out |y| (the output rounding of the accumulated error missing).
    Fails the certificates; the fixed worst_terms passes them (test_every_shipped_certificate_checks)."""
    from truestar import opbounds

    def old(g, u_out, mean_u=0):
        return g, mean_u + u_out
    monkeypatch.setattr(opbounds, "worst_terms", old)
    f = _fails(_doc("opbounds_matmul", case=["float32__bfloat16"], n=[16], bias=[0]), "TS222")
    assert "below the proven" in f["message"]
    _fails(_doc("opbounds_sum", case=["float32__bfloat16"], n=[1000]), "TS222")
    _fails(_doc("opbounds_mean", case=["float32__float16"], n=[3000]), "TS222")


def test_opbounds_worst_case_includes_the_output_rounding_of_the_error():
    import torch
    from truestar import opbounds
    x = torch.ones(1, 1000, dtype=torch.float32)
    w = opbounds.bound_sum(x, -1, acc="float32", out_dtype="bfloat16").worst
    g = opbounds.gamma(1000, 2.0 ** -24)
    assert float(w) == pytest.approx(g * 1000 * (1 + 2 ** -8) + 2 ** -8 * 1000, rel=1e-12)


def test_a_link_to_a_removed_constant_is_drift(monkeypatch):
    from truestar.kernel import triton_backend
    monkeypatch.delattr(triton_backend, "LOG2E_LO")
    _fails(_doc("ts_exp"), "TS222")


# ----------------------------------------------------------------------------- round once pair certificates

PAIRS = ("exp", "log", "erf", "tanh", "rsqrt", "sigmoid")


def test_the_pair_certificate_covers_every_pair_and_matches_certificate_covers():
    """ro_pairs (row 04-01): each pair's derived bound D (pairbound.RECORDED) is covered by the constant
    the generated source charges, with the same margin pairbound.certificate_covers computes."""
    from truestar.kernel import pairbound as P
    from truestar.kernel import roundonce as R
    r = C.check(_doc("ro_pairs"))
    assert r.ok, r.failure
    assert r.points == len(PAIRS) and r.link == "roundonce.pair_cert"
    assert 0.5 < r.worst_ratio < 1.0
    for name in PAIRS:
        rr = C.check(_doc("ro_pairs", case=[name]))
        assert rr.ok, (name, rr.failure)
        b = min(R.FAST_BOUND[name], R.DERIVED_CERT[name])
        assert P.certificate_covers(P.RECORDED[name]["bound"], b), name
        d = Fraction(P.RECORDED[name]["bound"])
        want = d * (1 + Fraction(1, 2 ** 24)) / (1 - d) / (Fraction(b) * (1 - Fraction(1, 2 ** 24)))
        assert rr.worst_ratio == pytest.approx(float(want), rel=1e-12), name


@pytest.mark.parametrize("name", ["rsqrt", "sigmoid"])
def test_a_smaller_pair_constant_fails_the_pair_certificate(monkeypatch, name):
    """DERIVED_CERT lowered to the derived bound itself: the certificate's own rounding is no longer
    covered (TS222). For rsqrt and sigmoid this is the constant both modes charge."""
    from truestar.kernel import pairbound as P
    from truestar.kernel import roundonce as R
    d = _doc("ro_pairs", case=[name])
    assert C.check(d).ok
    monkeypatch.setitem(R.DERIVED_CERT, name, P.RECORDED[name]["bound"])
    _fails(d, "TS222")


@pytest.mark.parametrize("name", ["rsqrt", "sigmoid"])
def test_a_larger_derived_bound_fails_the_pair_certificate(monkeypatch, name):
    from truestar.kernel import pairbound as P
    from truestar.kernel import roundonce as R
    d = _doc("ro_pairs", case=[name])
    rec = dict(P.RECORDED[name])
    rec["bound"] = R.DERIVED_CERT[name]          # D = B leaves no room for the certificate's rounding
    monkeypatch.setitem(P.RECORDED, name, rec)
    _fails(d, "TS222")


def test_the_pair_certificate_is_tied_to_the_source(monkeypatch):
    """Another pair source (its derivation not rerun), or a source that charges another constant, or a
    constant outside [2^-50, 2^-26]: drift (TS222)."""
    from truestar.kernel import pairbound as P
    from truestar.kernel import roundonce as R
    d = _doc("ro_pairs", case=["rsqrt"])
    with monkeypatch.context() as m:
        m.setattr(P, "pair_sha256", lambda name: "0" * 64)
        assert "another pair source" in _fails(d, "TS222")["message"]
    with monkeypatch.context() as m:
        m.setattr(R, "fast_bound", lambda name: 2.0 ** -30)
        assert "does not charge" in _fails(d, "TS222")["message"]
    with monkeypatch.context() as m:
        m.setitem(R.DERIVED_CERT, "rsqrt", 2.0 ** -25)
        m.setitem(R.FAST_BOUND, "rsqrt", 2.0 ** -25)
        assert "outside" in _fails(d, "TS222")["message"]
    assert C.check(d).ok


def test_the_pair_certificate_premise_holds_where_ro_sure_passes():
    """h_l of ro_pairs: wherever the generated _ro_sure (through the NumPy mirror) passes, |l| < 2^-24 |h|;
    random normal heads, tails up to an ulp, both signs, powers of two included."""
    np = pytest.importorskip("numpy")
    from truestar.kernel import pairmirror as M
    ns = M.module(["exp"])
    rng = np.random.default_rng(4)
    n = 200000
    h = (rng.uniform(1, 2, n) * 2.0 ** rng.integers(-100, 100, n)).astype(np.float32)
    h[: n // 8] = (2.0 ** rng.integers(-100, 100, n // 8)).astype(np.float32)
    h = np.where(rng.random(n) < 0.5, -h, h).astype(np.float32)
    l = (h.astype(np.float64) * rng.uniform(-2.0 ** -23, 2.0 ** -23, n)).astype(np.float32)
    for b in (2.0 ** -50, 4.263256414560601e-14, 2.0 ** -26):
        ok = np.asarray(ns["_ro_sure"](M._arr(h), M._arr(l), b)).astype(bool)
        assert ok.any() and not ok.all()
        assert np.all(np.abs(l[ok]).astype(np.float64) < 2.0 ** -24 * np.abs(h[ok]).astype(np.float64))


def test_rel_invert_and_rel_dist_lemmas():
    rng = random.Random(11)
    for _ in range(4000):
        b = Fraction(rng.choice([-1, 1]) * rng.randrange(1, 9999), rng.randrange(1, 997))
        r = Fraction(rng.randrange(0, 999), 1000)
        a = b * (1 + r * Fraction(rng.randrange(-1000, 1001), 1000))
        if a == 0:
            continue
        assert abs(a / b - 1) <= r
        assert abs(b / a - 1) <= r / (1 - r)
        assert abs(a - b) <= r * abs(b)
    # the invert bound is reached: a = b (1 - r)
    r = Fraction(1, 3)
    assert abs(1 / (1 - r) - 1) == r / (1 - r)


def test_rel_invert_needs_a_number_below_one():
    d = _doc("ro_pairs", case=["rsqrt"])
    d["hypotheses"][0]["bound"] = {"1": "1"}
    assert "r < 1" in _fails(d, "TS221", "step r_inv")["message"]
    d = _doc("ro_pairs", case=["rsqrt"])
    _step(d, "e_fs")["uses"] = ["r_inv", "h_h"]       # |h| is not |s|
    _fails(d, "TS221", "step e_fs")


# ----------------------------------------------------------------------------- exact arithmetic

def test_expressions_are_exact_and_restricted():
    assert evaluate("2e-3", {}) == Fraction(1, 500)
    assert evaluate("gamma(K - 1, pow2(-23))", {"K": Fraction(3)}) == Fraction(2, 2 ** 23 - 2)
    assert evaluate("1 / 3 + 1 / 6", {}) == Fraction(1, 2)
    assert evaluate("K >= 2", {"K": Fraction(2)}) == 1
    for bad in ("x.y", "open('f')", "2 ** 0.5", "[1]", "1 / 0"):
        with pytest.raises(ValueError):
            evaluate(bad, {"x": 1})


def test_forms_compare_coefficientwise_and_substitute_monotonically():
    a = Form({("S",): Fraction(1, 2), ("R",): Fraction(1)})
    b = Form({("S",): Fraction(1), ("R",): Fraction(1), (): Fraction(1)})
    assert a.le(b) and not b.le(a)
    s = Form({("X", "X"): Fraction(3)}).substitute("X", Form.const(5))
    assert s.c == {("X",): Fraction(15)}
    with pytest.raises(ValueError):
        Form({("S",): Fraction(-1)})


def test_ln2_enclosure_contains_ln2_and_log2e():
    lo, hi = ln2_enclosure()
    assert lo < hi and hi - lo < Fraction(1, 2 ** 80)
    assert float(lo) <= math.log(2) <= float(hi)
    assert 1 / hi < Fraction(math.log2(math.e)) * (1 + Fraction(1, 2 ** 50))


def test_grid_union_and_geom():
    pts = C.grid_points({"K": {"union": [{"range": [1, 4]}, {"geom": [4, 64, 2]}]}, "b": [0, 1]})
    ks = sorted({p["K"] for p in pts})
    assert ks[:4] == [1, 2, 3, 4] and ks[-1] == 64 and len(pts) == 2 * len(ks)


def test_the_ir_evaluator_reads_the_code_scale_exactly():
    from truestar.kernel import ir, verify
    k = L._acc16_kernel("float16_float16_load")
    red = k.outputs[0].expr
    sc = verify._own_sum_scale(4e-3, 4e-5, False)(red)
    v = L._ir_value(sc, {"M": 1000})
    # the code folds ACC_MARGIN / tol into one float constant: the evaluator takes that float exactly
    assert v == min(max(Fraction(4e-5), 1000 * Fraction(1, 2 ** 23)) * Fraction(verify.ACC_MARGIN / 4e-3), Fraction(1))


# ----------------------------------------------------------------------------- the lemmas, brute force

def _round(x: Fraction, p: int, emin: int, mode: str) -> Fraction:
    """x rounded to a binary format with p significant bits and smallest normal exponent emin
    (gradual underflow, no overflow), to nearest even or toward zero, exactly."""
    if x == 0:
        return x
    s, a = (1 if x > 0 else -1), abs(x)
    e = max(math.floor(math.log2(a)), emin)
    while Fraction(2) ** e > a and e > emin:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    q = Fraction(2) ** (e - p + 1)                   # the spacing in a's binade
    n, r = divmod(a, q)
    n = int(n)
    if mode == "toward_zero":
        return s * n * q
    if r * 2 > q or (r * 2 == q and n % 2 == 1):
        n += 1
    return s * n * q


@pytest.mark.parametrize("p", range(2, 9))
def test_round_lemma_on_every_value_of_small_formats(p):
    """|fl(x) - x| <= u |x| and <= u |fl(x)| (nearest u = 2^-p, toward zero 2^(1-p)) at every midpoint and
    quarter point of the normal range of a p bit format; the nearest bound is reached within (1 + u)."""
    u_n, u_z = Fraction(1, 2 ** p), Fraction(2, 2 ** p)
    worst = Fraction(0)
    for e in range(-3, 3):
        q = Fraction(2) ** (e - p + 1)
        for m in range(2 ** (p - 1), 2 ** p):
            g = m * q
            for frac in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1, 1000)):
                x = g + frac * q
                for sgn in (1, -1):
                    xs = sgn * x
                    rn = _round(xs, p, -10, "nearest")
                    rz = _round(xs, p, -10, "toward_zero")
                    assert abs(rn - xs) <= u_n * abs(xs) and abs(rn - xs) <= u_n * abs(rn)
                    assert abs(rz - xs) <= u_z * abs(xs) and abs(rz - xs) <= u_z * abs(rz)
                    worst = max(worst, abs(rn - xs) / abs(xs))
    assert worst * (1 + u_n) >= u_n


def _sum_tree(ts, p, mode, rng):
    """A random tree over a random order of ts, every add rounded."""
    vals = list(ts)
    rng.shuffle(vals)
    while len(vals) > 1:
        i = rng.randrange(len(vals) - 1)
        a, b = vals.pop(i), vals.pop(i)
        vals.insert(i, _round(a + b, p, -60, mode))
    return vals[0]


@pytest.mark.parametrize("mode,p", [("nearest", 5), ("nearest", 8), ("toward_zero", 5), ("toward_zero", 8)])
def test_sum_lemma_any_order_any_tree(mode, p):
    """|s_hat - s| <= gamma_(K-1)(u) sum |t| for random terms, orders and trees, and all positive sums
    reach at least a fifth of it in toward zero rounding (the bound is not vacuous)."""
    rng = random.Random(p * 7 + len(mode))
    u = Fraction(1, 2 ** p) if mode == "nearest" else Fraction(2, 2 ** p)
    best = Fraction(0)
    for trial in range(300):
        K = rng.randrange(2, 13)
        pos = trial % 3 == 0
        ts = [_round(Fraction(rng.randrange(1, 10 ** 6), 10 ** rng.randrange(3, 7)) * (1 if pos or rng.random() < .5 else -1),
                     p, -60, mode) for _ in range(K)]
        if (K - 1) * u >= 1:
            continue
        s = sum(ts)
        S = sum(abs(t) for t in ts)
        sh = _sum_tree(ts, p, mode, rng)
        bound = gamma(K - 1, u) * S
        assert abs(sh - s) <= bound
        if pos and mode == "toward_zero":
            best = max(best, abs(sh - s) / bound)
    if mode == "toward_zero":
        assert best > Fraction(1, 5)


@pytest.mark.parametrize("mode", ["nearest", "toward_zero"])
def test_nonneg_lower_lemma(mode):
    rng = random.Random(3)
    p = 6
    u = Fraction(1, 2 ** p) if mode == "nearest" else Fraction(2, 2 ** p)
    for _ in range(300):
        K = rng.randrange(1, 12)
        ts = [Fraction(rng.randrange(1, 1000), rng.randrange(1, 1000)) for _ in range(K)]
        rounded = [_round(t, p, -60, mode) for t in ts]                 # the products' own rounding
        ph = _sum_tree(rounded, p, mode, rng)
        n = K                                                           # product + K - 1 adds
        if n * u >= 1:
            continue
        assert sum(ts) <= ph / (1 - n * u)


def test_sum_lemma_with_underflowing_products():
    """Products below the normal range carry an absolute eta / 2: the gemmbound form holds."""
    rng = random.Random(5)
    p, emin = 6, -8
    u, eta = Fraction(1, 2 ** p), Fraction(2) ** (emin - p + 1)
    for _ in range(400):
        K = rng.randrange(1, 9)
        a = [Fraction(rng.randrange(1, 64), 2 ** rng.randrange(3, 9)) for _ in range(K)]
        b = [Fraction(rng.randrange(-64, 64), 2 ** rng.randrange(3, 9)) for _ in range(K)]
        prods = [_round(x * y, p, emin, "nearest") for x, y in zip(a, b)]
        ch = _sum_tree(prods, p, "nearest", rng)
        C_ = sum(x * y for x, y in zip(a, b))
        P = sum(abs(x * y) for x, y in zip(a, b))
        g = gamma(K, u)
        assert abs(ch - C_) <= g * P + (1 + g) * K * eta / 2


def test_mul_dist_lemma():
    rng = random.Random(9)
    for _ in range(2000):
        x, y = Fraction(rng.randrange(-999, 999), 97), Fraction(rng.randrange(-999, 999), 89)
        dx, dy = Fraction(rng.randrange(-50, 50), 1000), Fraction(rng.randrange(-50, 50), 1000)
        assert abs((x + dx) * (y + dy) - x * y) <= abs(x) * abs(dy) + abs(y) * abs(dx) + abs(dx) * abs(dy)


def test_exp2_lemma():
    """e^t - 1 <= t + t^2 on [0, 1] and |e^-t - 1| <= t (checked with an upper series bound of e^t)."""
    for i in range(0, 1001):
        t = Fraction(i, 1000)
        # e^t <= sum_{k <= 20} t^k / k! + t^21 / 21! * 2 for t <= 1
        up = sum(t ** k / math.factorial(k) for k in range(21)) + 2 * t ** 21 / math.factorial(21)
        assert up - 1 <= t + t * t
        assert 1 - Fraction(math.exp(-float(t))) <= t + Fraction(1, 10 ** 12)


def _enumerate(p, emin, emax):
    vals = []
    for e in range(emin, emax + 1):
        q = Fraction(2) ** (e - p + 1)
        vals.extend(m * q for m in range(2 ** (p - 1), 2 ** p))
    return vals


@pytest.mark.parametrize("name,p,emin,emax", [("float16", 11, -14, 15), ("bfloat16", 8, -126, 127),
                                              ("e4m3", 4, -6, 8), ("e2m1", 2, 0, 2)])
def test_every_normal_value_of_the_table_formats(name, p, emin, emax):
    """Between neighbouring normal values g < h the largest relative error of rounding to nearest is
    (h - g) / (h + g); over all of them it is 2^-p / (1 + 2^-p) <= 2^-p, the unit the tables use."""
    vals = _enumerate(p, emin, emax)
    if name == "e4m3":
        vals = [v for v in vals if v <= 448]
    if name == "e2m1":
        vals = [v for v in vals if v <= 6]
    worst = max((h - g) / (h + g) for g, h in zip(vals, vals[1:]))
    u = Fraction(1, 2 ** p)
    assert worst == u / (1 + u)
    if name == "e2m1":
        assert L.e2m1_max_rel() == worst


def test_e4m3_enumeration_matches_torch():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("no float8 in this torch")
    vals = _enumerate(4, -6, 8)
    vals = [v for v in vals if v <= 448]
    t = torch.tensor([float(v) for v in vals], dtype=torch.float32)
    assert torch.equal(t.to(torch.float8_e4m3fn).to(torch.float32), t)


def _f32(x: Fraction) -> Fraction:
    return _round(x, 24, -126, "nearest")


def test_ts_exp_argument_against_exact_rounding():
    """_ts_exp's argument q, with every float32 operation rounded exactly, is within 1.4426953 u |x| of
    x log2 e (the step e_arg of proofs/certs/ts_exp.json) for x over the float32 exp range."""
    from truestar.kernel import triton_backend as T
    lh, ll = Fraction(T.LOG2E_HI), Fraction(T.LOG2E_LO)
    lo, hi = ln2_enclosure()
    l2e = 1 / ((lo + hi) / 2)
    u = Fraction(1, 2 ** 24)
    rng = random.Random(11)
    xs = [Fraction(rng.uniform(-104, 104)) for _ in range(3000)]
    xs += [Fraction(v) for v in (44.36, 44.6, 64 / 1.4426950408889634, -87.3, 1e-20, 88.72)]
    worst = Fraction(0)
    for x in xs:
        x = _f32(x)
        p = _f32(x * lh)
        r = x * lh - p
        w = _f32(x * ll + r)
        q = _f32(p + w)
        err = abs(q - x * l2e) / (abs(x) * u)
        assert err <= Fraction(14426953, 10 ** 7)
        worst = max(worst, err)
    assert worst > Fraction(1, 2)          # the bound is a fair one: q's own rounding reaches near it


def test_the_generic_ibp_model_before_2026_12_09_is_below_its_proof(monkeypatch):
    from truestar.bounds import verifier as V
    d = _doc("ibp_sum", case=["generic"], K=[1, 4, 1000])
    assert C.check(d).ok
    real = V.sum_error_coeffs

    def old(K, model, exact=False):           # the 0.4 generic term: gamma_{K+1}(2^-24) A, no underflow
        ca, c0 = real(K, model, exact)
        return ca, 0 * c0
    monkeypatch.setattr(V, "sum_error_coeffs", old)
    _fails(d, "TS222")


def test_generic_ibp_interval_holds_products_below_the_float32_normal_range():
    """Four products of 0.625 2^-149 each round to 2^-149 in float32 and sum to 4 2^-149; the generic
    interval before 2026-12-09 was [2, 3] 2^-149 (no underflow term), so a correct float32 result fell
    outside it."""
    np = pytest.importorskip("numpy")
    from truestar.bounds import verifier as V
    W = np.full((1, 4), 2.0 ** -49)
    x = np.full((1, 4), 0.625 * 2.0 ** -100)
    ly = V.Layer(W=W, b=None, relu=False, narrowings=["float32"], accumulator="float64", step=0)
    p = (np.float32(x[0]) * np.float32(W[0])).astype(np.float32)
    y = np.float32(0)
    for v in p:
        y = np.float32(y + v)
    assert float(y) == 4 * 2.0 ** -149
    lo, hi = V.propagate([ly], x, x, model="generic")
    assert lo[0, 0] <= float(y) <= hi[0, 0]
    lo, hi = V.propagate([ly], x, x, model="exact")
    assert lo[0, 0] <= 2 * 2.0 ** -149 <= hi[0, 0]       # float64 sum 2.5 2^-149, stored to nearest even


def test_a_hypothesis_must_say_why_and_may_not_be_the_conclusion():
    d = _doc("unit_roundoff")
    d["hypotheses"][0]["why"] = ""
    _fails(d, "TS223")
    d = _doc("unit_roundoff")
    d["hypotheses"].append({"id": "h_c", "fact": ["dist", "v", "x"], "bound": {"X": "pow2(-p)"}, "why": "assumed"})
    _step(d, "rnd")["rule"] = "weaken"
    _step(d, "rnd")["uses"] = ["h_c"]
    _fails(d, "TS221", "hypothesis h_c")
