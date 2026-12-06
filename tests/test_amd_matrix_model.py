"""The AMD CDNA3 FP16 and BF16 matrix core rule (docs/TENSOR_CORE_MODELS.md section 7).

Hand computed cases in exact Fraction arithmetic, each from the published description (Khattak,
Mikaitis and Graziani, arXiv 2609.14845 section 4.3 and Algorithm 1; Xie et al., arXiv 2511.10909
Algorithm 10), aimed at the alignment window edge, cancellation, the two round down stages and the
final rounding; then a scalar Fraction reading of the same algorithm against the vectorised model
on random vectors, and the portable fp16 engine's digit chains through the model.
"""

from fractions import Fraction as Q

import numpy as np
import pytest

from truestar.devsim import tensorcore as tc
from truestar.devsim.tensorcore import GENERATIONS, UnmodelledFormat, unit_for, unit_matmul
from truestar.kernel import tcexact as X

F16 = unit_for("cdna3", "fp16")
B16 = unit_for("cdna3", "bf16")
P = Q(2)


def dot(unit, a, b, c=0.0, fmt="fp16"):
    return float(unit_matmul(np.array([a], dtype=float), np.array(b, dtype=float)[:, None],
                             np.array([[c]]), unit, fmt)[0, 0])


def q(x) -> Q:
    return Q(float(x))


def rne32(v: Q) -> Q:
    """Round an exact rational to float32, nearest even (subnormals included), by hand."""
    if v == 0:
        return Q(0)
    s = -1 if v < 0 else 1
    m = abs(v)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    while P ** e > m:
        e -= 1
    while P ** (e + 1) <= m:
        e += 1
    ulp = P ** (max(e, -126) - 23)
    n, r = divmod(m, ulp)
    if r > ulp / 2 or (r == ulp / 2 and n % 2 == 1):
        n += 1
    return s * n * ulp


def test_rule_is_the_published_data():
    """Leeds Table 3 and MMA-Sim Table III: groups of 8, (2, 24) product alignment cut toward zero,
    c added late with (24, 32, RD) alignment, 31 bits after normalization, round to nearest even,
    c = 0 reads exponent -126, products of 2**128 overflow."""
    for u in (F16, B16):
        assert (u.group, u.frac_bits, u.cut, u.final, u.c_stage) == (8, 24, "rz", "rne", "late_rd")
        assert (u.dot_frac_bits, u.norm_frac_bits, u.norm_min_exp, u.product_inf_exp) == (32, 31, -126, 128)
        assert u.floor_exp is None and u.acc == "fp32"
    assert tc.CDNA3_C_ZERO_EXP == -126
    with pytest.raises(UnmodelledFormat):
        unit_for("cdna3", "fp16", acc="fp16")      # MFMA has no fp16 output path
    with pytest.raises(UnmodelledFormat):
        unit_for("cdna3", "tf32")                  # published (Leeds 4.3.3) but not encoded here
    # the NVIDIA units are unchanged by the new fields
    assert all(u.c_stage == "fused" for g, us in GENERATIONS.items() if g != "cdna3" for u in us.values())


# ----------------------------------------------------------------------------- the window edge


def test_window_edge_products_cut_toward_zero():
    """p1 = +-1, p2 = +-(2**-24 + 2**-25): the 2**-25 bit is below the 24 bit grid and is cut toward
    zero on both signs, leaving +-(1 + 2**-24), a tie that rounds to even: +-1 (Leeds 4.3.1).
    The correctly rounded result would be +-(1 + 2**-23)."""
    a, b = [1.0, 1.5 * 2.0 ** -12], [1.0, 2.0 ** -12]
    exact = q(1) + q(1.5 * 2.0 ** -24)
    assert rne32(exact) == 1 + P ** -23
    assert dot(F16, a, b) == 1.0
    assert dot(F16, [-x for x in a], b) == -1.0
    # one bit higher is inside the window: 1 + 2**-23 + 2**-24 kept, a tie, rounded to even
    assert dot(F16, [1.0, 1.5 * 2.0 ** -12], [1.0, 2.0 ** -11]) == float(rne32(1 + P ** -23 + P ** -24))
    assert float(rne32(1 + P ** -23 + P ** -24)) == 1 + 2.0 ** -22


def test_final_rounding_is_nearest_even_not_truncation():
    """c = 0, p1 = 1, p2 = 2**-23 + 2**-24, both inside the window: the sum 1 + 2**-23 + 2**-24 is
    rounded to nearest even, 1 + 2**-22 (an NVIDIA unit truncates it to 1 + 2**-23)."""
    a, b = [1.0, 1.5 * 2.0 ** -12], [1.0, 2.0 ** -11]
    assert dot(F16, a, b) == 1 + 2.0 ** -22
    assert dot(unit_for("ada", "fp16"), a, b) == 1 + 2.0 ** -23


def test_unnormalized_products():
    """Leeds 4.3.1: 2.25 as 1.5 x 1.5 keeps exponent 0, so p2 = 2**-23 and p3 = p4 = 2**-24 stay in
    the window (2.25 + 2**-22); as 2.25 x 1 its exponent is 1 and the two 2**-24 are cut."""
    small_a = [2.0 ** -12, 2.0 ** -12, 2.0 ** -12]
    small_b = [2.0 ** -11, 2.0 ** -12, 2.0 ** -12]
    assert dot(F16, [1.5] + small_a, [1.5] + small_b) == 2.25 + 2.0 ** -22
    assert dot(F16, [2.25] + small_a, [1.0] + small_b) == 2.25


def test_c_is_added_after_the_products():
    """c = 1, p1 = p2 = 2**-25, p3 = 2**-24: the products are aligned among themselves first
    (exactly 2**-23), then added to c: 1 + 2**-23. Aligning them with c at 24 bits would drop the
    two 2**-25 and give 1 + 2**-24, a tie, 1 (Leeds 4.3.1)."""
    a = [2.0 ** -13, 2.0 ** -13, 2.0 ** -12]
    b = [2.0 ** -12, 2.0 ** -12, 2.0 ** -12]
    assert dot(F16, a, b, c=1.0) == 1 + 2.0 ** -23


def test_group_of_eight():
    """c = 1, p1 = p_j = 2**-24: inside one group of 8 the two products add to 2**-23 before c
    (1 + 2**-23); for j = 9 they fall in two groups, each 1 + 2**-24 rounds to even, 1."""
    for j, want in ((2, 1 + 2.0 ** -23), (8, 1 + 2.0 ** -23), (9, 1.0), (16, 1.0)):
        a = [0.0] * 16
        b = [0.0] * 16
        a[0] = a[j - 1] = 2.0 ** -12
        b[0] = b[j - 1] = 2.0 ** -12
        assert dot(F16, a, b, c=1.0) == want, j


# ----------------------------------------------------------------------------- the round down stages


def test_c_rounded_down_on_the_products_grid():
    """p1 = +-1, c = +-(2**-24 + 2**-26): c is shifted onto the products' grid (e_dot >= e_c) and
    rounded down: +(2**-24) on the positive side (1 + 2**-24, a tie, 1), -(2**-23) on the negative
    side (-(1 + 2**-23)): the published asymmetry (Leeds 4.3.1, MMA-Sim VI-B4)."""
    c = 2.0 ** -24 + 2.0 ** -26
    assert dot(F16, [1.0], [1.0], c=c) == 1.0
    assert dot(F16, [-1.0], [1.0], c=-c) == -(1 + 2.0 ** -23)
    assert float(rne32(1 + q(c))) == 1 + 2.0 ** -23   # correctly rounded: the positive side lost it


def test_cancellation_drops_c():
    """c = +-16, p1 = 2**29, p2 = -2**29 (fp16: 2**15 x 2**14): the products cancel, but c is still
    aligned to their exponent 29, whose grid is 2**5: +16 rounds down to 0 and -16 to -32. The
    exact result is +-16 (Leeds 4.3.1, last test, for the positive side)."""
    a, b = [2.0 ** 15, -(2.0 ** 15)], [2.0 ** 14, 2.0 ** 14]
    assert dot(F16, a, b, c=16.0) == 0.0
    assert dot(F16, a, b, c=-16.0) == -32.0
    # with c above the products, nothing is lost
    assert dot(F16, [2.0 ** 3, -(2.0 ** 3)], [2.0, 2.0], c=2.0 ** 10) == 2.0 ** 10


def test_product_sum_rounded_down_to_32_bits():
    """c = 1, p1 = -2**-25, p2 = -2**-33. The product sum joins c's grid 2**-32 rounding down,
    -(2**-25 + 2**-32): below the midpoint between 1 - 2**-24 and 1, so 1 - 2**-24. A cut toward
    zero there would leave exactly the midpoint and round to 1."""
    a = [-(2.0 ** -13), 2.0 ** -17]
    b = [2.0 ** -12, -(2.0 ** -16)]
    t = q(-(2.0 ** -25)) + q(-(2.0 ** -33))
    t32 = Q(np.floor(float(t * P ** 32))) / P ** 32
    assert t32 == -(P ** -25 + P ** -32)
    assert rne32(1 + t32) == 1 - P ** -24
    assert dot(F16, a, b, c=1.0) == 1 - 2.0 ** -24


def test_normalized_sum_rounded_down_to_31_bits():
    """c = 2 - 2**-22, p1 = 2**-22, p2 = 2**-23 + 2**-31: S = 2 + 2**-23 + 2**-31 has its leading
    bit at 2**1, so 31 fraction bits keep 2**-30 and the 2**-31 bit goes: 2 + 2**-23, a tie, 2. The
    correctly rounded result is 2 + 2**-22 (Leeds 4.3.1, the first test of the second RD)."""
    a = [2.0 ** -11, (1 + 2.0 ** -8) * 2.0 ** -12]
    b = [2.0 ** -11, 2.0 ** -11]
    c = 2 - 2.0 ** -22
    s = q(c) + P ** -22 + P ** -23 + P ** -31
    assert rne32(s) == 2 + P ** -22
    assert dot(F16, a, b, c=c) == 2.0


def test_subnormal_aware_normalization_bf16():
    """bf16, c = 2**-127 - 2**-140 (an fp32 subnormal, read with exponent -126), products 2**-140,
    2**-150 and 2**-(154 + j): 31 fraction bits below 2**-126 keep 2**-157, so for j <= 3 the sum
    is above the tie at 2**-127 + 2**-150 and rounds up to 2**-127 + 2**-149; for j >= 4 it is the
    tie and rounds to even, 2**-127 (Leeds 4.3.2, last test)."""
    c = 2.0 ** -127 - 2.0 ** -140
    for j in range(0, 8):
        a = [2.0 ** -70, 2.0 ** -75, 2.0 ** -77]
        b = [2.0 ** -70, 2.0 ** -75, 2.0 ** -(77 + j)]
        want = 2.0 ** -127 + 2.0 ** -149 if j <= 3 else 2.0 ** -127
        assert dot(B16, a, b, c=c, fmt="bf16") == want, j


def test_zero_c_reads_exponent_minus_126_bf16():
    """bf16, c = 0, p1 = +-2**-150, p2 = +-2**-(152 + i): c = 0 reads exponent -126, so the products
    are rounded down onto c's grid; positive: 2**-149 for i < 6, else 0; negative: -2**-149 for
    every i (Leeds 4.3.2 items 1 and 2)."""
    for i in range(0, 12):
        a = [2.0 ** -75, 2.0 ** -76]
        b = [2.0 ** -75, 2.0 ** -(76 + i)]
        assert dot(B16, a, b, fmt="bf16") == (2.0 ** -149 if i < 6 else 0.0), i
        assert dot(B16, [-x for x in a], b, fmt="bf16") == -(2.0 ** -149), i


def test_zero_product_reads_no_exponent():
    """A zero product does not raise the products' exponent (Leeds 4.3.2 item 3): 0 x 2**15 next to
    2**-14 x 2**-14 keeps 2**-28."""
    assert dot(F16, [0.0, 2.0 ** -14], [2.0 ** 15, 2.0 ** -14]) == 2.0 ** -28


def test_product_overflow_bf16():
    """bf16 products of magnitude 2**128 are infinite even inside the unit, and two of opposite sign
    give NaN where the exact sum is 0 (Leeds 4.3.2)."""
    big = 1.5 * 2.0 ** 64
    assert np.isnan(dot(B16, [big, big], [1.5 * 2.0 ** 63, -1.5 * 2.0 ** 63], fmt="bf16"))
    assert dot(B16, [2.0 ** 64], [2.0 ** 64], fmt="bf16") == np.inf
    assert dot(B16, [2.0 ** 64], [2.0 ** 63], fmt="bf16") == 2.0 ** 127


# ----------------------------------------------------------------------------- a second reading


def _ref_step(ps, c, frac=24, dot_bits=32, norm_bits=31, zmin=-126):
    """One step of the published algorithm, scalar, exact. ps: list of (value, exponent) of the
    unnormalized products; c: an fp32 value."""
    nz = [(v, e) for v, e in ps if v != 0]
    ec = -126 if c == 0 else max(_exp(c), -126)
    t = Q(0)
    edot = None
    if nz:
        edot = max(e for _, e in nz)
        g = P ** (edot - frac)
        for v, _ in nz:
            n = abs(v) // g
            t += n * g if v > 0 else -n * g
    if edot is not None and edot >= ec:
        g = P ** (edot - frac)
        return rne32(t + (c // g) * g)
    g = P ** (ec - dot_bits)
    s = (t // g) * g + c
    if s != 0:
        lead = max(_exp(s), zmin)
        g = P ** (lead - norm_bits)
        s = (s // g) * g
    return rne32(s)


def _exp(v: Q) -> int:
    m = abs(Q(v))
    e = m.numerator.bit_length() - m.denominator.bit_length()
    while P ** e > m:
        e -= 1
    while P ** (e + 1) <= m:
        e += 1
    return e


def _prod(a: float, b: float, emin: int):
    ea = max(_exp(q(a)), emin) if a != 0 else emin
    eb = max(_exp(q(b)), emin) if b != 0 else emin
    return q(a) * q(b), ea + eb


@pytest.mark.parametrize("fmt", ["fp16", "bf16"])
def test_vectorised_model_equals_a_scalar_reading(fmt):
    """The numpy model and a scalar Fraction transcription of Leeds Algorithm 1 agree on random
    vectors with wide exponent spreads, cancellation and subnormals, over chains of two groups."""
    import torch
    rs = np.random.RandomState(20261205)
    unit = F16 if fmt == "fp16" else B16
    dt = torch.float16 if fmt == "fp16" else torch.bfloat16
    emin = -14 if fmt == "fp16" else -126
    spread = (-20, 8) if fmt == "fp16" else (-80, 40)
    n = 300
    for i in range(n):
        k = 16
        a = rs.standard_normal(k) * 2.0 ** rs.randint(*spread, size=k)
        b = rs.standard_normal(k) * 2.0 ** rs.randint(*spread, size=k)
        if i % 5 == 0:
            b[1] = -b[0] * a[0] / a[1] if a[1] != 0 else b[1]      # near cancellation
        a = torch.tensor(np.clip(a, -6e4, 6e4)).to(dt).double().numpy()
        b = torch.tensor(np.clip(b, -6e4, 6e4)).to(dt).double().numpy()
        a[rs.rand(k) < 0.1] = 0.0
        c = float(np.float32(rs.standard_normal() * 2.0 ** rs.randint(-30, 30)))
        if i % 7 == 0:
            c = 0.0
        want = q(c)
        for g0 in (0, 8):
            ps = [_prod(a[j], b[j], emin) for j in range(g0, g0 + 8)]
            want = _ref_step(ps, want)
        got = dot(unit, list(a), list(b), c=c, fmt=fmt)
        assert q(got) == want, (i, a, b, c)


# ----------------------------------------------------------------------------- the portable engine


def test_fp16_engine_digit_chains_exact_on_cdna3_model():
    """The window lemma, executed: the fp16 engine's chained digit dot products from C = 1.5 * 2**23
    run through the CDNA3 model equal the exact integer sums, worst cases included, at every K block
    (the products, below 2**14, never reach c's exponent 23, and every grid is at most 2**-1)."""
    rs = np.random.RandomState(9)
    for kb in (16, 64, 128):
        planes_a = [np.full((16, kb), 127.0), np.full((16, kb), -64.0), np.full((16, kb), 64.0)]
        planes_b = [np.full((kb, 16), 127.0), np.full((kb, 16), 64.0), np.full((kb, 16), -64.0)]
        rnd_a = [rs.randint(-127, 128, size=(16, kb)).astype(np.float64)] + \
            [rs.randint(-64, 65, size=(16, kb)).astype(np.float64) for _ in range(2)]
        rnd_b = [rs.randint(-127, 128, size=(kb, 16)).astype(np.float64)] + \
            [rs.randint(-64, 65, size=(kb, 16)).astype(np.float64) for _ in range(2)]
        for da, db in ((planes_a, planes_b), (rnd_a, rnd_b)):
            for fmt, unit in (("fp16", F16), ("bf16", B16)):
                for pairs in (((0, 0),), ((0, 1), (1, 0)), ((0, 2), (1, 1), (2, 0))):
                    c = np.full((16, 16), X._RN)
                    exact = 0
                    for p, qq in pairs:
                        c = unit_matmul(da[p], db[qq], c, unit, fmt)
                        exact = exact + da[p].astype(np.int64) @ db[qq].astype(np.int64)
                    assert np.array_equal(c - X._RN, exact.astype(np.float64)), (kb, fmt, pairs)


def test_narrower_stages_would_lose_bits_on_the_model():
    """Each width the lemma needs matters: with a 10 bit product window, a 16 bit product sum stage
    or a 16 bit normalized stage, the same kind of digit chains from C lose bits on the model."""
    from dataclasses import replace
    a = np.full((4, 16), 127.0)
    a[:, 1::2] = 3.0
    b = np.full((16, 4), 63.0)
    exact = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float64)
    assert np.array_equal(unit_matmul(a, b, np.full((4, 4), X._RN), F16, "fp16") - X._RN, exact)
    for narrow in (replace(F16, frac_bits=10), replace(F16, dot_frac_bits=16),
                   replace(F16, norm_frac_bits=16)):
        got = unit_matmul(a, b, np.full((4, 4), X._RN), narrow, "fp16")
        assert not np.array_equal(got - X._RN, exact), narrow
