"""0.6 J6 (DUET-146): the grid bound of a 16 bit sum (kernel/verify.py GRID_BITS, _grid_sum_size).

The planted wrong output tests fail on the 0.5 release candidate (6851de563): there the only bound of
a sum of exact 16 bit terms was 2 max(acc, K 2^-23) sum |terms|, which on rows that cancel exactly
(one sign first) holds a 1% or 3% offset. The correct output tests pass on both trees: every float32
order (sequential, reversed, pairwise, split, truncating), the bit accurate matrix unit models, and
the grid bound itself is never above the older one (those last tests need the new code).
"""

import math

import numpy as np
import pytest

from truestar.devsim import tensorcore as tc
from truestar.kernel import compiler, ir, reference, verify


def _r16(a, dt):
    return reference.round_to_16(np.asarray(a, np.float64), dt)


def _kernel(op, dt, out_dt=None):
    n, m = ir.sym("N"), ir.sym("M")
    x, y = ir.buffer("x", (n, m), dt), ir.buffer("y", (n,), dt)
    i, r = ir.axis("i", n), ir.axis("r", m)
    s = ir.reduce_sum(r, ir.Load(x, (i, r)))
    yi = ir.Load(y, (i,))
    e = {"sum": s, "sum*y": s * yi, "sum+y": s + yi, "sum/y": s / yi, "exp": ir.Unary("exp", s),
         "tanh": ir.Unary("tanh", s), "where": ir.Where(ir.Binary("gt", yi, 0.0), s, ir.Unary("neg", s)),
         "sum(x*y)": ir.reduce_sum(r, ir.Load(x, (i, r)) * yi),
         "masked": ir.reduce_sum(r, ir.Where(ir.Binary("gt", ir.Load(x, (i, r)), 0.0), ir.Load(x, (i, r)), 0.0)),
         "offgrid_const": ir.reduce_sum(r, ir.Where(ir.Binary("gt", ir.Load(x, (i, r)), 0.0),
                                                     ir.Load(x, (i, r)), 0.1))}[op]
    return ir.kernel("grid16", [ir.output("o", [i], e, out_dt or dt)])


def _data(kind, K, rows=4, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((rows, K))
    if kind == "uniform":
        a = rng.uniform(0.0, 1.0, (rows, K))
    elif kind == "heavy":
        a = rng.standard_normal((rows, K)) * np.exp(2.0 * rng.standard_normal((rows, K)))
    if kind in ("cancel", "nearcancel"):
        h = K // 2
        a[:, :h] = np.abs(a[:, :h]) * 2
        a[:, h:2 * h] = -a[:, :h]
        if kind == "nearcancel":
            a = a + 1e-3 * rng.standard_normal((rows, K))
    return a


def _inputs(kind, dt, K, rows=4, seed=0):
    rng = np.random.default_rng(100 + seed)
    y = rng.uniform(0.5, 2.0, rows) * np.where(rng.standard_normal(rows) > 0, 1, -1)
    return {"x": _r16(_data(kind, K, rows, seed), dt), "y": _r16(y, dt)}


def _verdict(k, inputs, out, sizes):
    ref = reference.run_reference(k, inputs)
    tol = verify.output_tolerances(k, sizes)
    mk = verify.magnitude_kernel(k, tol)
    try:
        verify.check_outputs(k, "test", {"o": out}, ref, tol, lambda: reference.run_reference(mk, inputs), False,
                             lambda: compiler._derived_runs(k, inputs, ref))
        return "pass"
    except verify.KernelBiasError:
        return "lean"
    except verify.KernelMismatchError:
        return "refused"


def _f32_sum(t, order):
    t = np.asarray(t, np.float32)
    if order == "seq":
        acc = np.zeros(t.shape[:-1], np.float32)
        for q in range(t.shape[-1]):
            acc = (acc + t[..., q]).astype(np.float32)
        return acc
    if order == "rev":
        return _f32_sum(t[..., ::-1], "seq")
    if order == "pair":
        while t.shape[-1] > 1:
            if t.shape[-1] % 2:
                t = np.concatenate([t, np.zeros(t.shape[:-1] + (1,), np.float32)], -1)
            t = (t[..., 0::2] + t[..., 1::2]).astype(np.float32)
        return t[..., 0]
    if order == "split4":
        acc = np.zeros(t.shape[:-1], np.float32)
        for p in np.array_split(t, 4, axis=-1):
            acc = (acc + _f32_sum(p, "seq")).astype(np.float32)
        return acc
    if order == "rz":                       # sequential, every add truncated toward zero
        acc = np.zeros(t.shape[:-1], np.float64)
        for q in range(t.shape[-1]):
            v = acc + t[..., q].astype(np.float64)
            r = v.astype(np.float32).astype(np.float64)
            r = np.where(np.abs(r) > np.abs(v), np.nextafter(r.astype(np.float32), np.float32(0)).astype(np.float64), r)
            acc = r
        return acc
    raise KeyError(order)


def _bound(t):
    """The grid bound of rows of exact terms, as verify builds it (module comment at GRID_BITS)."""
    K = t.shape[-1]
    S = np.abs(t).sum(-1)
    p = S * (K * 2.0 ** -22 + 1.0) * (1.0 + 2.0 ** -20)
    q = p * 2.0 ** 53
    lo = np.abs((q + p) - q)
    Q = np.where(lo == 0, p, lo) * 2.0 ** -24
    c = Q * (3.0 * 2.0 ** 51)
    d = ((t + c[..., None]) - c[..., None]) - t
    off = d != 0
    A = np.where(off, np.where(d >= 0, d, d + Q[..., None]), 0.0).sum(-1)
    return np.maximum(A, off.sum(-1) * Q - A)


# ----------------------------------------------------------------------------- planted wrong outputs

PLANTED = [(op, K) for op in ("sum", "sum*y", "sum+y", "sum/y", "where") for K in (256, 1024)] + [("sum(x*y)", 256)]


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
@pytest.mark.parametrize("op,K", PLANTED)
def test_a_cancelling_sum_off_by_one_percent_is_refused(dt, op, K):
    if dt == "bfloat16" and op == "sum+y":
        pytest.skip("a 1% offset of y is inside y's own bfloat16 tolerance: not a wrong output")
    k = _kernel(op, dt)
    inputs = _inputs("cancel", dt, K)
    sizes = {"N": 4, "M": K}
    ref = reference.run_reference(k, inputs)["o"]
    big = max(float(np.max(np.abs(ref))), 1.0)
    for frac in (0.01, 0.03):
        out = _r16(ref + frac * big, dt)
        assert _verdict(k, inputs, out, sizes) == "refused", (frac, out, ref)


def test_exp_of_a_long_random_sum_one_percent_off_is_refused():
    k = _kernel("exp", "float16")
    inputs = _inputs("random", "float16", 1024, rows=32)
    ref = reference.run_reference(k, inputs)["o"]
    ok = np.isfinite(ref) & (np.abs(ref) < 6e4)
    assert ok.sum() >= 4
    inputs = {"x": inputs["x"][ok], "y": inputs["y"][ok]}
    ref = ref[ok]
    for f in (1.01, 1.03):
        assert _verdict(k, inputs, _r16(ref * f, "float16"), {"N": int(ok.sum()), "M": 1024}) == "refused"


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
def test_a_stored_sum_is_held_to_the_grid_bound_once_plus_its_store(dt):
    """An output that is its sum gets the grid bound B once plus the store's rounding (verify._stored_sum_size),
    not ACC_MARGIN (2) times B: a float32 output 1.5 B off on exactly cancelling rows is refused (it passed
    before), one 0.999 B off passes (a monotone float32 accumulator can be that far off)."""
    k = _kernel("sum", dt, "float32")
    inputs = _inputs("cancel", dt, 1024, rows=8)
    sizes = {"N": 8, "M": 1024}
    ref = reference.run_reference(k, inputs)["o"]
    B = _bound(inputs["x"])
    # a row whose terms all sit on the grid has B = 0 (a bfloat16 row here): no accumulator is off there
    assert np.any(B > 0) and np.all(ref == 0.0)
    good = (ref + 0.999 * B).astype(np.float32).astype(np.float64)
    bad = (ref + 1.5 * B).astype(np.float32).astype(np.float64)
    assert _verdict(k, inputs, good, sizes) == "pass"
    assert _verdict(k, inputs, bad, sizes) == "refused"
    # the magnitude it measures against is (B + 2^-24 (|s| + B) + 2^-150) / t where that is below the
    # margin's 2 B / t (every row with B > 0), else 2 B / t (B = 0: both bounds hold, the smaller one sizes)
    tol = verify.output_tolerances(k, sizes)
    mags = reference.run_reference(verify.magnitude_kernel(k, tol), inputs)["o"]
    t = verify._tol_of(tol, "o")
    assert np.allclose(mags * t, np.minimum(2 * B, B + 2.0 ** -24 * B + 2.0 ** -150), rtol=1e-12, atol=0)


# ----------------------------------------------------------------------------- correct outputs pass

@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
@pytest.mark.parametrize("kind", ["random", "uniform", "cancel", "nearcancel", "heavy"])
@pytest.mark.parametrize("K", [16, 256, 4096])
def test_every_float32_order_of_a_correct_sum_passes(dt, kind, K):
    inputs = _inputs(kind, dt, K, rows=8, seed=1)
    sizes = {"N": 8, "M": K}
    for op in ("sum", "sum(x*y)", "masked"):
        k = _kernel(op, dt)
        x = inputs["x"]
        t = x * inputs["y"][:, None] if op == "sum(x*y)" else (np.where(x > 0, x, 0.0) if op == "masked" else x)
        for order in ("seq", "rev", "pair", "split4", "rz"):
            out = _r16(_f32_sum(t, order), dt)
            assert _verdict(k, inputs, out, sizes) == "pass", (op, order)


@pytest.mark.parametrize("gen", ["v100", "a100", "h100", "b200", "cdna3"])
@pytest.mark.parametrize("kind", ["random", "cancel", "nearcancel", "heavy", "uniform"])
def test_matrix_unit_sums_pass_and_stay_inside_the_grid_bound(gen, kind):
    for dt, fmt in (("float16", "fp16"), ("bfloat16", "bf16")):
        try:
            unit = tc.unit_for(gen, fmt)
        except tc.UnmodelledFormat:
            continue
        for K in (64, 1024):
            a = _r16(_data(kind, K, 8, 3), dt)
            ones = np.ones((K, 1))
            got = tc.unit_matmul(a, ones, None, unit, fmt)[:, 0]
            exact = np.array([math.fsum(r) for r in a])
            assert np.all(np.abs(got - exact) <= _bound(a)), (dt, K)
            k = _kernel("sum", dt, "float32")
            assert _verdict(k, {"x": a, "y": np.ones(8)}, got, {"N": 8, "M": K}) == "pass", (dt, K)


@pytest.mark.parametrize("kind", ["random", "cancel", "heavy", "uniform"])
def test_float32_sums_in_any_order_stay_inside_the_grid_bound(kind):
    for dt in ("float16", "bfloat16"):
        for K in (16, 300, 2048):
            x = _r16(_data(kind, K, 6, 4), dt)
            t = x * _r16(np.linspace(0.5, 1.9, K), dt)
            for terms in (x, t):
                exact = np.array([math.fsum(r) for r in terms])
                B = _bound(terms)
                for order in ("seq", "rev", "pair", "split4", "rz"):
                    err = np.abs(_f32_sum(terms, order).astype(np.float64) - exact)
                    assert np.all(err <= B), (dt, K, order, float(np.max(err / np.maximum(B, 1e-300))))


# ----------------------------------------------------------------------------- the bound only tightens

def _sized_magnitudes(k, inputs, sizes, grid):
    tol = verify.output_tolerances(k, sizes)
    saved = verify._grid_sum_size
    if not grid:
        verify._grid_sum_size = lambda t, tf32: None
    try:
        mk = verify.magnitude_kernel(k, tol)
    finally:
        verify._grid_sum_size = saved
    return reference.run_reference(mk, inputs)["o"]


@pytest.mark.parametrize("op", ["sum", "sum*y", "exp", "tanh", "sum(x*y)", "masked"])
@pytest.mark.parametrize("kind", ["random", "cancel", "heavy", "uniform"])
def test_the_grid_bound_never_raises_a_magnitude(op, kind):
    for dt in ("float16", "bfloat16"):
        k = _kernel(op, dt)
        inputs = _inputs(kind, dt, 512, rows=6)
        with np.errstate(all="ignore"):
            new = _sized_magnitudes(k, inputs, {"N": 6, "M": 512}, True)
            old = _sized_magnitudes(k, inputs, {"N": 6, "M": 512}, False)
        same = np.isnan(new) & np.isnan(old)
        assert np.all(same | (new <= old)), (dt, new, old)


def test_terms_off_the_16_bit_grid_keep_the_older_bound():
    k = _kernel("offgrid_const", "float16")
    assert not verify._grid_terms(k.outputs[0].expr.body)
    assert verify._grid_terms(_kernel("masked", "float16").outputs[0].expr.body)
    n, m = ir.sym("N"), ir.sym("M")
    x = ir.buffer("x", (n, m), "float32")
    i, r = ir.axis("i", n), ir.axis("r", m)
    assert not verify._grid_terms(ir.Load(x, (i, r)))          # float32 products may round


def test_rows_of_zeros_and_infinities_keep_a_defined_magnitude():
    k = _kernel("sum", "float16")
    a = _r16(_data("cancel", 64, 4), "float16")
    a[0] = 0.0
    a[1, 3] = np.inf
    inputs = {"x": a, "y": np.ones(4)}
    with np.errstate(all="ignore"):
        new = _sized_magnitudes(k, inputs, {"N": 4, "M": 64}, True)
        old = _sized_magnitudes(k, inputs, {"N": 4, "M": 64}, False)
    assert new[0] == 0.0
    assert np.isnan(new[1]) == np.isnan(old[1]) and (np.isnan(new[1]) or new[1] == old[1])
    assert np.all(new[2:] <= old[2:])
