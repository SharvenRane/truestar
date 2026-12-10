"""0.5 row 05-37, checker depth. Each planted wrong output test fails on the 0.4 release candidate
(3574ffc8) and passes with the fix; each correct output test passes on both."""

import numpy as np
import pytest

from truestar.devsim import tensorcore as tc
from truestar.kernel import compiler, ir, reference, verify

# ----------------------------------------------------------------------------- 16 bit linear rescue
# DONE_V04_K04FIX.md, Audit 1, "Open": the rescue of a 16 bit sum with no nonlinear op above it
# allowed the kernel's 16 bit tolerance times sum |terms|, so a float16 sum (or sum * y, sum + y,
# sum / y, maximum, select) 1% to 3% wrong passed. The sum accumulates in float32.


def _r16(a, dt):
    if dt == "float16":
        return np.asarray(a, np.float64).astype(np.float16).astype(np.float64)
    import torch
    return torch.as_tensor(np.asarray(a, np.float64)).to(torch.bfloat16).double().numpy()


def _kernel(op, dt):
    n, m = ir.sym("N"), ir.sym("M")
    x, y = ir.buffer("x", (n, m), dt), ir.buffer("y", (n,), dt)
    i, r = ir.axis("i", n), ir.axis("r", m)
    s = ir.reduce_sum(r, ir.Load(x, (i, r)))
    yi = ir.Load(y, (i,))
    e = {"sum": s, "sum*y": s * yi, "sum+y": s + yi, "sum/y": s / yi,
         "maximum": ir.Binary("maximum", s, yi),
         "where": ir.Where(ir.Binary("gt", yi, 0.0), s, ir.Unary("neg", s)),
         "sum(x*y)": ir.reduce_sum(r, ir.Load(x, (i, r)) * yi)}[op]
    return ir.kernel("lin16", [ir.output("o", [i], e, dt)])


def _inputs(kind, dt, K=50, rows=4):
    rng = np.random.default_rng(0)
    a = rng.standard_normal((rows, K))
    if kind == "cancel":
        h = K // 2
        a[:, :h] = np.abs(a[:, :h]) * 2
        a[:, h:2 * h] = -a[:, :h]
    y = rng.uniform(0.5, 2.0, rows) * np.where(rng.standard_normal(rows) > 0, 1, -1)
    return {"x": _r16(a, dt), "y": _r16(y, dt)}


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


OPS = ["sum", "sum*y", "sum+y", "sum/y", "maximum", "where", "sum(x*y)"]


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
@pytest.mark.parametrize("off", [0.01, 0.03])
def test_a_16_bit_cancelling_sum_offset_by_1_or_3_percent_is_refused(op, dt, off):
    k = _kernel(op, dt)
    x = _inputs("cancel", dt)
    ref = reference.run_reference(k, x)["o"]
    big = max(float(np.max(np.abs(ref))), 1.0)
    sizes = {"N": 4, "M": 50}
    assert _verdict(k, x, _r16(ref, dt), sizes) == "pass"
    if op in ("sum+y", "maximum") and dt == "bfloat16" and off == 0.01:
        pytest.skip("within the plain bfloat16 tolerance: |ref| is 1 to 2 there")
    assert _verdict(k, x, _r16(ref + off * big, dt), sizes) == "refused"


@pytest.mark.parametrize("op", OPS)
def test_a_float16_sum_1_percent_wrong_is_refused(op):
    k = _kernel(op, "float16")
    x = _inputs("random", "float16")
    ref = reference.run_reference(k, x)["o"]
    assert _verdict(k, x, _r16(ref * 1.01, "float16"), {"N": 4, "M": 50}) == "refused"


@pytest.mark.parametrize("gen", ["v100", "a100", "h100", "cdna3"])
@pytest.mark.parametrize("K", [1024, 4096])
@pytest.mark.parametrize("fmt", ["fp16", "bf16"])
def test_truncating_tensor_core_sums_of_cancelling_terms_still_pass(gen, K, fmt):
    """The worst correct accumulation: terms of one sign first, then their negatives, on the bit accurate
    matrix unit models (truncating float32 adds). The new bound is K 2^-22 sum |terms|; these reach about
    0.17 K 2^-23 (scripts/checker_sum_sweep.py)."""
    try:
        unit = tc.unit_for(gen, fmt)
    except tc.UnmodelledFormat:
        pytest.skip(f"{gen} has no {fmt} path")
    dt = {"fp16": "float16", "bf16": "bfloat16"}[fmt]
    rng = np.random.default_rng(K)
    a = rng.standard_normal((8, K))
    h = K // 2
    a[:, :h] = np.abs(a[:, :h]) * 2
    a[:, h:] = -a[:, :h] * (1 + 1e-3 * rng.standard_normal((8, h)))
    b = np.abs(rng.standard_normal((K, 8)))
    b[h:] = b[:h]
    a, b = _r16(a, dt), _r16(b, dt)
    m, kk, n = ir.sym("M"), ir.sym("K"), ir.sym("N")
    A, B = ir.buffer("a", (m, kk), dt), ir.buffer("b", (kk, n), dt)
    i, j, r = ir.axis("i", m), ir.axis("j", n), ir.axis("r", kk)
    k = ir.kernel("mm16", [ir.output("o", [i, j], ir.reduce_sum(r, ir.Load(A, (i, r)) * ir.Load(B, (r, j))), dt)])
    out = _r16(tc.unit_matmul(a, b, None, unit, fmt), dt)
    assert _verdict(k, {"a": a, "b": b}, out, {"M": 8, "K": K, "N": 8}) == "pass"


def test_the_lean_test_keeps_the_wider_magnitude():
    k = _kernel("sum", "float16")
    mk = verify.magnitude_kernel(k, 2e-3)
    names = [o.name for o in mk.outputs]
    assert names == ["o", verify.LEAN_PREFIX + "o"]
    x = _inputs("cancel", "float16")
    got = reference.run_reference(mk, x)
    terms = np.abs(x["x"]).sum(1)
    assert np.allclose(got[verify.LEAN_PREFIX + "o"], terms)      # the 0.4 magnitude
    assert np.all(got["o"] < 0.05 * terms)                        # the float32 accumulation's


def test_float32_and_computed_terms_keep_the_04_magnitude():
    for dt in ("float32",):
        mk = verify.magnitude_kernel(_kernel("sum", dt), 1e-4)
        assert [o.name for o in mk.outputs] == ["o"]
    # a computed factor may be rounded to 16 bit before a matrix unit (attention's p before PV)
    n, m = ir.sym("N"), ir.sym("M")
    x, v = ir.buffer("x", (n, m), "float16"), ir.buffer("v", (m,), "float16")
    i, r = ir.axis("i", n), ir.axis("r", m)
    body = ir.Unary("exp", ir.Load(x, (i, r))) * ir.Load(v, (r,))
    assert not verify._unrounded_terms(body)
    assert verify._unrounded_terms(ir.Load(x, (i, r)) * ir.Load(v, (r,)))
    w32 = ir.buffer("w", (m,), "float32")
    assert not verify._unrounded_terms(ir.Load(x, (i, r)) * ir.Load(w32, (r,)))      # mixed dtypes
    assert verify._unrounded_terms(ir.Load(w32, (r,)) * ir.Load(w32, (r,)))
    assert not verify._unrounded_terms(ir.Load(w32, (r,)) * ir.Load(w32, (r,)), tf32=True)
