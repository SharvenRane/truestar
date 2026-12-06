"""The float32 range model of a scan (edge03 KERNEL CHECK RANGE GAP).

A correct sequential float32 running product of torch.rand * 3 inputs (examples/verify/
cumprod_sequential.py) passes the float32 maximum partway along each row and stays at infinity
where the float64 prefix comes back below it. The derived check used to call those elements
divergent (NaN or infinity where float64 has none), and the running product had no error rule
(4 ulp), 2.4x under the rounding of a 4096 factor row. Now:

* the rounded run models a scan in the working dtype: from the first element whose running value
  leaves the range on, the model is that infinity (tolerance._sticky_range), and the check takes
  there either the model's infinity or a finite value within the derived bound;
* a cumprod element i carries the error of its i multiplies (tolerance._cumprod_sigma);
* the absolute floor is the RMS of the elements the working dtype can hold (a 1e175 float64 prefix
  used to lift it to about 1e164 for every element);
* `truestar verify` runs inputs times 3 as a domain variant again.

Rule 19: planted bugs on the same times 3 inputs are still refused: a 10 ulp per step systematic
error, an infinity of the wrong sign, a clamp to the largest float32 instead of infinity, a
running product that saturates before it leaves the range, and a dropped factor.
"""
import importlib.util
import os

import pytest
import torch

from truestar import tolerance as T
from truestar import verify as V
from truestar.kernelcheck import check_kernel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
U32 = 2.0 ** -24
BIG = torch.finfo(torch.float32).max


def _example(name):
    path = os.path.join(ROOT, "examples", "verify", name)
    spec = importlib.util.spec_from_file_location("ex_" + name[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REF = _example("cumprod_ref.py")
SEQ = _example("cumprod_sequential.py")


def _times3(device, rows=64, cols=4096, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(rows, cols, generator=g) * 3).to(device)


def _check(cand, x, device):
    return check_kernel(REF.reference, cand, (x,), device=device, shapes=False, families=False,
                        strides=False, repeats=1, drill_ops=False, lean=False, symbolic=False,
                        degeneracy=False)


def _base(rep):
    return next(v for v in rep.variants if v.kind == "base")


@pytest.mark.parametrize("device", DEVICES)
def test_times3_inputs_really_leave_the_float32_range_and_come_back(device):
    """The case itself: rows pass the float32 maximum, and the float64 prefix comes back below it
    at elements where the sequential float32 product is infinite."""
    x = _times3(device)
    got = SEQ.kernel(x)
    ref = x.double().cumprod(-1)
    back = ~torch.isfinite(got) & (ref.abs() <= BIG)
    assert int(back.sum()) > 100, int(back.sum())


@pytest.mark.parametrize("device", DEVICES)
def test_a_correct_sequential_cumprod_on_times3_inputs_is_ok(device):
    """Fail before: divergent (NaN or infinity at 3755 places where float64 has none; RMS 2.4x)."""
    rep = _check(SEQ.kernel, _times3(device), device)
    base = _base(rep)
    assert base.status == "ok", (base.code, base.message)
    assert rep.numerics == "ok"


@pytest.mark.parametrize("device", DEVICES)
def test_verify_runs_times3_as_a_domain_variant_and_passes_the_sequential_cumprod(device):
    """Fail before: there was no times 3 domain variant (left out because of this false fail)."""
    torch.manual_seed(0)
    x = (torch.rand(16, 2048) * 1.0).to(device)
    rep = V.verify(REF.reference, SEQ.kernel, (x,), protocols=[], device=device, symbolic=False,
                   shapes=False, strides=False)
    names = {v.name: v for v in rep.kernel.variants}
    assert "domain: inputs times 3" in names, sorted(names)
    v3 = names["domain: inputs times 3"]
    assert v3.status == "ok", (v3.code, v3.message)
    assert rep.status == "ok", rep.to_text()
    xs = (x * 3).double().cumprod(-1)
    assert bool((xs.abs() > BIG).any()), "the times 3 variant must leave the float32 range here"


# ----------------------------------------------------------------------------- rule 19 plants


def _ten_roundings_per_step(x):
    """Each multiply 10 u off, the same way (a bad scale constant 1 + 10 u, exact in float32): 10x
    the largest rounding error of a correct step. Its infinities are put where the correct
    sequential kernel has them, so only finite elements are wrong (the drift alone must be
    refused, not a moved overflow)."""
    out = x.new_empty(x.shape)
    acc = x.new_ones(x.shape[0])
    step = 1.0 + 10.0 * U32
    for c in range(x.shape[1]):
        acc = acc * x[:, c] * step
        out[:, c] = acc
    right = SEQ.kernel(x)
    return torch.where(torch.isfinite(right) & torch.isfinite(out), out, right)


def _wrong_sign_infinity(x):
    out = SEQ.kernel(x)
    return torch.where(torch.isinf(out), -out, out)


def _clamped(x):
    """Saturates at the largest float32 instead of infinity: finite values where float64 is far
    off them."""
    return torch.nan_to_num(SEQ.kernel(x), posinf=BIG, neginf=-BIG)


def _early_saturation(x):
    """Gives up at 1e30: infinity long before the running value leaves the range."""
    out = SEQ.kernel(x)
    return torch.where(out.abs() > 1e30, torch.full_like(out, float("inf")), out)


def _dropped_factor(x):
    """Skips column 300 of every row (a wrong loop bound inside the scan)."""
    y = x.clone()
    y[:, 300] = 1.0
    return SEQ.kernel(y)


PLANTS = {"ten_roundings_per_step": _ten_roundings_per_step, "wrong_sign_infinity": _wrong_sign_infinity,
          "clamped": _clamped, "early_saturation": _early_saturation,
          "dropped_factor": _dropped_factor}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_planted_bugs_on_times3_inputs_are_refused(device, plant):
    x = _times3(device)
    if plant == "wrong_sign_infinity":
        assert bool(torch.isinf(SEQ.kernel(x)).any())
    rep = _check(PLANTS[plant], x, device)
    base = _base(rep)
    assert base.status == "divergent", (plant, base.code, base.message)
    assert base.code == "TS200", (plant, base.code)


def test_the_ten_roundings_plant_is_inside_the_old_floor():
    """Why the absolute floor follows the range: over every finite float64 element (up to 1e175
    here) the squares overflow float64 and the floor was infinite, so no finite element could be
    over its own bound (the 10 roundings per step plant was refused only by the whole output RMS
    test); over the elements float32 can hold it is finite and under that plant's errors."""
    x = _times3("cpu")
    ref = x.double().cumprod(-1)
    pol = T.policy_for(torch.float32)
    fin = ref[torch.isfinite(ref)]
    old = T.ABS_FLOOR * pol.u * float(fin.pow(2).mean().sqrt())
    new = float(T._abs_floor(ref, pol))
    assert old == float("inf") and new < 1e30, (old, new)
    got = _ten_roundings_per_step(x).double()
    err = (got - ref).abs()
    inside = (ref.abs() <= BIG) & torch.isfinite(got)
    assert float(err[inside].max()) < old and float(err[inside].max()) > new


# ----------------------------------------------------------------------------- the model itself


def test_range_model_of_cumprod_and_cumsum():
    inf = float("inf")
    x = torch.tensor([[1e20, 1e20, 1e-20, -2.0, 0.0, 5.0],
                      [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]], dtype=torch.float64)
    r = x.cumprod(1).to(torch.float32).double()
    m = T._sticky_range("aten.cumprod", x, r, 1)
    assert m[0, 0] == r[0, 0] and m[0, 1] == inf and m[0, 2] == inf and torch.isfinite(r[0, 2])  # float64: 1e20
    assert m[0, 3] == -inf and torch.isnan(m[0, 4]) and torch.isnan(m[0, 5])  # sign, then inf * 0
    assert torch.equal(m[1], r[1])                                             # never left: unchanged
    s = torch.tensor([[3e38, 3e38, -3e38, 1.0]], dtype=torch.float64)
    rs = s.cumsum(1).to(torch.float32).double()
    ms = T._sticky_range("aten.cumsum", s, rs, 1)
    assert ms[0, 0] == rs[0, 0] and ms[0, 1] == inf and ms[0, 2] == inf and ms[0, 3] == inf
    assert torch.isfinite(rs[0, 2])                     # per element rounding comes back: 3e38


@pytest.mark.parametrize("device", DEVICES)
def test_a_kernel_that_keeps_a_wider_running_value_is_ok_too(device):
    """The model accepts both: torch's own cumprod in float32 on the CPU accumulates in float64
    and comes back finite; a float64 running product rounded once per element does the same."""
    x = _times3(device)

    def wide(x):
        return x.double().cumprod(-1).to(torch.float32)

    rep = _check(wide, x, device)
    assert _base(rep).status == "ok", _base(rep).message


# ----------------------------------------------------------------------------- review R17 (review)


def _underflow_rows(device):
    """Rows that first shrink (factors in [0.01, 0.2) for 120 columns: about 1e-120 in float64, 0 in
    float32) and then grow (factors in [2, 9)) back into the float32 range (review's probe)."""
    g = torch.Generator().manual_seed(3)
    x = torch.empty(16, 400)
    x[:, :120] = torch.rand(16, 120, generator=g) * 0.19 + 0.01
    x[:, 120:] = torch.rand(16, 280, generator=g) * 7 + 2
    return x.to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_r17_m1_a_correct_cumprod_that_underflows_to_zero_and_comes_back_is_ok(device):
    """Fail before: TS200 (973 of 6400 elements 0 in float32 where float64 is back in range)."""
    x = _underflow_rows(device)
    ref = x.double().cumprod(-1)
    seq = SEQ.kernel(x)
    assert int(((seq == 0) & (ref.abs() > 1e-30) & (ref.abs() <= BIG)).sum()) > 100
    base = _base(_check(SEQ.kernel, x, device))
    assert base.status == "ok", (base.code, base.message)


def _dropped_early(x):
    """Skips column 10, while the running value is still in the normal range."""
    y = x.clone()
    y[:, 10] = 1.0
    return SEQ.kernel(y)


def _scaled_after_zero(c):
    def k(x):
        out = SEQ.kernel(x)
        wide = x.double().cumprod(-1)
        return torch.where(out == 0, (wide * c).to(torch.float32), out)
    return k


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("plant", ["times3", "negated", "infinity"])
def test_r17_m1_planted_bugs_on_underflow_rows_are_refused(device, plant):
    """Rule 19 on the bottom of the range: where the model holds 0 and float64 is p, a correct kernel
    gives 0 or p (or any value a rounding of the running product can give, within |p| of p); a
    kernel 3x off, of the other sign, infinite, or with a dropped factor is refused."""
    x = _underflow_rows(device)
    k = {"times3": _scaled_after_zero(3.0), "negated": _scaled_after_zero(-1.0),
         "infinity": lambda x: torch.where(SEQ.kernel(x) == 0, torch.full_like(x, float("inf")),
                                           SEQ.kernel(x))}[plant]
    base = _base(_check(k, x, device))
    assert base.status == "divergent" and base.code == "TS200", (plant, base.code, base.message)


@pytest.mark.parametrize("device", DEVICES)
def test_r17_l2_a_dropped_factor_among_small_elements_is_under_the_floor_on_these_rows_only(device):
    """Measured limit: on rows spanning 1e-120 to 3e38 the absolute floor (1e-3 u times
    the RMS of the in range elements, about 1e26 here) is above every element smaller than it, so a
    factor dropped at column 10 (elements 1e-10 to 1e-38 off by up to 100x) passes the base variant
    of these rows. The whole check refuses the same kernel: its shape and value variants draw
    inputs of their own scale, where the floor follows that scale."""
    x = _underflow_rows(device)
    assert _base(_check(_dropped_early, x, device)).status == "ok"
    rep = V.verify(REF.reference, _dropped_early, (x,), protocols=[], device=device, symbolic=False)
    assert rep.status == "divergent", rep.to_text()


@pytest.mark.parametrize("device", DEVICES)
def test_r17_m1_a_kernel_that_keeps_a_wider_running_value_is_ok_on_underflow_rows(device):
    x = _underflow_rows(device)
    base = _base(_check(lambda x: x.double().cumprod(-1).to(torch.float32), x, device))
    assert base.status == "ok", base.message


def _nan_after_overflow(x):
    out = SEQ.kernel(x)
    return torch.where(torch.isinf(out), torch.full_like(out, float("nan")), out)


@pytest.mark.parametrize("device", DEVICES)
def test_r17_l3_nan_where_the_cumprod_model_is_infinite_is_refused(device):
    """Fail before: accepted (the check took any non finite value where the model left the range)."""
    base = _base(_check(_nan_after_overflow, _times3(device), device))
    assert base.status == "divergent", (base.code, base.message)


def _cumsum_ref(x):
    return x.cumsum(-1)


def _cumsum_check(cand, x, device):
    return check_kernel(_cumsum_ref, cand, (x,), device=device, shapes=False, families=False,
                        strides=False, repeats=1, drill_ops=False, lean=False, symbolic=False,
                        degeneracy=False)


def _cumsum_rows(device):
    """Row 0: positive terms only; its prefix passes the float32 maximum at element 1 and no block of
    terms can reach -inf. Row 1: terms of both signs large enough for blocks of each sign to overflow
    (a tree scan may add +inf and -inf); its float64 prefix comes back (2.5e38, 0, -2.5e38)."""
    big = 2.5e38
    x = torch.tensor([[big, big, 1.0, 1.0, 1.0, 1.0],
                      [big, big, -big, -big, -big, 1.0]], dtype=torch.float32)
    return x.to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_r17_l3_cumsum_nan_only_where_a_tree_scan_can_overflow_both_ways(device):
    x = _cumsum_rows(device)
    seq = x.clone()
    for c in range(1, x.shape[1]):
        seq[:, c] = seq[:, c - 1] + x[:, c]
    assert bool(torch.isinf(seq[0, 1])) and bool(torch.isinf(seq[1, 1]))
    nan_row0 = seq.clone()
    nan_row0[0, 1:] = float("nan")
    assert _base(_cumsum_check(lambda _x: nan_row0, x, device)).status == "divergent"
    nan_row1 = seq.clone()
    nan_row1[1, 1:] = float("nan")
    b = _base(_cumsum_check(lambda _x: nan_row1, x, device))
    assert b.status == "ok", (b.code, b.message)


def _reviewer_one_u(x):
    """Review's 1 u plant: acc * x * (1 + 2^-24). In float32 1 + 2^-24 is a tie between 1 and
    1 + 2^-23 and rounds to even, 1.0: the plant is the correct kernel."""
    out = x.new_empty(x.shape)
    acc = x.new_ones(x.shape[0])
    for c in range(x.shape[1]):
        acc = acc * x[:, c] * (1.0 + U32)
        out[:, c] = acc
    right = SEQ.kernel(x)
    return torch.where(torch.isfinite(right) & torch.isfinite(out), out, right)


def _one_u_per_step(x):
    """A real 1 u per step bias: 1 + 2^-23 (2 u, exact in float32) on every second multiply."""
    out = x.new_empty(x.shape)
    acc = x.new_ones(x.shape[0])
    for c in range(x.shape[1]):
        acc = acc * x[:, c] * (1.0 + 2.0 * U32 if c % 2 else 1.0)
        out[:, c] = acc
    right = SEQ.kernel(x)
    return torch.where(torch.isfinite(right) & torch.isfinite(out), out, right)


def test_r17_l2_the_one_u_plant_is_the_correct_kernel_bit_for_bit():
    x = _times3("cpu")
    assert torch.tensor(1.0 + U32, dtype=torch.float32).item() == 1.0
    assert torch.equal(_reviewer_one_u(x), SEQ.kernel(x))


@pytest.mark.parametrize("device", DEVICES)
def test_r17_l2_a_real_one_u_per_step_bias_is_refused(device):
    base = _base(_check(_one_u_per_step, _times3(device), device))
    assert base.status == "divergent", (base.code, base.message)
