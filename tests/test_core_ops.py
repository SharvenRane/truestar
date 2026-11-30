"""Core ATen ops (coverage 2, 2026-11-28): edge values of the new lowerings, and torch's decompositions.

The value, gradient, forward mode and batching checks of every op run in tests/test_op_coverage.py
(``testing_ops.core_ops``). Here: accuracy over the whole range against torch in float64 (zeros of
both signs, subnormals, the points where a branch changes, huge values, infinities, NaN), ties,
repeated scatter indices, the refusals, and the rule that only ops without a handler are rewritten.
"""

import math
import warnings

import pytest
import torch

from truestar import ir
from truestar.ir import importer
from truestar.ir.autodiff import grad

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

F64 = torch.float64
INF, NAN = math.inf, math.nan
TINY, SUB, HUGE = 2.2250738585072014e-308, 5e-324, 1.7976931348623157e308


def _imp(fn, *xs):
    class M(torch.nn.Module):
        def forward(self, *a):
            return fn(*a)
    return ir.import_module(M(), xs), M()


def _same_specials(got, want):
    """NaN in the same places, infinities and zeros equal with their signs; returns the finite, non zero mask."""
    assert torch.equal(torch.isnan(got), torch.isnan(want)), (got, want)
    special = torch.isinf(want) | (want == 0)
    assert torch.equal(got[special], want[special]), (got[special], want[special])
    assert torch.equal(torch.signbit(got[special]), torch.signbit(want[special])), (got[special], want[special])
    return ~(special | torch.isnan(want))


def _worst_ulps(got, want):
    ok = _same_specials(got, want)
    if not ok.any():
        return 0.0
    g, w = got[ok], want[ok]
    spacing = torch.nextafter(w.abs(), torch.full_like(w, INF)) - w.abs()
    return ((g - w).abs() / spacing).max().item()


def _both_signs(values):
    v = torch.tensor(values, dtype=F64)
    return torch.cat([v, -v])


_RANGE = [0.0, SUB, TINY, 1e-300, 1e-20, 1e-9, 1e-4, 0.01, 0.1989, 0.2, 0.3, 0.4142135623730950, 0.5, 0.75,
          0.9999999999999999, 1.0, 1.0000000000000002, 1.5, 2.0, 2.414213562373095, 3.0, 10.0, 37.0, 699.9, 700.0,
          700.1, 709.7, 710.0, 710.4, 711.0, 1e5, 9.99e7, 1e8, 1.01e8, 1e16, 1e154, 1e200, HUGE, INF, NAN]
_UNIT = [0.0, SUB, TINY, 1e-300, 1e-20, 1e-9, 1e-4, 0.01, 0.1, 0.3, 0.5, 0.7071067811865476, 0.9, 0.99, 0.999999,
         0.9999999999999999, 1.0, 1.0000000000000002, 2.0, INF, NAN]

# measured worst error in units in the last place of torch's float64 result, 2026-11-28 (bars a little above)
_UNARY = {
    "atan": (torch.atan, _RANGE, 3.0),
    "asin": (torch.asin, _UNIT, 3.0),
    "acos": (torch.acos, _UNIT, 3.0),
    "sinh": (torch.sinh, _RANGE, 3.0),
    "cosh": (torch.cosh, _RANGE, 3.0),
    "asinh": (torch.asinh, _RANGE, 3.0),
    "acosh": (torch.acosh, _RANGE, 3.0),
    "atanh": (torch.atanh, _UNIT, 3.0),
    "log2": (torch.log2, _RANGE, 2.0),
    "log10": (torch.log10, _RANGE, 2.0),
    "tan": (torch.tan, [0.0, SUB, 1e-300, 1e-9, 0.1, 0.5, 0.7853981633974483, 1.0, 1.5, 1.5707963267948966, 2.0, 3.0,
                        10.0, 1e5, INF, NAN], 3.0),
}


def test_sinh_and_cosh_overflow_where_the_functions_do():
    """Between 709.78 (exp overflows) and 710.4758 (e^x / 2 overflows) the functions are finite.
    The Windows libm behind torch returns inf there, so this window is compared with exact values
    (40 digit decimal arithmetic) instead of torch."""
    from decimal import Decimal, getcontext
    getcontext().prec = 40
    pts = [709.7, 709.79, 710.0, 710.4, 710.47]
    over = [710.5, 711.0, 1e300]
    x = _both_signs(pts + over)
    exact = torch.tensor([float(Decimal(p).exp() / 2) for p in pts], dtype=F64)
    for fn, sign in ((torch.sinh, -1.0), (torch.cosh, 1.0)):
        prog, _ = _imp(fn, x)
        got = ir.run(prog, x)[0]
        assert ((got[:5] - exact).abs() / exact).max().item() < 1e-15
        assert torch.equal(got[5:8], torch.full((3,), INF, dtype=F64))
        assert torch.equal(got[8:], sign * got[:8])


_LIBM_WINDOW = (709.7, 710.48)     # see the test above


@pytest.mark.parametrize("name", sorted(_UNARY))
def test_elementary_functions_over_the_whole_range(name):
    fn, values, bar = _UNARY[name]
    if name in ("sinh", "cosh"):
        values = [v for v in values if not _LIBM_WINDOW[0] <= v <= _LIBM_WINDOW[1]]
    x = _both_signs(values)
    prog, m = _imp(fn, x)
    got, want = ir.run(prog, x)[0], m(x)
    ulps = _worst_ulps(got, want)
    assert ulps <= bar, (name, ulps)


def test_exp2_is_exact_at_powers_of_two_and_at_the_ends_of_the_range():
    """Imported as pow of base 2 (exp(x ln 2) would give the largest float at
    1024, where 2 ** x overflows, and a subnormal at -1075, where it is 0)."""
    x = _both_signs([0.0, 0.5, 1.0, 3.0, 10.0, 52.5, 1000.0, 1023.0, 1023.7, 1024.0, 1074.0, 1074.5, 1075.0, INF, NAN])
    prog, m = _imp(torch.exp2, x)
    got, want = ir.run(prog, x)[0], m(x)
    assert _worst_ulps(got, want) <= 1.0


def test_abs_of_minus_zero_is_plus_zero():
    """The float64 reference kept the sign bit of -0.0 until 2026-11-28 (the kernels did not)."""
    x = torch.tensor([-0.0, 0.0, -1.5, 2.0, -INF, NAN], dtype=F64)
    prog, m = _imp(torch.abs, x)
    got, want = ir.run(prog, x)[0], m(x)
    assert torch.equal(torch.signbit(got), torch.signbit(want)) and torch.equal(got[:5], want[:5])
    i = torch.tensor([-3, 0, 4, -(2 ** 63)])
    prog, m = _imp(torch.abs, i)
    assert torch.equal(ir.run(prog, i)[0], m(i))


def test_atan2_in_every_quadrant_and_at_the_special_points():
    vals = [-INF, -HUGE, -1e300, -2.0, -1.0, -1e-300, -SUB, -0.0, 0.0, SUB, 1e-300, 0.5, 1.0, 2.0, 1e300, HUGE, INF, NAN]
    y = torch.tensor(vals, dtype=F64)[:, None].expand(len(vals), len(vals)).contiguous()
    x = torch.tensor(vals, dtype=F64)[None, :].expand(len(vals), len(vals)).contiguous()
    prog, m = _imp(torch.atan2, y, x)
    got, want = ir.run(prog, y, x)[0], m(y, x)
    assert _worst_ulps(got, want) <= 3.0, _worst_ulps(got, want)


def test_round_and_trunc_are_exact_at_ties_and_edges():
    big = 2.0 ** 52
    x = torch.tensor([-3.5, -2.5, -1.5, -0.5, -0.5000000000000001, -0.49999999999999994, -0.2, -0.0, 0.0, 0.2,
                      0.49999999999999994, 0.5, 0.5000000000000001, 1.5, 2.5, 3.5, 1e-300, -1e-300, SUB,
                      big - 0.5, big - 1.5, -(big - 0.5), big, big + 1, 2.0 ** 53 + 2, 1e300, -1e300, HUGE, INF, -INF, NAN],
                     dtype=F64)
    for fn in (torch.round, torch.trunc):
        prog, m = _imp(fn, x)
        got, want = ir.run(prog, x)[0], m(x)
        assert torch.equal(torch.isnan(got), torch.isnan(want))
        ok = ~torch.isnan(want)
        assert torch.equal(got[ok], want[ok]), (fn, got, want)
        assert torch.equal(torch.signbit(got[ok]), torch.signbit(want[ok])), (fn, got, want)
        g = ir.run(grad(prog, [prog.inputs[0].name], seed="ones"), x)[1]
        assert torch.equal(g, torch.zeros_like(x))
    i = torch.tensor([-3, 0, 7])
    for fn in (torch.round, torch.trunc):
        prog, m = _imp(fn, i)
        assert torch.equal(ir.run(prog, i)[0], m(i))


def test_float_class_tests_on_floats_and_integers():
    x = torch.tensor([NAN, INF, -INF, 0.0, -0.0, 1.0, -HUGE, HUGE, SUB], dtype=F64)
    i = torch.tensor([0, -1, 5])
    for fn in (torch.isnan, torch.isinf, torch.isposinf, torch.isneginf, torch.isfinite):
        prog, m = _imp(fn, x)
        got = ir.run(prog, x)[0]
        assert got.dtype == torch.bool and torch.equal(got, m(x)), fn
    for fn in (torch.isnan, torch.isinf, torch.isfinite):
        prog, m = _imp(fn, i)
        assert torch.equal(ir.run(prog, i)[0], m(i)), fn


def test_two_argument_functions_at_their_edges():
    vals = [-INF, -HUGE, -1e200, -3.0, -1e-200, -0.0, 0.0, SUB, 1e-200, 4.0, 1e200, HUGE, INF, NAN]
    a = torch.tensor(vals, dtype=F64)[:, None].expand(len(vals), len(vals)).contiguous()
    b = torch.tensor(vals, dtype=F64)[None, :].expand(len(vals), len(vals)).contiguous()
    for fn, bar in ((torch.copysign, 0.0), (torch.fmax, 0.0), (torch.fmin, 0.0)):
        prog, m = _imp(fn, a, b)
        got, want = ir.run(prog, a, b)[0], m(a, b)
        assert torch.equal(torch.isnan(got), torch.isnan(want)), fn
        ok = ~torch.isnan(want)
        assert torch.equal(got[ok], want[ok]), fn
    # hypot: no overflow of the squares, inf wins over nan only where torch says so is not claimed
    fin = ~(torch.isnan(a) | torch.isnan(b))
    prog, m = _imp(torch.hypot, a, b)
    got, want = ir.run(prog, a, b)[0], m(a, b)
    assert torch.equal(torch.isinf(got[fin]), torch.isinf(want[fin]))
    ok = fin & torch.isfinite(want) & (want != 0)
    assert ((got[ok] - want[ok]).abs() / want[ok]).max().item() < 4e-16
    assert torch.equal(got[fin & (want == 0)], want[fin & (want == 0)])
    assert torch.isnan(got[~fin & ~torch.isinf(a) & ~torch.isinf(b)]).all()


def test_xlogy_is_zero_at_x_zero_and_nan_for_a_nan_y():
    x = torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0, 2.0, -1.5, 3.0], dtype=F64)
    y = torch.tensor([0.0, INF, 5.0, NAN, 0.0, 3.0, 2.0, NAN], dtype=F64)
    prog, m = _imp(torch.xlogy, x, y)
    got, want = ir.run(prog, x, y)[0], m(x, y)
    assert torch.equal(torch.isnan(got), torch.isnan(want))
    ok = ~torch.isnan(want)
    assert torch.equal(got[ok], want[ok])


# ----------------------------------------------------------------------------- scatter


def test_scatter_with_repeated_indices_writes_the_last_source_and_differentiates_that():
    """torch's CPU kernel writes sources in order, so the last one stays. The gradient is the
    derivative of that function: 1 for the source element that stayed, 0 for the overwritten ones
    and for the slots of x that were written (torch.autograd gives every writer a gradient)."""
    x = torch.arange(10, dtype=F64).reshape(2, 5) + 0.5
    src = torch.arange(8, dtype=F64).reshape(2, 4) * 10.0 + 100.0
    idx = torch.tensor([[1, 1, 3, 1], [4, 0, 4, 2]])
    prog, m = _imp(lambda a, s: a.scatter(1, idx, s), x, src)
    got = ir.run(prog, x, src)[0]
    assert torch.equal(got, m(x, src))
    assert torch.equal(got, torch.tensor([[0.5, 130.0, 2.5, 120.0, 4.5], [150.0, 6.5, 170.0, 8.5, 160.0]], dtype=F64))
    names = [v.name for v in prog.inputs]
    gx, gs = ir.run(grad(prog, names, seed="ones"), x, src)[1:]
    assert torch.equal(gx, torch.tensor([[1.0, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=F64))
    assert torch.equal(gs, torch.tensor([[0.0, 0, 1, 1], [0, 1, 1, 1]], dtype=F64))


@pytest.mark.parametrize("reduce", ["sum", "mean", "amax", "amin"])
@pytest.mark.parametrize("include_self", [True, False])
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_scatter_reduce_matches_torch_with_repeats(reduce, include_self, dim):
    g = torch.Generator().manual_seed(3)
    x = torch.randn(3, 4, 5, generator=g, dtype=F64)
    shape = [3, 4, 5]
    shape[dim] = 7
    idx = torch.randint(0, x.shape[dim], shape, generator=g)
    idx.select(dim, 0).fill_(0)                      # slot 0 is always written; some slots never are
    idx = torch.where(idx == x.shape[dim] - 1, torch.zeros_like(idx), idx)
    src = torch.randn(shape, generator=g, dtype=F64)
    prog, m = _imp(lambda a, s: a.scatter_reduce(dim, idx, s, reduce=reduce, include_self=include_self), x, src)
    got, want = ir.run(prog, x, src)[0], m(x, src)
    assert (got - want).abs().max().item() < 1e-14, (reduce, include_self, dim)


@pytest.mark.parametrize("fn", [
    lambda a, i, s: a.scatter(1, i, s),
    lambda a, i, s: a.scatter_reduce(1, i, s, reduce="amax"),
    lambda a, i, s: a.scatter_reduce(1, i, s, reduce="amin", include_self=False),
    lambda a, i, s: a.scatter_reduce(1, i, s, reduce="sum"),
    lambda a, i, s: a.scatter_add(1, i, s)])
@pytest.mark.parametrize("bad", [5, -1, 7, -6])
def test_scatter_with_an_index_out_of_range_raises_like_torch(fn, bad):
    """Review M6: a one hot write matched no slot for a negative or too large index, so the entry
    was dropped in silence; torch refuses the call, and so do the interpreter and the compiled
    program."""
    x = torch.arange(10, dtype=F64).reshape(2, 5)
    s = torch.ones(2, 3, dtype=F64)
    i = torch.tensor([[0, 1, 2], [3, bad, 4]])
    with pytest.raises(RuntimeError):
        fn(x, i, s)
    prog, _ = _imp(fn, x, i, s)
    with pytest.raises(ir.IRError, match="index out of range"):
        ir.run(prog, x, i, s)
    ok = torch.tensor([[0, 1, 2], [3, 3, 4]])
    assert torch.equal(ir.run(prog, x, ok, s)[0], fn(x, ok, s))
    # the compiled program reads the index check too (a pending error after the run)
    from truestar.compiler import compile_program
    cp = compile_program(prog, "cpu")
    with pytest.raises(Exception, match="out of range"):
        cp([x.float(), i, s.float()])


def test_scatter_add_takes_a_source_larger_than_its_index():
    g = torch.Generator().manual_seed(4)
    x, src = torch.randn(3, 5, generator=g, dtype=F64), torch.randn(3, 6, generator=g, dtype=F64)
    idx = torch.randint(0, 5, (3, 4), generator=g)
    prog, m = _imp(lambda a, s: a.scatter_add(1, idx, s), x, src)
    assert (ir.run(prog, x, src)[0] - m(x, src)).abs().max().item() < 1e-15


def test_scatter_settings_are_refused_by_name():
    x = torch.randn(3, 5, dtype=F64)
    idx = torch.zeros(3, 2, dtype=torch.int64)
    with pytest.raises(ir.UnsupportedOpError, match=r"\[TS860\].*reduce='prod'"):
        _imp(lambda a: a.scatter_reduce(1, idx, a[:, :2], reduce="prod"), x)
    with pytest.raises(ir.UnsupportedOpError, match=r"\[TS860\].*does not cover dim 0"):
        _imp(lambda a: a.scatter(1, idx[:2], a[:2, :2]), x)


# ----------------------------------------------------------------------------- order statistics, layout, constants


def test_order_statistics_with_ties():
    x = torch.tensor([[3.0, 1.0, 2.0, 1.0, 3.0, 2.0], [0.5, 0.5, 0.5, -1.0, 4.0, 4.0]], dtype=F64)
    for fn in (lambda v: torch.argsort(v, dim=-1, stable=True),
               lambda v: torch.argsort(v, dim=-1, descending=True, stable=True),
               lambda v: v.msort(), lambda v: v.kthvalue(3, -1).values, lambda v: v.median(-1).values,
               lambda v: v.median(0, keepdim=True).values, lambda v: v.median()):
        prog, m = _imp(fn, x)
        assert torch.equal(ir.run(prog, x)[0], m(x))
    # the index of a tied value: the first in the input (torch names no rule); it reads the same value
    prog, m = _imp(lambda v: v.kthvalue(3, -1).indices, x)
    got = ir.run(prog, x)[0]
    assert torch.equal(x.gather(1, got[:, None]), x.kthvalue(3, -1, keepdim=True).values)


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("out_int32", [False, True])
def test_searchsorted_at_the_boundaries(right, out_int32):
    seq = torch.tensor([-1.0, 0.0, 0.0, 2.0], dtype=F64)
    v = torch.tensor([[-2.0, -1.0, -0.5, 0.0, 1.0, 2.0, 3.0, INF, -INF]], dtype=F64)
    prog, m = _imp(lambda a: torch.searchsorted(seq, a, right=right, out_int32=out_int32), v)
    got, want = ir.run(prog, v)[0], m(v)
    assert got.dtype == want.dtype and torch.equal(got, want)
    rows = torch.stack([seq, seq + 1.0])
    vv = torch.cat([v, v])
    prog, m = _imp(lambda a: torch.searchsorted(rows, a, side="right" if right else "left"), vv)
    assert torch.equal(ir.run(prog, vv)[0], m(vv))


def test_diagonal_of_every_offset_and_dim_pair():
    x = torch.arange(3 * 4 * 5, dtype=F64).reshape(3, 4, 5)
    for d1, d2 in ((0, 1), (1, 2), (2, 0), (-1, -3)):
        n, m_ = x.shape[d1], x.shape[d2]
        for off in range(-n - 1, m_ + 2):
            prog, m = _imp(lambda v, off=off, d1=d1, d2=d2: v.diagonal(off, d1, d2), x)
            got, want = ir.run(prog, x)[0], m(x)
            assert got.shape == want.shape and torch.equal(got, want), (d1, d2, off)


def test_layout_ops_match_torch():
    x = torch.arange(3 * 4 * 6, dtype=F64).reshape(3, 4, 6)
    fns = [lambda v: v.unfold(2, 3, 1), lambda v: v.unfold(1, 2, 2), lambda v: v.unfold(0, 3, 5), lambda v: v.mT,
           lambda v: v.mH, lambda v: v.adjoint(), lambda v: v.narrow(2, -4, 3), lambda v: v.ravel(),
           lambda v: torch.cat(torch.tensor_split(v, 4, dim=2)[1:3], 2), lambda v: torch.tensor_split(v, (2, 2, 5), -1)[3],
           lambda v: torch.atleast_1d(v[0, 0, 0]), lambda v: torch.atleast_2d(v[0, 0]), lambda v: torch.atleast_3d(v[0]),
           lambda v: v.prod(), lambda v: (v[0, :2, :3] * 0.5).prod(), lambda v: (v * 0.01).cumprod(1)]
    for k, fn in enumerate(fns):
        prog, m = _imp(fn, x)
        got, want = ir.run(prog, x)[0], m(x)
        assert got.shape == want.shape and torch.equal(got, want), k
    i = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    for fn in (lambda v: v.prod(), lambda v: v.cumprod(1)):
        prog, m = _imp(fn, i)
        got, want = ir.run(prog, i)[0], m(i)
        assert got.dtype == want.dtype and torch.equal(got, want)


def test_constant_tables_are_the_bits_torch_computes():
    """A float32 table inside a float64 model keeps torch's float32 values (a linspace computed in
    float64 and rounded differs from torch's float32 arithmetic in the last place)."""
    x = torch.randn(7, dtype=F64)
    tables = [lambda: torch.linspace(0.0, 1.0, 7), lambda: torch.linspace(-3.0, 0.1, 7, dtype=F64),
              lambda: torch.logspace(0.0, 2.0, 7), lambda: torch.hann_window(7), lambda: torch.hamming_window(7, periodic=False),
              lambda: torch.blackman_window(7, dtype=F64), lambda: torch.eye(7)[3], lambda: torch.eye(7, 9, dtype=F64)[:, 2]]
    for k, table in enumerate(tables):
        prog, m = _imp(lambda v, table=table: v * table(), x)
        got, want = ir.run(prog, x)[0], m(x)
        assert got.dtype == want.dtype and torch.equal(got, want), k
    prog, m = _imp(lambda v: v[torch.triu_indices(3, 3)[0]] + v[torch.tril_indices(3, 3)[1]] * 2.0, x)
    assert torch.equal(ir.run(prog, x)[0], m(x))


def test_distances_match_torch_and_are_zero_with_a_zero_gradient_at_equal_points():
    g = torch.Generator().manual_seed(2)
    a, b = torch.randn(2, 4, 3, generator=g, dtype=F64), torch.randn(2, 5, 3, generator=g, dtype=F64)
    b[0, 1] = a[0, 2]                                 # one pair of equal points
    for p in (1.0, 2.0, INF):
        prog, m = _imp(lambda u, v, p=p: torch.cdist(u, v, p=p), a, b)
        got, want = ir.run(prog, a, b)[0], m(a, b)
        assert (got - want).abs().max().item() < 1e-14, p
        assert got[0, 2, 1].item() == 0.0
    prog, m = _imp(lambda u, v: torch.cdist(u, v), a, b)
    names = [v.name for v in prog.inputs]
    ga = ir.run(grad(prog, names, seed="ones"), a, b)[1]
    al = a.clone().requires_grad_(True)
    torch.cdist(al, b).sum().backward()
    assert torch.isfinite(ga).all() and (ga - al.grad).abs().max().item() < 1e-13
    with pytest.raises(ir.UnsupportedOpError, match=r"\[TS860\].*p=3"):
        _imp(lambda u, v: torch.cdist(u, v, p=3.0), a, b)
    prog, m = _imp(lambda u: torch.nn.functional.pdist(u), a[0])
    assert (ir.run(prog, a[0])[0] - m(a[0])).abs().max().item() < 1e-14


# ----------------------------------------------------------------------------- refusals and the decomposition rule


def test_settings_that_cannot_be_exact_are_refused_by_name():
    x = torch.randn(3, 4, dtype=F64)
    with pytest.raises(ir.UnsupportedOpError, match=r"\[TS860\].*round to 2 decimals"):
        _imp(lambda v: torch.round(v, decimals=2), x)
    with pytest.raises(ir.UnsupportedOpError, match=r"\[TS860\].*searchsorted with a sorter"):
        _imp(lambda v: torch.searchsorted(v[0], v, sorter=torch.argsort(v[0])), x)
    B = torch.export.Dim("B", min=1, max=8)

    class Sym(torch.nn.Module):
        def forward(self, v):
            return v.cumprod(0)
    with pytest.raises(ir.UnsupportedOpError, match=r"\[TS861\].*cumprod along a symbolic dim"):
        ir.import_module(Sym(), (x,), dynamic_shapes=({0: B},))


U64 = 2.0 ** -53
# Measured 11-29 (OVH, 4000 seeds, 12000 rows of 4): the largest |ir.run - torch| of a float64 layer norm over
# 4 values is 4.0e-15 (the old constant bar 1e-15 failed on about one run in several), and in units of
# u (|y| + max|x| / sd), the scale of its rounding (mean, variance, root and division each round once on
# values of those sizes), it never passed 2.68. The bar takes 8: three times the measured worst.
LAYER_NORM_ULPS = 8.0


def _layer_norm_bar(x, y):
    """Per element bar for two correct float64 evaluations of layer_norm over the last dim."""
    mu = x.mean(-1, keepdim=True)
    sd = ((x - mu) ** 2).mean(-1, keepdim=True).sqrt()
    return LAYER_NORM_ULPS * U64 * (y.abs() + x.abs().max(-1, keepdim=True).values / sd)


def test_only_ops_without_a_handler_are_rewritten(monkeypatch):
    """A program of known ops reaches the importer as exported: run_decompositions is not called.
    With an unknown op, the table holds that op only, so layer_norm stays one node."""
    calls = []
    real = torch.export.ExportedProgram.run_decompositions

    def spy(self, table=None, *a, **k):
        calls.append(sorted(str(t) for t in (table or {})))
        return real(self, table, *a, **k)
    monkeypatch.setattr(torch.export.ExportedProgram, "run_decompositions", spy)
    x = torch.randn(3, 4, dtype=F64, generator=torch.Generator().manual_seed(5))
    prog, _ = _imp(lambda v: torch.nn.functional.layer_norm(v, (4,)) * 2.0, x)
    assert calls == [] and prog.op_counts().get("layer_norm") == 1
    prog, m = _imp(lambda v: torch.hstack([torch.nn.functional.layer_norm(v, (4,)), v]), x)
    assert calls and calls[0] == ["aten.hstack.default"]
    assert prog.op_counts().get("layer_norm") == 1
    got, want = ir.run(prog, x)[0], m(x)
    assert torch.equal(got[:, 4:], want[:, 4:])                      # the copied half is exact
    err, bar = (got - want).abs()[:, :4], _layer_norm_bar(x, want[:, :4])
    assert bool((err <= bar).all()), (err.max().item(), bar.min().item())
    # planted: an error of ten times the measured worst rounding (2.68 u scale) must be refused, and so must a
    # layer norm with the wrong eps (1e-3 for 1e-5), whose result moves by about 1e-4
    planted = want[:, :4] + 10 * 2.68 * U64 * (want[:, :4].abs() + x.abs().max(-1, keepdim=True).values
                                                / ((x - x.mean(-1, keepdim=True)) ** 2).mean(-1, keepdim=True).sqrt())
    assert not bool(((planted - want[:, :4]).abs() <= bar).all())
    wrong = torch.nn.functional.layer_norm(x, (4,), eps=1e-3)
    assert not bool(((wrong - want[:, :4]).abs() <= bar).all())


def test_a_refused_decomposition_names_the_op_the_user_wrote(monkeypatch):
    """Reflection padding was refused for its integer ``&`` until coverage 3; that refusal is put
    back here, so the message of a decomposition that ends in a refused op stays tested."""
    from truestar.ir.importer_extra import _unsupported
    monkeypatch.setattr(importer, "_int_bitwise",
                        lambda c, op, x, y: _unsupported(c, f"{op} of integer tensors is not supported"))
    x = torch.randn(1, 2, 5, 6, dtype=F64)
    grid = torch.rand(1, 3, 3, 2, dtype=F64) * 2 - 1
    with pytest.raises(ir.UnsupportedOpError) as info:
        _imp(lambda v: torch.nn.functional.grid_sample(v, grid, padding_mode="reflection", align_corners=False), x)
    text = str(info.value)
    assert "unsupported op" in text and "aten.grid_sampler" in text
    assert "torch's decomposition of these ops was tried and is refused too" in text
    assert "integer tensors" in text


@pytest.mark.parametrize("fn, op", [(torch.i0, "aten.i0"), (torch.special.erfcx, "aten.special_erfcx"),
                                    (lambda v: torch.linalg.lu_factor(v[:3, :3]).LU, "aten.linalg_lu_factor"),
                                    (lambda v: torch.special.bessel_j1(v), "aten.special_bessel_j1")])
def test_ops_without_a_handler_or_a_usable_decomposition_stay_refused(fn, op):
    """The remaining gaps are refused by name, never approximated: special functions whose composite
    would lose the tails, factorizations, and data dependent shapes."""
    x = torch.randn(4, 4, dtype=F64).abs() + 0.5
    with pytest.raises(ir.UnsupportedOpError, match=op.replace(".", r"\.")):
        _imp(fn, x)


def test_supported_op_list_has_the_core_ops():
    ops = set(importer.supported_aten_ops())
    for name in ("atan", "asin", "acos", "atan2", "sinh", "cosh", "tan", "asinh", "acosh", "atanh", "log2", "log10",
                 "round", "trunc", "isnan", "isinf", "logical_xor", "diagonal", "scatter.src", "scatter_add",
                 "scatter_reduce.two", "clamp.Tensor", "prod", "_cdist_forward"):
        key = f"aten.{name}" if "." in name else f"aten.{name}.default"
        assert key in ops, key


# ----------------------------------------------------------------------------- a symbolic sequence length


class _Table(torch.nn.Module):
    """BERT's embeddings: position and token type ids are fixed buffers cut to the sequence length."""

    def __init__(self):
        super().__init__()
        self.register_buffer("position_ids", torch.arange(32).unsqueeze(0))
        self.register_buffer("table", torch.randn(1, 32, 4, generator=torch.Generator().manual_seed(1), dtype=F64))
        self.emb = torch.nn.Embedding(32, 4).double()

    def forward(self, x):
        t = x.shape[1]
        return x + self.emb(self.position_ids[:, :t]) + self.table[:, 1:t + 1] + self.table[:, 0:t:2].sum(1, keepdim=True)


def test_a_fixed_table_cut_to_a_symbolic_length_imports():
    """``buffer[:, :T]`` with a symbolic T was refused ("slice with symbolic bounds"), so no BERT
    style encoder imported with a symbolic sequence length. One program serves every length."""
    m = _Table()
    B, T = torch.export.Dim("B", min=1, max=8), torch.export.Dim("T", min=3, max=31)
    prog = ir.import_module(m, (torch.randn(2, 6, 4, dtype=F64),), dynamic_shapes=({0: B, 1: T},))
    for b, t in ((2, 6), (1, 3), (5, 31), (3, 17)):
        x = torch.randn(b, t, 4, generator=torch.Generator().manual_seed(t), dtype=F64)
        assert (ir.run(prog, x)[0] - m(x)).abs().max().item() < 1e-14, (b, t)
    g = ir.run(grad(prog, [prog.inputs[0].name], seed="ones"), torch.randn(2, 9, 4, dtype=F64))[1]
    assert torch.equal(g, torch.ones(2, 9, 4, dtype=F64))


# ----------------------------------------------------------------------------- compiled


_COMPILED = ["atan", "asin", "acos", "atan2", "sinh", "cosh", "tan", "asinh", "acosh", "atanh", "log2", "exp2",
             "round", "trunc", "isinf", "nan_to_num", "clamp_tensor", "hypot", "copysign", "xlogy", "cumprod",
             "diagonal", "scatter_src", "scatter_add", "scatter_reduce_amax", "argsort", "median", "searchsorted",
             "unfold", "linspace", "cdist", "pdist", "logsumexp", "cross", "grid_sample", "grid_sample_nearest"]


@pytest.mark.parametrize("name", _COMPILED)
def test_compiled_float32_on_the_cpu_with_no_float64_fallback(name):
    """compile_program checks its first call against the float64 reference itself; no op of these
    lowerings may take the float64 CPU fallback."""
    import copy
    from truestar.compiler import compile_program
    from truestar.testing_ops import core_ops
    torch.manual_seed(0)
    module, args = dict(core_ops())[name]()
    m64 = copy.deepcopy(module).double().eval()
    a64 = tuple(a.double() for a in args)
    cp = compile_program(ir.import_module(m64, a64), "cpu", "float32")
    got = cp(list(args))[0]
    want = m64(*a64)
    assert cp.report.fallbacks == [], (name, cp.report.fallbacks)
    scale = max(want.abs().max().item(), 1.0)
    assert (got.double() - want).abs().max().item() < 2e-5 * scale, name


# ----------------------------------------------------------------------------- erfc, lgamma, digamma (coverage 3)
# The reference is mpmath (60 digits), not torch: torch's digamma is 2.5e8 units in the last place
# off next to its root and its trigamma 4e-10 relative off at 1.


def _special_sets(name):
    g = torch.Generator().manual_seed(11)

    def uni(lo, hi, n=150):
        return torch.rand(n, generator=g, dtype=F64) * (hi - lo) + lo

    def near(p, w=1e-6):
        return p + torch.randn(60, generator=g, dtype=F64) * w
    tiny = 10.0 ** uni(-300, -1, 60)
    if name == "erfc":
        return {"all": (torch.cat([uni(-30, 0.5), near(0.5, 1e-3), uni(0.5, 6), uni(6, 26.5), tiny, -tiny]), 6.0)}
    root = 1.4616321449683623
    pos = torch.cat([uni(0, 1), tiny, near(1.0), near(2.0), near(root), near(3.0), near(8.0), uni(1, 8), uni(8, 99),
                     10.0 ** uni(2, 300, 60)])
    return {"positive": (pos, 3.0), "negative": (-torch.cat([uni(0, 1), tiny, uni(1, 30)]), None)}


def _mp_special(name):
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    value = {"erfc": mp.erfc, "digamma": mp.digamma,
             "lgamma": lambda v: mp.log(abs(mp.gamma(v))) if abs(v) < 1000 else mp.re(mp.loggamma(v))}[name]
    slope = {"erfc": lambda v: -2 / mp.sqrt(mp.pi) * mp.exp(-v * v), "lgamma": mp.digamma,
             "digamma": lambda v: mp.polygamma(1, v)}[name]
    return mp, value, slope


@pytest.mark.parametrize("name", ["erfc", "lgamma", "digamma"])
def test_special_functions_against_exact_values(name):
    """Positive axis (and erfc everywhere): within a few units in the last place, also next to the
    zeros of lgamma (1, 2) and the root of digamma. Negative axis: the reflection's terms cancel
    next to the zeros there, so the bar is 1e-14 of 1 + the larger term. The gradient too."""
    mp, value, slope = _mp_special(name)
    for label, (x, bar) in _special_sets(name).items():
        prog, _ = _imp(getattr(torch, name), x)
        got = ir.run(prog, x)[0]
        dgot = ir.run(grad(prog, [prog.inputs[0].name], seed="ones"), x)[1]
        for v, g, d in zip(x.tolist(), got.tolist(), dgot.tolist()):
            w, dw = value(mp.mpf(v)), slope(mp.mpf(v))
            err = abs(mp.mpf(g) - w)
            if bar is not None:
                assert err <= bar * math.ulp(float(w)), (name, label, v, g, float(w))
            else:
                scale = 1 + abs(w) + abs(value(1 - mp.mpf(v)))
                assert err <= 1e-14 * scale, (name, label, v, g, float(w))
            if abs(dw) < 1e300:
                # the slope of lgamma is digamma, zero at 1.46: absolute there (3e-17 measured)
                floor = 1e-13 if bar is None else 1e-15 if name == "lgamma" else 0
                assert abs(mp.mpf(d) - dw) <= 1e-11 * (abs(dw) + 1e-300) + floor, (name, v, d)
            else:
                assert d == float(dw) or abs(d) > 1e299, (name, v, d)


@pytest.mark.parametrize("name", ["erfc", "lgamma", "digamma"])
def test_special_functions_at_the_special_points(name):
    """Zeros of both signs, subnormals, poles, overflow, infinities, NaN: torch's values; the
    derivative is infinite at 0 and NaN at a pole and at NaN, never a silent 0."""
    x = torch.tensor([0.0, -0.0, SUB, -SUB, 1.0, 2.0, -1.0, -2.0, -7.0, 26.6, 27.3, 40.0, -40.0, 2.5e305, 2.6e305, HUGE,
                      -(2.0 ** 52), -(2.0 ** 52) + 0.5, -1e300, INF, -INF, NAN], dtype=F64)
    prog, m = _imp(getattr(torch, name), x)
    got, want = ir.run(prog, x)[0], m(x)
    assert _worst_ulps(got, want) <= 6.0
    d = dict(zip([repr(v) for v in x.tolist()], ir.run(grad(prog, [prog.inputs[0].name], seed="ones"), x)[1].tolist()))
    assert math.isnan(d["nan"])
    if name == "erfc":
        assert d["inf"] == 0 and d["-inf"] == 0 and d["0.0"] == -2 / math.sqrt(math.pi)
    else:
        assert all(math.isnan(d[k]) for k in ("-1.0", "-2.0", "-7.0", "-40.0", "-1e+300", "-inf"))
        assert (d["0.0"], d["-0.0"], d["inf"]) == ((-INF, INF, INF) if name == "lgamma" else (INF, INF, 0.0))


@pytest.mark.parametrize("name", ["erfc", "lgamma", "digamma"])
def test_special_functions_forward_mode_batching_and_the_cpu_kernels(name):
    from truestar.compiler import compile_program
    from truestar.ir.forward import jvp
    x = torch.cat([torch.linspace(-4.77, 9.03, 23, dtype=F64), torch.tensor([1.0, 2.0, 1.4616321449683623, 30.0])])[None]
    prog, m = _imp(getattr(torch, name), x)
    rev = ir.run(grad(prog, [prog.inputs[0].name], seed="ones"), x)[1]
    fwd = ir.run(jvp(prog, [prog.inputs[0].name]), x, torch.ones_like(x))[-1]
    assert (fwd - rev).abs().max().item() <= 1e-12 * rev.abs().max().item()
    cp = compile_program(prog, "cpu", "float32")       # the first call is checked against the reference
    x32 = x.float()
    out, want = cp([x32])[0].double(), ir.run(prog, x32.double())[0]
    assert not cp.report.fallbacks, [f["ops"] for f in cp.report.fallbacks]
    assert ((out - want).abs() / (1e-30 + want.abs().clamp_min(1e-3 if name != "erfc" else 0.0))).max().item() < 2e-5


# ----------------------------------------------------------------------------- integer bit operations (coverage 3)

_INT_DTYPES = [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64]


def _wrap(v, dtype):
    info = torch.iinfo(dtype)
    v &= (1 << info.bits) - 1
    return v - (1 << info.bits) if dtype.is_signed and v >> (info.bits - 1) else v


def _int_values(dtype):
    info = torch.iinfo(dtype)
    vals = [0, 1, 2, 3, 5, 85, 100, info.max, info.max - 1, info.max // 3]
    if dtype.is_signed:
        vals += [-1, -2, -7, -100, info.min, info.min + 1]
    return vals


@pytest.mark.parametrize("dtype", _INT_DTYPES, ids=str)
def test_integer_bit_operations_against_python_integers(dtype):
    vals = _int_values(dtype)
    a = torch.tensor(vals, dtype=dtype)[:, None].expand(len(vals), len(vals)).contiguous()
    b = a.t().contiguous()
    for fn, py in ((lambda u, v: u & v, lambda p, q: p & q), (lambda u, v: u | v, lambda p, q: p | q),
                   (lambda u, v: u ^ v, lambda p, q: p ^ q), (torch.bitwise_and, lambda p, q: p & q),
                   (torch.bitwise_or, lambda p, q: p | q), (torch.bitwise_xor, lambda p, q: p ^ q)):
        prog, m = _imp(fn, a, b)
        got = ir.run(prog, a, b)[0]
        want = torch.tensor([[_wrap(py(p, q), dtype) for q in vals] for p in vals], dtype=dtype)
        assert got.dtype == dtype and torch.equal(got, want) and torch.equal(m(a, b), want)
    prog, _ = _imp(lambda u: (u & 12) | 3, a)
    assert torch.equal(ir.run(prog, a)[0], torch.tensor([[_wrap((p & 12) | 3, dtype) for _ in vals] for p in vals], dtype=dtype))


@pytest.mark.parametrize("dtype", _INT_DTYPES, ids=str)
def test_integer_shifts_are_defined_for_every_count(dtype):
    """Counts of the width and above and below 0 shift every bit out (the machine shift is
    undefined there); the right shift keeps the sign of signed dtypes."""
    bits = torch.iinfo(dtype).bits
    vals = _int_values(dtype)
    counts = [0, 1, 2, bits - 1, bits, bits + 1, 100] + ([-1, -bits] if dtype.is_signed else [])
    a = torch.tensor(vals, dtype=dtype)[:, None].expand(len(vals), len(counts)).contiguous()
    n = torch.tensor(counts, dtype=dtype)[None, :].expand(len(vals), len(counts)).contiguous()

    def left(p, k):
        return _wrap(p << k, dtype) if 0 <= k < bits else 0

    def right(p, k):
        return p >> k if 0 <= k < bits else (-1 if p < 0 else 0)
    for fn, py in ((lambda u, v: u << v, left), (lambda u, v: u >> v, right),
                   (torch.bitwise_left_shift, left), (torch.bitwise_right_shift, right)):
        prog, m = _imp(fn, a, n)
        got = ir.run(prog, a, n)[0]
        assert got.dtype == dtype
        assert torch.equal(got, torch.tensor([[py(p, k) for k in counts] for p in vals], dtype=dtype))
        assert torch.equal(got[:, :4], m(a, n)[:, :4])      # torch, at the counts every machine defines


def test_integer_bit_operations_mix_dtypes_compile_and_refuse_floats():
    from truestar.compiler import compile_program
    a = torch.tensor([[7, -3, 250], [0, 1 << 20, -(1 << 30)]], dtype=torch.int32)
    b = torch.tensor([[3, 5, 9], [1, 2, 4]], dtype=torch.uint8)
    mask = torch.tensor([[True, False, True], [True, True, False]])
    for fn, xs in ((lambda u, v: u & v, (a, b)), (lambda u, v: u | v, (a, mask)), (lambda u, v: (u ^ v) >> 1, (a, b))):
        prog, m = _imp(fn, *xs)
        got, want = ir.run(prog, *xs)[0], m(*xs)
        assert got.dtype == want.dtype and torch.equal(got, want)
        cp = compile_program(prog, "cpu", "float32")
        assert torch.equal(cp(list(xs))[0], want) and not cp.report.fallbacks
    x = torch.randn(2, 3, dtype=F64)
    prog, m = _imp(lambda v: v * (((v * 8).long() & 3) << 1), x)
    g = ir.run(grad(prog, [prog.inputs[0].name], seed="ones"), x)
    assert torch.equal(g[0], m(x)) and torch.equal(g[1], (((x * 8).long() & 3) << 1).double())
    from truestar.ir.shapes import ShapeError, infer_outputs
    from truestar.ir.core import TensorType
    for bad in (torch.float32, torch.bool):
        with pytest.raises(ShapeError, match="integer tensors"):
            infer_outputs("bitwise_and", [TensorType(bad, (2,)), TensorType(torch.int64, (2,))], {})


def test_grid_sample_with_reflection_padding():
    """torch's decomposition of it folds the coordinates with an integer ``&``."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 2, 5, 6, dtype=F64, generator=g)
    grid = torch.rand(1, 7, 4, 2, dtype=F64, generator=g) * 6 - 3
    for align in (False, True):
        prog, m = _imp(lambda v, align=align: torch.nn.functional.grid_sample(
            v, grid, padding_mode="reflection", align_corners=align), x)
        assert (ir.run(prog, x)[0] - m(x)).abs().max().item() < 1e-13
