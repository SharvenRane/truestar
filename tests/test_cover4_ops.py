"""Edge values of the coverage 4 lowerings (ir/importer_scans.py, ir/importer_linalg.py,
ir/export_twins.py, the keyed bernoulli and randperm, detach as ``frozen``). Values, gradients,
vmap and forward mode of the smooth cases are in tests/test_op_coverage.py (core_ops)."""

import math

import pytest
import torch
import torch.nn.functional as F

from truestar import ir
from truestar.ir.autodiff import grad
from truestar.ir.core import UnsupportedOpError
from truestar.ir.importer_random import keyed_torch_random
from truestar.ir.require import RuntimeRequirementError

F64 = torch.float64
NAN, INF = math.nan, math.inf


class _Call(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *xs):
        return self.fn(*xs)


def _run(fn, *xs, at=None, **kw):
    prog = ir.import_module(_Call(fn), tuple(xs), **kw)
    out = ir.run(prog, *(xs if at is None else at))
    return out[0] if len(out) == 1 else out


def _same(got, want):
    """Bit for bit, NaN where NaN, the sign of zero included."""
    assert got.shape == want.shape and got.dtype == want.dtype, (got, want)
    if got.dtype.is_floating_point:
        assert torch.equal(torch.isnan(got), torch.isnan(want)), (got, want)
        g, w = torch.nan_to_num(got, nan=0.0), torch.nan_to_num(want, nan=0.0)
        assert torch.equal(g, w) and torch.equal(torch.signbit(g), torch.signbit(w)), (got, want)
    else:
        assert torch.equal(got, want), (got, want)


def _input_grad(fn, x, cot=None):
    prog = ir.import_module(_Call(fn), (x,))
    out = ir.run(prog, x)[0]
    cot = torch.ones_like(out) if cot is None else cot
    return ir.run(grad(prog, wrt=[prog.inputs[0].name], of=[0], seed="input"), x, cot)[-1]


# ----------------------------------------------------------------------------- detach


def test_detach_carries_no_gradient_a_straight_through_estimator():
    """x + (q(x) - x).detach() has the value q(x) and the gradient 1 (torch). Before cover4 the
    importer read detach as the identity and gave the gradient of q."""
    x = torch.randn(4, 5, generator=torch.Generator().manual_seed(1), dtype=F64)

    def ste(t):
        return t + (torch.round(t * 3) / 3 * t - t).detach()

    _same(_run(ste, x), ste(x))
    assert torch.equal(_input_grad(ste, x), torch.ones_like(x))


def test_detach_of_an_integer_tensor_stays_an_integer():
    i = torch.tensor([1, 2, 3])
    _same(_run(lambda t: t.detach() * 2, i), i * 2)


# ----------------------------------------------------------------------------- scans


@pytest.mark.parametrize("fn", [torch.cummax, torch.cummin])
def test_running_extremes_follow_torch_on_ties_nan_and_signed_zeros(fn):
    rows = torch.tensor([[1., 3., 3., 2., NAN, 5., NAN, 1.],
                         [0., -0., 0., -0., 2., 2., -INF, INF],
                         [-0., 0., -0., 1., 1., NAN, NAN, NAN],
                         [INF, -INF, INF, 7., -7., 0., -0., 0.]], dtype=F64)
    for x in (rows, rows.T.contiguous()):
        d = 1 if x is rows else 0
        got = _run(lambda t: tuple(fn(t, d)), x)
        want = fn(x, d)
        _same(got[0], want.values)
        _same(got[1], want.indices)


def test_cummax_of_one_element_and_of_odd_lengths():
    for n in (1, 2, 3, 5, 7, 9, 17):
        x = torch.randn(2, n, generator=torch.Generator().manual_seed(n), dtype=F64).round()
        want = torch.cummax(x, 1)
        got = _run(lambda t: tuple(torch.cummax(t, 1)), x)
        _same(got[0], want.values)
        _same(got[1], want.indices)


def test_logcumsumexp_at_the_extremes():
    x = torch.tensor([[-1000., 0., INF, 1., -INF], [-INF, -INF, NAN, 1., 2.], [INF, INF, -INF, 3., 700.],
                      [710., 710., -710., 0., 1e-300]], dtype=F64)
    got, want = _run(lambda t: torch.logcumsumexp(t, 1), x), torch.logcumsumexp(x, 1)
    assert torch.equal(torch.isnan(got), torch.isnan(want))
    assert torch.equal(torch.isinf(got), torch.isinf(want)) and torch.equal(got[torch.isinf(got)], want[torch.isinf(want)])
    fin = torch.isfinite(want)
    assert ((got[fin] - want[fin]).abs() <= 4 * torch.finfo(F64).eps * want[fin].abs().clamp_min(1)).all()


def test_logcumsumexp_gradient_at_a_tie_splits_evenly():
    x = torch.tensor([0.5, 0.5], dtype=F64)
    xr = x.clone().requires_grad_(True)
    (w,) = torch.autograd.grad(torch.logcumsumexp(xr, 0)[-1], xr)
    g = _input_grad(lambda t: torch.logcumsumexp(t, 0), x, torch.tensor([0.0, 1.0], dtype=F64))
    assert torch.allclose(g, w, rtol=0, atol=1e-15) and torch.allclose(g, torch.full_like(g, 0.5))


# ----------------------------------------------------------------------------- histc


def _edges_and_neighbours(lo, hi, bins, dtype):
    e = torch.linspace(lo, hi, bins + 1, dtype=F64).to(dtype)
    up, down = (torch.nextafter(e, torch.tensor(v, dtype=dtype)) for v in (INF, -INF))
    return torch.cat([e, up, down, torch.tensor([NAN, INF, -INF], dtype=dtype)])


@pytest.mark.parametrize("bins,lo,hi", [(4, -2.0, 2.0), (7, -1.3, 2.9), (10, 0.1, 0.7), (3, -1e-3, 5.5)])
def test_histc_bins_on_both_sides_of_every_edge(bins, lo, hi):
    x = _edges_and_neighbours(lo, hi, bins, F64)
    x = torch.cat([x, torch.rand(500, generator=torch.Generator().manual_seed(bins), dtype=F64) * (hi - lo) * 1.4 + lo - 0.2 * (hi - lo)])
    _same(_run(lambda t: torch.histc(t, bins, lo, hi), x), torch.histc(x, bins, lo, hi))


def test_histc_takes_the_data_range_when_min_equals_max():
    for x in (torch.tensor([1., 2., 3., 2.5], dtype=F64), torch.tensor([2., 2.], dtype=F64),
              torch.tensor([-1., 5., 0.25, 5.], dtype=F64)):
        for lo, hi in ((0, 0), (1, 1)):
            _same(_run(lambda t: torch.histc(t, 3, lo, hi), x), torch.histc(x, 3, lo, hi))


def test_histc_stops_on_a_range_that_is_not_finite_and_refuses_min_above_max():
    prog = ir.import_module(_Call(lambda t: torch.histc(t, 3)), (torch.tensor([1., 2.], dtype=F64),))
    with pytest.raises(RuntimeRequirementError, match="not finite"):
        ir.run(prog, torch.tensor([1., INF], dtype=F64))
    with pytest.raises(RuntimeRequirementError):
        ir.run(prog, torch.tensor([1., NAN], dtype=F64))
    with pytest.raises(Exception, match="above max|max must be larger than min"):     # torch.export's own check first
        ir.import_module(_Call(lambda t: torch.histc(t, 3, 2.0, 1.0)), (torch.tensor([1., 2.], dtype=F64),))


# ----------------------------------------------------------------------------- pooling indices, unpool, rrelu


@pytest.mark.parametrize("kw", [dict(kernel_size=2), dict(kernel_size=3, stride=2, padding=1),
                                dict(kernel_size=3, stride=1, dilation=2, padding=1),
                                dict(kernel_size=(2, 3), stride=(2, 1), ceil_mode=True)])
def test_max_pool_indices_first_largest_last_nan_and_first_inside_of_minus_inf(kw):
    x = torch.randn(2, 3, 7, 9, generator=torch.Generator().manual_seed(2), dtype=F64).round()
    x[0, 0, 1, 1] = x[0, 0, 1, 2] = NAN
    x[1, 1] = -INF
    x[0, 2, 2:4, 2:4] = 1.0
    fn = lambda t: F.max_pool2d(t, return_indices=True, **kw)[1]  # noqa: E731
    _same(_run(fn, x), fn(x))


def test_max_unpool_checks_the_indices_at_run_time():
    x = torch.randn(1, 1, 2, 2, dtype=F64)
    idx = torch.tensor([[[[0, 1], [4, 5]]]])
    _same(_run(lambda t, i: F.max_unpool2d(t, i, 2), x, idx), F.max_unpool2d(x, idx, 2))
    prog = ir.import_module(_Call(lambda t, i: F.max_unpool2d(t, i, 2)), (x, idx))
    with pytest.raises(Exception):
        ir.run(prog, x, torch.tensor([[[[0, 1], [4, 99]]]]))


def test_rrelu_in_training_mode_is_refused():
    class R(torch.nn.Module):
        def forward(self, t):
            return F.rrelu(t, training=True)
    with pytest.raises(UnsupportedOpError, match="training mode"):
        ir.import_module(R(), (torch.randn(3, dtype=F64),))


# ----------------------------------------------------------------------------- keyed bernoulli and randperm


@pytest.mark.parametrize("fn", [lambda t: torch.bernoulli(torch.sigmoid(t)), lambda t: torch.bernoulli(t, 0.3),
                                lambda t: t[..., torch.randperm(t.shape[-1])], lambda t: torch.randperm(7).to(t.dtype) * t[0]])
def test_bernoulli_and_randperm_are_keyed_draws(fn):
    x = torch.randn(3, 7, generator=torch.Generator().manual_seed(4), dtype=F64)
    m = _Call(fn).eval()
    with keyed_torch_random(m, 5):
        want = m(x)
    got = ir.run(ir.import_module(m, (x,), seed=5), x)[0]
    _same(got, want)
    other = ir.run(ir.import_module(m, (x,), seed=6), x)[0]
    assert not torch.equal(other, got)


def test_bernoulli_frequency_and_randperm_is_a_permutation():
    p = torch.full((4000,), 0.25, dtype=F64)
    got = ir.run(ir.import_module(_Call(torch.bernoulli), (p,), seed=1), p)[0]
    assert set(got.unique().tolist()) <= {0.0, 1.0} and abs(got.mean().item() - 0.25) < 0.03
    perm = ir.run(ir.import_module(_Call(lambda t: torch.randperm(50) + t.long()), (torch.tensor(0),), seed=2),
                  torch.tensor(0))[0]
    assert sorted(perm.tolist()) == list(range(50))


# ----------------------------------------------------------------------------- export twins


def test_one_hot_out_of_range_stops_the_program():
    idx = torch.tensor([0, 2, 4])
    fn = lambda i: F.one_hot(i, 5)  # noqa: E731
    _same(_run(fn, idx), fn(idx))
    prog = ir.import_module(_Call(fn), (idx,))
    for bad in (torch.tensor([0, 5, 1]), torch.tensor([-1, 0, 1])):
        with pytest.raises(RuntimeRequirementError, match="one_hot"):
            ir.run(prog, bad)


def test_gaussian_nll_negative_var_stops_and_the_clamp_passes_the_gradient():
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(6), dtype=F64)
    var = torch.tensor([[1e-9, 0.5, 2.0, 1e-7]], dtype=F64).expand(3, 4).contiguous()
    fn = lambda v: F.gaussian_nll_loss(x, x.flip(0), v, eps=1e-6, reduction="sum")  # noqa: E731
    vr = var.clone().requires_grad_(True)
    (w,) = torch.autograd.grad(fn(vr), vr)
    assert abs(_run(fn, var) - fn(var)).item() <= 1e-12 * abs(fn(var).item())
    g = _input_grad(fn, var)
    assert ((g - w).abs() <= 1e-10 * w.abs().max()).all()
    prog = ir.import_module(_Call(fn), (var,))
    with pytest.raises(RuntimeRequirementError, match="negative"):
        ir.run(prog, -var)
    for shape in ((3,), (3, 1)):   # var without the last dim, and with a last dim of 1
        v = torch.rand(shape, generator=torch.Generator().manual_seed(7), dtype=F64) + 0.1
        f2 = lambda t: F.gaussian_nll_loss(x, x.flip(0), t, reduction="none")  # noqa: E731
        assert ((_run(f2, v) - f2(v)).abs() <= 1e-13).all()


_CTC = [
    ("padded", [[1, 2, 2, 0], [3, 1, 0, 0], [4, 4, 4, 4], [1, 0, 0, 0]], [9, 7, 9, 3], [3, 2, 4, 1], dict(reduction="none")),
    ("blank2", [[1, 3, 3], [4, 1, 0], [0, 0, 0], [1, 1, 1]], [9, 8, 5, 9], [3, 2, 0, 3], dict(blank=2, reduction="sum")),
    ("impossible", [[1, 1, 1, 1], [2, 2, 2, 2], [1, 2, 1, 2], [3, 3, 3, 3]], [5, 9, 3, 7], [4, 4, 4, 4], dict(reduction="none")),
    ("zero_inf", [[1, 1, 1, 1], [2, 2, 2, 2], [1, 2, 1, 2], [3, 3, 3, 3]], [5, 9, 3, 7], [4, 4, 4, 4],
     dict(reduction="mean", zero_infinity=True)),
    ("concatenated", [1, 2, 2, 3, 1, 4, 4, 4, 4, 1], [9, 7, 9, 3], [3, 2, 4, 1], dict(reduction="none")),
    ("empty_input", [[1, 2], [3, 1], [4, 4], [1, 0]], [0, 7, 9, 0], [2, 2, 2, 0], dict(reduction="none")),
]


@pytest.mark.parametrize("case", _CTC, ids=[c[0] for c in _CTC])
def test_ctc_loss_twin_matches_torch_values_and_gradients(case):
    _, tg, il, tl, kw = case
    tg, il, tl = torch.tensor(tg), torch.tensor(il), torch.tensor(tl)
    x = torch.randn(9, 4, 5, generator=torch.Generator().manual_seed(8), dtype=F64)
    fn = lambda t: F.ctc_loss(t.log_softmax(-1), tg, il, tl, **kw)  # noqa: E731
    xr = x.clone().requires_grad_(True)
    want = fn(xr)
    got = _run(fn, x)
    assert torch.equal(torch.isinf(got), torch.isinf(want.detach()))
    fin = torch.isfinite(want.detach())
    assert ((got[fin] - want.detach()[fin]).abs() <= 1e-12 * want.detach().abs().max()).all()
    if bool(fin.all()):
        (w,) = torch.autograd.grad(want, xr, torch.ones_like(want))
        g = _input_grad(fn, x, torch.ones_like(got))
        assert ((g - w).abs() <= 1e-10 * w.abs().max()).all()


def test_ctc_length_above_the_steps_stops_the_program():
    tg = torch.tensor([[1, 2], [3, 1]])
    fn = lambda t, il: F.ctc_loss(t.log_softmax(-1), tg, il, torch.tensor([2, 2]))  # noqa: E731
    x = torch.randn(5, 2, 4, dtype=F64)
    prog = ir.import_module(_Call(fn), (x, torch.tensor([5, 4])))
    with pytest.raises(RuntimeRequirementError, match="ctc_loss"):
        ir.run(prog, x, torch.tensor([6, 4]))


# ----------------------------------------------------------------------------- linear algebra


def _sym(n, seed):
    a = torch.randn(n, n, generator=torch.Generator().manual_seed(seed), dtype=F64)
    return a + a.mT


@pytest.mark.parametrize("name,fn,x", [
    ("inv_perm", torch.linalg.inv, torch.tensor([[0., 1, 0], [0, 0, 1], [1, 0, 0]], dtype=F64)),
    ("inv_6", torch.linalg.inv, torch.randn(2, 6, 6, generator=torch.Generator().manual_seed(1), dtype=F64)),
    ("det_singular", torch.linalg.det, torch.tensor([[1., 2], [2, 4]], dtype=F64)),
    ("det_ones", torch.linalg.det, torch.ones(3, 3, dtype=F64)),
    ("det_7", torch.linalg.det, torch.randn(3, 7, 7, generator=torch.Generator().manual_seed(2), dtype=F64)),
    ("qr_tall_Q", lambda a: torch.linalg.qr(a).Q, torch.randn(6, 4, generator=torch.Generator().manual_seed(3), dtype=F64)),
    ("qr_wide_R", lambda a: torch.linalg.qr(a).R, torch.randn(3, 5, generator=torch.Generator().manual_seed(4), dtype=F64)),
    ("qr_complete", lambda a: torch.linalg.qr(a, mode="complete").Q, torch.randn(5, 3, generator=torch.Generator().manual_seed(5), dtype=F64)),
    ("qr_triangular", lambda a: torch.linalg.qr(a).R, torch.tensor([[-2., 1], [0, 3]], dtype=F64)),
    ("eigvalsh_32", torch.linalg.eigvalsh, _sym(32, 6)),
    ("eigvalsh_repeated", torch.linalg.eigvalsh, torch.diag(torch.tensor([1., 1, 2, 2, 2], dtype=F64))),
    ("eigvalsh_upper", lambda a: torch.linalg.eigvalsh(a, UPLO="U"), torch.randn(5, 5, generator=torch.Generator().manual_seed(7), dtype=F64)),
    ("svdvals_wide", torch.linalg.svdvals, torch.randn(3, 6, generator=torch.Generator().manual_seed(8), dtype=F64)),
    ("svdvals_rank1", torch.linalg.svdvals, torch.ones(4, 4, dtype=F64)),
    ("expm_large", torch.linalg.matrix_exp, torch.randn(5, 5, generator=torch.Generator().manual_seed(9), dtype=F64) * 3),
    ("expm_nilpotent", torch.linalg.matrix_exp, torch.triu(torch.randn(4, 4, generator=torch.Generator().manual_seed(10), dtype=F64), 1) * 10),
    ("expm_zero", torch.linalg.matrix_exp, torch.zeros(3, 3, dtype=F64)),
    ("solve_vector", lambda a: torch.linalg.solve(a, a[..., 0]), torch.randn(4, 4, generator=torch.Generator().manual_seed(11), dtype=F64)),
    ("solve_right", lambda a: torch.linalg.solve(a, a.mT @ a, left=False), torch.randn(4, 4, generator=torch.Generator().manual_seed(12), dtype=F64)),
    ("cholesky_upper", lambda a: torch.linalg.cholesky(a @ a.mT + torch.eye(4, dtype=F64), upper=True),
     torch.randn(4, 4, generator=torch.Generator().manual_seed(13), dtype=F64)),
])
def test_linalg_matches_torch_float64(name, fn, x):
    got, want = _run(fn, x), fn(x)
    assert got.shape == want.shape
    assert ((got - want).abs().max() <= 1e-13 * want.abs().max().clamp_min(1.0)).item(), (name, (got - want).abs().max())


def test_singular_and_not_positive_definite_stop_the_program():
    eye = torch.eye(2, dtype=F64)
    for fn, bad in ((torch.linalg.inv, torch.tensor([[1., 2], [2, 4]], dtype=F64)),
                    (lambda a: torch.linalg.solve(a, a), torch.zeros(2, 2, dtype=F64)),
                    (torch.linalg.cholesky, torch.tensor([[1., 2], [2, 1]], dtype=F64)),
                    (torch.linalg.cholesky, torch.tensor([[NAN, 0], [0, 1]], dtype=F64))):
        prog = ir.import_module(_Call(fn), (eye,))
        with pytest.raises(RuntimeRequirementError):
            ir.run(prog, bad)


def test_eigenvectors_and_large_matrices_are_refused_with_the_reason():
    with pytest.raises(UnsupportedOpError, match="eigenvectors"):
        ir.import_module(_Call(lambda a: torch.linalg.eigh(a).eigenvectors), (_sym(3, 1),))
    with pytest.raises(UnsupportedOpError, match="capped"):
        ir.import_module(_Call(torch.linalg.inv), (torch.eye(65, dtype=F64),))


_COMPILED = {
    "cummax": lambda t: torch.cummax(t, -1).values,
    "logcumsumexp": lambda t: torch.logcumsumexp(t, 1),
    "inv": lambda t: torch.linalg.inv(t + 3 * torch.eye(3, dtype=t.dtype)),
    "cholesky": lambda t: torch.linalg.cholesky(t @ t.mT + torch.eye(3, dtype=t.dtype)),
    "matrix_exp": lambda t: torch.linalg.matrix_exp(t * 0.5),
    "eigvalsh": lambda t: torch.linalg.eigvalsh(t + t.mT),
    "qr": lambda t: torch.linalg.qr(t).R,
}


@pytest.mark.parametrize("name", sorted(_COMPILED))
def test_compiled_cpu_float32_runs_the_new_ops_without_a_fallback(name):
    from truestar.compiler import compile_program

    fn = _COMPILED[name]
    x = torch.randn(2, 3, 3, generator=torch.Generator().manual_seed(14), dtype=F64)
    prog = ir.import_module(_Call(fn), (x,))
    cp = compile_program(prog, "cpu", "float32")
    got = cp([x.float()])[0]
    want = fn(x)
    assert ((got.double() - want).abs().max() <= 1e-4 * want.abs().max()).item(), name
    assert cp.report.fallbacks == [], cp.report.fallbacks
