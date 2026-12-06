"""Property based fuzzing (hypothesis) of the float64 interpreter, ir.run, against torch on the CPU.

Each property draws shapes, dims and values (special values included: signed zeros, subnormals,
infinities, NaN) and checks a rule that holds for every draw:

* elementwise ops that IEEE 754 rounds once (add, sub, mul, div, sqrt, min, max, abs, neg, floor, ceil,
  trunc, where) give the bits torch gives, after broadcasting;
* layout ops (permute, transpose, flip, roll, narrow, reshape, expand, cat, stack, unsqueeze) move
  values without changing a bit;
* amax and amin are exact, and propagate NaN as torch does;
* a float64 sum stays inside the classic recursive summation bound against math.fsum,
  (n - 1) u sum|x| + n * tiny, a bound derived from n, not tuned (rule 19 plant below);
* a compiled CPU program gives the same bits on two calls and passes its own float64 first call check.

hypothesis (MPL 2.0) is pinned in the test extra (pyproject.toml, hypothesis==6.170.27); the file skips without it. Runs are
derandomized (the same draws every run, so a red CI run reproduces); TRUESTAR_FUZZ_EXAMPLES=<n> asks for
more draws, TRUESTAR_FUZZ_RANDOM=1 for fresh random draws (a nightly fuzz job).
"""
import math
import os
import warnings

import pytest
import torch

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from truestar import ir  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

F64 = torch.float64
N = int(os.environ.get("TRUESTAR_FUZZ_EXAMPLES", "20"))
FUZZ = settings(max_examples=N, deadline=None, database=None, print_blob=True,
                derandomize=os.environ.get("TRUESTAR_FUZZ_RANDOM", "0") != "1",
                suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
SPECIALS = (0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, 1e308, -1e308, math.inf, -math.inf, math.nan, 1.0, -1.0)

shapes = st.lists(st.integers(1, 5), min_size=1, max_size=4).map(tuple)


def _imp(fn, *xs):
    class M(torch.nn.Module):
        def forward(self, *a):
            return fn(*a)
    return ir.import_module(M(), xs)


def _tensor(draw, shape, specials=True, small_ints=False):
    """A float64 tensor of ``shape``: normal values with a drawn scale, some special values planted."""
    seed = draw(st.integers(0, 2**31 - 1))
    g = torch.Generator().manual_seed(seed)
    if small_ints:                                                  # ties for min/max and exact sums
        return torch.randint(-3, 4, shape, generator=g).to(F64)
    scale = draw(st.sampled_from((1e-300, 1e-8, 1.0, 1e8, 1e300)))
    x = torch.randn(shape, generator=g, dtype=F64) * scale
    if specials and x.numel():
        density = draw(st.sampled_from((0.0, 0.1, 0.3, 0.6)))
        where = torch.rand(shape, generator=g, dtype=F64) < density
        table = torch.tensor(SPECIALS, dtype=F64)
        pick = table[torch.randint(0, len(SPECIALS), shape, generator=g)]
        x = torch.where(where, pick, x)
    return x


def _same_bits(got, want):
    """Same shape, dtype and bits; any NaN equals any NaN (payloads are not part of the contract)."""
    assert got.shape == want.shape, (got.shape, want.shape)
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    gn, wn = torch.isnan(got), torch.isnan(want)
    assert torch.equal(gn, wn), "NaN in different places"
    bits = {8: torch.int64, 4: torch.int32, 2: torch.int16}[got.element_size()]
    g = got.masked_fill(gn, 0.0).contiguous().reshape(-1).view(bits)
    w = want.masked_fill(wn, 0.0).contiguous().reshape(-1).view(bits)
    bad = (g != w).nonzero().reshape(-1)
    if bad.numel():
        i = int(bad[0])
        raise AssertionError(f"{bad.numel()} of {g.numel()} elements differ, first at flat index {i}: "
                             f"{got.reshape(-1)[i].item()!r} vs {want.reshape(-1)[i].item()!r}")


@st.composite
def broadcast_pair(draw):
    a = draw(shapes)
    b = list(a[draw(st.integers(0, len(a) - 1)):])                  # drop leading dims
    b = tuple(1 if draw(st.booleans()) else d for d in b)           # and set some to 1
    if draw(st.booleans()):
        a, b = b, a
    return a, b


_BINARY = {
    "add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div,
    "maximum": torch.maximum, "minimum": torch.minimum, "fmax": torch.fmax, "fmin": torch.fmin,
}
_UNARY = {"neg": torch.neg, "abs": torch.abs, "sqrt": torch.sqrt, "floor": torch.floor, "ceil": torch.ceil,
          "trunc": torch.trunc, "relu": torch.relu, "square": torch.square}


@pytest.mark.parametrize("op", sorted(_BINARY))
@FUZZ
@given(data=st.data())
def test_correctly_rounded_binary_ops_give_torch_bits(data, op):
    sa, sb = data.draw(broadcast_pair())
    a, b = _tensor(data.draw, sa), _tensor(data.draw, sb)
    fn = _BINARY[op]
    want = fn(a, b)
    if op in _MINMAX:                   # torch keeps an operand on a +0 / -0 tie; the rule is IEEE
        ties = (a == 0) & (b == 0) & (torch.signbit(a) != torch.signbit(b))
        want = _ieee_zero(want, ties, op in ("maximum", "fmax"))
    _same_bits(ir.run(_imp(fn, a, b), a, b)[0], want)


_MINMAX = ("maximum", "minimum", "fmax", "fmin")


def _ieee_zero(want, ties, largest):
    """want with every zero at a +0 / -0 tie set to the IEEE 754-2019 result (-0 < +0): +0 for a
    maximum, -0 for a minimum (owner decision 12-01, docs/IR.md)."""
    z = torch.zeros_like(want)
    return torch.where(ties & (want == 0), z if largest else z.neg(), want)


@pytest.mark.parametrize("op", _MINMAX)
def test_signed_zero_ties_follow_ieee_754_2019(op):
    """Found by the fuzz test (12-01): on a +0 / -0 tie ir.run gave the second operand, torch (CPU,
    2.11) the first. The rule now is IEEE 754-2019's, in either operand order: max +0, min -0."""
    a = torch.tensor([0.0, -0.0], dtype=F64)
    b = torch.tensor([-0.0, 0.0], dtype=F64)
    fn = getattr(torch, op)
    z = 0.0 if op in ("maximum", "fmax") else -0.0
    _same_bits(ir.run(_imp(fn, a, b), a, b)[0], torch.tensor([z, z], dtype=F64))


@pytest.mark.parametrize("op", sorted(_UNARY))
@FUZZ
@given(data=st.data())
def test_correctly_rounded_unary_ops_give_torch_bits(data, op):
    x = _tensor(data.draw, data.draw(shapes))
    fn = _UNARY[op]
    want = fn(x)
    if op == "relu":                  # relu is max(x, +0): relu(-0) = +0 (IEEE 754-2019), torch keeps -0
        want = _ieee_zero(want, x == 0, True)
    _same_bits(ir.run(_imp(fn, x), x)[0], want)


@FUZZ
@given(data=st.data())
def test_where_selects_bits(data):
    sa, sb = data.draw(broadcast_pair())
    a, b = _tensor(data.draw, sa), _tensor(data.draw, sb)
    fn = lambda p, q: torch.where(p > q, p, q * 0.5)  # noqa: E731
    _same_bits(ir.run(_imp(fn, a, b), a, b)[0], fn(a, b))


@st.composite
def layout_case(draw):
    shape = draw(shapes)
    r = len(shape)
    d = draw(st.integers(-r, r - 1))
    kind = draw(st.sampled_from(("permute", "transpose", "flip", "roll", "narrow", "reshape", "expand", "cat",
                                 "stack", "unsqueeze", "movedim")))
    if kind == "permute":
        perm = tuple(draw(st.permutations(range(r))))
        return shape, kind, (lambda v: v.permute(perm))
    if kind == "transpose":
        e = draw(st.integers(-r, r - 1))
        return shape, kind, (lambda v: v.transpose(d, e))
    if kind == "flip":
        dims = tuple(sorted(set(draw(st.lists(st.integers(0, r - 1), min_size=1, max_size=r)))))
        return shape, kind, (lambda v: v.flip(dims))
    if kind == "roll":
        s = draw(st.integers(-7, 7))
        return shape, kind, (lambda v: v.roll(s, d))
    if kind == "narrow":
        n = shape[d]
        start = draw(st.integers(0, n - 1))
        length = draw(st.integers(1, n - start))
        return shape, kind, (lambda v: v.narrow(d, start, length))
    if kind == "reshape":
        return shape, kind, (lambda v: v.reshape(-1, shape[-1]).mT.reshape(shape[-1], -1))
    if kind == "expand":
        k = draw(st.integers(1, 3))
        return shape, kind, (lambda v: v.unsqueeze(0).expand(k, *shape) * 1.0)
    if kind == "cat":
        return shape, kind, (lambda v: torch.cat([v, v.flip(d)], d))
    if kind == "stack":
        return shape, kind, (lambda v: torch.stack([v, -v], d))
    if kind == "unsqueeze":
        u = draw(st.integers(-r - 1, r))
        return shape, kind, (lambda v: v.unsqueeze(u) + 0.0)
    m = draw(st.integers(-r, r - 1))
    return shape, kind, (lambda v: v.movedim(d, m))


@FUZZ
@given(data=st.data())
def test_layout_ops_move_bits_unchanged(data):
    shape, kind, fn = data.draw(layout_case())
    x = _tensor(data.draw, shape)
    got = ir.run(_imp(fn, x), x)[0]
    _same_bits(got.contiguous(), fn(x).contiguous())


@pytest.mark.parametrize("op", ("amax", "amin"))
@FUZZ
@given(data=st.data(), keepdim=st.booleans())
def test_amax_and_amin_are_exact_and_propagate_nan(data, keepdim, op):
    shape = data.draw(shapes)
    x = _tensor(data.draw, shape, small_ints=data.draw(st.booleans()))
    d = data.draw(st.integers(-len(shape), len(shape) - 1))
    fn = lambda v: getattr(v, op)(d, keepdim=keepdim)  # noqa: E731
    pos, neg = (x == 0) & ~torch.signbit(x), (x == 0) & torch.signbit(x)
    ties = pos.any(d, keepdim=keepdim) & neg.any(d, keepdim=keepdim)     # torch's vectorized pick is either
    _same_bits(ir.run(_imp(fn, x), x)[0], _ieee_zero(fn(x), ties, op == "amax"))


def test_signed_zero_ties_in_reductions_follow_ieee_754_2019():
    """The draw the random run found: a (4, 4, 5) amax over dim 0 where one slice is [0.0, -0.0, -2.1e-300, -1.0];
    torch's vectorized CPU reduction gives -0.0 there, ir.run gave 0.0 by its order. The rule (owner, 12-01) is
    IEEE 754-2019's: +0 for amax over a slice with both zeros, whatever the order."""
    g = torch.Generator().manual_seed(857)
    shape = (4, 4, 5)
    x = torch.randn(shape, generator=g, dtype=F64) * 1e-300
    where = torch.rand(shape, generator=g, dtype=F64) < 0.3
    x = torch.where(where, torch.tensor(SPECIALS, dtype=F64)[torch.randint(0, len(SPECIALS), shape, generator=g)], x)
    fn = lambda v: v.amax(0)  # noqa: E731
    ties = ((x == 0) & ~torch.signbit(x)).any(0) & ((x == 0) & torch.signbit(x)).any(0)
    assert bool(ties.any())                             # the draw still holds the tie it was kept for
    _same_bits(ir.run(_imp(fn, x), x)[0], _ieee_zero(fn(x), ties, True))


def _sum_bound(x, dim):
    """Recursive summation in any order: |s - exact| <= (n - 1) u sum|x| (Higham 4.3), plus n * tiny for
    the underflow of the partial sums. u = 2^-53."""
    n = x.shape[dim]
    return (n - 1) * 2.0**-53 * x.abs().sum(dim) + n * 5e-324


def _fsum(x, dim):
    xm = x.movedim(dim, -1)
    flat = xm.reshape(-1, xm.shape[-1]).tolist()
    return torch.tensor([math.fsum(r) for r in flat], dtype=F64).reshape(xm.shape[:-1])


def _check_sum(got, x, dim):
    err = (got - _fsum(x, dim)).abs()
    bound = _sum_bound(x, dim)
    bad = err > bound
    assert not bad.any(), f"sum off by {err[bad].max().item()!r}, bound {bound[bad].min().item()!r}"


@FUZZ
@given(data=st.data())
def test_sum_is_inside_the_recursive_summation_bound(data):
    shape = data.draw(shapes)
    x = _tensor(data.draw, shape, specials=False)
    d = data.draw(st.integers(-len(shape), len(shape) - 1))
    fn = lambda v: v.sum(d)  # noqa: E731
    got = ir.run(_imp(fn, x), x)[0]
    assert got.shape == fn(x).shape
    _check_sum(got, x, d)


def test_sum_bound_catches_a_planted_error():
    """Rule 19: the bound must refuse an error of a real bug's size, 10x the measured rounding."""
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4, 64, generator=g, dtype=F64)
    ok = x.sum(1)
    _check_sum(ok, x, 1)
    rounding = (ok - _fsum(x, 1)).abs().max().item()
    plant = ok.clone()
    plant[2] += 10 * max(rounding, 2.0**-53 * x.abs().sum(1)[2].item())
    plant[2] += _sum_bound(x, 1)[2]                                  # just past the bound as well
    with pytest.raises(AssertionError, match="sum off by"):
        _check_sum(plant, x, 1)


COMPILED = settings(FUZZ, max_examples=max(2, N // 8))   # each draw JIT compiles CPU kernels (~23 s on OVH)


@pytest.mark.slow
@COMPILED
@given(data=st.data())
def test_compiled_cpu_program_is_run_to_run_identical_and_checked(data):
    """A small elementwise + reduction program through compile_program on the CPU: the first call runs
    the float64 check (an error there fails the test), and a second call gives the same bits."""
    pytest.importorskip("numba")
    from truestar.compiler.executor import compile_program
    rows = data.draw(st.integers(1, 9))
    cols = data.draw(st.integers(1, 40))
    x = _tensor(data.draw, (rows, cols), specials=False).clamp(-1e3, 1e3).to(torch.float32)
    w = _tensor(data.draw, (cols,), specials=False).clamp(-1e3, 1e3).to(torch.float32)
    fn = lambda a, b: (torch.tanh(a * b) + a.abs()).sum(-1)  # noqa: E731
    cp = compile_program(_imp(fn, x, w), "cpu", "float32")
    one = cp([x, w])[0]
    assert cp.verify_seconds > 0, "the first call ran no float64 check"          # a review finding
    two = cp([x, w])[0]
    _same_bits(one, two)
