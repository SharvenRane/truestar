"""Signed zero in min and max (owner decision 2026-12-01, docs/IR.md): IEEE 754-2019 minimum and
maximum order -0 below +0, so max(+0, -0) = +0 and min(+0, -0) = -0 in either operand order, and amax /
amin over a slice holding both zeros give +0 / -0 whatever the order of the elements and of the lanes
that reduce them. fmax and fmin keep their NaN rule with the same zero order. Checked in ir.run, the
kernel layer (numba on the CPU, Triton on CUDA) and the compiled executor."""
import pytest
import torch

from truestar import ir
from truestar import kernel as K
from truestar.compiler import compile_program

F32, F64 = torch.float32, torch.float64
CUDA = torch.cuda.is_available()
_CUDA_OPEN = pytest.mark.xfail(strict=True, reason="open: Triton kernel outputs on the "
                                "RTX 5060 return +0 where the rule gives -0, also for a plain negation of +0")
DEVICES = ["cpu"] + ([pytest.param("cuda", marks=_CUDA_OPEN)] if CUDA else [])
PLAIN_DEVICES = ["cpu"] + (["cuda"] if CUDA else [])   # relu in a compiled program keeps +0 on CUDA too

P, N = 0.0, -0.0
# every operand pair with a zero tie, both orders, plus same sign pairs and a NaN
A = [P, N, N, P, P, N, float("nan"), N]
B = [N, P, N, P, float("nan"), 1.0, N, -1.0]


def _ieee(op, a, b):
    """The IEEE 754-2019 result, element by element, from plain Python floats."""
    out = []
    for x, y in zip(a, b):
        nan = x != x or y != y
        if op in ("fmax", "fmin") and nan:
            out.append(y if x != x else x)
            continue
        if nan:
            out.append(float("nan"))
        elif x == 0 and y == 0:
            neg = (str(x)[0] == "-", str(y)[0] == "-")
            out.append((N if all(neg) else P) if op in ("maximum", "fmax") else (N if any(neg) else P))
        else:
            out.append(max(x, y) if op in ("maximum", "fmax") else min(x, y))
    return torch.tensor(out, dtype=F64)


def _same_bits(got, want):
    got, want = got.detach().cpu().to(F64), want.to(F64)
    assert got.shape == want.shape
    gn, wn = torch.isnan(got), torch.isnan(want)
    assert torch.equal(gn, wn), (got, want)
    g, w = got.masked_fill(gn, 0.0), want.masked_fill(wn, 0.0)
    assert torch.equal(g, w) and torch.equal(torch.signbit(g), torch.signbit(w)), (got.tolist(), want.tolist())


def _rows(n, largest):
    """Rows of length n: zeros of both signs at varied places among values that lose to every zero
    (-1 for max, +1 for min), one row with only -0, one with only +0, and both zeros alone."""
    other = -1.0 if largest else 1.0
    rows, want = [], []
    for pp, nn in [(0, 1), (1, 0), (3, n - 1), (n - 1, 0), (n // 2, n // 2 + 1), (5, 7)]:
        if pp % n == nn % n:
            continue                    # a short row: both zeros would land on one place
        r = [other] * n
        r[pp % n] = P
        r[nn % n] = N
        rows.append(r)
        want.append(P if largest else N)
    rows += [[N] * n, [P] * n]
    want += [N, P]
    return torch.tensor(rows, dtype=F64), torch.tensor(want, dtype=F64)


# ----------------------------------------------------------------------------- ir.run


def _imp(fn, *xs):
    class M(torch.nn.Module):
        def forward(self, *a):
            return fn(*a)
    return ir.import_module(M(), xs, name="signedzero")


@pytest.mark.parametrize("op", ["maximum", "minimum", "fmax", "fmin"])
def test_binary_ties_in_ir_run(op):
    a, b = torch.tensor(A, dtype=F64), torch.tensor(B, dtype=F64)
    fn = getattr(torch, op)
    _same_bits(ir.run(_imp(fn, a, b), a, b)[0], _ieee(op, A, B))
    _same_bits(ir.run(_imp(fn, b, a), b, a)[0], _ieee(op, B, A))


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("n", [2, 9, 300])
def test_reduction_ties_in_ir_run(largest, n):
    x, want = _rows(n, largest)
    fn = (lambda v: v.amax(-1)) if largest else (lambda v: v.amin(-1))
    _same_bits(ir.run(_imp(fn, x), x)[0], want)


def test_relu_of_negative_zero_is_positive_zero_in_ir_run():
    x = torch.tensor([N, P, -1.0, 2.0], dtype=F64)
    _same_bits(ir.run(_imp(torch.relu, x), x)[0], torch.tensor([P, P, P, 2.0], dtype=F64))


# ----------------------------------------------------------------------------- kernel layer


def _be(device):
    return "cpu" if device == "cpu" else "cuda"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", ["maximum", "minimum"])
def test_binary_ties_in_kernels(device, op):
    M = K.sym("M")
    x, y = K.buffer("x", (M,)), K.buffer("y", (M,))
    i = K.axis("i", M)
    f = K.maximum if op == "maximum" else K.minimum
    fn = K.compile(K.kernel(f"sz_{op}", [K.output("o", (i,), f(x[i], y[i]))]), _be(device))
    a, b = torch.tensor(A, dtype=F32, device=device), torch.tensor(B, dtype=F32, device=device)
    _same_bits(fn(x=a, y=b), _ieee(op, A, B))
    _same_bits(fn(x=b, y=a), _ieee(op, B, A))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("n", [2, 9, 300, 5000])
def test_reduction_ties_in_kernels(device, largest, n):
    M, R = K.sym("M"), K.sym("R")
    x = K.buffer("x", (M, R))
    i, r = K.axis("i", M), K.axis("r", R)
    red = K.reduce_max if largest else K.reduce_min
    fn = K.compile(K.kernel(f"sz_red_{largest}", [K.output("o", (i,), red(r, x[i, r]))]), _be(device))
    rows, want = _rows(n, largest)
    _same_bits(fn(x=rows.to(F32).to(device)), want)


# ----------------------------------------------------------------------------- compiled executor


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", ["maximum", "minimum", "fmax", "fmin"])
def test_binary_ties_in_compiled_programs(device, op):
    a, b = torch.tensor(A, dtype=F32), torch.tensor(B, dtype=F32)
    fn = getattr(torch, op)
    cp = compile_program(_imp(fn, a, b), device, "float32")
    _same_bits(cp([a.to(device), b.to(device)])[0], _ieee(op, A, B))
    _same_bits(cp([b.to(device), a.to(device)])[0], _ieee(op, B, A))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("largest", [True, False])
def test_reduction_ties_in_compiled_programs(device, largest):
    rows, want = _rows(300, largest)
    x = rows.to(F32)
    fn = (lambda v: v.amax(-1)) if largest else (lambda v: v.amin(-1))
    cp = compile_program(_imp(fn, x), device, "float32")
    _same_bits(cp([x.to(device)])[0], want)


@pytest.mark.parametrize("device", PLAIN_DEVICES)
def test_relu_of_negative_zero_in_compiled_programs(device):
    x = torch.tensor([N, P, -1.0, 2.0], dtype=F32)
    cp = compile_program(_imp(torch.relu, x), device, "float32")
    _same_bits(cp([x.to(device)])[0], torch.tensor([P, P, P, 2.0], dtype=F64))


@pytest.mark.parametrize("device", DEVICES)
def test_negation_flips_the_sign_of_zero_in_kernels(device):
    """-x of +0 is -0 and of -0 is +0. Triton's unary minus is 0 - x, which gave +0 for +0 (found with
    this rule: amin as -max(-x) and the min tie -((-a) + (-b)) lost every -0 on CUDA)."""
    M = K.sym("M")
    x = K.buffer("x", (M,))
    i = K.axis("i", M)
    fn = K.compile(K.kernel("sz_neg", [K.output("o", (i,), -x[i])]), _be(device))
    a = torch.tensor([P, N, 1.5, -2.0, float("nan")], dtype=F32, device=device)
    _same_bits(fn(x=a), torch.tensor([N, P, -1.5, 2.0, float("nan")], dtype=F64))
