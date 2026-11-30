"""The importer types every result as PyTorch does (torch's type promotion): a tensor with a Python
bool, int or float; two tensors of any of 7 dtypes, each one dimensional or 0 dim; for add, sub, mul,
div, floor division, pow, maximum, where and the reversed subtraction. The declared output dtype of
the imported program must be torch's, and an integer or bool result must also run as that dtype
(the float64 reference interpreter carries every float result in float64 by design, so a float
result is checked by its declared type)."""

import itertools

import pytest
import torch

from truestar import ir

DT = [torch.bool, torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64]
SCALARS = [True, 2, 2.5]
OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
       "div": lambda a, b: a / b, "floordiv": lambda a, b: a // b, "pow": lambda a, b: a ** b,
       "maximum": torch.maximum, "where": lambda a, b: torch.where(a == a, a, b), "rsub": lambda a, b: b - a}


def _make(dt, shape=(3,)):
    if dt == torch.bool:
        return torch.tensor([True, False, True]).reshape(shape) if shape else torch.tensor(True)
    return (torch.arange(1, 4) if shape else torch.tensor(2)).to(dt).reshape(shape)


class _Scalar(torch.nn.Module):
    def __init__(self, fn, other):
        super().__init__()
        self.fn, self.other = fn, other

    def forward(self, x):
        return self.fn(x, self.other)


class _Pair(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, y):
        return self.fn(x, y)


def _check(mod, args):
    try:
        want = mod(*args)
    except Exception:  # noqa: BLE001  (torch itself refuses the combination)
        pytest.skip("torch raises")
    prog = ir.import_module(mod, args)
    assert prog.outputs[0].type.dtype == want.dtype, (prog.outputs[0].type, want.dtype)
    got = ir.run(prog, *args)[0]
    if want.dtype.is_floating_point:
        assert got.dtype.is_floating_point
        assert torch.equal(got.to(want.dtype), want) or torch.allclose(got.double(), want.double(), rtol=1e-2, equal_nan=True), (got, want)
    else:
        assert got.dtype == want.dtype and torch.equal(got, want), (got, want)


SCALAR_CASES = [(n, d, s) for n, d, s in itertools.product(OPS, DT, SCALARS) if n != "maximum"]


@pytest.mark.parametrize("op,dtype,scalar", SCALAR_CASES, ids=[f"{n}-{str(d)[6:]}-{s!r}" for n, d, s in SCALAR_CASES])
def test_tensor_with_a_python_scalar_has_torchs_dtype(op, dtype, scalar):
    if op == "pow" and dtype == torch.bool and scalar is True:
        pytest.skip("torch disagrees with itself: eager bool ** True is bool, torch.export records int64 (the "
                    "importer follows the export, as for bool ** 2, which eager also gives as int64)")
    _check(_Scalar(OPS[op], scalar), (_make(dtype),))


PAIR_CASES = [(n, a, b, sa, sb) for n, a, b in itertools.product(OPS, DT, DT)
              for sa, sb in (((3,), (3,)), ((3,), ()), ((), (3,)))]


@pytest.mark.parametrize("op,a,b,sa,sb", PAIR_CASES,
                         ids=[f"{n}-{str(a)[6:]}{list(sa)}-{str(b)[6:]}{list(sb)}" for n, a, b, sa, sb in PAIR_CASES])
def test_two_tensors_have_torchs_dtype(op, a, b, sa, sb):
    _check(_Pair(OPS[op]), (_make(a, sa), _make(b, sb)))
