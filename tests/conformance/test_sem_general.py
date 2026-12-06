"""Conformance tests for the execution model rules of docs/SEMANTICS.md (SEM-GEN-*)."""

import pytest
import torch

import semharness as sh
import truestar
from truestar import Tensor, ops
from truestar.compiler import CompiledExecutor
from truestar.frontend.errors import InputError


def _relu_and_count(x, n):
    return ops.relu(x), n + 1


def _tanh_sum(x, n):
    return ops.tanh(x) * 2.0 + ops.sum(x, dim=-1, keepdim=True), n * 3


@pytest.mark.semantics("SEM-GEN-1")
def test_reference_returns_float64_and_keeps_integers():
    x = sh.seeded(3, 4)
    n = torch.arange(4, dtype=torch.int64)
    out = sh.run(_relu_and_count, x, n)
    assert out[0].dtype == torch.float64
    assert out[1].dtype == torch.int64 and out[1].tolist() == [1, 2, 3, 4]


@pytest.mark.semantics("SEM-GEN-2")
@pytest.mark.parametrize("name,ok", [("float32", True), ("f16", True), ("bf16", True), ("half", True),
                                     ("float16", True), ("bfloat16", True), ("float64", False),
                                     ("int8", False)])
def test_executor_precisions(name, ok):
    if ok:
        CompiledExecutor("cpu", name)
    else:
        with sh.raises_code("TS1823"):
            CompiledExecutor("cpu", name)


@pytest.mark.semantics("SEM-GEN-2")
def test_unknown_device_is_ts1823():
    with sh.raises_code("TS1823"):
        CompiledExecutor("gpu0", "float32")


@pytest.mark.semantics("SEM-GEN-3")
@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_cuda_without_cuda_is_ts1824():
    with sh.raises_code("TS1824"):
        CompiledExecutor("cuda", "float32")


@pytest.mark.semantics("SEM-GEN-4", "SEM-GEN-7", "SEM-GEN-8")
def test_compiled_precision_determinism_and_first_call_check():
    x64 = sh.seeded(5, 7, dtype=torch.float64)
    n = torch.arange(7, dtype=torch.int64)
    fn = sh.native(_tanh_sum, x64, n, executor="cpu")
    # a float64 input is cast to the executor precision at call time, the output is float32
    a, i = fn(x64, n)
    assert a.dtype == torch.float32 and i.dtype == torch.int64 and i.tolist() == [3 * k for k in range(7)]
    ex = fn.executor
    assert ex.last.verified
    want = sh.run(_tanh_sum, x64, n)[0]
    assert torch.allclose(a.double(), want, atol=1e-5)
    # run to run, and in a fresh executor of the same options
    b, _ = fn(x64, n)
    fresh = truestar.native(executor=CompiledExecutor("cpu", "float32"))(_rebuild())
    c, _ = fresh(x64, n)
    assert sh.sha256(a) == sh.sha256(b) == sh.sha256(c)
    sh.golden("general/tanh_sum", a)


def _rebuild():
    def f(x: Tensor[5, 7, "f64"], n: Tensor[7, "i64"]):
        return ops.tanh(x) * 2.0 + ops.sum(x, dim=-1, keepdim=True), n * 3
    return f


@pytest.mark.semantics("SEM-GEN-8")
def test_a_wrong_kernel_is_refused_not_returned():
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.compiler.runtime import ProgramMismatchError

    @truestar.native
    def f(x: Tensor[4, 8]):
        return ops.softmax(x, dim=-1)

    f(sh.seeded(4, 8))
    cp = compile_program(f.program, "cpu", _break={"exp": lambda v: f"math.exp(({v}) * 0.97)"})
    with pytest.raises(ProgramMismatchError):
        cp([sh.seeded(4, 8)])
    assert not cp.verified
    assert ir is not None


@pytest.mark.semantics("SEM-GEN-5")
@pytest.mark.parametrize("bad", [torch.zeros(3, 5), torch.zeros(3, 4, dtype=torch.float64), torch.zeros(12)])
def test_signature_mismatch_is_input_error(bad):
    @truestar.native
    def f(x: Tensor[3, 4]):
        return x * 2.0

    with pytest.raises(InputError) as e:
        f(bad)
    assert e.value.code == "input_mismatch"


@pytest.mark.semantics("SEM-GEN-6")
def test_unannotated_parameters_are_static():
    def g(x, d):
        return ops.softmax(x, dim=d)

    x = sh.seeded(2, 3)
    f = sh.native(g, x, 0)
    assert torch.allclose(f(x, 0).sum(0), torch.ones(3, dtype=torch.float64))
    assert torch.allclose(f(x, 1).sum(1), torch.ones(2, dtype=torch.float64))
    with pytest.raises(InputError):
        f(x, torch.tensor(1))
