"""A fresh reproduction of docs/SEMANTICS.md (ROADMAP row 04-10).

Every case below was written from the normative text of docs/SEMANTICS.md, the harness API of
semharness.py and the op signatures of docs/api/truestar_ops.md. The other conformance tests, their
goldens and the implementation were not read. Each case quotes the clause words it relies on. A
case where Truestar and the text disagree is kept as a strict expected failure whose reason states
the disagreement.
"""

from __future__ import annotations

import inspect
import math
import struct
import warnings

import pytest
import torch

import truestar
from truestar import Tensor, ops

from semharness import as_bits, native, raises_code, run, tensor_from_bits

EXECS = ["ref", "cpu"] + (["cuda"] if torch.cuda.is_available() else [])
CPU = ["cpu"]

INF = float("inf")
NAN = float("nan")
F32_MAX = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]
MIN_SUB = struct.unpack("<f", struct.pack("<I", 0x00000001))[0]

_DT = {torch.float64: "f64", torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16",
       torch.int64: "i64", torch.int32: "i32", torch.int16: "i16", torch.int8: "i8",
       torch.uint8: "u8", torch.bool: "bool"}


def native_on(fn, ex_obj, *inputs):
    """``fn`` typed from ``inputs`` as a native function on the executor object ``ex_obj``."""
    params = list(inspect.signature(fn).parameters)
    fn.__annotations__ = {p: Tensor[tuple(x.shape) + (_DT[x.dtype],)]
                          for p, x in zip(params, inputs) if isinstance(x, torch.Tensor)}
    return truestar.native(executor=ex_obj)(fn)


def go(fn, *inputs, ex):
    if ex == "cuda":
        from truestar.compiler import CompiledExecutor
        return native_on(fn, CompiledExecutor("cuda", "float32"), *inputs)(*inputs)
    return run(fn, *inputs, executor=ex)


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def fdt(ex):
    """SEM-GEN-1 and SEM-GEN-4: float results are float64 on the reference, float32 compiled."""
    return torch.float64 if ex == "ref" else torch.float32


def vals(t):
    return t.detach().cpu().to(torch.float64).flatten().tolist()


def sign(v: float) -> int:
    return 1 if math.copysign(1.0, v) < 0 else 0


def check(t, expected):
    """Values equal, the sign of every zero equal, NaN where NaN is expected."""
    got = vals(t)
    assert len(got) == len(expected), (got, expected)
    for g, e in zip(got, expected):
        if isinstance(e, float) and math.isnan(e):
            assert math.isnan(g), (got, expected)
        else:
            assert g == e and sign(g) == sign(e), (got, expected)


def bits32(t):
    t = t.detach().cpu()
    assert t.dtype == torch.float32, t.dtype
    return as_bits(t)


def nan_sign(t, i):
    """Sign bit of element i of a float32 or float64 tensor."""
    t = t.detach().cpu()
    width = 8 * t.element_size()
    return (as_bits(t)[i] >> (width - 1)) & 1


def disagree(reason):
    return pytest.mark.xfail(strict=True, reason=f"fresh reproduction disagrees: {reason}")


# CUDA executor disagreements found by this file's CUDA leg (A10G, 2026-12-16), strict so a fix shows
_ZERO_SIGN = ("open on CUDA: Triton kernel outputs lose a -0.0 (docs/IR.md, signed zero; the CUDA legs "
              "of tests/test_signed_zero.py)")
_CUDA_OPEN = {name: _ZERO_SIGN for name in (
    "test_neg_signed_zero", "test_gelu_specials", "test_tanh_specials_and_oddness", "test_silu_specials",
    "test_expm1_specials", "test_sqrt_rsqrt_specials", "test_trig_specials", "test_clamp_signed_zero_bounds",
    "test_maximum_minimum_signed_zero_and_nan", "test_where_non_bool_condition", "test_amax_signed_zero",
    "test_max_pool_zero_tie_nan_and_padding", "test_full_rounding", "test_dropout_zero_signs")}
_CUDA_OPEN["test_sum_order_and_spread"] = ("open on CUDA: [2^127, 2^127, -2^127, -2^127] overflows in the "
                                           "device order and the kernel check refuses it (no wrong value)")
_CUDA_OPEN["test_amax_first_nan_with_payload"] = ("open on CUDA: amax returns 0x7FFFFFFF, not the first "
                                                  "NaN's payload")


@pytest.fixture(autouse=True)
def _open_on_cuda(request):
    cs = getattr(request.node, "callspec", None)
    why = _CUDA_OPEN.get(getattr(request.node, "originalname", ""))
    if why and cs is not None and cs.params.get("ex") == "cuda":
        request.applymarker(pytest.mark.xfail(strict=True, reason=why))


# ============================================================================ execution model

@pytest.mark.semantics("SEM-GEN-2")
def test_gen_float64_executor_refused():
    # "Any other precision, float64 included, raises ValueError with code TS1823"
    from truestar.compiler import CompiledExecutor
    with raises_code("TS1823"):
        CompiledExecutor("cpu", "float64")
    with raises_code("ValueError"):
        CompiledExecutor("cpu", "float64")


@pytest.mark.semantics("SEM-GEN-3")
@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_gen_cuda_without_cuda_refused():
    # "Asking for device "cuda" on a machine without CUDA raises RuntimeError with code TS1824"
    from truestar.compiler import CompiledExecutor
    with raises_code("TS1824"):
        CompiledExecutor("cuda", "float32")


def k_add(a, b):
    return a + b


@pytest.mark.semantics("SEM-GEN-5")
@pytest.mark.parametrize("ex", EXECS)
def test_gen_signature_dtype_mismatch(ex):
    # "a wrong rank, a wrong fixed dim or a wrong dtype raises InputError (... input_mismatch)"
    a = torch.ones(3)
    if ex == "cuda":
        from truestar.compiler import CompiledExecutor
        f = native_on(k_add, CompiledExecutor("cuda", "float32"), a, a)
    else:
        f = native(k_add, a, a, executor=ex)
    with raises_code("input_mismatch"):
        f(a, torch.ones(3, dtype=torch.float64))


def k_sig(x):
    return ops.sigmoid(x) * x + ops.exp(x)


@pytest.mark.semantics("SEM-GEN-7", "SEM-ELEM-10")
def test_gen_same_bits_run_to_run_and_new_executor():
    # "the same output bits on every call, and in a second executor of the same options";
    # "permuting the input permutes the output bits"
    from truestar.compiler import CompiledExecutor
    x = (torch.arange(257, dtype=torch.float64) * 0.0371 - 4.5).to(torch.float32)
    a = run(k_sig, x, executor="cpu")
    b = run(k_sig, x, executor="cpu")
    c = native_on(k_sig, CompiledExecutor("cpu", "float32"), x)(x)
    perm = torch.randperm(257, generator=torch.Generator().manual_seed(3))
    d = run(k_sig, x[perm].contiguous(), executor="cpu")
    assert bits32(a) == bits32(b) == bits32(c)
    assert bits32(d) == bits32(a[perm].contiguous())


@pytest.mark.semantics("SEM-ELEM-13")
def test_same_bits_mode_refused_on_cpu():
    # "CompiledExecutor("cpu", same_bits=True) ... raises PortableTensorCoreError with code TS1330"
    from truestar.compiler import CompiledExecutor
    with raises_code("TS1330"):
        CompiledExecutor("cpu", same_bits=True)


# ============================================================================ elementwise

def k_neg(x):
    return -x


@pytest.mark.semantics("SEM-PYOP-1")
@pytest.mark.parametrize("ex", EXECS)
def test_neg_signed_zero(ex):
    # "-0.0 negated is +0.0 and -(+0.0) is -0.0"
    check(go(k_neg, torch.tensor([-0.0, 0.0, 1.5, -INF]), ex=ex), [0.0, -0.0, -1.5, INF])


@pytest.mark.semantics("SEM-ELEM-12")
@pytest.mark.parametrize("ex", CPU)
def test_neg_nan_flips_only_the_sign_bit(ex):
    # "unary - flips only its sign bit", "a signaling NaN included"
    x = tensor_from_bits([0x7FC00123, 0xFFC00456, 0x7F800001, 0x3F800000])
    assert bits32(go(k_neg, x, ex=ex)) == [0xFFC00123, 0x7FC00456, 0xFF800001, 0xBF800000]


def k_frozen(x):
    return ops.frozen(x)


@pytest.mark.semantics("SEM-ELEM-12", "SEM-FROZEN-1")
@pytest.mark.parametrize("ex", CPU)
def test_frozen_keeps_signaling_nan_bits(ex):
    # "frozen and clamp return the input NaN's bits", "a signaling NaN included"
    x = tensor_from_bits([0x7F800001, 0xFFC00123, 0x80000000, 0x00000001])
    assert bits32(go(k_frozen, x, ex=ex)) == [0x7F800001, 0xFFC00123, 0x80000000, 0x00000001]


def k_sqrt(x):
    return ops.sqrt(x)


@pytest.mark.semantics("SEM-ELEM-12", "SEM-SQRT-1")
@pytest.mark.parametrize("ex", CPU)
def test_sqrt_nan_is_canonical(ex):
    # "sqrt(-2) and sqrt(0x7FC00123) are both 0x7FC00000"
    x = tensor_from_bits([0xC0000000, 0x7FC00123, 0xFFC00456, 0x40800000])
    assert bits32(go(k_sqrt, x, ex=ex)) == [0x7FC00000, 0x7FC00000, 0x7FC00000, 0x40000000]


@pytest.mark.semantics("SEM-ELEM-12")
@pytest.mark.parametrize("ex", CPU)
def test_add_made_nan_is_negative_quiet_one_dim(ex):
    # "a NaN that +, -, * ... make from two non NaN operands (inf - inf ...) is the negative quiet
    # NaN 0xFFC00000"; "a NaN operand of these ops comes back quieted with its sign and payload"
    a = tensor_from_bits([0x7F800000, 0xFF800123, 0x3F800000, 0x3F800000])
    b = tensor_from_bits([0xFF800000, 0x3F800000, 0x7FC00456, 0x3F800000])
    assert bits32(go(k_add, a, b, ex=ex)) == [0xFFC00000, 0xFFC00123, 0x7FC00456, 0x40000000]


def k_mul01(x):
    return x * 0.1


@pytest.mark.semantics("SEM-ELEM-5")
@pytest.mark.parametrize("ex", CPU)
def test_mul_by_python_constant_uses_exact_double(ex):
    # "x = 3.0742283: 0x3e9d6686 compiled"
    x = torch.tensor([3.0742283], dtype=torch.float32)
    assert bits32(go(k_mul01, x, ex=ex)) == [0x3E9D6686]


@pytest.mark.semantics("SEM-ELEM-4")
def test_reference_constant_is_exact_double():
    # "a Python float constant takes part with its exact double value"
    x = torch.tensor([3.0742283], dtype=torch.float32)
    y = run(k_mul01, x, executor="ref")
    assert y.dtype == torch.float64
    assert vals(y) == [float(x[0]) * 0.1]


def k_cube(x):
    return x ** 3


@pytest.mark.semantics("SEM-ELEM-6", "SEM-PYOP-3")
@pytest.mark.parametrize("ex", CPU)
def test_cube_is_two_rounded_multiplies(ex):
    # "x ** 3 is round(round(x * x) * x), the bits of eager float32 x * x * x"
    x = (torch.linspace(-7.3, 9.1, 300, dtype=torch.float64) * 1.0001).to(torch.float32)
    assert bits32(go(k_cube, x, ex=ex)) == as_bits(x * x * x)


def k_half(x):
    return x * 0.5


@pytest.mark.semantics("SEM-ELEM-7")
@pytest.mark.parametrize("ex", EXECS)
def test_int_operand_rounded_to_executor_dtype(ex):
    # "(2^24 + 1) * 0.5 is 8388608.0 there and 8388608.5 on the reference"
    y = go(k_half, torch.tensor([2 ** 24 + 1], dtype=torch.int64), ex=ex)
    check(y, [8388608.5 if ex == "ref" else 8388608.0])


def k_exp(x):
    return ops.exp(x)


def k_sq(x):
    return x * x


@pytest.mark.semantics("SEM-ELEM-11")
@pytest.mark.parametrize("ex", EXECS)
def test_overflow_is_infinity_on_float32(ex):
    # "exp(89.0) is +inf and x * x with x = 1e20 is +inf"; "The reference ... exp(89.0) is 4.49e38"
    e = go(k_exp, torch.tensor([89.0]), ex=ex)
    s = go(k_sq, torch.tensor([1e20]), ex=ex)
    if ex == "ref":
        assert vals(e)[0] == pytest.approx(math.exp(89.0), rel=1e-12)
        assert vals(s)[0] == pytest.approx(float(f32(1e20)) ** 2, rel=1e-15)
    else:
        check(e, [INF])
        check(s, [INF])


def k_int32_add1(x):
    return x + 1


@pytest.mark.semantics("SEM-ELEM-4", "SEM-ELEM-3")
@pytest.mark.parametrize("ex", EXECS)
def test_int32_wraps(ex):
    # "int32 arithmetic wraps modulo 2^32"; "an int takes the tensor's dtype"
    y = go(k_int32_add1, torch.tensor([2 ** 31 - 1, -5], dtype=torch.int32), ex=ex)
    assert y.dtype == torch.int32
    assert y.cpu().tolist() == [-2 ** 31, -4]


def k_bool_plus_int(x):
    return x + 1


def k_int_plus_half(x):
    return x + 0.5


@pytest.mark.semantics("SEM-ELEM-3", "SEM-ELEM-2")
@pytest.mark.parametrize("ex", EXECS)
def test_scalar_typing(ex):
    # "an int takes the tensor's dtype (int64 next to a bool tensor); a float takes ... float32 next
    # to an integer or bool tensor"
    y = go(k_bool_plus_int, torch.tensor([True, False]), ex=ex)
    assert y.dtype == torch.int64 and y.cpu().tolist() == [2, 1]
    z = go(k_int_plus_half, torch.tensor([1, 2], dtype=torch.int32), ex=ex)
    assert z.dtype == fdt(ex)
    check(z, [1.5, 2.5])


@pytest.mark.semantics("SEM-ELEM-2")
@pytest.mark.parametrize("ex", EXECS)
def test_promotion_bool_with_int8(ex):
    # "bool with int8 gives int8"
    y = go(k_add, torch.tensor([True, False]), torch.tensor([5, -7], dtype=torch.int8), ex=ex)
    assert y.dtype == torch.int8 and y.cpu().tolist() == [6, -7]


def k_div(a, b):
    return a / b


@pytest.mark.semantics("SEM-PYOP-6", "SEM-ELEM-2")
@pytest.mark.parametrize("ex", EXECS)
def test_division_by_zero(ex):
    # "x / ±0 is an infinity whose sign is the product of the signs ..., 0 / 0 and NaN / 0 are NaN,
    # ±inf / 0 is an infinity. An integer divided by an integer zero is a float division"
    a = torch.tensor([1.0, -1.0, 1.0, 0.0, NAN, INF, -INF])
    b = torch.tensor([0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0])
    check(go(k_div, a, b, ex=ex), [INF, -INF, -INF, NAN, NAN, -INF, -INF])
    ia = torch.tensor([1, 0, -3], dtype=torch.int32)
    ib = torch.tensor([0, 0, 0], dtype=torch.int32)
    y = go(k_div, ia, ib, ex=ex)
    assert y.dtype == fdt(ex)
    check(y, [INF, NAN, -INF])


def k_cmp(a, b):
    return a == b, a != b, a < b, a <= b, a > b, a >= b


@pytest.mark.semantics("SEM-PYOP-2")
@pytest.mark.parametrize("ex", EXECS)
def test_comparisons_ieee(ex):
    # "every comparison with a NaN is False except !=, which is True; -0 equals +0; infinities
    # compare as numbers"
    a = torch.tensor([NAN, -0.0, INF, 1.0, -INF])
    b = torch.tensor([NAN, 0.0, INF, NAN, 3.0])
    eq, ne, lt, le, gt, ge = go(k_cmp, a, b, ex=ex)
    for t in (eq, ne, lt, le, gt, ge):
        assert t.dtype == torch.bool
    assert eq.cpu().tolist() == [False, True, True, False, False]
    assert ne.cpu().tolist() == [True, False, False, True, True]
    assert lt.cpu().tolist() == [False, False, False, False, True]
    assert le.cpu().tolist() == [False, True, True, False, True]
    assert gt.cpu().tolist() == [False, False, False, False, False]
    assert ge.cpu().tolist() == [False, True, True, False, False]


def k_chain(a, b, c):
    return a < b < c


@pytest.mark.semantics("SEM-PYOP-2")
@pytest.mark.parametrize("ex", EXECS)
def test_comparison_chain(ex):
    # "A chain a < b < c is the elementwise and of the two comparisons"
    a = torch.tensor([1.0, 1.0, 3.0, NAN])
    b = torch.tensor([2.0, 2.0, 2.0, 1.0])
    c = torch.tensor([3.0, 2.0, 4.0, 2.0])
    assert go(k_chain, a, b, c, ex=ex).cpu().tolist() == [True, False, False, False]


def k_pow(x):
    return x ** -2, x ** 0.5


@pytest.mark.semantics("SEM-PYOP-3")
@pytest.mark.parametrize("ex", EXECS)
def test_negative_int_power_of_int_tensor(ex):
    # "a negative int then divides 1.0 by it (a float result, also for an integer tensor)";
    # "e == 0.5 is sqrt(x)"
    p, r = go(k_pow, torch.tensor([2, 4], dtype=torch.int64), ex=ex)
    assert p.dtype == fdt(ex)
    check(p, [0.25, 0.0625])
    if ex != "ref":
        check(r, [f32(math.sqrt(2.0)), 2.0])


def k_half_pow(x):
    return x ** 0.5


@pytest.mark.semantics("SEM-PYOP-3", "SEM-ELEM-4", "SEM-SQRT-1")
@pytest.mark.xfail(strict=False, reason="fresh reproduction disagrees on some machines: the float64 "
                   "reference gave sqrt(2) = 0x3FF6A09E667F3BCC, one ulp below the IEEE square root "
                   "0x3FF6A09E667F3BCD, on E2B (torch 2.15.0+cpu); the GPU box (torch 2.15.0+cu132) "
                   "gives the IEEE bits, so the reference's float64 bits depend on the build")
@pytest.mark.parametrize("src", ["sqrt_f64", "pow_f64", "pow_f32", "pow_i64"])
def test_reference_sqrt_of_two(src):
    # "e == 0.5 is sqrt(x)"; "The reference computes every float op in float64 on the float64
    # widened inputs"
    dt = {"sqrt_f64": torch.float64, "pow_f64": torch.float64, "pow_f32": torch.float32,
          "pow_i64": torch.int64}[src]
    x = torch.tensor([2, 3, 5], dtype=dt)
    y = run(k_sqrt if src == "sqrt_f64" else k_half_pow, x, executor="ref")
    check(y, [math.sqrt(2.0), math.sqrt(3.0), math.sqrt(5.0)])


def k_not(x):
    return not x


@pytest.mark.semantics("SEM-PYOP-4")
@pytest.mark.parametrize("ex", EXECS)
def test_python_not_on_tensor(ex):
    # "a non bool operand is converted with != 0 (a NaN is True), so not x is x == 0"
    y = go(k_not, torch.tensor([NAN, 0.0, -0.0, 2.0]), ex=ex)
    assert y.cpu().tolist() == [False, True, True, False]


def k_invert(x):
    return ~x


@pytest.mark.semantics("SEM-PYOP-5")
@pytest.mark.parametrize("ex", EXECS)
def test_invert_integer_is_bitwise_not(ex):
    # "Of an integer tensor it is the bitwise not (~1 == -2, in the integer's dtype)"
    y = go(k_invert, torch.tensor([1, 0, -1], dtype=torch.int32), ex=ex)
    assert y.dtype == torch.int32 and y.cpu().tolist() == [-2, -1, 0]


def k_relu(x):
    return ops.relu(x)


@pytest.mark.semantics("SEM-RELU-2", "SEM-RELU-1")
@pytest.mark.parametrize("ex", EXECS)
def test_relu_specials(ex):
    # "relu(-0) is +0, relu(-inf) is +0, relu(NaN) is NaN, a positive subnormal is kept"
    x = torch.tensor([-0.0, -INF, NAN, MIN_SUB, -2.0, 3.0])
    check(go(k_relu, x, ex=ex), [0.0, 0.0, NAN, MIN_SUB, 0.0, 3.0])
    yi = go(k_relu, torch.tensor([-3, 4], dtype=torch.int64), ex=ex)
    assert yi.dtype == torch.int64 and yi.cpu().tolist() == [0, 4]


@pytest.mark.semantics("SEM-RELU-2")
@pytest.mark.parametrize("ex", CPU)
def test_relu_nan_keeps_payload(ex):
    # "On the compiled CPU executor a NaN keeps its sign and payload"
    x = tensor_from_bits([0xFFC00123, 0x7FC00456, 0x3F800000, 0xBF800000])
    assert bits32(go(k_relu, x, ex=ex)) == [0xFFC00123, 0x7FC00456, 0x3F800000, 0x00000000]


def k_gelu(x):
    return ops.gelu(x), ops.gelu(x, "tanh")


@pytest.mark.semantics("SEM-GELU-2")
@pytest.mark.parametrize("ex", EXECS)
def test_gelu_specials(ex):
    # "gelu(+inf) is +inf, gelu(-inf) is NaN, gelu(±0) is ±0 and gelu of the largest float32 is
    # itself, for both forms and on both executors"
    x = torch.tensor([INF, -INF, 0.0, -0.0, F32_MAX])
    for y in go(k_gelu, x, ex=ex):
        check(y, [INF, NAN, 0.0, -0.0, F32_MAX])


def k_sigmoid(x):
    return ops.sigmoid(x)


@pytest.mark.semantics("SEM-SIGMOID-1")
@pytest.mark.parametrize("ex", EXECS)
def test_sigmoid_specials(ex):
    # "sigmoid(-inf) is 0, sigmoid(+inf) is 1, sigmoid(±0) is 0.5; in float32 sigmoid(-104) is 0
    # and the largest float32 gives 1"
    check(go(k_sigmoid, torch.tensor([-INF, INF, 0.0, -0.0]), ex=ex), [0.0, 1.0, 0.5, 0.5])
    if ex != "ref":
        check(go(k_sigmoid, torch.tensor([-104.0, F32_MAX]), ex=ex), [0.0, 1.0])


def k_tanh(x):
    return ops.tanh(x)


@pytest.mark.semantics("SEM-TANH-1")
@pytest.mark.parametrize("ex", EXECS)
def test_tanh_specials_and_oddness(ex):
    # "tanh(±inf) is ±1, tanh(±0) is ±0, a subnormal is kept"; "tanh(-x) has the bits of -tanh(x)"
    check(go(k_tanh, torch.tensor([INF, -INF, 0.0, -0.0, MIN_SUB]), ex=ex),
          [1.0, -1.0, 0.0, -0.0, MIN_SUB])
    if ex == "cpu":
        x = torch.linspace(-9.0, 9.0, 513, dtype=torch.float32)
        pos = bits32(go(k_tanh, x, ex=ex))
        neg = bits32(go(k_tanh, (-x).contiguous(), ex=ex))
        assert neg == [p ^ 0x80000000 for p in pos]


def k_silu(x):
    return ops.silu(x)


@pytest.mark.semantics("SEM-SILU-1")
@pytest.mark.parametrize("ex", EXECS)
def test_silu_specials(ex):
    # "silu(+inf) is +inf, silu(-inf) is NaN (as eager torch), silu(±0) is ±0"
    check(go(k_silu, torch.tensor([INF, -INF, 0.0, -0.0]), ex=ex), [INF, NAN, 0.0, -0.0])


@pytest.mark.semantics("SEM-EXP-1")
@pytest.mark.parametrize("ex", EXECS)
def test_exp_specials(ex):
    # "exp(+inf) is +inf, exp(-inf) is +0, exp(±0) and exp of a subnormal are 1; in float32
    # exp(-104) is +0"
    check(go(k_exp, torch.tensor([INF, -INF, 0.0, -0.0, MIN_SUB]), ex=ex), [INF, 0.0, 1.0, 1.0, 1.0])
    if ex != "ref":
        check(go(k_exp, torch.tensor([-104.0]), ex=ex), [0.0])


@pytest.mark.semantics("SEM-ELEM-9")
@pytest.mark.parametrize("ex", CPU)
def test_exp_within_4_ulps(ex):
    # "within 4 float32 ulps of the float64 reference for exp ... (for x in [-80, 80])"
    x = torch.linspace(-80.0, 80.0, 4001, dtype=torch.float32)
    y = vals(go(k_exp, x, ex=ex))
    for xi, yi in zip(x.tolist(), y):
        r = math.exp(xi)
        ulp = 2.0 ** (math.frexp(r)[1] - 24) if r >= 2.0 ** -126 else 2.0 ** -149
        assert abs(yi - r) <= 4 * ulp, (xi, yi, r)


def k_expm1(x):
    return ops.expm1(x)


@pytest.mark.semantics("SEM-EXPM1-2")
@pytest.mark.parametrize("ex", EXECS)
def test_expm1_specials(ex):
    # "expm1(±0) is ±0, a subnormal is kept, expm1(+inf) is +inf, expm1(-inf) is -1"
    check(go(k_expm1, torch.tensor([0.0, -0.0, MIN_SUB, INF, -INF]), ex=ex),
          [0.0, -0.0, MIN_SUB, INF, -1.0])


def k_log(x):
    return ops.log(x)


@pytest.mark.semantics("SEM-LOG-1", "SEM-UNARY-1")
@pytest.mark.parametrize("ex", EXECS)
def test_log_specials(ex):
    # "log(±0) is -inf, log(+inf) is +inf, log(1) is +0, log of a negative number or -inf is NaN.
    # An integer input gives a float32 result"
    check(go(k_log, torch.tensor([0.0, -0.0, INF, 1.0, -1.0, -INF]), ex=ex),
          [-INF, -INF, INF, 0.0, NAN, NAN])
    y = go(k_log, torch.tensor([1, 0], dtype=torch.int64), ex=ex)
    assert y.dtype == fdt(ex)
    check(y, [0.0, -INF])


def k_rsqrt(x):
    return ops.rsqrt(x)


@pytest.mark.semantics("SEM-RSQRT-1", "SEM-SQRT-1")
@pytest.mark.parametrize("ex", EXECS)
def test_sqrt_rsqrt_specials(ex):
    # "sqrt(±0) is ±0, sqrt(+inf) is +inf, sqrt of a negative number or -inf is NaN";
    # "rsqrt(+0) is +inf, rsqrt(-0) is -inf, rsqrt(+inf) is +0, a negative number, -inf or NaN give NaN"
    x = torch.tensor([0.0, -0.0, INF, -2.0, -INF, NAN])
    check(go(k_sqrt, x, ex=ex), [0.0, -0.0, INF, NAN, NAN, NAN])
    check(go(k_rsqrt, x, ex=ex), [INF, -INF, 0.0, NAN, NAN, NAN])


def k_trig(x):
    return ops.cos(x), ops.sin(x)


@pytest.mark.semantics("SEM-TRIG-1")
@pytest.mark.parametrize("ex", EXECS)
def test_trig_specials(ex):
    # "cos(±0) is 1, sin(±0) is ±0, sin of a subnormal is itself, cos and sin of ±inf are NaN"
    c, s = go(k_trig, torch.tensor([0.0, -0.0, MIN_SUB, INF, -INF]), ex=ex)
    check(c, [1.0, 1.0, 1.0, NAN, NAN])
    check(s, [0.0, -0.0, MIN_SUB, NAN, NAN])


@pytest.mark.semantics("SEM-ELEM-12", "SEM-TRIG-1")
@pytest.mark.parametrize("ex", CPU)
def test_trig_of_infinity_nan_bits(ex):
    # "and so is the NaN of sin and cos of ±inf" (the negative quiet NaN 0xFFC00000)
    c, s = go(k_trig, torch.tensor([INF, -INF, 0.0, 1.0]), ex=ex)
    assert bits32(c)[:2] == [0xFFC00000, 0xFFC00000]
    assert bits32(s)[:2] == [0xFFC00000, 0xFFC00000]


def k_abs(x):
    return ops.abs(x)


@pytest.mark.semantics("SEM-ABS-1", "SEM-ABS-2")
@pytest.mark.parametrize("ex", EXECS)
def test_abs_clears_sign(ex):
    # "abs(-0.0) is +0.0 and abs of a negative NaN is a positive NaN"; "abs(-inf) is +inf"
    x = tensor_from_bits([0x80000000, 0xFFC00123, 0xFF800000, 0x80000001])
    y = go(k_abs, x, ex=ex)
    check(y, [0.0, NAN, INF, MIN_SUB])
    assert nan_sign(y, 1) == 0


@pytest.mark.semantics("SEM-ABS-2")
@pytest.mark.parametrize("ex", CPU)
def test_abs_nan_bits(ex):
    # "abs clears the sign bit"
    x = tensor_from_bits([0xFFC00123, 0x7FC00456, 0xBF800000, 0x3F800000])
    assert bits32(go(k_abs, x, ex=ex)) == [0x7FC00123, 0x7FC00456, 0x3F800000, 0x3F800000]


def k_clamp_zero(x):
    return ops.clamp(x, min=0.0), ops.clamp(x, max=-0.0)


@pytest.mark.semantics("SEM-CLAMP-3")
@pytest.mark.parametrize("ex", EXECS)
def test_clamp_signed_zero_bounds(ex):
    # "clamp(-0, min=+0) is +0 and clamp(+0, max=-0) is -0"
    lo, hi = go(k_clamp_zero, torch.tensor([-0.0, 0.0]), ex=ex)
    assert sign(vals(lo)[0]) == 0
    assert sign(vals(hi)[1]) == 1


def k_clamp_inverted(x):
    return ops.clamp(x, 2.0, 1.0)


@pytest.mark.semantics("SEM-CLAMP-2")
@pytest.mark.parametrize("ex", EXECS)
def test_clamp_min_above_max(ex):
    # "with min > max every non NaN element is max"; "NaN stays NaN"; "±inf go to the bounds"
    x = torch.tensor([-5.0, 0.0, 5.0, NAN, INF, -INF])
    check(go(k_clamp_inverted, x, ex=ex), [1.0, 1.0, 1.0, NAN, 1.0, 1.0])


def k_clamp(x):
    return ops.clamp(x, -1.0, 1.0)


@pytest.mark.semantics("SEM-CLAMP-2", "SEM-ELEM-12")
@pytest.mark.parametrize("ex", CPU)
def test_clamp_keeps_nan_bits(ex):
    # "NaN stays NaN (its bits are kept on the compiled CPU executor)"
    x = tensor_from_bits([0x7FC00123, 0xFFC00456, 0x40000000, 0x80000000])
    assert bits32(go(k_clamp, x, ex=ex)) == [0x7FC00123, 0xFFC00456, 0x3F800000, 0x80000000]


def k_clamp_half(x):
    return ops.clamp(x, 0.5)


@pytest.mark.semantics("SEM-CLAMP-4")
@pytest.mark.parametrize("ex", EXECS)
def test_clamp_int_by_float_bound(ex):
    # "clamp([1, -2, 3], 0.5) is [1.0, 0.5, 3.0], float32 on the compiled CPU executor"
    y = go(k_clamp_half, torch.tensor([1, -2, 3], dtype=torch.int64), ex=ex)
    assert y.dtype == fdt(ex)
    check(y, [1.0, 0.5, 3.0])


def k_maxmin(a, b):
    return ops.maximum(a, b), ops.minimum(a, b)


@pytest.mark.semantics("SEM-MAXIMUM-2", "SEM-MAXIMUM-1")
@pytest.mark.parametrize("ex", EXECS)
def test_maximum_minimum_signed_zero_and_nan(ex):
    # "maximum(+0, -0) = maximum(-0, +0) = +0, minimum of the two is -0, whatever the operand
    # order"; "A NaN operand gives NaN"
    a = torch.tensor([0.0, -0.0, NAN, 1.0, MIN_SUB])
    b = torch.tensor([-0.0, 0.0, 1.0, NAN, -MIN_SUB])
    mx, mn = go(k_maxmin, a, b, ex=ex)
    check(mx, [0.0, 0.0, NAN, NAN, MIN_SUB])
    check(mn, [-0.0, -0.0, NAN, NAN, -MIN_SUB])


def k_max_scalar(a):
    return ops.maximum(a, 2.5)


@pytest.mark.semantics("SEM-MAXIMUM-1")
@pytest.mark.parametrize("ex", EXECS)
def test_maximum_int_tensor_and_float_number(ex):
    # "maximum of an int64 tensor and 2.5 is float32"
    y = go(k_max_scalar, torch.tensor([1, 3], dtype=torch.int64), ex=ex)
    assert y.dtype == fdt(ex)
    check(y, [2.5, 3.0])


def k_where(c, a, b):
    return ops.where(c, a, b)


@pytest.mark.semantics("SEM-WHERE-2", "SEM-WHERE-1")
@pytest.mark.parametrize("ex", CPU)
def test_where_selects_bits(ex):
    # "the selected operand's element, bitwise ...: signed zeros, subnormals and NaN payloads are
    # kept, and a NaN in the operand not selected has no effect"
    c = torch.tensor([True, True, True, False])
    a = tensor_from_bits([0x80000000, 0x00000001, 0xFFC00123, 0x7FC00999])
    b = tensor_from_bits([0x7FC00777, 0x7FC00777, 0x00000000, 0x80000001])
    assert bits32(go(k_where, c, a, b, ex=ex)) == [0x80000000, 0x00000001, 0xFFC00123, 0x80000001]


@pytest.mark.semantics("SEM-WHERE-1", "SEM-WHERE-2")
@pytest.mark.parametrize("ex", EXECS)
def test_where_non_bool_condition(ex):
    # "A non bool condition is accepted and means condition != 0 (a NaN selects a)"
    c = torch.tensor([NAN, 0.0, -0.0, 2.0])
    a = torch.tensor([1.0, 1.0, 1.0, -0.0])
    b = torch.tensor([NAN, -0.0, 7.0, 9.0])
    check(go(k_where, c, a, b, ex=ex), [1.0, -0.0, 7.0, -0.0])


# ------------------------------------------------------------------------------- cast

def k_cast_ints(x):
    return ops.cast(x, "i64"), ops.cast(x, "i32")


@pytest.mark.semantics("SEM-CAST-2", "SEM-CAST-3")
@pytest.mark.parametrize("ex", EXECS)
def test_cast_float_to_int(ex):
    # "truncates toward zero (2.7 to 2, -2.7 to -2, -0.5 to 0)"; "-2^63 for int64 (1e20, ±inf and
    # NaN), -2^31 for int32 (3e9, -3e9, 1e20, ±inf and NaN)"
    x = torch.tensor([2.7, -2.7, -0.5, 1e20, INF, -INF, NAN, 3e9, -3e9])
    i64, i32 = go(k_cast_ints, x, ex=ex)
    assert i64.dtype == torch.int64 and i32.dtype == torch.int32
    m64, m32 = -2 ** 63, -2 ** 31
    assert i64.cpu().tolist() == [2, -2, 0, m64, m64, m64, m64, 3000000000, -3000000000]
    assert i32.cpu().tolist() == [2, -2, 0, m32, m32, m32, m32, m32, m32]


def k_cast_small(x):
    return ops.cast(x, "i8"), ops.cast(x, "i16")


@pytest.mark.semantics("SEM-CAST-3")
@pytest.mark.parametrize("ex", EXECS)
def test_cast_narrow_ints_keep_low_bits(ex):
    # "128.0 to int8 is -128, 255.5 to int8 is -1, 3e9 to int16 is 0"
    i8, i16 = go(k_cast_small, torch.tensor([128.0, 255.5, 3e9]), ex=ex)
    assert i8.cpu().tolist()[:2] == [-128, -1]
    assert i16.cpu().tolist()[2] == 0


def k_cast_bool(x):
    return ops.cast(x, "bool")


@pytest.mark.semantics("SEM-CAST-4")
@pytest.mark.parametrize("ex", EXECS)
def test_cast_to_bool(ex):
    # "A cast to bool is x != 0: ±0 give False, NaN and ±inf give True"
    y = go(k_cast_bool, torch.tensor([0.0, -0.0, NAN, INF, -INF, MIN_SUB]), ex=ex)
    assert y.cpu().tolist() == [False, False, True, True, True, True]


def k_cast16(x):
    return ops.cast(x, "f16"), ops.cast(x, "bf16")


@pytest.mark.semantics("SEM-CAST-5")
@pytest.mark.parametrize("ex", EXECS)
def test_cast_to_16_bit_rounds_nearest_even(ex):
    # "in float16 65519 rounds to 65504, 65520 (the tie) to +inf, 6e-8 to the smallest subnormal
    # 2^-24 and 2.98e-8 to 0; in bfloat16 3.3961e38 rounds to the largest finite 3.3895e38"
    h, _ = go(k_cast16, torch.tensor([65519.0, 65520.0, 6e-8, 2.98e-8]), ex=ex)
    check(h, [65504.0, INF, 2.0 ** -24, 0.0])
    _, b = go(k_cast16, torch.tensor([3.3961e38]), ex=ex)
    bf_max = float(torch.tensor([0x7F7F], dtype=torch.int16).view(torch.bfloat16).double())
    check(b, [bf_max])
    if ex != "ref":
        assert h.dtype == torch.float32


@pytest.mark.semantics("SEM-CAST-5")
@pytest.mark.parametrize("ex", CPU)
def test_cast_to_16_bit_nan_bits(ex):
    # "in bfloat16 the top 16 bits of its float32 pattern with bit 6 set (the default NaN
    # 0x7FC00000 gives 0x7FC0), in float16 the sign, 0x7E00 and the top 10 fraction bits"
    x = tensor_from_bits([0x7FC00000, 0xFFC12345, 0x7F812345])
    h, b = go(k_cast16, x, ex=ex)
    # bf16: 0x7FC0, 0xFFC1, 0x7F81 | 0x40 = 0x7FC1; held in float32 as the 16 bit value
    assert bits32(b) == [0x7FC00000, 0xFFC10000, 0x7FC10000]
    # f16: 0x7E00, 0xFE09 (0x8000 | 0x7E00 | 0x412345 >> 13), 0x7E09 (0x7E00 | 0x012345 >> 13)
    assert bits32(h) == [0x7FC00000, 0xFFC12000, 0x7FC12000]


def k_cast_f32(x):
    return ops.cast(x, "f32")


@pytest.mark.semantics("SEM-CAST-6", "SEM-ELEM-7")
@pytest.mark.parametrize("ex", EXECS)
def test_cast_int_to_f32(ex):
    # "an int64 2^24 + 1 cast to float32 stays 16777217. The compiled float32 executor rounds to
    # float32 (16777216). Bool casts to 1.0 and 0.0"
    y = go(k_cast_f32, torch.tensor([2 ** 24 + 1], dtype=torch.int64), ex=ex)
    check(y, [16777217.0 if ex == "ref" else 16777216.0])
    check(go(k_cast_f32, torch.tensor([True, False]), ex=ex), [1.0, 0.0])


# ============================================================================ reductions

def k_sum_rows(x):
    return ops.sum(x, -1)


@pytest.mark.semantics("SEM-SUM-4")
@pytest.mark.parametrize("ex", EXECS)
def test_sum_order_and_spread(ex):
    # "the rows [2^60, 1, -2^60, 0] and [2^60, -2^60, 1, 0] sum to 0 and 1, and
    # [2^127, 2^127, -2^127, -2^127] sums to 0"; "[2^30, 2^-20, -2^30] keeps its 2^-20 exactly"
    x = torch.tensor([[2.0 ** 60, 1.0, -2.0 ** 60, 0.0],
                      [2.0 ** 60, -2.0 ** 60, 1.0, 0.0],
                      [2.0 ** 127, 2.0 ** 127, -2.0 ** 127, -2.0 ** 127],
                      [2.0 ** 30, 2.0 ** -20, -2.0 ** 30, 0.0]])
    check(go(k_sum_rows, x, ex=ex), [0.0, 1.0, 0.0, 2.0 ** -20])


@pytest.mark.semantics("SEM-SUM-5")
@pytest.mark.parametrize("ex", EXECS)
def test_sum_special_values(ex):
    # "any NaN term, or both +inf and -inf, gives NaN; otherwise any +inf gives +inf and any -inf
    # gives -inf. A zero total is +0.0, also when every term is -0.0. Subnormal terms add exactly"
    x = torch.tensor([[1.0, NAN, 2.0], [INF, -INF, 1.0], [INF, 1.0, -5.0], [-INF, 1.0, 9.0],
                      [-0.0, -0.0, -0.0], [MIN_SUB, MIN_SUB, MIN_SUB]])
    check(go(k_sum_rows, x, ex=ex), [NAN, NAN, INF, -INF, 0.0, 3 * MIN_SUB])


@pytest.mark.semantics("SEM-SUM-5")
@pytest.mark.parametrize("ex", CPU)
def test_sum_nan_is_default_quiet_nan(ex):
    # "The compiled CPU executor returns the NaN of a sum as the default quiet NaN 0x7FC00000"
    x = tensor_from_bits([0xFFC00123, 0x3F800000, 0x7F800000, 0xFF800000]).reshape(2, 2)
    assert bits32(go(k_sum_rows, x, ex=ex)) == [0x7FC00000, 0x7FC00000]


def _seq_sum(row):
    acc = 0.0
    for v in row:
        acc += v
    return acc


def _spread_rows(rows, n, seed):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(rows, n, generator=g, dtype=torch.float64)
    expo = torch.randint(-12, 13, (rows, n), generator=g).to(torch.float64)
    return (base * torch.pow(2.0, expo)).to(torch.float32)


@pytest.mark.semantics("SEM-SUM-3")
@pytest.mark.parametrize("ex", CPU)
def test_sum_is_one_float64_accumulator_in_index_order(ex):
    # "returns rnd32(S) for each output element: one float64 accumulator, the terms in index order"
    x = _spread_rows(6, 1001, seed=11)
    want = [f32(_seq_sum(r)) for r in x.double().tolist()]
    assert vals(go(k_sum_rows, x, ex=ex)) == want


def k_sum_02(y):
    return ops.sum(y, (0, 2))


def k_sum_12(y):
    return ops.sum(y, (1, 2))


@pytest.mark.semantics("SEM-REDUCE-4")
@pytest.mark.parametrize("ex", CPU)
def test_reduce_runs(ex):
    # "sum(y, dim=(1, 2)) of [6, 7, 9] is S over 63 terms rounded once, and sum(y, dim=(0, 2)) is
    # rnd32 of the sum over dim 0 of rnd32 of the sums over dim 2"
    y = _spread_rows(42, 9, seed=5).reshape(6, 7, 9)
    yd = y.double().tolist()
    want12 = [f32(_seq_sum([v for row in yd[i] for v in row])) for i in range(6)]
    assert vals(go(k_sum_12, y, ex=ex)) == want12
    inner = [[f32(_seq_sum(yd[i][j])) for j in range(7)] for i in range(6)]
    want02 = [f32(_seq_sum([inner[i][j] for i in range(6)])) for j in range(7)]
    assert vals(go(k_sum_02, y, ex=ex)) == want02


@pytest.mark.semantics("SEM-REDUCE-5", "SEM-SUM-3")
@pytest.mark.parametrize("ex", CPU)
def test_sum_row_bits_independent_of_batch(ex):
    # "an output element's bits do not depend on the size of the dims that are not reduced"
    x = _spread_rows(16, 300, seed=9)
    full = bits32(go(k_sum_rows, x, ex=ex))
    one = bits32(go(k_sum_rows, x[5:6].contiguous(), ex=ex))
    five = bits32(go(k_sum_rows, x[3:8].contiguous(), ex=ex))
    assert one == [full[5]] and five == full[3:8]


def k_sum_shapes(x):
    return ops.sum(x), ops.sum(x, [], True), ops.sum(x, -1, True), ops.sum(x, None, True)


@pytest.mark.semantics("SEM-REDUCE-1", "SEM-REDUCE-2")
@pytest.mark.parametrize("ex", EXECS)
def test_reduce_shapes(ex):
    # "None and an empty list or tuple reduce every dim (the result is 0 dim)"; "with keepdim=True
    # each reduced dim stays with size 1 (with dim None, every dim is 1)"
    a, b, c, d = go(k_sum_shapes, torch.ones(2, 3), ex=ex)
    assert tuple(a.shape) == () and tuple(b.shape) == (1, 1)
    assert tuple(c.shape) == (2, 1) and tuple(d.shape) == (1, 1)
    check(a, [6.0])


def k_sum_int(x):
    return ops.sum(x, -1)


@pytest.mark.semantics("SEM-SUM-1", "SEM-SUM-2", "SEM-SUM-8")
@pytest.mark.parametrize("ex", EXECS)
def test_sum_int_dtypes_and_empty(ex):
    # "An int32, int16, int8, uint8 or bool input gives int64"; "A sum over an empty dim is +0.0"
    y = go(k_sum_int, torch.tensor([[2 ** 31 - 1, 2 ** 31 - 1]], dtype=torch.int32), ex=ex)
    assert y.dtype == torch.int64 and y.cpu().tolist() == [2 ** 32 - 2]
    b = go(k_sum_int, torch.tensor([[True, True, False]]), ex=ex)
    assert b.dtype == torch.int64 and b.cpu().tolist() == [2]
    e = go(k_sum_rows, torch.zeros(3, 0), ex=ex)
    check(e, [0.0, 0.0, 0.0])


@pytest.mark.semantics("SEM-SUM-6")
@pytest.mark.parametrize("ex", EXECS)
def test_sum_overflow(ex):
    # "A float32 sum whose float64 value is past the largest float32 is returned as the infinity of
    # its sign"
    y = go(k_sum_rows, torch.tensor([[3e38, 3e38], [-3e38, -3e38]]), ex=ex)
    if ex == "ref":
        check(y, [2 * f32(3e38), -2 * f32(3e38)])
    else:
        check(y, [INF, -INF])


@pytest.mark.semantics("SEM-SUM-7")
def test_sum_float16_two_roundings():
    # "the float16 sum of [1, 2^-11, 2^-24] is 1.0"
    x = torch.tensor([[1.0, 2.0 ** -11, 2.0 ** -24]], dtype=torch.float16)
    y = run(k_sum_rows, x, executor="cpu16")
    assert y.dtype == torch.float16 and vals(y) == [1.0]


def k_mean_rows(x):
    return ops.mean(x, -1)


@pytest.mark.semantics("SEM-MEAN-3")
@pytest.mark.parametrize("ex", CPU)
def test_mean_two_roundings(ex):
    # "rnd32(rnd32(S) / n) in float32"
    x = _spread_rows(8, 777, seed=21)
    want = [f32(f32(_seq_sum(r)) / 777) for r in x.double().tolist()]
    assert vals(go(k_mean_rows, x, ex=ex)) == want


@pytest.mark.semantics("SEM-MEAN-2")
@pytest.mark.parametrize("ex", EXECS)
def test_mean_empty_is_nan(ex):
    # "A mean over an empty dim is 0 / 0 = NaN, on the reference and the compiled CPU executor"
    check(go(k_mean_rows, torch.zeros(2, 0), ex=ex), [NAN, NAN])


@pytest.mark.semantics("SEM-MEAN-4")
@pytest.mark.xfail(strict=True, reason="documented deviation BUG-RED-5")
def test_mean_does_not_overflow():
    # "the mean of [3e38, 3e38] is rnd32(3e38). Deviation: BUG-RED-5"
    y = run(k_mean_rows, torch.tensor([[3e38, 3e38]]), executor="cpu")
    check(y, [f32(3e38)])


def k_any_all(x):
    return ops.any(x, -1), ops.all(x, -1)


@pytest.mark.semantics("SEM-ANY-1")
@pytest.mark.parametrize("ex", EXECS)
def test_any_all(ex):
    # "NaN and infinities are True, +0.0 and -0.0 are False"; "any over an empty dim is False and
    # all is True"
    a, b = go(k_any_all, torch.tensor([[NAN, 0.0], [0.0, -0.0], [-INF, 1.0]]), ex=ex)
    assert a.dtype == torch.bool and a.cpu().tolist() == [True, False, True]
    assert b.cpu().tolist() == [False, False, True]
    a, b = go(k_any_all, torch.zeros(2, 0), ex=ex)
    assert a.cpu().tolist() == [False, False] and b.cpu().tolist() == [True, True]


def k_amax_amin(x):
    return ops.amax(x, -1), ops.amin(x, -1)


@pytest.mark.semantics("SEM-AMAX-3", "SEM-AMAX-4")
@pytest.mark.parametrize("ex", EXECS)
def test_amax_signed_zero(ex):
    # "the amax of a slice holding both zeros is +0 and the amin is -0, whatever their order"
    mx, mn = go(k_amax_amin, torch.tensor([[-0.0, 0.0], [0.0, -0.0], [-0.0, -0.0]]), ex=ex)
    check(mx, [0.0, 0.0, -0.0])
    check(mn, [-0.0, -0.0, -0.0])


@pytest.mark.semantics("SEM-AMAX-2")
@pytest.mark.parametrize("ex", EXECS)
def test_amax_first_nan_with_payload(ex):
    # "it is the first NaN of the slice in index order, with its sign and payload, on the reference
    # and the compiled CPU executor"
    x = tensor_from_bits([0x3F800000, 0xFFC00123, 0x7FC00456, 0x40000000]).reshape(1, 4)
    mx, mn = go(k_amax_amin, x, ex=ex)
    if ex == "ref":
        assert math.isnan(vals(mx)[0]) and nan_sign(mx, 0) == 1
        assert math.isnan(vals(mn)[0]) and nan_sign(mn, 0) == 1
    else:
        assert bits32(mx) == [0xFFC00123] and bits32(mn) == [0xFFC00123]


def k_cumsum(x):
    return ops.cumsum(x, -1)


@pytest.mark.semantics("SEM-CUMSUM-2", "SEM-CUMSUM-3")
@pytest.mark.parametrize("ex", EXECS)
def test_cumsum_order(ex):
    # "[2^60, 1, -2^60, 1] gives [2^60, 2^60, 0, 1]"
    x = torch.tensor([[2.0 ** 60, 1.0, -2.0 ** 60, 1.0]])
    check(go(k_cumsum, x, ex=ex), [2.0 ** 60, 2.0 ** 60, 0.0, 1.0])


@pytest.mark.semantics("SEM-CUMSUM-4")
@pytest.mark.parametrize("ex", EXECS)
def test_cumsum_specials(ex):
    # "a prefix of -0.0 terms is +0.0"; "From the first NaN of a row on, or from the point where
    # both infinities have been added, the prefix is NaN"
    x = torch.tensor([[-0.0, -0.0, 1.0], [INF, -INF, 1.0], [1.0, NAN, 2.0]])
    check(go(k_cumsum, x, ex=ex), [0.0, 0.0, 1.0, INF, NAN, NAN, 1.0, NAN, NAN])


@pytest.mark.semantics("SEM-CUMSUM-4")
@pytest.mark.parametrize("ex", CPU)
def test_cumsum_nan_bits(ex):
    # "inf + (-inf) gives the negative quiet NaN (0xFFC00000 in float32), and where the running sum
    # and the added term are both NaN the result is the added term's NaN, quieted ([NaN a, 1, NaN b]
    # gives [a, a, b])"
    x = tensor_from_bits([0x7FC00123, 0x3F800000, 0xFFC00456,
                          0x7F800000, 0xFF800000, 0x3F800000]).reshape(2, 3)
    assert bits32(go(k_cumsum, x, ex=ex)) == [0x7FC00123, 0x7FC00123, 0xFFC00456,
                                              0x7F800000, 0xFFC00000, 0xFFC00000]


@pytest.mark.semantics("SEM-CUMSUM-1")
@pytest.mark.parametrize("ex", EXECS)
def test_cumsum_int_gives_int64(ex):
    # "an integer or bool input gives int64"
    y = go(k_cumsum, torch.tensor([[2 ** 31 - 1, 1]], dtype=torch.int32), ex=ex)
    assert y.dtype == torch.int64 and y.cpu().tolist() == [[2 ** 31 - 1, 2 ** 31]]


def k_softmax(x):
    return ops.softmax(x, -1)


@pytest.mark.semantics("SEM-SOFTMAX-4")
@pytest.mark.parametrize("ex", EXECS)
def test_softmax_special_rows(ex):
    # "A row holding a NaN or +inf, or only -inf, is NaN in every element ... A -inf score among
    # finite ones gives 0. +0 and -0 are equal scores"
    x = torch.tensor([[1.0, NAN, 2.0], [1.0, INF, 2.0], [-INF, -INF, -INF],
                      [-INF, 0.0, 0.0], [0.0, -0.0, 0.0]])
    t = 1.0 / 3.0 if ex == "ref" else f32(1.0 / 3.0)
    check(go(k_softmax, x, ex=ex), [NAN] * 9 + [0.0, 0.5, 0.5, t, t, t])


def k_softmax_t0(x):
    return ops.softmax(x, -1, 0.0), ops.softmax(x, -1, -1.0)


@pytest.mark.semantics("SEM-SOFTMAX-1")
@pytest.mark.parametrize("ex", EXECS)
def test_softmax_temperature(ex):
    # "temperature 0 gives NaN rows and a negative temperature reverses the order"
    z, r = go(k_softmax_t0, torch.tensor([[1.0, 2.0, 3.0]]), ex=ex)
    check(z, [NAN, NAN, NAN])
    v = vals(r)
    assert v[0] > v[1] > v[2]


def k_softmax0(x):
    return ops.softmax(x), ops.log_softmax(x)


@pytest.mark.semantics("SEM-SOFTMAX-1", "SEM-LOG_SOFTMAX-1")
@pytest.mark.parametrize("ex", EXECS)
def test_softmax_zero_dim(ex):
    # "a 0 dim input gives 1.0"; "a 0 dim input gives 0.0"
    s, ls = go(k_softmax0, torch.tensor(-7.25), ex=ex)
    check(s, [1.0])
    check(ls, [0.0])


@pytest.mark.semantics("SEM-SOFTMAX-3")
@pytest.mark.parametrize("ex", CPU)
def test_softmax_within_one_ulp(ex):
    # "every element of the corpus is within 1 ulp of rnd32 of the reference"
    x = _spread_rows(8, 64, seed=4) * 0.01
    y = bits32(go(k_softmax, x, ex=ex))
    r = torch.softmax(x.double(), -1).to(torch.float32)
    for a, b in zip(y, as_bits(r)):
        assert abs(a - b) <= 1


def k_log_softmax(x):
    return ops.log_softmax(x, -1)


@pytest.mark.semantics("SEM-LOG_SOFTMAX-3")
@pytest.mark.parametrize("ex", EXECS)
def test_log_softmax_special_rows(ex):
    # "A row holding a NaN or +inf, or only -inf, is NaN; a -inf score among finite ones gives -inf"
    x = torch.tensor([[1.0, NAN, 2.0], [1.0, INF, 2.0], [-INF, -INF, -INF], [-INF, 0.0, 0.0]])
    y = vals(go(k_log_softmax, x, ex=ex))
    assert all(math.isnan(v) for v in y[:9])
    assert y[9] == -INF and y[10] == pytest.approx(-math.log(2.0), rel=1e-6)


@pytest.mark.semantics("SEM-LOG_SOFTMAX-3")
@pytest.mark.parametrize("ex", CPU)
def test_log_softmax_overflow_is_minus_inf(ex):
    # "the row [3.4e38, -3.4e38, 0, 1] gives -inf at element 1"
    y = vals(go(k_log_softmax, torch.tensor([[3.4e38, -3.4e38, 0.0, 1.0]]), ex=ex))
    assert y[1] == -INF and y[0] == 0.0


def k_layer_norm(x, b):
    return ops.layer_norm(x, 4, None, b)


@pytest.mark.semantics("SEM-LAYER_NORM-2")
@pytest.mark.parametrize("ex", EXECS)
def test_layer_norm_constant_row(ex):
    # "A constant row gives 0 (then bias)"
    x = torch.tensor([[3.0, 3.0, 3.0, 3.0], [-7.5, -7.5, -7.5, -7.5]])
    b = torch.tensor([1.0, -2.0, 0.25, 4.0])
    assert vals(go(k_layer_norm, x, b, ex=ex)) == [1.0, -2.0, 0.25, 4.0] * 2


def k_rms_norm(x):
    return ops.rms_norm(x, 3)


@pytest.mark.semantics("SEM-RMS_NORM-2")
@pytest.mark.parametrize("ex", EXECS)
def test_rms_norm_zero_row(ex):
    # "a zero row gives 0"
    assert vals(go(k_rms_norm, torch.zeros(2, 3), ex=ex)) == [0.0] * 6


# ============================================================================ contractions

def k_matmul(a, b):
    return a @ b


@pytest.mark.semantics("SEM-MATMUL-4")
@pytest.mark.parametrize("ex", CPU)
def test_matmul_float32_sequential_fma(ex):
    # "[2^60, -2^60, 1] sums to 1, [1, 2^60, -2^60] sums to 0 (the reference gives 1), and
    # 1 + 2^-24 + 2^-24 gives 1"
    a = torch.tensor([[2.0 ** 60, -2.0 ** 60, 1.0], [1.0, 2.0 ** 60, -2.0 ** 60],
                      [1.0, 2.0 ** -24, 2.0 ** -24]])
    b = torch.ones(3, 1)
    check(go(k_matmul, a, b, ex=ex), [1.0, 0.0, 1.0])


@pytest.mark.semantics("SEM-MATMUL-4", "SEM-MATMUL-3")
@disagree("SEM-MATMUL-4 says the reference gives 1 for [1, 2^60, -2^60], the reference gives 0; "
          "SEM-MATMUL-3 leaves the reference's sum order to the library")
def test_matmul_reference_cancellation():
    # "[1, 2^60, -2^60] sums to 0 (the reference gives 1)"
    a = torch.tensor([[1.0, 2.0 ** 60, -2.0 ** 60]])
    check(run(k_matmul, a, torch.ones(3, 1), executor="ref"), [1.0])


@pytest.mark.semantics("SEM-MATMUL-7")
@pytest.mark.parametrize("ex", CPU)
def test_matmul_zero_products_give_plus_zero(ex):
    # "A sum whose products are all ±0 is +0, never -0"
    a = torch.tensor([[-0.0, -0.0, -0.0], [1.0, 0.0, -0.0]])
    b = torch.tensor([[-0.0], [5.0], [3.0]])
    check(go(k_matmul, a, b, ex=ex), [0.0, 0.0])


@pytest.mark.semantics("SEM-MATMUL-7")
@pytest.mark.parametrize("ex", CPU)
def test_matmul_partial_overflow_stays_infinite(ex):
    # "A partial sum beyond the float32 range is ±inf and stays so (max + max - max gives +inf)"
    a = torch.tensor([[F32_MAX, F32_MAX, -F32_MAX]])
    check(go(k_matmul, a, torch.ones(3, 1), ex=ex), [INF])


@pytest.mark.semantics("SEM-MATMUL-8", "SEM-MATMUL-2")
@pytest.mark.parametrize("ex", EXECS)
def test_matmul_empty_inner_and_int(ex):
    # "An inner dim of size 0 is accepted: every entry of the result is +0"; "Integer operands are
    # accepted: the result is the exact integer product (int64 stays int64)"
    z = go(k_matmul, torch.zeros(2, 0), torch.zeros(0, 3), ex=ex)
    assert tuple(z.shape) == (2, 3)
    check(z, [0.0] * 6)
    a = torch.tensor([[2 ** 40, 3]], dtype=torch.int64)
    b = torch.tensor([[2 ** 20], [5]], dtype=torch.int64)
    y = go(k_matmul, a, b, ex=ex)
    assert y.dtype == torch.int64 and y.cpu().tolist() == [[2 ** 60 + 15]]


def k_linear(x, w, b):
    return ops.linear(x, w, b)


@pytest.mark.semantics("SEM-LINEAR-4", "SEM-LINEAR-3")
@pytest.mark.parametrize("ex", EXECS)
def test_linear_bias_after_float32_sum(ex):
    # "round_f32(S + bias[o]) with S the float32 sequential sum"; "(under TRUESTAR_CPU_ACC=float64
    # ... 1 + 2^-30 - 1 gives 2^-30)", so the float32 contract gives 0
    x = torch.tensor([[1.0, 2.0 ** -30]])
    w = torch.tensor([[1.0, 1.0]])
    b = torch.tensor([-1.0])
    check(go(k_linear, x, w, b, ex=ex), [2.0 ** -30 if ex == "ref" else 0.0])


def k_attention(q, k, v, m):
    return ops.attention(q, k, v, mask=m)


@pytest.mark.semantics("SEM-ATTENTION-5")
@pytest.mark.parametrize("ex", EXECS)
def test_attention_fully_masked_row_is_nan(ex):
    # "A query row whose every key is masked ... gives NaN in every entry of its output row"
    q = torch.tensor([[[0.5, -1.0], [1.0, 2.0]]])
    k = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    v = torch.tensor([[[3.0, 4.0], [5.0, 6.0]]])
    m = torch.tensor([[False, False], [True, True]])
    y = vals(go(k_attention, q, k, v, m, ex=ex))
    assert all(math.isnan(t) for t in y[:2])
    assert all(math.isfinite(t) for t in y[2:])


def k_maxpool_pair(x):
    return ops.max_pool2d(x, (1, 2))


def k_maxpool_pad(x):
    return ops.max_pool2d(x, 3, 1, 1)


@pytest.mark.semantics("SEM-MAX_POOL2D-4", "SEM-MAX_POOL2D-3", "SEM-MAX_POOL2D-2")
@pytest.mark.parametrize("ex", EXECS)
def test_max_pool_zero_tie_nan_and_padding(ex):
    # "a window whose largest values are +0 and -0 gives +0 whatever their order"; "A NaN anywhere
    # in a window gives NaN"; "a window of -inf inputs gives -inf"
    x = torch.tensor([[[[0.0, -0.0]], [[-0.0, 0.0]], [[NAN, 1.0]], [[-0.0, -0.0]]]])
    check(go(k_maxpool_pair, x, ex=ex), [0.0, 0.0, NAN, -0.0])
    check(go(k_maxpool_pad, torch.full((1, 1, 1, 1), -INF), ex=ex), [-INF])


@pytest.mark.semantics("SEM-MAX_POOL2D-3")
@pytest.mark.parametrize("ex", CPU)
def test_max_pool_nan_canonical(ex):
    # "The compiled CPU executor stores it as the canonical quiet NaN 0x7FC00000"
    x = tensor_from_bits([0xFFC00123, 0x3F800000]).reshape(1, 1, 1, 2)
    assert bits32(go(k_maxpool_pair, x, ex=ex)) == [0x7FC00000]


def k_amaxpool(x):
    return ops.adaptive_max_pool2d(x, 1)


@pytest.mark.semantics("SEM-ADAPTIVE_MAX_POOL2D-2")
@pytest.mark.parametrize("ex", CPU)
def test_adaptive_max_pool_first_nan_kept(ex):
    # "returns, bit for bit, the first maximal element in row major order with NaN counting as the
    # largest ..., so the payload and sign of the first NaN are kept"
    x = tensor_from_bits([0x3F800000, 0xFFC00123, 0x7FC00456, 0x40000000]).reshape(1, 1, 2, 2)
    assert bits32(go(k_amaxpool, x, ex=ex)) == [0xFFC00123]


# ============================================================================ indexing, ordering

def k_argmax_argmin(x):
    return ops.argmax(x, -1), ops.argmin(x, -1)


@pytest.mark.semantics("SEM-ARGMAX-2", "SEM-ARGMAX-3", "SEM-ARGMAX-5")
@pytest.mark.parametrize("ex", EXECS)
def test_argmax_ties_and_nan(ex):
    # "the smallest index among the entries equal to the extreme wins"; "-0 and +0 are equal, so the
    # first zero wins"; "NaN counts as the extreme for both ops"; "+inf and -inf are ordinary values"
    x = torch.tensor([[3.0, 1.0, 3.0, 1.0], [-0.0, 0.0, -0.0, 0.0], [1.0, NAN, 5.0, NAN],
                      [INF, -INF, INF, -INF]])
    mx, mn = go(k_argmax_argmin, x, ex=ex)
    assert mx.dtype == torch.int64
    assert mx.cpu().tolist() == [0, 0, 1, 0]
    assert mn.cpu().tolist() == [1, 0, 1, 1]


def k_argmax_none(x):
    return ops.argmax(x)


@pytest.mark.semantics("SEM-ARGMAX-1")
@pytest.mark.parametrize("ex", EXECS)
def test_argmax_flat_and_rank0(ex):
    # "With dim=None it is the index into the row major flattened tensor, of shape ()"; "A rank 0
    # input gives 0"
    y = go(k_argmax_none, torch.tensor([[1.0, 9.0], [9.0, 0.0]]), ex=ex)
    assert tuple(y.shape) == () and int(y) == 1
    assert int(go(k_argmax_none, torch.tensor(4.0), ex=ex)) == 0


def k_sort_both(x):
    return ops.sort(x), ops.sort(x, -1, True)


@pytest.mark.semantics("SEM-SORT-2", "SEM-SORT-3", "SEM-SORT-4")
@pytest.mark.parametrize("ex", EXECS)
def test_sort_stable_nan_largest(ex):
    # "stable in both directions ... (descending is not the reverse of ascending). -0 and +0 compare
    # equal, so they stay in input order"; "NaN sorts as the largest value ... NaNs keep their input
    # order among themselves"
    x = torch.tensor([1.0, -0.0, 0.0, NAN, INF, 1.0, NAN])
    (av, ai), (dv, di) = go(k_sort_both, x, ex=ex)
    assert ai.dtype == torch.int64
    assert ai.cpu().tolist() == [1, 2, 0, 5, 4, 3, 6]
    assert di.cpu().tolist() == [3, 6, 4, 0, 5, 1, 2]
    check(av, [-0.0, 0.0, 1.0, 1.0, INF, NAN, NAN])
    check(dv, [NAN, NAN, INF, 1.0, 1.0, -0.0, 0.0])


def k_topk(x):
    return ops.topk(x, 2), ops.topk(x, 2, -1, False), ops.topk(x, 0)


@pytest.mark.semantics("SEM-TOPK-2", "SEM-TOPK-3", "SEM-TOPK-1")
@pytest.mark.parametrize("ex", EXECS)
def test_topk_nan_and_ties(ex):
    # "with largest=False a NaN is selected only when k exceeds the number of non NaN entries";
    # "Among equal values the smaller index comes first"; "k = 0 gives empty results"
    x = torch.tensor([NAN, 3.0, 1.0, 1.0])
    (v1, i1), (v2, i2), (v0, i0) = go(k_topk, x, ex=ex)
    assert i1.cpu().tolist() == [0, 1]
    check(v1, [NAN, 3.0])
    assert i2.cpu().tolist() == [2, 3]
    check(v2, [1.0, 1.0])
    assert v0.numel() == 0 and i0.numel() == 0


def k_gather_flip(x, i):
    return ops.gather(x, 0, i), ops.flip(x, 0)


@pytest.mark.semantics("SEM-INDEXING-1", "SEM-GATHER-1")
@pytest.mark.parametrize("ex", CPU)
def test_gather_keeps_nan_bits(ex):
    # "the index steps (gather, ...) ... keep a NaN's sign and payload"
    x = tensor_from_bits([0x80000000, 0x00000001, 0x7FC00123, 0xFFC00456])
    i = torch.tensor([3, 2, 1, 0, 0], dtype=torch.int64)
    g, _ = go(k_gather_flip, x, i, ex=ex)
    assert bits32(g) == [0xFFC00456, 0x7FC00123, 0x00000001, 0x80000000, 0x80000000]


@pytest.mark.semantics("SEM-INDEXING-1")
@pytest.mark.parametrize("ex", CPU)
@disagree("SEM-INDEXING-1 says compiled CPU flip stores every NaN as 0x7FC00000; "
          "flip of a 1 dim float32 tensor returned 0xFFC00456 and 0x7FC00123 unchanged")
def test_flip_stores_canonical_nan(ex):
    # "flip, cat and masked_fill run as Truestar elementwise kernels, which store every NaN as the
    # canonical quiet NaN 0x7FC00000"
    x = tensor_from_bits([0x80000000, 0x00000001, 0x7FC00123, 0xFFC00456])
    i = torch.tensor([3, 2, 1, 0, 0], dtype=torch.int64)
    _, f = go(k_gather_flip, x, i, ex=ex)
    assert bits32(f) == [0x7FC00000, 0x7FC00000, 0x00000001, 0x80000000]


def k_gather(x, i):
    return ops.gather(x, 0, i)


@pytest.mark.semantics("SEM-INDEXING-3", "SEM-INDEXING-4", "SEM-GATHER-2")
@pytest.mark.parametrize("ex", EXECS)
def test_gather_negative_index_refused(ex):
    # "gather: [0, n)"; "On the reference the error is a plain IRError"; "The first call of a
    # compiled program raises SentinelError TS504 for a bad index too"
    x = torch.tensor([1.0, 2.0, 3.0])
    with raises_code("IRError" if ex == "ref" else "TS504"):
        go(k_gather, x, torch.tensor([0, -1], dtype=torch.int64), ex=ex)


def k_index_select(x, i):
    return ops.index_select(x, 0, i)


@pytest.mark.semantics("SEM-INDEX_SELECT-2", "SEM-INDEX_SELECT-1")
@pytest.mark.parametrize("ex", EXECS)
def test_index_select_negative_counts_from_end(ex):
    # "Index entries lie in [-n, n); a negative entry counts from the end"; "repeats allowed"
    x = torch.tensor([10.0, 20.0, 30.0])
    check(go(k_index_select, x, torch.tensor([-1, 0, -3, -1], dtype=torch.int64), ex=ex),
          [30.0, 10.0, 10.0, 30.0])


def k_index_copy(x, i, s):
    return ops.index_copy(x, 0, i, s)


@pytest.mark.semantics("SEM-INDEX_COPY-3", "SEM-INDEXING-3")
@pytest.mark.parametrize("ex", EXECS)
def test_index_copy_repeated_position_refused(ex):
    # "Two entries naming the same position after the wrap (2 and -1 of a dim of size 3 ...) are
    # refused"
    x = torch.zeros(3)
    with raises_code("IRError" if ex == "ref" else "TS504"):
        go(k_index_copy, x, torch.tensor([2, -1], dtype=torch.int64), torch.ones(2), ex=ex)


@pytest.mark.semantics("SEM-INDEX_COPY-1", "SEM-INDEX_COPY-2")
@pytest.mark.parametrize("ex", EXECS)
def test_index_copy_negative_index(ex):
    # "out.select(dim, index[j]) = src.select(dim, j)"; "a negative entry counts from the end"
    x = torch.tensor([1.0, 2.0, 3.0])
    y = go(k_index_copy, x, torch.tensor([-1, 0], dtype=torch.int64), torch.tensor([7.0, 8.0]), ex=ex)
    check(y, [8.0, 2.0, 7.0])
    assert x.tolist() == [1.0, 2.0, 3.0]


def k_masked_fill_int(x, m):
    return ops.masked_fill(x, m, -1.5)


@pytest.mark.semantics("SEM-MASKED_FILL-4", "SEM-MASKED_FILL-2")
@pytest.mark.parametrize("ex", EXECS)
def test_masked_fill_int_tensor_float_value(ex):
    # "a float value written into an integer tensor is truncated toward zero"; "a non bool mask
    # counts as true where it is nonzero"
    x = torch.tensor([5, 6, 7], dtype=torch.int64)
    m = torch.tensor([NAN, 0.0, 2.0])
    y = go(k_masked_fill_int, x, m, ex=ex)
    assert y.dtype == torch.int64 and y.cpu().tolist() == [-1, 6, -1]


def k_chunk(x):
    return ops.chunk(x, 4)


@pytest.mark.semantics("SEM-CHUNK-2")
@pytest.mark.parametrize("ex", EXECS)
def test_chunk_fewer_pieces(ex):
    # "6 in 4 chunks gives 3 pieces of 2"
    parts = go(k_chunk, torch.arange(6, dtype=torch.float32), ex=ex)
    assert [tuple(p.shape) for p in parts] == [(2,), (2,), (2,)]


def k_slices(x):
    return x[2:100], x[-2:], x[4:1], x[::2]


@pytest.mark.semantics("SEM-SUBSCRIPT-2")
@pytest.mark.parametrize("ex", EXECS)
def test_slices_follow_python(ex):
    # "bounds are clamped to [0, n], a negative bound counts from the end, and an empty range gives a
    # dim of size 0"
    a, b, c, d = go(k_slices, torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]), ex=ex)
    check(a, [2.0, 3.0, 4.0])
    check(b, [3.0, 4.0])
    assert c.numel() == 0
    check(d, [0.0, 2.0, 4.0])


# ------------------------------------------------------------------------------- creation

def k_full_f32():
    return (ops.full([1], 16777217.0), ops.full([1], 1e-46), ops.full([1], -1e-46),
            ops.full([1], 1.4e-45), ops.full([1], 1e39))


@pytest.mark.semantics("SEM-FULL-2", "SEM-FULL-1", "SEM-FULL-6")
@pytest.mark.parametrize("ex", EXECS)
def test_full_rounding(ex):
    # "2**24 + 1 gives 2**24, 1e-46 gives +0 and -1e-46 gives -0, 1.4e-45 gives the smallest
    # subnormal"; "The reference holds a float value as the exact Python number in float64"; "a
    # finite constant beyond the executor dtype's range ... becomes the largest finite value"
    outs = go(k_full_f32, ex=ex)
    got = [vals(t)[0] for t in outs]
    if ex == "ref":
        want = [16777217.0, 1e-46, -1e-46, 1.4e-45, 1e39]
    else:
        want = [16777216.0, 0.0, -0.0, MIN_SUB, F32_MAX]
    for g, w in zip(got, want):
        assert g == w and sign(g) == sign(w), (got, want)


def k_full_like(x):
    return ops.full_like(x, -1.5)


@pytest.mark.semantics("SEM-FULL_LIKE-1")
@pytest.mark.parametrize("ex", EXECS)
def test_full_like_int_truncates(ex):
    # "A float value for an integer x is truncated toward zero (-1.5 gives -1)"
    y = go(k_full_like, torch.tensor([4, 5], dtype=torch.int32), ex=ex)
    assert y.dtype == torch.int32 and y.cpu().tolist() == [-1, -1]


def k_arange():
    return (ops.arange(-2.5, 2, 1.25), ops.arange(16777217.0, 16777218.0, 1.0, "f32"),
            ops.arange(0.0, 1.0, 0.3, "f32"), ops.arange(5, 5))


@pytest.mark.semantics("SEM-ARANGE-1", "SEM-ARANGE-2", "SEM-ARANGE-3")
@pytest.mark.parametrize("ex", EXECS)
def test_arange(ex):
    # "arange(-2.5, 2, 1.25) is [-2, -1, 0, 1]"; "16777217 gives 16777216 in float32"; "The length is
    # max(0, ceil((end - start) / step)); start == end gives an empty tensor"
    a, b, c, d = go(k_arange, ex=ex)
    assert a.dtype == torch.int64 and a.cpu().tolist() == [-2, -1, 0, 1]
    check(b, [16777217.0 if ex == "ref" else 16777216.0])
    assert c.numel() == 4 and d.numel() == 0


# ============================================================================ random

def k_rand():
    return ops.rand([4096], key=7)


@pytest.mark.semantics("SEM-RAND-2", "SEM-RAND-4", "SEM-RANDOM-4")
def test_rand_grid_range_and_executor_agreement():
    # "the value is (h >> (64 - p)) * 2**-p ... every value is a multiple of 2**-p"; "lies in [0, 1)";
    # "the same bits on ... the float64 reference interpreter ... and the compiled CPU executor"
    r = run(k_rand, executor="ref")
    c = run(k_rand, executor="cpu")
    rv, cv = vals(r), vals(c)
    assert rv == cv
    assert all(0.0 <= v < 1.0 and (v * 2 ** 24).is_integer() for v in cv)


@pytest.mark.semantics("SEM-RANDOM-5", "SEM-RANDOM-1")
def test_rand_flat_index_and_key_pattern():
    # "rand([2, 3]) flattened equals rand([6]), a shorter draw is a prefix of a longer one";
    # "-1 and 2**64 - 1 are the same key"
    a = ops.rand([2, 3], key=5, name="s").flatten()
    b = ops.rand([6], key=5, name="s")
    c = ops.rand([4], key=5, name="s")
    assert as_bits(a) == as_bits(b) and as_bits(c) == as_bits(b)[:4]
    assert as_bits(ops.rand([8], key=-1, name="s")) == as_bits(ops.rand([8], key=2 ** 64 - 1, name="s"))


@pytest.mark.semantics("SEM-RANDN-3", "SEM-RANDINT-2", "SEM-BERNOULLI-2")
def test_random_ranges():
    # "|z| is at most 8.29236125946045 (float32)"; "in [low, high - 1]"; "p = 0 is never True, p = 1
    # is always True"
    z = ops.randn([200000], key=3, name="z")
    assert bool(torch.isfinite(z).all()) and float(z.abs().max()) <= 8.29236125946045
    r = ops.randint(3, 10, [20000], key=2, name="r")
    assert int(r.min()) >= 3 and int(r.max()) <= 9
    assert not bool(ops.bernoulli([5000], p=0.0, key=1, name="b").any())
    assert bool(ops.bernoulli([5000], p=1.0, key=1, name="b").all())


@pytest.mark.semantics("SEM-RANDINT-1")
def test_randint_full_int32_span_refused():
    # "the full int32 range [-2**31, 2**31) is refused (span 2**32)"; "ValueError eagerly"
    with raises_code("ValueError"):
        ops.randint(-2 ** 31, 2 ** 31, [4], dtype="i32", key=1, name="r")


def k_dropout(x):
    return ops.dropout(x, 0.5, True, key=11)


@pytest.mark.semantics("SEM-DROPOUT-2")
@pytest.mark.parametrize("ex", EXECS)
def test_dropout_zero_signs(ex):
    # "Dropped entries are +0.0 for every x, NaN and -0.0 included; kept entries follow IEEE rules
    # (a NaN keeps its payload, -0.0 stays -0.0 ...)"
    x = torch.cat([torch.full((1000,), -0.0), torch.full((1000,), NAN)])
    y = vals(go(k_dropout, x, ex=ex))
    neg = pos = nans = 0
    for i, v in enumerate(y):
        if i < 1000:
            assert v == 0.0
            neg += sign(v)
            pos += 1 - sign(v)
        else:
            assert math.isnan(v) or (v == 0.0 and sign(v) == 0)
            nans += math.isnan(v)
    assert neg > 0 and pos > 0 and 0 < nans < 1000


def k_multinomial(w):
    return ops.multinomial(w, 64, 3)


@pytest.mark.semantics("SEM-MULTINOMIAL-2", "SEM-MULTINOMIAL-3")
@pytest.mark.parametrize("ex", EXECS)
def test_multinomial_zero_weight_never_drawn(ex):
    # "a zero weight is never drawn"; "The eager op, the reference and the compiled CPU executor ...
    # return the same indices"
    w = torch.tensor([0.0, 1.0, 0.0, 3.0, 0.0])
    y = go(k_multinomial, w, ex=ex)
    assert y.dtype == torch.int64 and tuple(y.shape) == (64,)
    assert set(y.cpu().tolist()) <= {1, 3}
    assert y.cpu().tolist() == ops.multinomial(w, 64, 3).tolist()


def k_top_p(x):
    return ops.top_p_filter(x, 0.9)


@pytest.mark.semantics("SEM-TOP_P_FILTER-3")
@pytest.mark.parametrize("ex", EXECS)
def test_top_p_nan_rows_unchanged(ex):
    # "A row of all -inf, or a row holding NaN or +inf, has NaN probabilities, so nothing is removed
    # and the row is returned unchanged"
    x = torch.tensor([[-INF, -INF, -INF, -INF], [1.0, NAN, 2.0, 3.0], [1.0, INF, 2.0, 0.5]])
    check(go(k_top_p, x, ex=ex), [-INF] * 4 + [1.0, NAN, 2.0, 3.0] + [1.0, INF, 2.0, 0.5])


def k_debug(x):
    return ops.debug_print(x, "fresh")


@pytest.mark.semantics("SEM-DEBUG_PRINT-1")
@pytest.mark.parametrize("ex", CPU)
def test_debug_print_keeps_bits(ex):
    # "compiled and on the reference the same bits (NaN payloads, signed zeros, subnormals and
    # infinities kept)"
    x = tensor_from_bits([0x7FC00123, 0x80000000, 0x00000001, 0xFF800000])
    assert bits32(go(k_debug, x, ex=ex)) == [0x7FC00123, 0x80000000, 0x00000001, 0xFF800000]


# ============================================================================ order free sums

def _osum_exec():
    from truestar.compiler import CompiledExecutor
    return CompiledExecutor("cpu", "float32", policy_invariant=True)


def k_osum(x):
    return ops.sum(x, -1)


@pytest.mark.semantics("SEM-OSUM-1", "SEM-OSUM-2")
def test_osum_permutation_and_specials():
    # "Its bits are the same for every permutation of the terms"; "any NaN, or both infinities, gives
    # the default NaN 0x7FC00000 ... A zero total is +0.0, also for all -0.0 terms"
    ex = _osum_exec()
    x = _spread_rows(4, 200, seed=17)
    perm = torch.randperm(200, generator=torch.Generator().manual_seed(1))
    a = native_on(k_osum, ex, x)(x)
    b = native_on(k_osum, ex, x)(x[:, perm].contiguous())
    assert bits32(a) == bits32(b)
    s = tensor_from_bits([0xFFC00123, 0x3F800000, 0x7F800000, 0xFF800000,
                          0x80000000, 0x80000000, 0x7F800000, 0x3F800000]).reshape(4, 2)
    assert bits32(native_on(k_osum, ex, s)(s)) == [0x7FC00000, 0x7FC00000, 0x00000000, 0x7F800000]


@pytest.mark.semantics("SEM-OSUM-3")
def test_osum_cancellation_warns():
    # "the osum of [2^60, -2^60, 1, 0] ... is 0"; "A sum that cancels below the grid is returned
    # within its bound and warns with TS212"
    ex = _osum_exec()
    x = torch.tensor([[2.0 ** 60, -2.0 ** 60, 1.0, 0.0]])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        y = native_on(k_osum, ex, x)(x)
    check(y, [0.0])
    assert any("TS212" in f"{type(w.message).__name__} {w.message}" or
               "OsumCancellation" in type(w.message).__name__ for w in rec)


# ============================================================================ 16 bit executors

@pytest.mark.semantics("SEM-ELEM-8")
@pytest.mark.parametrize("name,dt", [("cpu16", torch.float16), ("cpubf16", torch.bfloat16)])
def test_16_bit_add_and_sqrt_rounded_once(name, dt):
    # "+, -, *, /, sqrt and abs of 16 bit values give the float64 reference rounded once to the
    # executor dtype"
    a = torch.linspace(0.01, 50.0, 400, dtype=torch.float64).to(dt)
    b = torch.linspace(-3.3, 7.7, 400, dtype=torch.float64).to(dt)
    y = run(k_add, a, b, executor=name)
    assert y.dtype == dt
    assert as_bits(y) == as_bits((a.double() + b.double()).to(dt))
    s = run(k_sqrt, a, executor=name)
    assert as_bits(s) == as_bits(torch.sqrt(a.double()).to(dt))


# ============================================================================ refusals

def k_mean_all(x):
    return ops.mean(x)


def k_sum_twice(x):
    return ops.sum(x, [1, -1])


def k_amax_empty(x):
    return ops.amax(x, 1)


def k_cast_bad(x):
    return ops.cast(x, "f17")


def k_permute_bad(x):
    return ops.permute(x, (0, 0))


def k_topk_big(x):
    return ops.topk(x, 4)


def k_arange_step0():
    return ops.arange(0, 5, 0)


def k_full_float_int():
    return ops.full([2], 2.0, "i64")


def k_bcast(a, b):
    return a + b


REFUSALS = [
    # "an integer or bool input raises FrontendShapeError (code shape_mismatch ...)"
    ("SEM-MEAN-1", k_mean_all, (torch.ones(3, dtype=torch.int64),), "shape_mismatch"),
    # "A dim named twice in a dim list ([1, -1] on a rank 2 input) raises FrontendShapeError"
    ("SEM-REDUCE-3", k_sum_twice, (torch.ones(2, 3),), "FrontendShapeError"),
    # "A reduction over a dim of size 0 raises FrontendShapeError (code shape_mismatch ...)"
    ("SEM-AMAX-1", k_amax_empty, (torch.ones(2, 0),), "shape_mismatch"),
    # "an integer tensor raises FrontendError with code type_error"
    ("SEM-EXPM1-1", k_expm1, (torch.ones(3, dtype=torch.int64),), "type_error"),
    # "abs of a bool tensor raises FrontendShapeError at trace time"
    ("SEM-ABS-3", k_abs, (torch.ones(3, dtype=torch.bool),), "FrontendShapeError"),
    # "An unknown name raises FrontendError (code type_error, TS2191)"
    ("SEM-CAST-1", k_cast_bad, (torch.ones(3),), "TS2191"),
    # "dims that is not a permutation of the rank (a repeated dim ...)"
    ("SEM-PERMUTE-2", k_permute_bad, (torch.ones(2, 2),), "FrontendShapeError"),
    # "k larger than the dim or negative ... (FrontendShapeError)"
    ("SEM-TOPK-5", k_topk_big, (torch.ones(3),), "FrontendShapeError"),
    # "A step of 0 is refused with FrontendShapeError when translated"
    ("SEM-ARANGE-4", k_arange_step0, (), "FrontendShapeError"),
    # "a Python float value (2.0 included) for an integer or bool dtype" -> type_error
    ("SEM-FULL-4", k_full_float_int, (), "type_error"),
    # "Shapes that do not broadcast raise FrontendShapeError (code shape_mismatch) at trace time"
    ("SEM-ELEM-1", k_bcast, (torch.ones(3), torch.ones(4)), "shape_mismatch"),
]


@pytest.mark.parametrize("ex", EXECS)
@pytest.mark.parametrize("rule,fn,inputs,code", [
    pytest.param(r, f, i, c, marks=pytest.mark.semantics(r), id=r) for r, f, i, c in REFUSALS])
def test_refusals(rule, fn, inputs, code, ex):
    with raises_code(code):
        go(fn, *inputs, ex=ex)


@pytest.mark.semantics("SEM-ELEM-1")
@pytest.mark.parametrize("ex", EXECS)
def test_broadcast_zero_size(ex):
    # "A dim of size 0 is allowed and gives an empty result"
    y = go(k_bcast, torch.ones(0, 3), torch.ones(1, 3), ex=ex)
    assert tuple(y.shape) == (0, 3)
