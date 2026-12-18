"""Conformance corpus: inputs on which other compilers and kernel libraries were reported to return
wrong results, as regression cases of docs/SEMANTICS.md (ROADMAP 04-43).

Each case states the input and the exact result the rules give, and runs it on the float64 reference
and the compiled CPU executor. Where the rules fix the bits, the bits are compared; where they bound
the result, the bound is checked. Nothing here reproduces another project's code: a case is only an
input and its expected result, written from the rules.

The classes of wrong result covered (one comment per case says which):

* a fused softmax that overflows or gives NaN on large, equal or masked scores;
* a split or float32 running sum that drops small terms of a long row;
* abs of a negative zero or a negative NaN that keeps the sign;
* a square root that is not correctly rounded, or whose bits depend on the vector path;
* a scaled sum (a + alpha b) in bfloat16 whose bits depend on the tensor length or position;
* a matrix product over a long inner dim that reads past its operands;
* a product whose row bits depend on the batch size, and a scaled bias left unscaled after fusion;
* a convolution with a tall filter wrong at some batch sizes, or with a non contiguous weight;
* a layer norm of a constant row that is not zero;
* expm1 (and so elu) that returns 0 for tiny negative inputs;
* a fused abs(x) / mean(x) farther from float64 than the rules allow;
* exp near the top of the float32 range that turns infinite on a vector path.

On a machine with CUDA every executor parametrized case also runs on the compiled CUDA executor
(float32). Its first run (A10G, 2026-12-16) found one: the long inner dim product chose a K split
above the largest its launch accepts (TS2212), fixed in triton_backend._small_m_config.

Owed (need hardware this file does not run on): the same classes through the Metal executor, and
the cases that exist only on a GPU (a while loop mixing int32 and bfloat16, device to host float64
copies that write nothing).
"""

from __future__ import annotations

import math

import pytest
import torch

import semharness as sh
import truestar
from truestar import Tensor, ops

INF = math.inf
EXECS = ["ref", "cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def bits32(t: torch.Tensor) -> list:
    return sh.as_bits(t.float())


def f32(x) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float32)


# ----------------------------------------------------------------------------- softmax


def softmax_last(x):
    return ops.softmax(x, -1)


@pytest.mark.semantics("SEM-SOFTMAX-3", "SEM-SOFTMAX-4")
@pytest.mark.parametrize("ex", EXECS)
def test_softmax_of_large_equal_and_masked_scores_is_exact(ex):
    """Large equal scores (a softmax without the max subtracted overflows to NaN), scores past the
    float32 exp range, -inf masks and signed zeros: every result is 0, 1/4, 1/2 or 1 exactly."""
    big = 3.0e38
    x = f32([[100.0, 100.0, 100.0, 100.0],
             [88.75, 88.75, -INF, -INF],
             [-INF, 0.0, -INF, -INF],
             [-big, 0.0, -big, -big],
             [1.0e30, 1.0e30, 1.0e30, 1.0e30],
             [-0.0, 0.0, -0.0, 0.0]])
    want = f32([[0.25] * 4, [0.5, 0.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                [0.25] * 4, [0.25] * 4])
    got = sh.run(softmax_last, x, executor=ex)
    assert bits32(got) == bits32(want)


@pytest.mark.semantics("SEM-SOFTMAX-4")
@pytest.mark.parametrize("ex", EXECS)
def test_softmax_of_a_fully_masked_row_is_nan(ex):
    got = sh.run(softmax_last, f32([[-INF, -INF, -INF], [0.0, 1.0, 2.0]]), executor=ex)
    assert bool(torch.isnan(got[0]).all()) and bool(torch.isfinite(got[1]).all())


# ----------------------------------------------------------------------------- sum


def sum_last(x):
    return ops.sum(x, -1)


@pytest.mark.semantics("SEM-SUM-3")
@pytest.mark.parametrize("ex", EXECS)
def test_small_terms_after_a_large_one_are_kept(ex):
    """2^24 then 1000 ones: a float32 running sum stays at 2^24; the rule gives 2^24 + 1000, which
    float32 holds exactly. A row that cancels to 1 gives 1."""
    x = torch.ones(2, 1001, dtype=torch.float32)
    x[0, 0] = 2.0 ** 24
    x[1, :] = 0.0
    x[1, 0], x[1, 1], x[1, 2] = 1.0e8, 1.0, -1.0e8
    got = sh.run(sum_last, x, executor=ex)
    assert bits32(got) == bits32(f32([2.0 ** 24 + 1000, 1.0]))


@pytest.mark.semantics("SEM-SUM-3")
@pytest.mark.parametrize("ex", EXECS)
def test_a_long_row_of_ones_sums_exactly(ex):
    """65537 ones in one row (a split reduction that loses its last block, or a float16 partial, does
    not give 65537)."""
    got = sh.run(sum_last, torch.ones(1, 65537, dtype=torch.float32), executor=ex)
    assert bits32(got) == bits32(f32([65537.0]))


@pytest.mark.semantics("SEM-SUM-5")
@pytest.mark.parametrize("ex", EXECS)
def test_a_sum_of_negative_zeros_is_positive_zero(ex):
    got = sh.run(sum_last, f32([[-0.0] * 5]), executor=ex)
    assert bits32(got) == [0]


# ----------------------------------------------------------------------------- abs


def absolute(x):
    return ops.abs(x)


@pytest.mark.semantics("SEM-ABS-2")
@pytest.mark.parametrize("ex", EXECS)
def test_abs_clears_the_sign_of_zero_nan_infinity_and_subnormals(ex):
    x = sh.tensor_from_bits([0x80000000, 0xFFC00001, 0xFF800000, 0x80000001, 0x807FFFFF, 0xBF800000])
    got = bits32(sh.run(absolute, x, executor=ex))
    assert got[0] == 0x00000000                         # abs(-0.0) is +0.0
    assert got[1] & 0x80000000 == 0 and (got[1] & 0x7F800000) == 0x7F800000 and got[1] & 0x7FFFFF
    assert got[2:] == [0x7F800000, 0x00000001, 0x007FFFFF, 0x3F800000]


# ----------------------------------------------------------------------------- sqrt


def root(x):
    return ops.sqrt(x)


def _positive_words(n, seed):
    import random
    rng = random.Random(seed)
    us = [1, 2, 0x007FFFFF, 0x00800000, 0x7F7FFFFF, 0x3F800000, 0x40000000]
    us += [rng.randrange(1, 0x7F800000) for _ in range(n - len(us))]
    return sh.tensor_from_bits(us)


@pytest.mark.semantics("SEM-ELEM-5", "SEM-ELEM-10")
def test_sqrt_is_correctly_rounded_and_its_bits_do_not_depend_on_the_length():
    """Correct rounding: the float64 root rounded once to float32 (a double rounding of a square root
    from float64 to float32 is never wrong). The same elements in a shorter tensor (the scalar tail of
    a vector loop) give the same bits."""
    x = _positive_words(203, 7)
    want = bits32(torch.sqrt(x.double()).float())
    got = bits32(sh.run(root, x, executor="cpu"))
    assert got == want
    for n in (1, 3, 9):
        assert bits32(sh.run(root, x[:n].clone(), executor="cpu")) == want[:n]


# ----------------------------------------------------------------------------- scaled add, bfloat16


@pytest.mark.semantics("SEM-ELEM-8", "SEM-ELEM-10")
def test_bfloat16_scaled_add_bits_do_not_depend_on_length_or_position():
    """a + 0.3 b in bfloat16: each element's bits are the same in a tensor of any length and at any
    position (a vector body and a scalar tail that round the scale differently disagree)."""
    @truestar.native(executor=sh.executor("cpubf16"))
    def scaled_add(a: Tensor["N", "bf16"], b: Tensor["N", "bf16"]) -> Tensor["N", "bf16"]:
        return a + b * 0.3

    g = torch.Generator().manual_seed(3)
    a = (torch.randn(37, generator=g) * 50).to(torch.bfloat16)
    b = (torch.randn(37, generator=g) * 50).to(torch.bfloat16)
    full = sh.as_bits(scaled_add(a, b))
    for n in (1, 2, 7, 8, 9, 16, 17):
        assert sh.as_bits(scaled_add(a[:n].clone(), b[:n].clone())) == full[:n], n
    rev = sh.as_bits(scaled_add(a.flip(0).clone(), b.flip(0).clone()))
    assert rev == full[::-1]


# ----------------------------------------------------------------------------- matmul and linear


def mm(a, b):
    return a @ b


@pytest.mark.semantics("SEM-MATMUL-4")
@pytest.mark.parametrize("ex", EXECS)
def test_a_long_inner_dim_sums_only_its_operands(ex):
    """K = 32769 (past 2^15): every entry of ones @ ones is exactly 32769; a kernel that reads past
    the operands' ends gives other values."""
    got = sh.run(mm, torch.ones(2, 32769), torch.ones(32769, 3), executor=ex)
    assert bits32(got) == bits32(torch.full((2, 3), 32769.0))


@pytest.mark.semantics("SEM-MATMUL-5")
def test_product_row_bits_do_not_depend_on_the_batch():
    g = torch.Generator().manual_seed(5)
    a = torch.randn(6, 40, generator=g)
    b = torch.randn(40, 9, generator=g)
    many = sh.run(mm, a, b, executor="cpu")
    for i in (0, 5):
        one = sh.run(mm, a[i:i + 1].clone(), b, executor="cpu")
        assert bits32(one) == bits32(many[i:i + 1])


def scaled_linear(x, w, bias):
    return ops.linear(x, w, bias) * 0.5


@pytest.mark.semantics("SEM-LINEAR-4")
@pytest.mark.parametrize("ex", EXECS)
def test_a_scale_after_a_linear_scales_the_bias_too(ex):
    """0.5 (x w^T + bias) on small integers is exact: a fused epilogue that leaves the bias unscaled
    gives other values."""
    x = f32([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
    w = f32([[1.0, 0.0, -1.0], [2.0, 2.0, 2.0]])
    bias = f32([10.0, -20.0])
    want = 0.5 * (x.double() @ w.double().t() + bias.double())
    assert bits32(sh.run(scaled_linear, x, w, bias, executor=ex)) == bits32(want.float())


# ----------------------------------------------------------------------------- conv2d


def conv(x, w):
    return ops.conv2d(x, w)


def _small_ints(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=g).float()


@pytest.mark.semantics("SEM-CONV2D-5")
def test_a_tall_filter_gives_the_same_exact_rows_at_every_batch_size():
    """A 64 x 1 filter over small integers: every output is an exact integer sum, the same for an
    image alone and in a batch of 4, and equal to the float64 convolution."""
    import torch.nn.functional as F
    x = _small_ints((4, 1, 70, 3), 11)
    w = _small_ints((2, 1, 64, 1), 12)
    want = F.conv2d(x.double(), w.double()).float()
    four = sh.run(conv, x, w, executor="cpu")
    assert bits32(four) == bits32(want)
    one = sh.run(conv, x[2:3].clone(), w, executor="cpu")
    assert bits32(one) == bits32(want[2:3])


@pytest.mark.semantics("SEM-CONV2D-5")
@pytest.mark.parametrize("ex", EXECS)
def test_a_non_contiguous_weight_gives_the_contiguous_result(ex):
    import torch.nn.functional as F
    x = _small_ints((2, 2, 6, 6), 13)
    w_t = _small_ints((2, 3, 3, 3), 14).transpose(0, 1)       # [3, 2, 3, 3], not contiguous
    assert not w_t.is_contiguous()
    want = F.conv2d(x.double(), w_t.double()).float()
    assert bits32(sh.run(conv, x, w_t, executor=ex)) == bits32(want)
    assert bits32(sh.run(conv, x, w_t.contiguous(), executor=ex)) == bits32(want)


# ----------------------------------------------------------------------------- layer norm


def norm_rows(x):
    return ops.layer_norm(x, [8])


@pytest.mark.semantics("SEM-LAYER_NORM-2", "SEM-LAYER_NORM-3")
@pytest.mark.parametrize("ex", EXECS)
def test_layer_norm_of_a_constant_row_is_zero(ex):
    x = f32([[3.5] * 8, [-1.0e4] * 8, [1.0e-30] * 8])
    got = sh.run(norm_rows, x, executor=ex)
    assert bits32(got) == [0] * 24


# ----------------------------------------------------------------------------- expm1


def em1(x):
    return ops.expm1(x)


@pytest.mark.semantics("SEM-EXPM1-2")
@pytest.mark.parametrize("ex", EXECS)
def test_expm1_keeps_tiny_negative_inputs(ex):
    """expm1 of -1e-8 and -1e-6 (where an elu built on exp(x) - 1 returns 0): the result keeps the
    input's sign and its relative accuracy."""
    x = f32([-1.0e-8, -1.0e-6, -3.0e-6, 1.0e-8])
    got = sh.run(em1, x, executor=ex).double()
    want = torch.expm1(x.double())
    assert bool((torch.sign(got) == torch.sign(want)).all())
    assert float(((got - want) / want).abs().max()) <= 2.0 ** -22


# ----------------------------------------------------------------------------- abs(x) / mean(x)


def over_mean(x):
    return ops.abs(x) / ops.mean(x, -1, keepdim=True)


@pytest.mark.semantics("SEM-MEAN-3", "SEM-ELEM-5")
def test_abs_over_a_near_zero_mean_follows_the_rules_exactly():
    """|x| / mean(x) with a mean near zero amplifies any error in the mean: the rules fix the mean as
    rnd32(rnd32(S) / n) and the quotient as one correctly rounded division."""
    g = torch.Generator().manual_seed(17)
    x = torch.randn(3, 64, generator=g)
    x = x - x.mean(-1, keepdim=True) + 1.0e-4
    s = torch.zeros(3, dtype=torch.float64)
    for k in range(64):
        s = s + x[:, k].double()
    m = (s.float().double() / 64).float()
    want = (x.abs().double() / m.double().unsqueeze(-1)).float()
    assert bits32(sh.run(over_mean, x, executor="cpu")) == bits32(want)


# ----------------------------------------------------------------------------- exp near the top of the range


def ex_(x):
    return ops.exp(x)


@pytest.mark.semantics("SEM-ELEM-9", "SEM-ELEM-11")
def test_exp_near_the_float32_limit_is_finite_on_every_path():
    """exp(88.72) is below the largest float32 (exp(88.7229) is not): finite and within one ulp of
    the correctly rounded value, at every position of a vector and in a tensor of one element."""
    x = f32([88.0, 88.5, 88.7, 88.72, 88.722, -87.0, 1.0, 0.0, 88.72])
    got = sh.run(ex_, x, executor="cpu")
    assert bool(torch.isfinite(got).all())
    want = torch.exp(x.double()).float()
    assert int(torch.tensor(bits32(got)).sub(torch.tensor(bits32(want))).abs().max()) <= 1
    one = sh.run(ex_, x[3:4].clone(), executor="cpu")
    assert bits32(one) == bits32(got[3:4]) == bits32(got[8:9])
    over = sh.run(ex_, f32([88.7229, 89.0]), executor="cpu")
    assert bits32(over) == [0x7F800000, 0x7F800000]
