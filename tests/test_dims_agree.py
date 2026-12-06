"""The importer compares an IR shape rule's size with the one torch.export recorded by VALUE over the
symbols' ranges (core.dims_agree), never by how torch writes the expression. torch 2.14 records
istft's length 15*T as Min(15*T + 10, 15*T + 20) - 10 (its own non evaluating Min); torch 2.11
records 15*T. Both must pass; a genuinely different size must still fail."""

import pytest
import sympy
import torch

from truestar.ir.core import TensorType, dims_agree, symbol

T, L, B = symbol("T"), symbol("L"), symbol("B")


def _torch_min(*args):
    """torch's own Min (torch.utils._sympy.functions, 2.12 and later), else sympy's unevaluated one."""
    from torch.utils._sympy import functions as tf
    cls = getattr(tf, "Min", None)
    return cls(*args) if cls is not None else sympy.Min(*args, evaluate=False)


def test_the_old_torch_form_and_the_new_one_both_agree_with_the_rule():
    rule = 15 * T
    assert dims_agree(rule, 15 * T)                                         # torch 2.11
    assert dims_agree(rule, _torch_min(15 * T + 10, 15 * T + 20) - 10)      # torch 2.14 / 2.15
    q = 4 * sympy.floor(L / 4)
    assert dims_agree(q, _torch_min(q + 8, q + 16) - 8)
    assert dims_agree(5 * sympy.floor(L / 5), _torch_min(5 * sympy.floor(L / 5) + 10, 5 * sympy.floor(L / 5) + 20) - 10)


def test_a_rewritten_but_equal_expression_agrees():
    a = symbol("a")
    assert dims_agree(a, sympy.Min(a + 10, a + 20, evaluate=False) - 10)
    assert dims_agree(a, _torch_min(a + 10, a + 20) - 10)
    # forms no simplification matches: settled by the range (proof by shift) or by evaluation
    assert dims_agree(2 * a, sympy.Max(2 * a, a + 3, evaluate=False), {"a": (3, None)})
    assert dims_agree(sympy.floor((a + 3) / 4), sympy.ceiling(a / 4), None)


@pytest.mark.parametrize("other", [
    lambda a: a + 1,                                      # off by one everywhere
    lambda a: _torch_min(a + 10, a + 20) - 9,             # the Min form, but one more
    lambda a: _torch_min(a, 64),                          # equal only up to 64
    lambda a: sympy.Max(a, 5),                            # differs only below 5
    lambda a: 2 * sympy.floor(a / 2),                     # differs at every odd a
])
def test_a_genuinely_different_size_does_not_agree(other):
    a = symbol("a")
    assert not dims_agree(a, other(a))


def test_the_declared_range_decides():
    a = symbol("a")
    assert dims_agree(a, _torch_min(a, 64), {"a": (2, 64)})        # every allowed a is at most 64
    assert not dims_agree(a, _torch_min(a, 64), {"a": (2, 65)})
    assert dims_agree(a, sympy.Max(a, 5), {"a": (5, None)})
    assert not dims_agree(a, sympy.Max(a, 5), {"a": (4, None)})


def test_two_symbols():
    a, b = symbol("a"), symbol("b")
    assert dims_agree(a * b + 3, _torch_min(a * b + 13, a * b + 23) - 10)
    assert not dims_agree(a * b, _torch_min(a * b, a + b))


def test_tensor_types_compare_dtype_rank_and_sizes_by_value():
    rule = TensorType(torch.float64, (B, 15 * T))
    recorded = TensorType(torch.float64, (B, _torch_min(15 * T + 10, 15 * T + 20) - 10))
    assert rule.agrees_with(recorded)
    assert not rule.agrees_with(TensorType(torch.float32, recorded.shape))
    assert not rule.agrees_with(TensorType(torch.float64, (B, 15 * T + 1)))
    assert not rule.agrees_with(TensorType(torch.float64, (B, 15 * T, 1)))


# Review finding: sizes that differ only far out (past every value a sampler would
# try) or at one point must be refused. Before the fix these four were accepted from sampled points.
_R = sympy.Symbol("T", integer=True, positive=True)
_RB = sympy.Symbol("B", integer=True, positive=True)
R12_DIFFERENT = {
    "cap_past_sampled_range": (_R, sympy.Min(_R, 2 ** 22), None),
    "cap_past_sampled_range_2pow23": (_R, sympy.Min(_R, 2 ** 23 + 7), None),
    "product_cap": (_RB * _R, sympy.Min(_RB * _R, 3_000_000), None),
    "narrow_window": (_R, _R + sympy.Max(0, sympy.Min(1, 777_777 - _R, _R - 777_777 + 1)), None),
    "bounded_by_range_differs_at_top": (_R, sympy.Min(_R, 8191), {"T": (1, 8192)}),
    "floor_far": (sympy.floor(_R / 3), sympy.floor(_R / 3) + sympy.Max(0, sympy.Min(1, _R - 5_000_000)), None),
}


@pytest.mark.parametrize("name", sorted(R12_DIFFERENT))
def test_r20_h4_a_size_that_differs_anywhere_in_range_is_refused(name):
    a, b, r = R12_DIFFERENT[name]
    assert not dims_agree(a, b, r), f"{name}: {a} vs {b} judged the same size"


def test_r20_h4_only_proofs_count_and_the_istft_forms_are_proved():
    """No sampled acceptance exists any more: every True is a proof (dims_equal, the range shift, or a
    complete bounded box). The real torch 2.14/2.15 istft forms are proved symbolically, unbounded."""
    import truestar.ir.core as C
    assert not hasattr(C, "_sample_values") and not hasattr(C, "_SAMPLE_BUDGET")
    assert dims_agree(15 * T, _torch_min(15 * T + 10, 15 * T + 20) - 10)
    for k, pad in ((4, 8), (5, 8), (5, 10), (6, 9), (7, 6)):
        q = k * sympy.floor(L / k)
        assert dims_agree(q, _torch_min(q + pad, q + 2 * pad) - pad), (k, pad)
    # unprovable without a bound: refused (the importer then raises, as before the change)
    assert not dims_agree(T, _torch_min(T, 64))
