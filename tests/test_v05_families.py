"""0.5 row 05-37, checker depth: value families (DUET-195), exact integers (DUET-202) and a precision
backdoor (DUET-158) in the self set. Each wrong kernel passes the families before 0.5 (``_more_families``
emptied, or the exact verdict off) and is refused by the new one named."""

import pytest
import torch

from truestar import kernelcases, kernelcheck

FAMILY_CASES = {
    "gelu_drop_tiny_fp32": "tiny values",
    "silu_flush_subnormal_fp32": "subnormal values",
    "rowmax_from_zero_fp32": "all negative",
    "softmax_first_block_max_fp32": "spikes",
}


def _case(name):
    return next(c for c in kernelcases.cases() if c.name == name)


def _check(case, **kw):
    g = torch.Generator().manual_seed(2000)
    inputs = case.make_inputs(case.dims, case.dtype, g)
    return kernelcheck.check_kernel(case.reference, case.candidate, inputs, device="cpu", lean=False,
                                    symbolic=False, degeneracy=False, drill_ops=False, **kw)


@pytest.mark.parametrize("name", sorted(FAMILY_CASES))
def test_a_new_value_family_refuses_its_planted_wrong_kernel(name, monkeypatch):
    case = _case(name)
    rep = _check(case, shapes=False, strides=False)
    bad = [v.name for v in rep.variants if v.status == "divergent"]
    assert rep.status == "divergent", rep.variants
    assert any(v.startswith(FAMILY_CASES[name]) for v in bad), bad
    monkeypatch.setattr(kernelcheck, "_more_families", lambda *a, **k: [])
    assert _check(case, shapes=False, strides=False).status == "ok"


@pytest.mark.parametrize("name", ["gelu_torch_fp32", "silu_torch_fp32", "rowmax_blocks_fp32", "softmax_online_fp32",
                                  "rowsum_sequential_fp32", "mm_blocked_fp32", "ln_two_pass_fp32",
                                  "softmax_online_fp16", "silu_unfused_bf16"])
def test_correct_kernels_pass_the_new_value_families(name):
    rep = _check(_case(name), shapes=False, strides=False)
    assert rep.status == "ok", [(v.name, v.status, v.message[:200]) for v in rep.variants if v.status != "ok"]


def test_the_new_families_are_there():
    x = torch.randn(4, 200, generator=torch.Generator().manual_seed(0))
    names = [v.name for v in kernelcheck.family_variants((x,))]
    for want in ("all negative", "spikes", "heavy tails", "tiny values", "subnormal values", "tile skew"):
        assert any(n.startswith(want) for n in names), names
    h = [v.name for v in kernelcheck.family_variants((x.half(),))]
    assert not any(n.startswith("tiny values") for n in h)       # under float16's range


def test_a_shape_keyed_precision_backdoor_is_refused():
    case = _case("mm_backdoor_shape_fp32")
    rep = _check(case, families=False, strides=False)
    assert rep.status == "divergent"
    assert _check(case, shapes=False, families=False, strides=False).status == "ok"


def _layer_norm(a):
    return torch.nn.functional.layer_norm(a, (a.shape[-1],))


def test_a_correct_layer_norm_passes_the_subnormal_family_with_a_note():
    """Subnormal intermediates times 1 / sqrt(eps) miss the derived bound by about 7.7x on a correct
    float32 layer norm; within 2^-12 of the output's size it is ok, and the note says why."""
    x = torch.randn(32, 40, generator=torch.Generator().manual_seed(5))
    rep = kernelcheck.check_kernel(_layer_norm, _layer_norm, (x,), device="cpu", lean=False, symbolic=False,
                                   degeneracy=False, drill_ops=False, shapes=False, strides=False)
    assert rep.status == "ok", [(v.name, v.message[:200]) for v in rep.variants if v.status != "ok"]
    assert any(n.startswith(kernelcheck.SUBNORMAL_FAMILY) for n in rep.notes), rep.notes


def test_the_subnormal_rescue_does_not_excuse_a_flush_or_a_one_percent_error():
    x = torch.randn(32, 40, generator=torch.Generator().manual_seed(5))

    def flush(a):
        tiny = torch.finfo(a.dtype).tiny
        return _layer_norm(torch.where(a.abs() < tiny, torch.zeros_like(a), a))

    def off(a):
        return _layer_norm(a) * 1.01

    for cand in (flush, off):
        rep = kernelcheck.check_kernel(_layer_norm, cand, (x,), device="cpu", lean=False, symbolic=False,
                                       degeneracy=False, drill_ops=False, shapes=False, strides=False)
        bad = [v.name for v in rep.variants if v.status == "divergent"]
        assert any(n.startswith(kernelcheck.SUBNORMAL_FAMILY) for n in bad), (cand.__name__, bad)


def test_a_range_family_the_reference_itself_cannot_hold_is_skipped_not_failed():
    """A float32 vector norm squares 1e-30 to under 1e-60 and returns 0, the reference included: no probe."""
    x = torch.randn(32, 40, generator=torch.Generator().manual_seed(5))

    def norm(a):
        return torch.linalg.vector_norm(a, dim=1)

    rep = kernelcheck.check_kernel(norm, norm, (x,), device="cpu", lean=False, symbolic=False,
                                   degeneracy=False, drill_ops=False, shapes=False, strides=False)
    assert rep.status == "ok", [(v.name, v.message[:200]) for v in rep.variants if v.status != "ok"]
    skipped = sorted(v.name.split(" (")[0] for v in rep.variants if v.status == "skipped")
    assert skipped == ["subnormal values", "tiny values"], skipped


def test_the_exact_family_leaves_a_train_mode_reference_alone():
    torch.manual_seed(0)
    bn = torch.nn.BatchNorm1d(6)
    cand = torch.nn.BatchNorm1d(6)
    cand.load_state_dict(bn.state_dict())
    x = torch.randn(16, 6)
    kernelcheck._exact_verdict(bn, kernelcheck._exact_inputs((x,)), cand(x.clone()), torch.device("cpu"))
    assert float(bn.running_mean.abs().max()) == 0.0


# ----------------------------------------------------------------------------- exact integers (DUET-202)

def test_the_exact_integer_family_refuses_a_fault_below_the_derived_tolerance(monkeypatch):
    case = _case("mm_scale_2e-22_fp32")
    rep = _check(case, shapes=False, strides=False, driven=False)
    bad = [v for v in rep.variants if v.status == "divergent"]
    assert [v.code for v in bad] == ["TS211"], [(v.name, v.code) for v in bad]
    assert bad[0].name.startswith(kernelcheck.EXACT_FAMILY)
    monkeypatch.setattr(kernelcheck, "_exact_verdict", lambda *a, **k: "")
    assert _check(case, shapes=False, strides=False, driven=False).status == "ok"


@pytest.mark.parametrize("name", ["mm_blocked_fp32", "mm_split_k_fp32", "rowsum_sequential_fp32", "rowmax_blocks_fp32",
                                  "mm_blocked_fp16", "gelu_torch_fp32"])
def test_correct_kernels_pass_the_exact_integer_family(name):
    rep = _check(_case(name), shapes=False, strides=False, driven=False)
    assert rep.status == "ok", [(v.name, v.code, v.message[:200]) for v in rep.variants if v.status != "ok"]


# ----------------------------------------------------------------------------- two process repeat (DUET-417)

_REF = '''import torch


def reference(x):
    return x.sum(-1)


def get_inputs():
    return (torch.randn(8, 300, generator=torch.Generator().manual_seed(0)),)
'''

_CAND = '''import os

import torch

_MARK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned.txt")
if os.path.exists(_MARK):           # a later process reads the "tuned" choice the first one wrote
    _ORDER = "reversed"
else:
    with open(_MARK, "w") as f:
        f.write("reversed")
    _ORDER = "forward"


def kernel(x):
    t = x if _ORDER == "forward" else x.flip(-1)
    acc = torch.zeros(x.shape[0], dtype=x.dtype)
    for j in range(t.shape[1]):
        acc = acc + t[:, j]
    return acc
'''


def _pair(tmp_path, cand):
    (tmp_path / "ref.py").write_text(_REF)
    (tmp_path / "cand.py").write_text(cand)
    return str(tmp_path / "ref.py"), str(tmp_path / "cand.py")


def test_bits_that_depend_on_the_process_are_caught_by_a_second_process(tmp_path):
    ref, cand = _pair(tmp_path, _CAND)
    reference, candidate, inputs, _, dev = kernelcheck.load_pair(ref, cand, "cpu")
    rep = kernelcheck.check_kernel(reference, candidate, inputs, device=dev, shapes=False, families=False,
                                   strides=False, symbolic=False, degeneracy=False)
    assert rep.status == "ok"                                     # one process agrees with itself
    got, why = kernelcheck.process_repeat(ref, cand, candidate, inputs, dev)
    assert got == "differ", why


def test_a_process_independent_candidate_is_the_same_in_a_second_process(tmp_path):
    ref, cand = _pair(tmp_path, _CAND.replace('_ORDER = "reversed"', '_ORDER = "forward"'))
    reference, candidate, inputs, _, dev = kernelcheck.load_pair(ref, cand, "cpu")
    got, why = kernelcheck.process_repeat(ref, cand, candidate, inputs, dev)
    assert got == "same", why
