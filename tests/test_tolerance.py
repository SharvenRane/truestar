"""Derived tolerances (`truestar.assert_derived_close`, R6): correct kernels pass, wrong ones fail with a
named reason, against hand picked tolerances that do one or the other."""

import math

import pytest
import torch

import truestar
from truestar import kernelcases
from truestar.tolerance import (ToleranceError, clear_cache, close_report, derive,
                                policy_for)

pytest_plugins = ["truestar.pytest_plugin"]


def _inputs(case, draw=0):
    g = torch.Generator().manual_seed(1000 + draw)
    return case.make_inputs(case.dims, case.dtype, g)


VISIBLE = [c for c in kernelcases.cases() if not c.needs]
# A constant off by 1e-3 in float16 is about one to two ulps: within what a correct float16 kernel
# that rounds twice shows, so it is out of reach by design (docs/TOLERANCE.md). The bfloat16 last
# row tile scaled by 1 + 2^-7 is about one bfloat16 ulp: a measured miss (docs/KERNEL_CHECK.md,
# held out bound 5), not a design choice.
BELOW_PRECISION = {"mm_scale_1e-3_fp16", "mm_last_row_tile_scale_bf16"}


@pytest.mark.parametrize("case", [c for c in VISIBLE if c.correct], ids=lambda c: c.name)
def test_correct_kernels_pass(case):
    for draw in range(2):
        clear_cache()
        x = _inputs(case, draw)
        rep = close_report(case.reference, x, case.candidate(*x))
        assert rep.ok, rep.message()
        assert rep.consistent_with_noise


@pytest.mark.parametrize("case", [c for c in VISIBLE if not c.correct
                                  and c.name not in BELOW_PRECISION], ids=lambda c: c.name)
def test_wrong_kernels_fail(case):
    clear_cache()
    x = _inputs(case)
    rep = close_report(case.reference, x, case.candidate(*x))
    assert not rep.ok, f"{case.name} ({case.bug}) passed: {rep.message()}"


def _rounded_once(case, x):
    """The reference evaluated in float64 and rounded once to the case's dtype: the best answer the
    dtype can hold, and the same on every CPU (a float64 result moves by about 1e-16 between BLAS
    builds, far from a float32 or float16 rounding boundary)."""
    xd = tuple(t.double() if torch.is_tensor(t) and t.is_floating_point() else t for t in x)
    return case.reference(*xd).to(case.dtype)


def test_rates_against_torch_defaults():
    """The R6 acceptance numbers in small: zero false fails where torch's default assert_close
    false fails, and fewer false passes than a loose allclose.

    torch's tolerances and the loose allclose are judged against the correctly rounded answer, not
    against the reference run in the case's own dtype on this CPU. That run is itself one more
    implementation whose error depends on the CPU's BLAS and kernels: on one Windows AVX512 CPU the
    count of correct kernels torch rejects against it was 8 at draws 0, 1, 2 and 4 and 5 at draw 3,
    and a GitHub ubuntu runner gave 4 at draw 0 (the old `torch_ff >= 5` failed there). Against the
    rounded once answer the rejected set is the same 3 kernels at draws 0 to 4 and under
    ATEN_CPU_CAPABILITY avx2 and default, with worst ratios to torch's tolerance of 1.59, 3.17 and
    5.35 at draw 0. A rejection there cannot be blamed on the reference: it is torch's default
    tolerance refusing a correct kernel."""
    ours_ff = ours_fp = loose_fp = 0
    torch_rejects = set()
    for case in VISIBLE:
        x = _inputs(case)
        out = case.candidate(*x)
        best = _rounded_once(case, x)
        clear_cache()
        ok = close_report(case.reference, x, out).ok
        try:
            torch.testing.assert_close(out, best)
            t_ok = True
        except AssertionError:
            t_ok = False
        loose = bool(torch.allclose(out.double(), best.double(), rtol=1e-2, atol=1e-2))
        if case.correct:
            ours_ff += not ok
            if not t_ok:
                torch_rejects.add(case.name)
        else:
            ours_fp += ok
            loose_fp += loose
    assert ours_ff == 0
    # blocked and split K float32 GEMMs over K = 1000, Welford layer norm of rows with mean 300
    assert {"mm_blocked_fp32", "mm_split_k_fp32", "ln_welford_offset_fp32"} <= torch_rejects, torch_rejects
    assert ours_fp <= len(BELOW_PRECISION)
    assert loose_fp >= 4  # wrong scale, wrong eps, tanh GELU, a constant off by 1e-5


def test_rounded_run_always_passes():
    """The correctly rounded run is a correct implementation by definition."""
    from truestar.gradcheck import _rounding_mode

    x = torch.randn(32, 300, dtype=torch.float64).half()
    f = lambda t: torch.softmax(t * 3, -1) @ t.transpose(0, 1)  # noqa: E731
    with _rounding_mode(torch.float16):
        r = f(x.double())
    rep = close_report(f, (x,), r.half())
    assert rep.ok, rep.message()


def test_failure_message_names_location_ulps_and_cause():
    case = next(c for c in VISIBLE if c.name == "mm_fp16_accumulation")
    x = _inputs(case)
    with pytest.raises(ToleranceError) as ei:
        truestar.assert_derived_close(case.reference, x, case.candidate(*x))
    msg = str(ei.value)
    assert "ulp of float16" in msg and "float16 accumulation" in msg
    assert "Not reordering noise" in msg
    assert ei.value.report.worst.bad > 0

    tail = next(c for c in VISIBLE if c.name == "mm_column_tail_fp16")
    x = _inputs(tail)
    rep = close_report(tail.reference, x, tail.candidate(*x))
    assert "tail of dim 1 (indices 192 to 199 of 200)" in rep.message()

    edge = next(c for c in VISIBLE if c.name == "attn_mask_edge_fp16")
    x = _inputs(edge)
    rep = close_report(edge.reference, x, edge.candidate(*x))
    assert "indices 128 to 190 of dim 2" in rep.message(), rep.message()

    tf = next(c for c in VISIBLE if c.name == "mm_tf32_fp32")
    x = _inputs(tf)
    rep = close_report(tf.reference, x, tf.candidate(*x))
    assert "TF32" in rep.hint


def test_tf32_policy_follows_flags_and_override():
    assert not policy_for(torch.float32, "cpu").tf32_mm
    assert policy_for(torch.float32, "cpu", tf32=True).tf32_mm
    assert not policy_for(torch.float16, "cuda", tf32=True).tf32_mm
    case = next(c for c in VISIBLE if c.name == "mm_tf32_fp32")
    x = _inputs(case)
    assert close_report(case.reference, x, case.candidate(*x), tf32=True).ok


def test_nonfinite_handling():
    x = torch.randn(8, 16)
    x[0, 3] = float("nan")
    f = lambda t: t * 2  # noqa: E731
    assert close_report(f, (x,), x * 2).ok
    y = x * 2
    y[1, 1] = float("nan")
    rep = close_report(f, (x,), y)
    assert not rep.ok and rep.outputs[0].nonfinite_mismatch == 1
    y = x * 2
    y[0, 3] = 0.0  # NaN dropped where the reference has one
    assert not close_report(f, (x,), y).ok


def test_overflow_the_dtype_cannot_resolve_is_not_a_failure():
    """exp(12) overflows float16 in a per op rounded run but the float64 product does not: a
    kernel that keeps a float32 intermediate (finite) and one that does not (inf) both pass."""
    x = torch.full((4,), 12.0, dtype=torch.float16)
    f = lambda t: torch.exp(t) * 1e-3  # noqa: E731
    good = (torch.exp(x.float()) * 1e-3).half()
    assert close_report(f, (x,), good).ok
    assert close_report(f, (x,), torch.exp(x) * 1e-3).outputs[0].unresolved == 4


def test_tuple_outputs_module_and_shape_mismatch():
    lin = torch.nn.Linear(64, 32).half()
    x = torch.randn(8, 64).half()
    out = (lin.float()(x.float())).half()
    assert close_report(lin, (x,), out).ok
    f = lambda t: (t.sum(-1), t.amax(-1))  # noqa: E731
    t = torch.randn(4, 100)
    assert close_report(f, (t,), f(t)).ok
    rep = close_report(f, (t,), (t.sum(-1), t.amax(-1)[:3]))
    assert not rep.ok and rep.outputs[1].shape_mismatch


def test_derived_reference_is_cached_per_input_signature():
    clear_cache()
    a, b = torch.randn(64, 2048), torch.randn(2048, 64)
    t1 = derive(kernelcases.mm_ref, (a, b))
    t2 = derive(kernelcases.mm_ref, (a, b))
    assert t1 is t2
    a.add_(0)  # an in place write bumps the version: derive again
    assert derive(kernelcases.mm_ref, (a, b)) is not t1


def test_cache_never_serves_another_tensor_at_the_same_address():
    """A new input can land at a freed input's address with the same version counter; it must not
    get that input's derived reference (found by the R1 benchmark: a stale reference)."""
    clear_cache()
    f = torch.nn.functional.gelu
    for seed in range(6):
        x = torch.randn(33, 127, generator=torch.Generator().manual_seed(seed))
        assert close_report(f, (x,), f(x)).ok
        del x


def test_cache_keeps_no_input_or_module_alive():
    """The cache holds its inputs and fn weakly: once the caller drops them, they and the entry's
    float64 references are freed by reference counting, with no garbage collection."""
    import gc
    import weakref
    from truestar import tolerance as T
    clear_cache()
    lin = torch.nn.Linear(64, 32)
    x = torch.randn(8, 64)
    tol = derive(lin, (x,))
    assert derive(lin, (x,)) is tol and len(T._CACHE) == 1      # still a hit while both live
    refs = [weakref.ref(o) for o in (lin, x, tol)]
    gc.disable()
    try:
        del lin, x, tol
        assert all(r() is None for r in refs) and len(T._CACHE) == 0
    finally:
        gc.enable()


def test_flatten_tensors_keeps_order_and_no_reference():
    import gc
    import weakref
    from truestar.capture import flatten_tensors
    a, b, c, d = (torch.zeros(1) for _ in range(4))
    assert [id(t) for t in flatten_tensors([a, {"y": c, "x": (b,)}, [[d]]])] == [id(a), id(b), id(c), id(d)]
    r = weakref.ref(a)
    gc.disable()
    try:
        flatten_tensors(([a], {"k": a}))
        del a
        assert r() is None                  # the call left no cycle holding the tensor
    finally:
        gc.enable()


def test_reduced_precision_split_k_and_gated_activations_are_modelled():
    """cuBLAS may round split K partial sums to float16 when PyTorch allows it (the default);
    float32 GELU cancels to about 4 u |x| where the output is tiny. Both are correct."""
    p = policy_for(torch.float16, "cuda")
    assert p.reduced_precision_reduction == bool(
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    x = torch.linspace(-6, 6, 4001)
    assert close_report(torch.nn.functional.gelu, (x,), torch.nn.functional.gelu(x)).ok


def test_cancellation_inputs_do_not_false_fail():
    """Running sums that grow and then cancel (all positive, then all negative) are the worst case
    for accumulation; a sequential float32 kernel there must still pass."""
    k = 4096
    a = torch.cat([torch.rand(16, k // 2) + 1, -(torch.rand(16, k // 2) + 1)], dim=1)
    b = torch.rand(k, 8) + 1
    seq = torch.zeros(16, 8)
    for k0 in range(k):
        seq = seq + a[:, k0:k0 + 1] * b[k0:k0 + 1]
    rep = close_report(kernelcases.mm_ref, (a, b), seq)
    assert rep.ok, rep.message()


def test_pytest_fixture(assert_derived_close):
    x = torch.randn(16, 300, dtype=torch.float16)
    assert_derived_close(lambda t: torch.softmax(t, -1), (x,), torch.softmax(x.float(), -1).half())
    with pytest.raises(AssertionError):
        bad = torch.softmax(x.float(), -1).half()
        bad[:, -1] = 0
        assert_derived_close(lambda t: torch.softmax(t, -1), (x,), bad)


# the whole output rule as documented (tolerance.py module docstring, docs/TOLERANCE.md): RMS error at most
# 2 times the RMS of sigma
RMS_CONTRACT = 2.0


def test_lambda_rms_is_the_limit_the_check_applies():
    """The whole output rule decides on its own: errors of 0.9 RMS_CONTRACT floors on every element
    pass, 1.1 fail, while every element stays far inside its own bound (ADVERSARIAL_REVIEW T5: the
    old test asserted the constant and could not catch a change in the rule). The plants use the
    documented value, not the constant: planted from LAMBDA_RMS they moved with it, so a 4x looser
    rule still passed (mutant tolerance_lambda_rms_4x, tests/mutants.py, 2026-12-01)."""
    from truestar.tolerance import Tolerance, policy_for

    ref = torch.ones(64, 64, dtype=torch.float64)
    sig = torch.full_like(ref, 1e-3)  # far above float32 ulps, so the floor is about sigma
    tol = Tolerance(policy_for(torch.float32), torch.device("cpu"), [ref], [ref.clone()], [sig], 8, 0.0)
    for factor, ok in ((0.9, True), (1.1, False)):
        out = (ref + factor * RMS_CONTRACT * 1e-3).to(torch.float32)
        rep = tol.check(out, explain=False)
        r = rep.outputs[0]
        assert r.bad == 0, r  # no element over its own bound: the rms rule alone decides
        assert rep.ok is ok and (r.rms_ratio > RMS_CONTRACT) is (not ok), (factor, r.rms_ratio)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0),
                    reason="TF32 needs sm_80 or newer: below it cuBLAS computes float32 in IEEE and "
                           "the 'TF32 is wrong under the IEEE policy' half has nothing to see")
def test_cuda_tf32_and_cublas_pass_under_the_device_policy():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(256, 2048, generator=g).cuda()
    b = torch.randn(2048, 200, generator=g).cuda()
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        out = a @ b
        assert close_report(kernelcases.mm_ref, (a, b), out).ok
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    assert not close_report(kernelcases.mm_ref, (a, b), out).ok  # IEEE policy: TF32 is wrong
    h = (a.half(), b.half())
    assert close_report(kernelcases.mm_ref, h, h[0] @ h[1]).ok


def _repro():
    import importlib.util
    import os

    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts",
                     "repro_heldout_misses.py")
    spec = importlib.util.spec_from_file_location("repro_heldout_misses", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", ["sum, constant tensor", "mean, constant tensor",
                                  "cumsum, constant tensor", "masked cumsum, constant tensor",
                                  "instance norm"])
def test_held_out_bound_misses_are_derived_now(name):
    """Held out false fails (sequential float32 sums of a constant tensor, two pass instance norm)
    pass by the derived model, and the same kernels with a small real fault still fail."""
    ref, cand, x = _repro().cases()[name]
    clear_cache()
    out = cand(*x)
    assert close_report(ref, x, out).ok
    if name == "instance norm":
        bad = out.clone()
        bad[:, -1] = bad[:, -1] * (1 + 2 ** -10)  # one channel scaled by 0.1%
    else:
        bad = out * (1 + 2 ** -12)  # 2.4e-4: a stale scale, far below allclose 1e-2
    clear_cache()
    assert not close_report(ref, x, bad).ok


def test_one_pass_norm_sums_at_zero_mean_pass_and_faults_still_fail():
    """Held out third round: layer and group norms that sum x and x^2 one term after another in
    float32 (one thread per group, or atomicAdd onto one address) over a million terms. The
    sum of squares drops its squares below one ulp of the running sum, which the probabilistic
    tier alone does not cover; the stagnation charge of _running_sigma does. The price is
    resolution: the sound charge grows with K (bound / |y| about 1e-5 at K = 768, 9e-4 at 65536,
    7e-2 at a million, docs/KERNEL_CHECK.md), so a channel off by 2^-10 still fails at K = 4096
    and one off by 2^-3 at a million."""
    rp = _repro()
    g = torch.Generator().manual_seed(3)
    ref = lambda x, w, b: torch.nn.functional.layer_norm(x, x.shape[1:], w, b)  # noqa: E731
    for shape, scale in (((1, 16, 256, 256), 2 ** -3), ((1, 16, 16, 16), 2 ** -10)):
        x = torch.randn(*shape, generator=g)
        w, b = torch.ones(shape[1:]), torch.zeros(shape[1:])
        clear_cache()
        out = rp.ln_atomic(x, w, b)
        rep = close_report(ref, (x, w, b), out)
        assert rep.ok, rep.message()
        bad = out.clone()
        bad[:, -1] = bad[:, -1] * (1 + scale)
        clear_cache()
        assert not close_report(ref, (x, w, b), bad).ok, shape
    xg = torch.randn(1, 64, 128, 128, generator=g)  # groups of 8 x 16384
    wg, bg = torch.ones(64), torch.zeros(64)
    refg = lambda x, w, b: torch.nn.functional.group_norm(x, 8, w, b)  # noqa: E731
    clear_cache()
    assert close_report(refg, (xg, wg, bg), rp.gn_one_pass(xg, wg, bg)).ok


def test_repeated_terms_use_the_rigorous_tier_after_upstream_ops():
    """A conv of a constant tensor gives each channel one value; summed after a sigmoid (held out
    KB level 2 task 65) the repeated terms round alike. The tier test sees the exact terms (the
    clean sigma pass), not terms the error model has already perturbed."""
    rp = _repro()
    ref, cand, x = rp.norm_cases(small=True)["sum after sigmoid, constant tensor"]
    clear_cache()
    out = cand(*x)
    assert close_report(ref, x, out).ok
    clear_cache()
    assert not close_report(ref, x, out * (1 + 2 ** -10)).ok


@pytest.mark.parametrize("mode", ["memo_off", "memo_budget_0"])
def test_repeated_terms_keep_the_clean_tier_without_the_memo(mode, monkeypatch):
    """The clean tier test of a sum must not depend on the memo: with derive(memo=False) or a
    memo budget of 0 the task 65 stand in passes correct and refuses x (1 + 2^-10), as with it."""
    rp = _repro()
    ref, cand, x = rp.norm_cases(small=True)["sum after sigmoid, constant tensor"]
    memo = mode != "memo_off"
    if mode == "memo_budget_0":
        monkeypatch.setenv("TRUESTAR_VERIFY_MEMO_MB", "0")
    out = cand(*x)
    clear_cache()
    rep = close_report(ref, x, out, memo=memo)
    assert rep.ok, rep.message()
    clear_cache()
    assert not close_report(ref, x, out * (1 + 2 ** -10), memo=memo).ok


def test_one_pass_instance_norm_with_a_large_mean_is_refused():
    """Held out KB level 2 task 17 at x / 128: the conv bias makes |mean| / std 25 to 50, and the
    one pass variance cancels (the kernelcases.ln_one_pass fault). The same input through a
    two pass kernel with the same sequential sums passes."""
    rp = _repro()
    ref, cand, x = rp.norm_cases(small=True)["instance norm, one pass, x / 128"]
    clear_cache()
    assert not close_report(ref, x, cand(*x)).ok
    clear_cache()
    assert close_report(ref, x, rp.inorm_div_two_pass(*x)).ok


def test_half_softmax_and_layer_norm_charge_float32_and_one_rounding():
    """Half types compute softmax and layer norm in float32 and round once: the bound is a few
    output ulps, not TRANSCENDENTAL_ULPS of them per op (FPTaylor cross check: 113x to 243x
    over its sound bound before, 29x to 63x now; tests/test_bound_crosscheck.py keeps it above)."""
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(64, 1000, generator=g) * 3).half()
    clear_cache()
    tol = derive(lambda t: torch.softmax(t, -1), (x,))
    ref = tol.reference[0]
    ulp = torch.where(ref != 0, (ref.abs().half().double() * 2 ** -10), torch.zeros_like(ref))
    assert float((tol.bound() / ulp.clamp_min(1e-300))[ref.abs() > 1e-3].median()) < 12


# ----------------------------------------------------------------------------- audit H1, H2


def test_cache_sees_module_weights_and_mode():
    """H1: a module whose weights changed in place, or whose training flag flipped, is derived
    again; the stale output of the old weights is refused."""
    clear_cache()
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 8)
    x = torch.randn(4, 8)
    stale = lin(x).detach()
    assert close_report(lin, (x,), stale).ok
    with torch.no_grad():
        lin.weight.add_(1.0)
    assert not close_report(lin, (x,), stale).ok
    t1 = derive(lin, (x,))
    lin.train(not lin.training)
    assert derive(lin, (x,)) is not t1


def test_cache_sees_state_a_closure_reads():
    """H1: a function that reads a tensor from its closure, a default argument or a global is
    derived again once that tensor changes, so a stale result is refused."""
    clear_cache()
    g = torch.Generator().manual_seed(1)
    w = torch.randn(16, 16, generator=g, dtype=torch.float64).float()
    x = torch.randn(8, 16, generator=g)

    def ref(x):
        return x @ w.to(x.dtype)
    stale = ref(x)
    assert close_report(ref, (x,), stale).ok
    w.mul_(1.5)                          # in place
    assert not close_report(ref, (x,), stale).ok
    w = w * 2                            # the cell rebound to a new tensor
    assert not close_report(ref, (x,), stale * 1.5).ok
    scale = [2.0]

    def ref2(x, s=scale):
        return x * s[0]
    out2 = ref2(x)
    assert close_report(ref2, (x,), out2).ok
    scale[0] = 3.0                       # a mutable default
    assert not close_report(ref2, (x,), out2).ok
    clear_cache()
    t = derive(kernelcases.mm_ref, (x, w))   # a state free function is still cached
    assert derive(kernelcases.mm_ref, (x, w)) is t


def test_unknown_closure_state_turns_the_cache_off():
    from truestar import tolerance as T

    class Holder:
        pass
    h = Holder()
    h.k = 2.0

    def ref(x):
        return x * h.k
    assert T._fn_sig(ref) is T._UNCACHEABLE
    x = torch.randn(8)
    clear_cache()
    out = ref(x)
    assert close_report(ref, (x,), out).ok
    h.k = 5.0
    assert not close_report(ref, (x,), out).ok


def test_input_mutating_reference_leaves_the_callers_inputs_alone():
    """H2: every float64 run gets its own copy of the inputs, so an fn that writes into an input
    neither corrupts later runs nor the caller's float64 tensors."""
    clear_cache()
    x = torch.randn(32, 32, dtype=torch.float64)
    keep = x.clone()

    def ref(x):
        x.mul_(2.0)
        return x.sum(-1)
    out = keep.mul(2.0).sum(-1).float()
    rep = close_report(ref, (x.float(),), out)
    assert rep.ok, rep.message()
    out64 = keep.mul(2.0).sum(-1)
    tol = derive(ref, (x,), like=out64, cache=False)
    assert torch.equal(x, keep) and tol.check(out64, explain=False).ok


@pytest.mark.parametrize("kind", ["rng", "dropout", "state"])
def test_nondeterministic_reference_is_refused(kind):
    """H2: an fn whose two float64 runs differ (random numbers, dropout in training mode, a
    counter it updates) would give a sigma that absorbs the difference: derive refuses it."""
    from truestar.tolerance import NondeterministicReferenceError
    clear_cache()
    x = torch.randn(64, 64)
    if kind == "rng":
        def fn(x):
            return x + torch.randn_like(x)
    elif kind == "dropout":
        fn = torch.nn.Dropout(0.5).train()
    else:
        calls = {"n": 0}

        def fn(x):
            calls["n"] += 1
            return x * calls["n"]
    with pytest.raises(NondeterministicReferenceError, match="not deterministic"):
        derive(fn, (x,), cache=False)


def test_deterministic_reference_with_nan_and_inf_is_accepted():
    clear_cache()
    x = torch.tensor([1.0, float("nan"), float("inf"), -float("inf"), 0.0, 1e-40])
    f = lambda x: x * 2  # noqa: E731
    assert close_report(f, (x,), f(x)).ok
