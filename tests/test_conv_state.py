"""The short causal convolution with its state as one op (truestar.linattn.conv_state, the IR op
causal_conv_state, docs/LINEAR_ATTENTION.md section 14).

* The definition equals transformers' three convolution calls (no cache; a prompt or a chunk after
  the cache's update; one token from the state) in float64, outputs and states.
* Chaining: a prompt then token by token steps from the returned state is the one long call, and in
  float32 bit for bit (every element is the same products in the same order).
* The CPU form and the Triton kernel are within the derived bound (conv_state.tolerance), the state
  exact, bitwise run to run, and a row alone equals the row in a batch.
* Compiled: the first run is checked against float64 at that bound; a planted error of 10 times the
  measured rounding is refused, and the bound is below that.
Reverse, forward and batching rules: the causal_conv_state cases of test_autodiff.py, test_forward.py
and test_batched.py.
"""

import pytest
import torch

from truestar import ir
from truestar.linattn import conv_state as CS

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _inputs(B=3, C=40, T=9, K=4, W=4, bias=True, dtype=torch.float32, seed=0, s0=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, C, T, generator=g, dtype=torch.float64)
    s = torch.randn(B, C, W, generator=g, dtype=torch.float64) if s0 else None
    w = 0.5 * torch.randn(C, K, generator=g, dtype=torch.float64)
    b = torch.randn(C, generator=g, dtype=torch.float64) if bias else None
    return [None if t is None else t.to(dtype) for t in (x, s, w, b)]


def _err(y, x, s0, w, b, W, act):
    """Largest |y - ref| / max(|ref|, M), M the term magnitudes (the bound's measure)."""
    ref, _ = CS.reference(x, s0, w, b, W, act)
    M = CS.magnitude(x, s0, w, b, W)
    return ((y.double().cpu() - ref.cpu()).abs() / torch.maximum(ref.abs(), M).cpu()).max().item()


# ----------------------------------------------------------------------------- the definition


def test_definition_equals_transformers_three_convolution_calls_in_float64():
    """No cache (pad K - 1 zeros), a prompt and a chunk through the cache's update_conv_state, and
    one token through causal_conv1d_update, against the definition: outputs and states."""
    pytest.importorskip("transformers")
    try:
        from transformers.models.qwen3_next import modeling_qwen3_next as Q
        from transformers.cache_utils import LinearAttentionLayer
    except ImportError:
        pytest.skip("needs transformers 5 (Qwen3 Next, LinearAttentionLayer)")
    x, s0, w, b = _inputs(dtype=torch.float64)
    K, W = w.shape[1], 4
    # no cache
    want = Q.causal_conv1d_fn(x, w, b, activation="silu")
    got, _ = CS.reference(x, None, w, b, K - 1, "silu")
    assert (got - want).abs().max() < 1e-14
    # a prompt into an empty cache layer, then a chunk, then one token, as the layers call them
    layer = LinearAttentionLayer()
    full = layer.update_conv_state(x[..., :6], conv_kernel_size=W)
    want = Q.causal_conv1d_fn(full, w, b, activation="silu")[..., -6:]
    got, state = CS.reference(x[..., :6], None, w, b, W, "silu")
    assert (got - want).abs().max() < 1e-14 and torch.equal(state, layer.conv_states[0])
    full = layer.update_conv_state(x[..., 6:8], conv_kernel_size=W)
    want = Q.causal_conv1d_fn(full, w, b, activation="silu")[..., -2:]
    got, state = CS.reference(x[..., 6:8], state, w, b, W, "silu")
    assert (got - want).abs().max() < 1e-14 and torch.equal(state, layer.conv_states[0])
    conv_state = layer.conv_states[0].clone()
    want = Q.causal_conv1d_update(x[..., 8:9], conv_state, w, b, "silu")
    got, state = CS.reference(x[..., 8:9], state, w, b, W, "silu")
    assert (got - want).abs().max() < 1e-14 and torch.equal(state, conv_state)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_a_prompt_then_steps_is_the_one_long_call(dtype):
    """Steps 1 to 5 from no state, then one token at a time from the returned state, give the
    outputs and the state of the 12 step call: in the
    CPU form bit for bit in float64 and float32 (each element is the same products in the same
    order, and its SiLU is position independent)."""
    x, s0, w, b = _inputs(T=12, dtype=dtype)
    form = CS.torch_form
    whole, whole_s = form(x, s0, w, b, 4, "silu")
    y, s = form(x[..., :5], s0, w, b, 4, "silu")
    ys = [y]
    for t in range(5, 12):
        y, s = form(x[..., t:t + 1], s, w, b, 4, "silu")
        ys.append(y)
    assert torch.equal(torch.cat(ys, -1), whole) and torch.equal(s, whole_s)
    none, _ = form(x, None, w, b, 4, "silu")
    zero, _ = form(x, torch.zeros_like(s0), w, b, 4, "silu")
    assert torch.equal(none, zero) and not torch.equal(none, whole)       # the state is read


# ----------------------------------------------------------------------------- the CPU form


@pytest.mark.parametrize("shape", [(3, 40, 9, 4, 4), (2, 256, 1, 4, 4), (2, 33, 17, 3, 2), (1, 8192, 1, 4, 4)])
@pytest.mark.parametrize("act", ["silu", ""])
def test_cpu_form_is_within_the_derived_bound_and_the_state_is_exact(shape, act):
    B, C, T, K, W = shape
    x, s0, w, b = _inputs(B, C, T, K, W)
    y, S = CS.causal_conv_state(x, s0, w, b, W, act)
    assert CS.last_call()["impl"] == "torch"
    assert _err(y, x, s0, w, b, W, act) <= CS.tolerance(torch.float32, K)
    assert torch.equal(S.double(), CS.reference(x, s0, w, b, W, act)[1])


def _invariance(device):
    x, s0, w, b = [None if t is None else t.to(device) for t in _inputs(B=5, C=72, T=7)]
    y, S = CS.causal_conv_state(x, s0, w, b, 4, "silu")
    y2, S2 = CS.causal_conv_state(x, s0, w, b, 4, "silu")
    assert torch.equal(y, y2) and torch.equal(S, S2)                       # run to run
    for r in range(5):                                                      # a row alone
        ya, Sa = CS.causal_conv_state(x[r:r + 1], s0[r:r + 1], w, b, 4, "silu")
        assert torch.equal(ya, y[r:r + 1]) and torch.equal(Sa, S[r:r + 1])
    return y


def test_cpu_form_is_bitwise_run_to_run_and_batch_invariant():
    _invariance("cpu")


def test_bad_arguments_are_refused():
    x, s0, w, b = _inputs()
    with pytest.raises(CS.ConvStateError, match="width"):
        CS.causal_conv_state(x, None, w, b, 2, "silu")
    with pytest.raises(CS.ConvStateError, match="activation"):
        CS.causal_conv_state(x, None, w, b, 4, "gelu")
    with pytest.raises(CS.ConvStateError, match="s0"):
        CS.causal_conv_state(x, s0[..., :3], w, b, 4, "silu")
    with pytest.raises(CS.ConvStateError, match="T = 0"):
        CS.causal_conv_state(x[..., :0], s0, w, b, 4, "silu")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exp_is_torch_at_the_extremes_and_within_two_u(dtype):
    """The CPU form's exp: 0 at -inf and far below, inf at +inf and past overflow, NaN kept, and
    finite where the true value is (float32 exp(88.7) = 3.3e38: one power 2^128 would overflow)."""
    inf = float("inf")
    a = torch.tensor([-inf, inf, float("nan"), 88.5, 88.7, -103.0, -200.0, 0.0, 1e4, -1e4], dtype=dtype)
    got, want = CS.exp(a), torch.exp(a)
    assert torch.equal(torch.isnan(got), torch.isnan(want))
    keep = ~torch.isnan(want)
    assert torch.equal(torch.isinf(got[keep]), torch.isinf(want[keep]))
    fin = keep & torch.isfinite(want) & (want > 0)
    u = CS.unit_roundoff(dtype)
    assert ((got[fin].double() - want[fin].double()).abs() / want[fin].double()).max() <= 2.5 * u
    assert got[0] == 0 and got[1] == inf and torch.isfinite(got[4])


# ----------------------------------------------------------------------------- the IR op, compiled


def _program(B, C, T, K, W, dtype=torch.float32, with_s0=True, bias=True, act="silu"):
    bld = ir.Builder(f"conv_state_{T}")
    x = bld.input("x", dtype, (B, C, T))
    s0 = bld.input("s0", dtype, (B, C, W)) if with_s0 else None
    w = bld.input("w", dtype, (C, K))
    b = bld.input("b", dtype, (C,)) if bias else None
    return bld.build(list(bld.op_multi("causal_conv_state", x, s0, w, b, width=W, activation=act)))


def test_shape_rule_refuses_a_wrong_state_width_or_activation():
    from truestar.ir.core import ShapeError
    bld = ir.Builder("bad")
    x, w = bld.input("x", torch.float32, (2, 8, 5)), bld.input("w", torch.float32, (8, 4))
    with pytest.raises(ShapeError, match="width"):
        bld.op_multi("causal_conv_state", x, None, w, None, width=2, activation="silu")
    with pytest.raises(ShapeError, match="state of the previous call"):
        bld.op_multi("causal_conv_state", x, bld.input("s", torch.float32, (2, 8, 3)), w, None, width=4,
                     activation="silu")
    with pytest.raises(ShapeError, match="activation"):
        bld.op_multi("causal_conv_state", x, None, w, None, width=4, activation="relu")
    with pytest.raises(ShapeError, match="at least one step"):
        bld.op_multi("causal_conv_state", bld.input("e", torch.float32, (2, 8, 0)), None, w, None, width=4,
                     activation="silu")


def test_ir_reference_is_the_definition():
    x, s0, w, b = _inputs(dtype=torch.float64)
    y, S = ir.run(_program(3, 40, 9, 4, 4, torch.float64), x, s0, w, b)
    ry, rS = CS.reference(x, s0, w, b, 4, "silu")
    assert torch.equal(y, ry) and torch.equal(S, rS)


def _compiled(device, T=9, **kw):
    from truestar.compiler import compile_program
    return compile_program(_program(3, 40, T, 4, 4, **kw), device, "float32")


def _first_call_checked(device):
    cp = _compiled(device)
    xs = [t.to(device) for t in _inputs()]
    y, S = cp(xs)
    assert not cp.report.fallbacks
    assert "causal_conv_state" in str(cp.report.entries), cp.report.entries
    assert _err(y, *[t.cpu() for t in xs], 4, "silu") <= CS.tolerance(torch.float32, 4)
    y2, S2 = cp(xs)
    assert torch.equal(y, y2) and torch.equal(S, S2)
    return cp


def test_compiled_cpu_runs_the_op_as_one_checked_step():
    _first_call_checked("cpu")


def _planted(device, monkeypatch):
    """The first run check refuses an output 10x the measured rounding off float64 (rule 19), and
    the bound sits below that; the correct output passes."""
    from truestar.compiler.runtime import ProgramMismatchError
    xs = [t.to(device) for t in _inputs(B=3, C=256, T=9)]
    y, _ = CS.causal_conv_state(*xs, 4, "silu")
    cpu = [t.cpu() for t in xs]
    measured = _err(y, *cpu, 4, "silu")
    tol = CS.tolerance(torch.float32, 4)
    assert 0 < measured <= tol < 9 * measured, (measured, tol)
    ref, _ = CS.reference(*cpu, 4, "silu")
    M = CS.magnitude(*cpu, 4)
    floor = 4 * ref.pow(2).mean().sqrt()
    shift = (10 * measured * torch.maximum(M, floor)).to(device)
    real = CS.causal_conv_state

    def wrong(*a, **k):
        y, S = real(*a, **k)
        return (y.double() + shift).to(y.dtype), S
    monkeypatch.setattr(CS, "causal_conv_state", wrong)
    from truestar.compiler import compile_program
    cp = compile_program(_program(3, 256, 9, 4, 4), device, "float32")
    with pytest.raises(ProgramMismatchError):
        cp(xs)
    monkeypatch.setattr(CS, "causal_conv_state", real)
    cp = compile_program(_program(3, 256, 9, 4, 4), device, "float32")
    cp(xs)
    # a state that is not an exact copy is refused too (its bar is 0)

    def stale(*a, **k):
        y, S = real(*a, **k)
        return y, S + 1e-6 * S.abs().max()
    monkeypatch.setattr(CS, "causal_conv_state", stale)
    cp = compile_program(_program(3, 256, 9, 4, 4), device, "float32")
    with pytest.raises(ProgramMismatchError):
        cp(xs)


def test_planted_error_ten_times_the_rounding_is_refused_on_the_cpu(monkeypatch):
    _planted("cpu", monkeypatch)


def _refused(device, monkeypatch, plant, xs=None):
    """Whether the first run check refuses the op's results changed by ``plant(y, S) -> (y, S)``."""
    from truestar.compiler import compile_program
    from truestar.compiler.runtime import ProgramMismatchError
    xs = xs or [t.to(device) for t in _inputs(B=3, C=256, T=9)]
    real = CS.causal_conv_state
    monkeypatch.setattr(CS, "causal_conv_state", lambda *a, **k: plant(*real(*a, **k)))
    try:
        cp = compile_program(_program(*xs[0].shape, 4, 4), device, "float32")
        try:
            cp(xs)
        except ProgramMismatchError:
            return True
        return False
    finally:
        monkeypatch.setattr(CS, "causal_conv_state", real)


def _one_ulp_state(device, monkeypatch):
    """The state is a copy: one element one ulp off, or every element one ulp up, must be refused
    (review 03 H1: both were accepted through the generic fallbacks of the region check)."""
    def one(y, S):
        S = S.clone()
        S[1, 7, 2] = torch.nextafter(S[1, 7, 2], torch.tensor(float("inf"), device=S.device))
        return y, S

    def all_up(y, S):
        return y, S * (1 + 2.0 ** -23)
    assert not _refused(device, monkeypatch, lambda y, S: (y, S))       # the untouched results pass
    assert _refused(device, monkeypatch, one)
    assert _refused(device, monkeypatch, all_up)


def _small_channel(device, monkeypatch):
    """y in a channel whose terms are 1e-4 of the others, off by 100 times the bound times its own
    term magnitude, must be refused: the bound is per element over M, not over a floor of the rms
    of y (review 03 M1: accepted up to about 1000x before)."""
    x, s0, w, b = _inputs(B=3, C=256, T=9)
    w[5] *= 1e-4
    b[5] *= 1e-4
    xs = [t.to(device) for t in (x, s0, w, b)]
    M = CS.magnitude(x, s0, w, b, 4)
    tol = CS.tolerance(torch.float32, 4)
    shift = torch.zeros_like(M)
    shift[:, 5] = 100 * tol * M[:, 5]
    shift = shift.to(device)
    assert not _refused(device, monkeypatch, lambda y, S: (y, S), xs)
    assert _refused(device, monkeypatch, lambda y, S: ((y.double() + shift).to(y.dtype), S), xs)


def test_a_one_ulp_state_is_refused_on_the_cpu(monkeypatch):
    _one_ulp_state("cpu", monkeypatch)


def test_a_small_channel_is_held_to_its_own_bound_on_the_cpu(monkeypatch):
    _small_channel("cpu", monkeypatch)


# ----------------------------------------------------------------------------- CUDA (Triton)


@needs_cuda
@pytest.mark.parametrize("shape", [(3, 40, 9, 4, 4), (2, 256, 1, 4, 4), (2, 33, 17, 3, 2), (2, 8192, 1, 4, 4),
                                   (2, 8192, 40, 4, 4)])
@pytest.mark.parametrize("with_s0", [True, False])
def test_triton_kernel_is_within_the_bound_and_the_state_is_exact(shape, with_s0):
    B, C, T, K, W = shape
    xs = _inputs(B, C, T, K, W, s0=with_s0)
    y, S = CS.causal_conv_state(*[None if t is None else t.cuda() for t in xs], W, "silu")
    assert CS.last_call()["impl"] == "triton"
    assert _err(y, *xs, W, "silu") <= CS.tolerance(torch.float32, K)
    assert torch.equal(S.double().cpu(), CS.reference(*xs, W, "silu")[1])


@needs_cuda
def test_triton_kernel_on_a_transposed_input_as_the_layers_pass_it():
    """The layers hand the convolution x as a transposed view ([B, T, C] memory)."""
    x, s0, w, b = _inputs(B=2, C=96, T=11)
    xt = x.transpose(1, 2).contiguous().cuda().transpose(1, 2)
    y, S = CS.causal_conv_state(xt, s0.cuda(), w.cuda(), b.cuda(), 4, "silu")
    yc, Sc = CS.causal_conv_state(x.cuda(), s0.cuda(), w.cuda(), b.cuda(), 4, "silu")
    assert torch.equal(y, yc) and torch.equal(S, Sc)


@needs_cuda
def test_triton_kernel_float64():
    xs = _inputs(dtype=torch.float64)
    y, S = CS.causal_conv_state(*[t.cuda() for t in xs], 4, "silu")
    ry, rS = CS.reference(*xs, 4, "silu")
    assert (y.cpu() - ry).abs().max() < 1e-13 and torch.equal(S.cpu(), rS)


@needs_cuda
def test_triton_kernel_is_bitwise_run_to_run_and_batch_invariant():
    _invariance("cuda")


@needs_cuda
def test_compiled_cuda_runs_the_kernel_as_one_checked_step():
    _first_call_checked("cuda")
    assert CS.last_call()["impl"] == "triton"


@needs_cuda
def test_planted_error_ten_times_the_rounding_is_refused_on_cuda(monkeypatch):
    _planted("cuda", monkeypatch)


@needs_cuda
def test_a_one_ulp_state_is_refused_on_cuda(monkeypatch):
    _one_ulp_state("cuda", monkeypatch)


@needs_cuda
def test_a_small_channel_is_held_to_its_own_bound_on_cuda(monkeypatch):
    _small_channel("cuda", monkeypatch)


# ----------------------------------------------------------------------------- review 03 M2, L5


def _island_refused(device, monkeypatch, plant):
    """A causal_conv_state declared float32 inside a bfloat16 mixed program (a float32 island): is
    its result, changed by ``plant``, refused?"""
    from truestar.compiler import compile_program
    from truestar.compiler.runtime import ProgramMismatchError
    xs = [t.to(device) for t in _inputs(B=2, C=64, T=7, bias=False)[:3]]
    bld = ir.Builder("island")
    x = bld.input("x", torch.float32, (2, 64, 7))
    s0 = bld.input("s0", torch.float32, (2, 64, 4))
    w = bld.input("w", torch.float32, (64, 4))
    prog = bld.build(list(bld.op_multi("causal_conv_state", x, s0, w, None, width=4, activation="silu")))
    real = CS.causal_conv_state
    monkeypatch.setattr(CS, "causal_conv_state", lambda *a, **k: plant(*real(*a, **k)))
    try:
        cp = compile_program(prog, device, "bfloat16", mixed=True)
        try:
            y, _ = cp(xs[:3])
        except ProgramMismatchError:
            return True
        assert y.dtype == torch.float32                      # the island computes in float32
        return False
    finally:
        monkeypatch.setattr(CS, "causal_conv_state", real)


def _island(device, monkeypatch):
    """Review 03 M2: the bar is the dtype the node computes in, not the program's. A float32 island
    of a bfloat16 program off by 1000 times the float32 bound (6e-4 of its terms, 30 times under the
    bfloat16 bar) is refused; the untouched island passes (it failed before: the op's reference gave
    float64 where the declared precision evaluation wants the declared dtype)."""
    x, s0, w, _ = _inputs(B=2, C=64, T=7, bias=False)
    M = CS.magnitude(x, s0, w, None, 4)
    shift = (1000 * CS.tolerance(torch.float32, 4) * M).to(device)
    assert 1000 * CS.tolerance(torch.float32, 4) < CS.tolerance(torch.bfloat16, 4) / 30
    assert not _island_refused(device, monkeypatch, lambda y, S: (y, S))
    assert _island_refused(device, monkeypatch, lambda y, S: ((y.double() + shift).to(y.dtype), S))


def test_a_float32_island_is_held_to_the_float32_bar_on_the_cpu(monkeypatch):
    _island("cpu", monkeypatch)


@needs_cuda
def test_a_float32_island_is_held_to_the_float32_bar_on_cuda(monkeypatch):
    _island("cuda", monkeypatch)


def _deriv_program(op, wrt, B=3, C=40, T=9, K=4, W=4):
    bld = ir.Builder(op)
    shapes = [(B, C, T), (B, C, W), (C, K), (C,)]
    ins = [bld.input(n, torch.float32, s) for n, s in zip(("x", "s0", "w", "b"), shapes)]
    if op == "causal_conv_state_vjp":
        cot = [bld.input("dy", torch.float32, (B, C, T)), bld.input("dS", torch.float32, (B, C, W))]
        return bld.build([bld.op(op, *ins, *cot, width=W, activation="silu", wrt=wrt)]), shapes + [(B, C, T), (B, C, W)]
    tans = [bld.input("t" + n, torch.float32, s) for n, s in zip(("x", "s0", "w", "b"), shapes)]
    return bld.build(list(bld.op_multi(op, *ins, *tans, width=W, activation="silu"))), shapes * 2


def _deriv_refused(device, monkeypatch, op, wrt, plant):
    from truestar.compiler import compile_program
    from truestar.compiler import runtime as RT
    from truestar.compiler.runtime import ProgramMismatchError
    prog, shapes = _deriv_program(op, wrt)
    g = torch.Generator().manual_seed(3)
    xs = [torch.randn(s, generator=g).to(device) for s in shapes]
    real = RT.INDEX_IMPLS[op]
    monkeypatch.setitem(RT.INDEX_IMPLS, op, lambda rt, a, args: plant(real(rt, a, args), args))
    try:
        cp = compile_program(prog, device, "float32")
        try:
            cp(xs)
        except ProgramMismatchError:
            return True
        return False
    finally:
        monkeypatch.setitem(RT.INDEX_IMPLS, op, real)


def _measured(op, wrt, outs, args):
    """(largest error over the term magnitude, that magnitude) of the step's first result."""
    from truestar.ir import conv_state_ops as O
    a = {"width": 4, "activation": "silu", "wrt": wrt}
    a64 = [t.double().cpu() for t in args]
    if op == "causal_conv_state_vjp":
        ref = O._ref_vjp(a, a64, None)
        mag = CS.vjp_magnitude(*a64[:4], 4, "silu", a64[4], a64[5], wrt)
    else:
        ref = O._ref_jvp(a, a64, None)[0]
        mag = CS.jvp_magnitude(*a64[:4], 4, "silu", *a64[4:])
    return ((outs[0].double().cpu() - ref).abs() / mag).max().item(), mag


def _derivative_bars(device, monkeypatch, op, wrt):
    """Review 03 L5: the derivative ops are held to their derived bound (conv_state.grad_tolerance
    over the term magnitude), not the base tolerance. A plant of 10 times the measured rounding
    (bar / measured is 7 to 17 for these) is refused, the untouched results pass; before, the
    base 2e-5 bar over 4 rms accepted it."""
    seen = {}

    def keep(outs, args):
        seen["e"], seen["mag"] = _measured(op, wrt, outs, args)
        return outs
    assert not _deriv_refused(device, monkeypatch, op, wrt, keep)

    def wrong(outs, args):
        o = outs[0]
        return [(o.double() + 10 * seen["e"] * seen["mag"].to(o.device)).to(o.dtype)] + list(outs[1:])
    assert _deriv_refused(device, monkeypatch, op, wrt, wrong)


@pytest.mark.parametrize("op,wrt", [("causal_conv_state_vjp", 0), ("causal_conv_state_vjp", 1),
                                    ("causal_conv_state_jvp", None)])
def test_derivative_ops_are_held_to_their_derived_bound_on_the_cpu(monkeypatch, op, wrt):
    _derivative_bars("cpu", monkeypatch, op, wrt)


@needs_cuda
@pytest.mark.parametrize("op,wrt", [("causal_conv_state_vjp", 0), ("causal_conv_state_jvp", None)])
def test_derivative_ops_are_held_to_their_derived_bound_on_cuda(monkeypatch, op, wrt):
    _derivative_bars("cuda", monkeypatch, op, wrt)


def _weight_and_bias_bars(device, monkeypatch, wrt):
    """The cotangents of w and b sum B T terms: their bar is a worst case bound (gamma_(BT + 3) +
    12 u over the term magnitude), 50 to 470 times the rounding measured on random data, still 8 to
    70 times under the old base bar (approved by the project decision under rule 19 as a derived worst
    case bound). It is live at both ends: the untouched result and one off by half the bar pass,
    one off by 1.5 times the bar is refused."""
    op = "causal_conv_state_vjp"

    def shifted(factor):
        def plant(outs, args):
            a64 = [t.double().cpu() for t in args]
            mag = CS.vjp_magnitude(*a64[:4], 4, "silu", a64[4], a64[5], wrt)
            tol = CS.grad_tolerance(torch.float32, CS.vjp_length(a64[0], wrt, 4))
            o = outs[0]
            return [(o.double() + factor * tol * mag.to(o.device)).to(o.dtype)]
        return plant
    assert not _deriv_refused(device, monkeypatch, op, wrt, lambda outs, args: outs)
    assert not _deriv_refused(device, monkeypatch, op, wrt, shifted(0.5))
    assert _deriv_refused(device, monkeypatch, op, wrt, shifted(1.5))


@pytest.mark.parametrize("wrt", [2, 3])
def test_weight_and_bias_cotangents_refuse_1_5x_and_accept_0_5x_their_bar_on_the_cpu(monkeypatch, wrt):
    _weight_and_bias_bars("cpu", monkeypatch, wrt)


@needs_cuda
@pytest.mark.parametrize("wrt", [2, 3])
def test_weight_and_bias_cotangents_refuse_1_5x_and_accept_0_5x_their_bar_on_cuda(monkeypatch, wrt):
    _weight_and_bias_bars("cuda", monkeypatch, wrt)


def test_the_compiled_step_takes_operands_of_mixed_dtypes():
    """A program may hand the step x in float64 (a value kept in float64 by the importer's
    convention) and the state in float32 (a cached input), as Falcon H1's float32 step does: the
    step computes in the promoted dtype, as the plain chain it replaced did (torch.cat promotes),
    instead of refusing (the Falcon H1 CPU decode failed with a ConvStateError before)."""
    from truestar.compiler import runtime as RT
    x, s0, w, b = _inputs(dtype=torch.float64)
    a = {"width": 4, "activation": "silu"}
    y, S = RT._index_causal_conv_state(None, a, [x, s0.float(), w.float(), b])
    ry, rS = CS.reference(x, s0.float().double(), w.float().double(), b, 4, "silu")
    assert y.dtype == S.dtype == torch.float64
    assert (y - ry).abs().max() < 1e-13 and torch.equal(S, rS)
