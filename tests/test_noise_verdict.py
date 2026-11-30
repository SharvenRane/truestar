"""The noise verdict: the end to end check of a float32 training step by default (docs/TRAINING.md,
Verified by default).

Every float output is held to NOISE_FACTOR times the distance from float64 of an independent
correct float32 evaluation of the same step (the reference interpreter computing in float32), both
measured against the float64 reference taking this run's decisions at near ties; an output computed
from other outputs (a new weight from its new momentum) is judged from their compiled values.

* a correct SGD or AdamW step passes by default (``update=``), with every output's numbers listed;
* a relu mask decided the other way on a near tie is adjudicated (named, TS783) instead of refused,
  which the older default refused;
* still refused: one element 1% off, a gradient stored in float16 or bfloat16, a wrong optimizer
  formula (wrong decay sign, a mean over n - 1), a wiring fault next to a near tie and a mask moved by
  a wiring fault (a decision far from a tie).

Faults are injected after the region checks (the compiled plan's outputs are replaced), so only the
end to end check stands between them and the caller.
"""

import copy
import os
import tempfile
import warnings

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir, train as T  # noqa: E402
from truestar.compiler import ProgramMismatchError, compile_program  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(64, 256), nn.Linear(256, 32)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def _step(opt, dev, batch=64):
    torch.manual_seed(0)
    m = MLP().eval()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(batch, 64, generator=g)
    y = torch.randint(0, 32, (batch,), generator=g)
    prog = ir.import_module(copy.deepcopy(m), (x,), name="mlp_train")
    st = T.build_train_step(prog, T.CrossEntropy(), opt, params=m)
    lst = []
    for i, n in enumerate(v.name for v in st.program.inputs):
        if i == 0:
            lst.append(x.to(dev))
        elif i == 1:
            lst.append(y.to(dev))
        elif n == "lr":
            lst.append(torch.tensor(opt.lr, dtype=torch.float32, device=dev))
        else:
            t = st.initial[n]
            lst.append(t.to(dev, torch.float32) if t.is_floating_point() else t.to(dev))
    upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}
    return st, lst, upd


OPTS = {"sgd": lambda: T.SGD(1e-2, momentum=0.9), "adamw": lambda: T.AdamW(1e-3, weight_decay=0.01)}


def _swap_outputs(cp, change):
    """Replace the compiled plan's outputs after its region checks (a code generator or wiring bug
    the region checks cannot see)."""
    real = cp.plan.run

    def run(*a, **kw):
        outs = list(real(*a, **kw))
        change(outs)
        return outs
    cp.plan.run = run


def _index(st, name):
    return [v.name for v in st.program.outputs].index(name)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("opt", sorted(OPTS))
def test_a_correct_step_passes_by_default_and_lists_every_output(device, opt):
    st, lst, upd = _step(OPTS[opt](), device)
    cp = compile_program(st.program, device, "float32", graphs="off")
    cp([t.clone() for t in lst], update=upd)
    assert cp.verified
    rows = {r["output"]: r for r in cp.noise_bounds}
    assert set(rows) == {v.name for v in st.program.outputs}
    for r in rows.values():
        assert r["error"] <= r["bar"] or r["bar"] == 0.0
    # a new weight is judged from its new momentum or moments (the cut), and its bar is tight
    w = rows["fc1.weight_new"]
    assert w["level"] == 1 and w["via"] and w["bar"] < 1e-5
    # the gradient's state is judged on the whole program, by its own float32 evaluation
    m = rows["fc1.weight_momentum" if opt == "sgd" else "fc1.weight_exp_avg"]
    assert m["level"] == 0 and 0 < m["float32_error"] < 1e-5 and m["bar"] == pytest.approx(
        max(R.NOISE_FACTOR * m["float32_error"], R.NOISE_FLOOR))


FAULTS = {
    # one element of the gradient state 1% off: its largest element, and one of typical size
    "elem_max": lambda t: t.view(-1).__setitem__(int(t.abs().argmax()), t.view(-1)[int(t.abs().argmax())] * 1.01),
    "elem_rms": lambda t: t.view(-1).__setitem__(
        int((t.abs().reshape(-1) - t.pow(2).mean().sqrt()).abs().argmin()),
        t.view(-1)[int((t.abs().reshape(-1) - t.pow(2).mean().sqrt()).abs().argmin())] * 1.01),
    # the gradient accumulated or stored in a 16 bit dtype
    "float16": lambda t: t.copy_(t.to(torch.float16).to(t.dtype)),
    "bfloat16": lambda t: t.copy_(t.to(torch.bfloat16).to(t.dtype)),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("opt", sorted(OPTS))
@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_a_fault_in_the_gradient_state_is_refused_by_default(device, opt, fault):
    st, lst, upd = _step(OPTS[opt](), device)
    name = "fc1.weight_momentum" if opt == "sgd" else "fc1.weight_exp_avg"
    k = _index(st, name)
    cp = compile_program(st.program, device, "float32", graphs="off")

    def change(outs):
        outs[k] = outs[k].clone()
        FAULTS[fault](outs[k])
    _swap_outputs(cp, change)
    with pytest.raises(ProgramMismatchError) as e:
        cp([t.clone() for t in lst], update=upd)
    assert e.value.stage == "end_to_end" and e.value.value == name
    assert "independent float32 evaluation" in str(e.value)


@pytest.mark.parametrize("device", DEVICES)
def test_one_element_of_a_new_weight_1_percent_off_is_refused_through_its_moments(device):
    """AdamW's first update divides by |g|: an entry whose gradient cancels moves by about lr either
    way, so the new weight is far from float64 in every correct float32 run. Judged from its compiled
    moments, its bar is a few roundings, and one element 1% off is far beyond it."""
    st, lst, upd = _step(OPTS["adamw"](), device)
    k = _index(st, "fc2.weight_new")
    cp = compile_program(st.program, device, "float32", graphs="off")

    def change(outs):
        outs[k] = outs[k].clone()
        FAULTS["elem_rms"](outs[k])
    _swap_outputs(cp, change)
    with pytest.raises(ProgramMismatchError, match="judged from the compiled outputs") as e:
        cp([t.clone() for t in lst], update=upd)
    assert e.value.value == "fc2.weight_new"


class AdamWWrongDecaySign(T.AdamW):
    def emit(self, e, params, grads, state, lr):
        wd = self.weight_decay
        self.weight_decay = -wd
        try:
            return super().emit(e, params, grads, state, lr)
        finally:
            self.weight_decay = wd


class SGDOverNMinus1(T.SGD):
    def emit(self, e, params, grads, state, lr):
        grads = [e.op("mul", g, e.const(64 / 63, g.type.dtype)) for g in grads]
        return super().emit(e, params, grads, state, lr)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bug,base,watch", [
    (AdamWWrongDecaySign, "adamw", "fc1.weight_new"),
    (SGDOverNMinus1, "sgd", "fc1.weight_momentum"),
], ids=["adamw_wrong_decay_sign", "sgd_grad_over_n_minus_1"])
def test_a_wrong_optimizer_formula_is_refused_by_default(device, bug, base, watch):
    good, lst, upd = _step(OPTS[base](), device)
    kw = dict(weight_decay=0.01) if base == "adamw" else dict(momentum=0.9)
    bad, _, _ = _step(bug(1e-3 if base == "adamw" else 1e-2, **kw), device)
    wrong = compile_program(bad.program, device, "float32", verify="off", graphs="off")(
        [t.clone() for t in lst])
    cp = compile_program(good.program, device, "float32", graphs="off")
    cp.plan.run = lambda args, rt, own=False: [w.clone() for w in wrong]
    with pytest.raises(ProgramMismatchError) as e:
        cp([t.clone() for t in lst], update=upd)
    assert e.value.value == watch, str(e.value)


# ----------------------------------------------------------------------------- near ties

TIE = 2.0 ** -30          # the float64 value of h[0, 0]: positive, far below float32 rounding of h


def tie_program(wiring_output: bool = False, argmax: bool = False):
    """As tests/test_near_tie_diagnosis.py: h = x @ w is its own kernel, the mask gt(h, 0) is decided
    in a later kernel on the h that kernel received, as a relu's gradient is. With ``argmax`` the
    program also returns the argmax of each row of h + v, whose row 0 is tied at columns 0 and 1."""
    g = torch.Generator().manual_seed(0)
    b = Builder("tie")
    x = b.input("x", torch.float32, ("B", 8))
    u = b.input("u", torch.float32, ("B", 8))
    w = torch.randn(8, 8, generator=g)
    w[0, 0] = 1.0
    h = b.op("matmul", x, b.param("w", w))
    z = b.op("matmul", b.op("relu", h), b.param("w2", torch.randn(8, 8, generator=g)))
    mask = b.op("gt", h, b.param("zero", torch.zeros(())))
    y = b.op("where", mask, b.op("add", u, z), b.op("full_like", u, value=0.0, dtype=None))
    outs = [b.op("tanh", y)]
    if wiring_output:
        outs.append(b.op("select", b.op("permute", z, dims=[1, 0]), dim=0, index=3))
    xv = torch.randn(4, 8, generator=g)
    xv[0] = 0.0
    xv[0, 0] = TIE                        # h[0, 0] = TIE * w[0, 0] exactly, in float32 and float64
    uv = torch.randn(4, 8, generator=g)
    uv[0, 0] = 2.0
    return b.build(outs), [xv, uv]


def nudge_across_the_tie(cp):
    """The compiled h lands on the other side of 0 at [0, 0], by 2^-29 (a rounding size difference)."""
    step = next(s for s in cp.plan.steps if s.ops() == ["matmul"])
    real = step.run

    def run(env, rt):
        real(env, rt)
        env[step.out] = env[step.out].clone()
        env[step.out][0, 0] -= 2 * TIE

    step.run = run


@pytest.mark.parametrize("device", DEVICES)
def test_a_near_tie_in_a_state_writing_call_is_adjudicated_not_refused(device):
    """Before: the default of a call that writes its state (donate=True) was the derived bound, and the
    flipped mask moved the output far beyond it: refused. Now the run's decision is replayed in the
    float64 reference, named (TS783, near_ties) and the output judged against that replay."""
    prog, inputs = tie_program()
    cp = compile_program(prog, device)
    nudge_across_the_tie(cp)
    with pytest.warns(R.NearTieWarning, match="TS783") as rec:
        cp([t.to(device) for t in inputs], donate=True)
    assert cp.verified
    [tie] = cp.near_ties
    assert tie["value"] == "gt" and tie["at"] == [0, 0] and tie["lhs_value"] == TIE and tie["near"]
    assert "%gt = gt(%matmul, %zero) on 1 element(s), first at [0, 0]" in str(rec[0].message)
    # the older strict rule (end_to_end="derived") still refuses the same run
    old = compile_program(prog, device, end_to_end="derived")
    nudge_across_the_tie(old)
    with pytest.raises(ProgramMismatchError):
        old([t.to(device) for t in inputs], donate=True)


def test_a_wiring_fault_next_to_a_near_tie_is_refused():
    prog, inputs = tie_program(wiring_output=True)
    cp = compile_program(prog, "cpu", end_to_end="noise")
    nudge_across_the_tie(cp)
    step = next(s for s in cp.plan.steps if s.kind == "layout" and s.nodes[0].op == "permute")
    real = step.fn
    step.fn = lambda attrs, args, shape: real(attrs, [args[0].flip(0)], shape)   # moves data wrongly
    with pytest.raises(ProgramMismatchError, match="wired wrongly") as e:
        cp(inputs)
    assert e.value.stage == "end_to_end" and e.value.value == "select"


def test_a_mask_moved_by_a_wiring_fault_is_not_a_near_tie():
    """The fault only reaches a comparison: the replay taking its decisions would explain the output
    exactly, but the decisions are taken on values far from a tie (beyond float32 noise)."""
    g = torch.Generator().manual_seed(1)
    b = Builder("mask_wiring")
    x = b.input("x", torch.float32, ("B", 8))
    h = b.op("matmul", x, b.param("w", torch.randn(8, 8, generator=g)))
    u = b.input("u", torch.float32, (8, "B"))
    ht = b.op("permute", h, dims=[1, 0])
    mask = b.op("gt", ht, b.param("zero", torch.zeros(())))
    y = b.op("where", mask, u, b.op("full_like", u, value=0.0, dtype=None))
    prog = b.build([y])
    inputs = [torch.randn(4, 8, generator=g), torch.randn(8, 4, generator=g)]
    cp = compile_program(prog, "cpu", end_to_end="noise")
    step = next(s for s in cp.plan.steps if s.kind == "layout" and s.nodes[0].op == "permute")
    real = step.fn
    step.fn = lambda attrs, args, shape: real(attrs, [args[0].flip(0)], shape)
    with pytest.raises(ProgramMismatchError, match="not a near tie") as e:
        cp(inputs)
    assert e.value.stage == "end_to_end"


def test_an_argmax_on_a_near_tie_is_adjudicated_and_one_far_from_a_tie_is_refused():
    g = torch.Generator().manual_seed(2)
    b = Builder("argmax_tie")
    x = b.input("x", torch.float32, ("B", 6))
    h = b.op("matmul", x, b.param("w", torch.eye(6)))
    idx = b.op("argmax", h, dim=1)
    y = b.op("mul", b.op("cast", idx, dtype=torch.float32), b.param("two", torch.full((), 2.0)))
    prog = b.build([y])
    xv = torch.randn(4, 6, generator=g)
    xv[0] = torch.tensor([1.0, 1.0 - 2.0 ** -40, -1.0, -1.0, -1.0, -1.0])   # float64 argmax 0; tied in float32
    xv[1] = torch.tensor([3.0, 1.0, -1.0, -1.0, -1.0, -1.0])               # far from a tie

    def nudge(cp, row, col, by):
        step = next(s for s in cp.plan.steps if s.ops() == ["matmul"])
        real = step.run

        def run(env, rt):
            real(env, rt)
            env[step.out] = env[step.out].clone()
            env[step.out][row, col] += by
        step.run = run
    cp = compile_program(prog, "cpu", end_to_end="noise")
    nudge(cp, 0, 1, 2.0 ** -22)            # one float32 rounding of 1.0 or so: column 1 wins
    with pytest.warns(R.NearTieWarning):
        cp([xv])
    [tie] = cp.near_ties
    assert tie["op"] == "argmax" and tie["at"] == [0] and tie["near"]
    # a layout step that moves rows wrongly (not region checked): the argmax is decided on values
    # far from any tie, and its index is not a near tie
    b = Builder("argmax_wiring")
    x = b.input("x", torch.float32, ("B", 6))
    ht = b.op("permute", b.op("matmul", x, b.param("w", torch.eye(6))), dims=[1, 0])
    idx = b.op("argmax", ht, dim=0)
    prog = b.build([b.op("mul", b.op("cast", idx, dtype=torch.float32), b.param("two", torch.full((), 2.0)))])
    cp = compile_program(prog, "cpu", end_to_end="noise")
    step = next(s for s in cp.plan.steps if s.kind == "layout" and s.nodes[0].op == "permute")
    real = step.fn
    step.fn = lambda attrs, args, shape: real(attrs, [args[0].flip(0)], shape)
    with pytest.raises(ProgramMismatchError, match="not a near tie"):
        cp([xv])


def test_end_to_end_noise_is_a_documented_choice_and_bad_values_are_refused():
    prog, inputs = tie_program()
    with pytest.raises(ValueError, match="'noise'"):
        compile_program(prog, "cpu", end_to_end="loose")
    cp = compile_program(prog, "cpu", end_to_end="noise")
    with warnings.catch_warnings():
        warnings.simplefilter("error")       # no tie, no warning
        cp(inputs)
    assert cp.verified and not cp.near_ties and cp.noise_bounds


def test_the_bar_rule_at_its_edges():
    cp = compile_program(tie_program()[0], "cpu")
    tol = 1e-3
    assert cp._noise_bar(1e-6, 10_000, 0, tol) == pytest.approx(8e-6)          # 8x the evaluation
    assert cp._noise_bar(0.0, 10_000, 0, tol) == R.NOISE_FLOOR                 # an exact output
    assert cp._noise_bar(1e-6, 10, 0, tol) == tol                              # small: the fixed bar too
    assert cp._noise_bar(1e-6, 10, 1, tol) == pytest.approx(8e-6)              # small, judged from its cuts
    assert cp._noise_bar(float("nan"), 10_000, 0, tol) == tol                  # no number: the fixed bar
    assert cp._noise_bar(float("inf"), 10_000, 0, tol) == tol
    assert cp._noise_bar(1.0, 10_000, 0, tol) == R.NOISE_CAP                   # never above the cap


@pytest.mark.parametrize("device", DEVICES)
def test_a_stale_compile_cache_record_reruns_from_the_saved_inputs(device, monkeypatch):
    """A program record whose output bits differ (TS1354) reruns the verified call. With update= the
    rerun's arguments were the saved copies of the updated inputs themselves: the rerun wrote the
    step into them, and the end to end check then compared against the next step's state (on CUDA,
    97 relu decisions far from their ties). The rerun now writes into a copy."""
    from truestar import compile_cache as CC
    st, lst, upd = _step(OPTS["sgd"](), device)
    first = compile_program(st.program, device, "float32", graphs="off")
    first([t.clone() for t in lst], update=upd)              # stores the program record
    real = CC.load
    monkeypatch.setattr(CC, "load", lambda key: (lambda r: r and dict(r, outputs="stale"))(real(key)))
    cp = compile_program(st.program, device, "float32", graphs="off")
    cp([t.clone() for t in lst], update=upd)
    assert cp.verified and cp.compile_cache.get("code") == "TS1354"
