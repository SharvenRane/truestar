"""The compiled executor's opt in projection mode (compiler/project.py, docs/GEMM_VERIFY.md):
TRUESTAR_VERIFY=first+project or verify="project". The default verification is unchanged; the first
call's large contractions are judged by the prefilter, which defers to the full checks; later calls
are checked by the projection (TS2130) and recompute digests (TS2131)."""

import copy

import pytest
import torch

from truestar import kernel as K
from truestar.compiler import ProgramMismatchError, compile_program, lower
from truestar.compiler import project as PJ
from truestar.compiler import runtime as R
from truestar.ir.core import Builder
from truestar.kernel import gemmproject as GP


def _linear_prog(M=128, K=256, N=256, op="linear"):
    b = Builder(f"proj_{op}")
    x = b.input("x", torch.float32, (M, K))
    w = b.input("w", torch.float32, (N, K) if op == "linear" else (K, N))
    return b.build([b.op(op, x, w, None) if op == "linear" else b.op(op, x, w)])


def _inputs(M=128, K=256, N=256, op="linear", seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(M, K, generator=g), torch.randn(*((N, K) if op == "linear" else (K, N)), generator=g)]


@pytest.fixture
def small(monkeypatch):
    """Every contraction is large enough for the prefilter (the tests stay fast)."""
    monkeypatch.setattr(GP, "MIN_WORK", 0)


def _contraction_step(cp):
    return next(s for s in cp.plan.steps if s.check is not None and s.ops() in (["linear"], ["matmul"]))


def test_the_default_never_projects(small, monkeypatch):
    monkeypatch.delenv("TRUESTAR_VERIFY", raising=False)
    monkeypatch.setenv("TRUESTAR_RECHECK", "1")     # each pass checks again (no check receipt reuse)
    prog = _linear_prog()
    xs = _inputs()
    for env in (None, "first"):
        if env:
            monkeypatch.setenv("TRUESTAR_VERIFY", env)
        K.compiler.clear_memory_cache()           # a new process: every kernel check runs again
        cp = compile_program(prog, "cpu", "float32")
        cp(xs)
        cp(xs)
        assert cp.projection == PJ.summary([])
        assert not hasattr(_contraction_step(cp), "projected")
        assert all(not rt.project for rt in cp._bound.values())
        assert cp.kernel_verify_seconds > 0 and cp.region_verify_seconds > 0


@pytest.mark.parametrize("how", ["arg", "env"])
def test_project_mode_accepts_and_returns_the_same_bits(small, monkeypatch, how):
    monkeypatch.delenv("TRUESTAR_VERIFY", raising=False)
    prog = _linear_prog()
    xs = _inputs()
    base = compile_program(prog, "cpu", "float32")
    want1, want2 = base(xs), base(xs)
    K.compiler.clear_memory_cache()
    if how == "env":
        monkeypatch.setenv("TRUESTAR_VERIFY", "first+project")
        cp = compile_program(prog, "cpu", "float32")
    else:
        cp = compile_program(prog, "cpu", "float32", verify="project")
    got1 = cp(xs)
    st = cp.projection
    assert st["accepted"] == 1 and st["deferred"] == 0
    assert _contraction_step(cp).projected["accepted"]
    # the prefilter stood for the kernel's own first launch check and the region check
    assert cp.region_verify_seconds == 0.0 and cp.kernel_verify_seconds == 0.0
    assert cp.end_to_end_verify_seconds > 0          # the end to end check is unchanged
    assert cp.verified and cp.compile_cache["verify"] == "off"
    got2 = cp(xs)
    assert cp.projection["later_checks"] == 1
    assert all(torch.equal(a, b) for a, b in zip(got1 + got2, want1 + want2))


def test_a_deferred_contraction_gets_the_default_checks(small, monkeypatch):
    monkeypatch.setattr(GP, "MISS", 1e-300)       # a threshold no residual meets: always defer
    prog = _linear_prog(op="matmul")
    K.compiler.clear_memory_cache()
    cp = compile_program(prog, "cpu", "float32", verify="project")
    cp(_inputs(op="matmul"))
    st = cp.projection
    assert st["accepted"] == 0 and st["deferred"] == 1 and st["reasons"]
    assert cp.region_verify_seconds > 0 and cp.kernel_verify_seconds > 0


def test_a_wrong_kernel_is_still_refused_at_the_first_call(small, monkeypatch):
    def bad_matmul(L, node):
        lv = lower._matmul_lv(L, node, L.operand(node.inputs[0]), L.operand(node.inputs[1]), L.shape_of(node.output))
        fn = lv.fn
        lv.fn = lambda idx, lo: fn(idx, lo) * 1.01
        return lv
    monkeypatch.setitem(lower.RULES, "matmul", bad_matmul)
    cp = compile_program(_linear_prog(op="matmul"), "cpu", "float32", verify="project")
    with pytest.raises(ProgramMismatchError) as e:
        cp(_inputs(op="matmul"))
    assert e.value.op == "matmul"
    assert cp.projection["deferred"] == 1 and cp.projection["accepted"] == 0


def _corrupt_after_first_call(cp, how):
    st = _contraction_step(cp)
    run = st.run

    def corrupted(env, rt):
        run(env, rt)
        out = env[st.check.outs[0][2]]
        if how == "scale":
            env[st.check.outs[0][2]] = out * 1.5
        else:
            bad = out.clone()
            bad[3, 7] += 1e4
            env[st.check.outs[0][2]] = bad
    st.run = corrupted
    cp.plan._tapes = False      # the default loop runs the steps (a CPU tape would replay the kernels)


@pytest.mark.parametrize("how", ["scale", "entry"])
def test_a_later_call_fault_raises_ts2130(small, how):
    prog = _linear_prog()
    xs = _inputs()
    cp = compile_program(prog, "cpu", "float32", verify="project")
    cp(xs)
    _corrupt_after_first_call(cp, how)
    with pytest.raises(PJ.ProjectionFaultError) as e:
        cp(xs)
    assert "[TS2130]" in str(e.value) and e.value.op == "linear" and e.value.code == "TS2130"
    assert isinstance(e.value, ProgramMismatchError) and e.value.excess > 1.0
    # the default checks only the first call: the same fault comes back unnoticed
    base = compile_program(prog, "cpu", "float32")
    want = base(xs)
    _corrupt_after_first_call(base, how)
    got = base(xs)
    assert not torch.equal(got[0], want[0])


class _TinyLM(torch.nn.Module):
    def __init__(self, d=32, layers=2, vocab=32):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True)
                                           for _ in range(layers)])
        self.head = torch.nn.Linear(d, vocab)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def _recompute_lm(verify):
    from torch.export import Dim

    from truestar import ir
    from truestar import train as T
    torch.manual_seed(0)
    model = _TinyLM().eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 32),), dynamic_shapes=({0: Dim("B", max=16)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    inputs = [torch.randn(4, 16, 32), torch.randint(0, 32, (4, 16))] + \
        [dict(model.named_parameters())[n].detach() for n in names]
    mp0 = compile_program(gp, "cpu", "float32").memory_plan({"B": 4})
    cp = compile_program(gp, "cpu", "float32", memory_budget=mp0.resident_bytes + int(mp0.peak_bytes * 0.85),
                         memory_dims={"B": 4}, recompute=True, verify=verify)
    return gp, cp, inputs


def test_recomputed_values_are_compared_by_digest_on_later_calls():
    gp, cp, inputs = _recompute_lm("project")
    victims = [s for s in cp.plan.steps if isinstance(s, R.RecomputeStep) and s.producer.kind == "kernel"]
    assert victims
    want = compile_program(gp, "cpu", "float32")(inputs)
    first = cp(inputs)
    second = cp(inputs)
    assert cp.projection["digests"] >= len(victims)
    assert all(torch.equal(a, b) for a, b in zip(first + second, want + want))
    victim = victims[0]
    run = victim.producer.run

    def corrupted(env, rt):
        s = victim.producer.in_slots[0]
        env[s] = env[s] * 1.5 + 0.25        # a stale or reused buffer handed to the recompute
        run(env, rt)
    victim.run = corrupted
    with pytest.raises(PJ.RecomputeDigestError) as e:
        cp(inputs)
    assert "[TS2131]" in str(e.value) and e.value.code == "TS2131"


def test_conv2d_is_prefiltered_but_not_checked_on_later_calls(small):
    b = Builder("proj_conv")
    x = b.input("x", torch.float32, (2, 16, 12, 12))
    w = b.input("w", torch.float32, (32, 16, 3, 3))
    prog = b.build([b.op("conv2d", x, w, None, stride=[1, 1], padding=[1, 1], dilation=[1, 1], groups=1)])
    g = torch.Generator().manual_seed(3)
    xs = [torch.randn(2, 16, 12, 12, generator=g), torch.randn(32, 16, 3, 3, generator=g)]
    cp = compile_program(prog, "cpu", "float32", verify="project")
    want = compile_program(prog, "cpu", "float32")(xs)
    got = cp(xs)
    assert [(s.ops(), type(s.check)) for s in cp.plan.steps] == [(["conv2d"], R.GroupCheck)]
    assert cp.projection["accepted"] == 1
    assert torch.equal(got[0], want[0])
    cp(xs)
    assert cp.projection["later_checks"] == 0
