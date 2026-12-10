"""Mixture of experts (truestar.moe): routing tie rule, grouped experts, importer lowering, training,
the near tie router report and the TS940 reasons for layers that are not covered.

The tiny block below has the transformers 5.x layout (a router returning (logits, weights, indices),
experts holding stacked gate_up_proj [E, 2I, H] and down_proj [E, H, I]); its eager experts loop over
experts with index_add like the library's eager implementation, so it is the eager reference. The
transformers families run when the installed transformers has them (5.x), else skip.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from truestar import ir
from truestar.ir.core import UnsupportedOpError
from truestar.moe import experts as X
from truestar.moe import grouped_experts, lowered, reference_experts, restore, route_topk, stable_topk, use_grouped
from truestar.moe.ties import router_ties


class TinyTopKRouter(nn.Module):
    def __init__(self, E, H, k):
        super().__init__()
        self.top_k, self.weight = k, nn.Parameter(torch.randn(E, H) * 0.3)

    def forward(self, hidden_states):
        logits = F.linear(hidden_states.reshape(-1, self.weight.shape[1]), self.weight)
        probs = torch.softmax(logits, dim=-1)
        top, idx = torch.topk(probs, self.top_k, dim=-1)
        return logits, top / top.sum(-1, keepdim=True), idx


class _TinyExpertWeights(nn.Module):
    """The weights of TinyExperts without a forward (classes with a forward of their own build on it:
    a forward over another forward is refused with TS943, hf525x)."""

    def __init__(self, E, H, inter):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * inter, H) * 0.2)
        self.down_proj = nn.Parameter(torch.randn(E, H, inter) * 0.2)
        self.act_fn = nn.SiLU()


class TinyExperts(_TinyExpertWeights):
    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in range(self.gate_up_proj.shape[0]):
            pos, tok = torch.where((top_k_index == e).t())
            if tok.numel() == 0:
                continue
            gate, up = F.linear(hidden_states[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            y = F.linear(self.act_fn(gate) * up, self.down_proj[e]) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out


class TinySparseMoeBlock(nn.Module):
    def __init__(self, E=4, H=16, inter=8, k=2):
        super().__init__()
        self.gate, self.experts = TinyTopKRouter(E, H, k), TinyExperts(E, H, inter)

    def forward(self, x):
        B, S, H = x.shape
        flat = x.reshape(-1, H)
        _, w, idx = self.gate(flat)
        return self.experts(flat, idx, w).reshape(B, S, H)


class TinyMoeModel(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.inp = nn.Linear(16, 16)
        self.moe = TinySparseMoeBlock(**kw)

    def forward(self, x):
        h = self.inp(x)
        return h + self.moe(h)


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    return TinyMoeModel(**kw).eval(), (torch.randn(2, 5, 16),)


# ----------------------------------------------------------------------------- routing


def test_route_topk_tie_rule():
    s = torch.tensor([[1.0, 3.0, 3.0, 2.0, 3.0], [float("nan"), 0.0, 1.0, 1.0, -1.0]])
    v, i = route_topk(s, 3)
    assert i.tolist() == [[1, 2, 4], [0, 2, 3]]       # equal scores: lower index first; NaN ranks first
    with stable_topk():
        assert torch.topk(s, 3).indices.tolist() == i.tolist()
        assert s.topk(2, dim=-1, sorted=False).indices.tolist() == i[:, :2].tolist()
    # the IR's topk follows the same rule
    ref = ir.reference.IMPLS["topk"] if hasattr(ir.reference, "IMPLS") else None
    if ref is not None:
        assert ref({"k": 3, "dim": -1, "largest": True}, [s], None)[1].tolist() == i.tolist()


# ----------------------------------------------------------------------------- grouped experts


def _expert_args(T=37, E=5, H=16, inter=8, k=2, dtype=torch.float64, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g, dtype=dtype)
    idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = torch.rand(T, k, generator=g, dtype=dtype)
    gu = torch.randn(E, 2 * inter, H, generator=g, dtype=dtype) * 0.3
    dn = torch.randn(E, H, inter, generator=g, dtype=dtype) * 0.3
    return x, idx, w, gu, dn


def test_grouped_matches_float64_and_eager_loop():
    x, idx, w, gu, dn = _expert_args()
    act = nn.SiLU()
    got = grouped_experts(x, idx, w, gu, dn, act)
    assert (got - reference_experts(x, idx, w, gu, dn, act)).abs().max() < 1e-13
    e = TinyExperts(5, 16, 8).double()
    e.gate_up_proj.data, e.down_proj.data = gu, dn
    assert (got - e(x, idx, w)).abs().max() < 1e-13
    x32, w32, gu32, dn32 = (t.float() for t in (x, w, gu, dn))
    X.reset()
    n = X.STATS["checks"]
    grouped_experts(x32, idx, w32, gu32, dn32, act)
    grouped_experts(x32, idx, w32, gu32, dn32, act)
    assert X.STATS["checks"] == n + 1 and X.last_call()["checked"] is False   # first call per signature


def test_grouped_is_bitwise_reproducible_forward_and_backward():
    x, idx, w, gu, dn = (t.float() if t.is_floating_point() else t for t in _expert_args(T=64, E=6, k=3))

    def run():
        leaves = [t.clone().requires_grad_(True) for t in (x, w, gu, dn)]
        out = grouped_experts(leaves[0], idx, leaves[1], leaves[2], leaves[3], nn.SiLU())
        out.backward(torch.ones_like(out))
        return [out.detach()] + [t.grad for t in leaves]

    a, b = run(), run()
    assert all(torch.equal(p, q) for p, q in zip(a, b))


def test_grouped_gradients_match_eager_float64():
    x, idx, w, gu, dn = _expert_args()
    e = TinyExperts(5, 16, 8).double()
    e.gate_up_proj.data, e.down_proj.data = gu.clone(), dn.clone()
    lx, lw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    e(lx, idx, lw).pow(2).sum().backward()
    gx, gw = lx.grad, lw.grad
    lx, lw = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    lgu, ldn = gu.clone().requires_grad_(True), dn.clone().requires_grad_(True)
    grouped_experts(lx, idx, lw, lgu, ldn, nn.SiLU()).pow(2).sum().backward()
    for got, want in ((lx.grad, gx), (lw.grad, gw), (lgu.grad, e.gate_up_proj.grad), (ldn.grad, e.down_proj.grad)):
        assert (got - want).abs().max() <= 1e-12 * max(1.0, want.abs().max().item())


def test_grouped_mismatch_and_bad_index_are_named(monkeypatch):
    x, idx, w, gu, dn = (t.float() if t.is_floating_point() else t for t in _expert_args(T=9))
    bad = idx.clone()
    bad[3, 1] = 7
    with pytest.raises(ValueError, match="TS1180"):
        grouped_experts(x, bad, w, gu, dn, nn.SiLU())
    real = X.grouped_experts_unchecked
    monkeypatch.setattr(X, "grouped_experts_unchecked", lambda *a: real(*a) * 1.01)
    X.reset()
    with pytest.raises(X.MoEMismatchError, match="TS1181"):
        grouped_experts(x, idx, w, gu, dn, nn.SiLU())
    X.reset()


def test_use_grouped_eager_matches_and_restores():
    model, args = _model()
    with torch.no_grad():
        want = model(*args)
        assert use_grouped(model) == ["moe.experts"]
        got = model(*args)
        restore(model)
        again = model(*args)
    assert (got - want).abs().max() < 1e-5 and torch.equal(again, want)
    assert "forward" not in model.moe.experts.__dict__


# ----------------------------------------------------------------------------- importer and training


def test_import_lowers_the_block_and_matches_float64():
    model, args = _model()
    prog = ir.import_module(model, args)
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    p64 = ir.import_module(m64, a64)
    with torch.no_grad():
        want = m64(*a64)
    got = ir.run(p64, *a64)
    got = got[0] if isinstance(got, (list, tuple)) else got
    assert (got - want).abs().max() < 1e-13
    assert prog is not None and "forward" not in model.moe.experts.__dict__   # the module is restored


def test_outside_the_lowering_the_layer_is_refused_by_name():
    """The eager experts loop has data dependent shapes; only the lowered form exports."""
    from truestar.ir.refusals import check_module
    model, args = _model()
    with pytest.raises(UnsupportedOpError, match=r"TS940.*did not run inside truestar.moe.lowered") as err:
        check_module(model, "tiny")
    assert err.value.code == "TS940"
    with lowered(model):
        check_module(model, "tiny")
        ep = torch.export.export(model, args, strict=False)
        ir.import_exported(ep, name="tiny")
    with pytest.raises(UnsupportedOpError, match="TS940"):      # the same program, outside the context
        ir.import_exported(ep, name="tiny")


def test_ir_gradients_match_eager_float64():
    from truestar.ir.autodiff import grad
    model, args = _model()
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    prog = ir.import_module(m64, a64)
    sd = dict(m64.named_parameters())
    names = [v.name for v in prog.params if v.name in sd]
    assert "moe.experts.gate_up_proj" in names and "moe.gate.weight" in names
    step = grad(prog, wrt=names, of=[0], seed="input")
    cot = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    got = ir.run(step, *a64, cot)
    g = dict(zip(names, got[len(prog.outputs):]))
    m64(*a64).backward(cot)
    for nm in names:
        assert (g[nm] - sd[nm].grad).abs().max() <= 1e-12 * max(1.0, sd[nm].grad.abs().max().item()), nm


# ----------------------------------------------------------------------------- refusals


def test_uncovered_variants_keep_ts940_with_the_reason():
    from truestar.ir.refusals import check_module

    def refused(mutate):
        model, _ = _model()
        mutate(model.moe)
        with pytest.raises(UnsupportedOpError) as err:
            check_module(model, "tiny")
        assert err.value.code == "TS940"
        return str(err.value)

    assert "capacity" in refused(lambda b: setattr(b.gate, "expert_capacity", 4))
    assert "biases" in refused(lambda b: setattr(b.experts, "has_bias", True))
    assert "transposed" in refused(lambda b: setattr(b.experts, "is_transposed", True))
    assert "not [E, 2I, H]" in refused(lambda b: setattr(b.experts, "down_proj", nn.Parameter(torch.randn(4, 8, 16))))


# ----------------------------------------------------------------------------- near tie router report


def test_router_ties_planted_and_clear():
    torch.manual_seed(0)
    model = TinySparseMoeBlock().eval()
    x = torch.randn(1, 8, 16).abs()
    r = torch.randn(16) * 0.01
    with torch.no_grad():
        model.gate.weight[0], model.gate.weight[3], model.gate.weight[1] = 0.5, -0.5, r
        model.gate.weight[2] = r * (1 + 0.2)
    clear = router_ties(model, (x,), dtype=torch.float32)
    assert clear.codes == [] and clear.layers[0].rule == "softmax" and clear.layers[0].min_ratio > 1
    with torch.no_grad():
        model.gate.weight[2] = r * (1 + 1e-7)        # experts 1 and 2 now differ by about 1e-9
    rep = router_ties(model, (x,), dtype=torch.float32)
    assert "TS1182" in rep.codes and len(rep.ties) == 8
    t = rep.ties[0]
    assert t.layer == "gate" and {t.kth, t.next} == {1, 2} and t.gap < t.bound and t.position == (0, 0)
    assert "TS1183" not in rep.codes                  # every changed choice is a near tie
    assert "TS1182 token 0 (0, 0): experts" in rep.describe()


# ----------------------------------------------------------------------------- transformers families


def _families():
    from truestar import testing_hf
    return testing_hf.available(getattr(testing_hf, "MOE_2026", {}))


@pytest.mark.parametrize("name", ["mixtral", "qwen3_moe", "olmoe", "deepseek_v3", "deepseek_v3_groups"])
def test_transformers_families_import_and_match_float64(name):
    pytest.importorskip("transformers")
    if name not in _families():
        pytest.skip("this transformers has no such family")
    from truestar import testing_hf
    model, args = testing_hf.build(name)
    if not any(hasattr(m, "gate_up_proj") for m in model.modules()):
        pytest.skip("this transformers stores experts per module (before 5.x)")
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() if a.is_floating_point() else a for a in args)
    p64 = ir.import_module(m64, a64)
    with torch.no_grad(), ir.reference.exact_float32_casts():   # the routers' .float() casts stay float64
        want = m64(*a64)[0]
    got = ir.run(p64, *a64)[0]
    assert (got - want).abs().max() / want.abs().max() < 1e-12
    assert router_ties(model, args, dtype=torch.float32).layers


def test_moe_codes_are_registered():
    from truestar.codes import CODES
    from truestar.moe.codes import MOE_CODES
    assert sorted(MOE_CODES) == [f"TS{n}" for n in range(1180, 1185)] and set(MOE_CODES) <= set(CODES)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_grouped_bitwise_and_same_experts_as_cpu():
    x, idx, w, gu, dn = (t.float() if t.is_floating_point() else t for t in _expert_args(T=200, E=8, k=2))
    act = nn.SiLU()
    X.reset()
    dev = [t.cuda() for t in (x, idx, w, gu, dn)]
    a = grouped_experts(*dev, act)
    assert X.last_call()["checked"] and torch.equal(a, grouped_experts(*dev, act))
    model, args = _model()
    picks = {}
    for d in ("cpu", "cuda"):
        m = copy.deepcopy(model).to(d)
        use_grouped(m)
        seen = []
        h = m.moe.gate.register_forward_hook(lambda _m, _a, o: seen.append(o[2].cpu()))
        with torch.no_grad():
            m(args[0].to(d))
        h.remove()
        picks[d] = seen[0]
    assert torch.equal(picks["cpu"], picks["cuda"])


# ----------------------------------------------------------------------------- routed execution (2026-11-27)


def _ops(prog):
    return [n.op for n in prog.nodes]


def test_import_emits_one_routed_moe_experts_op():
    """The lowering records one moe_experts node: the compiled program runs only the routed experts,
    not every expert on every token (E / k times the work)."""
    model, args = _model()
    prog = ir.import_module(model, args)
    ops = _ops(prog)
    assert ops.count("moe_experts") == 1
    assert ops.count("linear") == 2          # the input projection and the router; no per expert matmuls
    node = next(n for n in prog.nodes if n.op == "moe_experts")
    assert node.attrs["act"] == "silu" and tuple(node.output.type.shape) == (10, 16)
    assert "forward" not in model.moe.experts.__dict__ and "_truestar_act" not in model.moe.experts.__dict__


def test_unknown_activation_keeps_the_static_form():
    model, args = _model()
    model.moe.experts.act_fn = nn.Tanh()      # not one of routed.ACTS
    prog = ir.import_module(model, args)
    assert "moe_experts" not in _ops(prog) and _ops(prog).count("linear") > 4


def test_act_name_by_value():
    from truestar.moe.routed import act_name
    assert act_name(nn.SiLU()) == "silu" and act_name(nn.GELU()) == "gelu"
    assert act_name(nn.GELU(approximate="tanh")) == "gelu_tanh" and act_name(nn.ReLU()) == "relu"
    assert act_name(nn.Tanh()) is None and act_name(None) is None


def test_act_name_refuses_clamped_lookalikes():
    """ReLU6, Hardtanh(0, 6) and a clamp at 10 agree with relu on [-6, 6] only: the probe reaches
    huge, tiny and infinite magnitudes, so they are refused (static form) instead of run as relu."""
    from truestar.moe.routed import act_name
    assert act_name(nn.ReLU6()) is None
    assert act_name(nn.Hardtanh(0.0, 6.0)) is None
    assert act_name(lambda x: x.clamp(0, 10)) is None
    assert act_name(lambda x: x.clamp(0, 1e300)) is None
    assert act_name(lambda x: torch.where(x.abs() < 1e-200, torch.zeros_like(x), F.relu(x))) is None
    assert act_name(nn.LeakyReLU(1e-300)) is None
    assert act_name(nn.SiLU()) == "silu" and act_name(nn.ReLU()) == "relu"
    assert act_name(nn.GELU()) == "gelu" and act_name(nn.GELU(approximate="tanh")) == "gelu_tanh"


def test_relu6_experts_keep_the_static_form_and_match_float64():
    """End to end: an experts module with ReLU6 whose gate values pass 6 imports to the static form
    and the float64 program equals the float64 eager module (ReLU6, not ReLU)."""
    model, args = _model()
    model.moe.experts.act_fn = nn.ReLU6()
    with torch.no_grad():
        model.moe.experts.gate_up_proj.mul_(20.0)
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    with torch.no_grad():
        flat = m64.inp(a64[0]).reshape(-1, 16)
        gate = torch.einsum("th,eih->tei", flat, m64.moe.experts.gate_up_proj[:, :8])
    assert gate.max() > 6.0                       # the clamp is reached
    p64 = ir.import_module(m64, a64)
    assert "moe_experts" not in _ops(p64)
    with torch.no_grad():
        want = m64(*a64)
    got = ir.run(p64, *a64)
    got = got[0] if isinstance(got, (list, tuple)) else got
    assert (got - want).abs().max() < 1e-12


def test_ir_grad_uses_one_moe_experts_grad_node():
    from truestar.ir.autodiff import grad
    model, args = _model()
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    prog = ir.import_module(m64, a64)
    names = [v.name for v in prog.params if v.name in dict(m64.named_parameters())]
    step = grad(prog, wrt=names, of=[0], seed="input")
    ops = _ops(step)
    assert ops.count("moe_experts_grad") == 1 and ops.count("moe_experts") == 1


def test_moe_experts_reference_and_lowering_agree():
    """The op's float64 reference, its static lowering (forward mode, batching) and the eager loop agree."""
    from truestar.ir.forward import pushforward
    model, args = _model()
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    prog = ir.import_module(m64, a64)
    t = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    jp = pushforward(prog, wrt=[prog.inputs[0].name])
    got = ir.run(jp, *a64, t)
    want_out, want_tan = torch.func.jvp(lambda x: m64(x), a64, (t,))
    assert (got[0] - want_out).abs().max() < 1e-12
    assert (got[-1] - want_tan).abs().max() < 1e-10 * max(1.0, want_tan.abs().max().item())


def test_compiled_cpu_program_matches_float64_forward_and_backward():
    from truestar.compiler import compile_program
    from truestar.ir.autodiff import grad
    model, args = _model()
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    cot = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    m64(*a64).backward(cot)
    want = dict(m64.named_parameters())
    prog = ir.import_module(model, args)
    names = [v.name for v in prog.params if v.name in want]
    step = grad(prog, wrt=names, of=[0], seed="input")
    cp = compile_program(step, "cpu", "float32")
    got = cp(list(args) + [cot.float()])
    got = dict(zip(names, got[len(prog.outputs):]))
    for nm in names:
        ref = want[nm].grad
        assert (got[nm].double() - ref).abs().max() <= 1e-4 * max(1.0, ref.abs().max().item()), nm


def _routed_args(T, E, H, inter, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g, dtype=torch.float64)
    w, idx = torch.softmax(torch.randn(T, E, generator=g, dtype=torch.float64), -1).topk(k, -1)
    gu = torch.randn(E, 2 * inter, H, generator=g, dtype=torch.float64) / H ** 0.5
    dn = torch.randn(E, H, inter, generator=g, dtype=torch.float64) / inter ** 0.5
    return x, idx, w, gu, dn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_routed_matches_float64_and_is_bitwise(act, dtype):
    """Forward and every gradient against the float64 definition, and two runs bitwise equal. Shapes
    with ragged tiles: experts with 0, 1 and many rows, H and I not multiples of the blocks."""
    from truestar.ir.moe_ops import definition
    from truestar.moe import routed as R
    x, idx, w, gu, dn = _routed_args(203, 9, 72, 40, 3)
    idx[:, 0] = torch.where(idx[:, 0] == 8, torch.zeros_like(idx[:, 0]), idx[:, 0])  # expert 8: few rows
    dout = torch.randn(203, 72, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    leaves = [t.clone().requires_grad_(True) for t in (x, w, gu, dn)]
    ref = definition(leaves[0], idx, leaves[1], leaves[2], leaves[3], act)
    ref.backward(dout)
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        def run():
            ls = [t.to("cuda", dtype).requires_grad_(True) for t in (x, w, gu, dn)]
            o = R.routed_experts(ls[0], idx.cuda(), ls[1], ls[2], ls[3], act)
            o.backward(dout.to("cuda", dtype))
            return [o.detach()] + [t.grad for t in ls]
        a, b = run(), run()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    assert all(torch.equal(p, q) for p, q in zip(a, b))
    bound = 2e-6 if dtype == torch.float32 else 3e-2
    for got, want in zip(a, [ref.detach()] + [t.grad for t in leaves]):
        assert (got.double().cpu() - want).abs().max() <= bound * want.abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_routed_bad_index_and_empty():
    from truestar.moe import routed as R
    x, idx, w, gu, dn = (t.cuda().float() if t.is_floating_point() else t.cuda() for t in _routed_args(16, 4, 32, 16, 2))
    bad = idx.clone()
    bad[3, 1] = 4
    with pytest.raises(ValueError, match="TS1180"):
        R.routed_experts(x, bad, w, gu, dn, "silu")
    out = R.routed_experts(x[:0], idx[:0], w[:0], gu, dn, "silu")
    assert out.shape == (0, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_compiled_program_runs_routed_and_is_bitwise():
    from truestar.compiler import compile_program
    from truestar.ir.autodiff import grad
    model, args = _model(E=6, k=2)
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    cot = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    m64(*a64).backward(cot)
    want = dict(m64.named_parameters())
    prog = ir.import_module(model, args)
    names = [v.name for v in prog.params if v.name in want]
    step = grad(prog, wrt=names, of=[0], seed="input")
    cp = compile_program(step, "cuda", "float32", allow_tf32=False)
    dargs = [args[0].cuda(), cot.float().cuda()]
    g1, g2 = cp(dargs), cp(dargs)
    assert all(torch.equal(p, q) for p, q in zip(g1, g2))
    got = dict(zip(names, g1[len(prog.outputs):]))
    for nm in names:
        ref = want[nm].grad
        assert (got[nm].double().cpu() - ref).abs().max() <= 1e-4 * max(1.0, ref.abs().max().item()), nm
    libs = [e for e in cp.report.of_kind("library") if "moe_experts" in str(e)]
    assert len(libs) == 2, libs        # moe_experts and moe_experts_grad, each one library step


class _Float32Router(TinyTopKRouter):
    """The transformers routers' form: softmax in float32, weights cast back to the hidden dtype."""

    def forward(self, hidden_states):
        logits = F.linear(hidden_states.reshape(-1, self.weight.shape[1]), self.weight)
        top, idx = torch.topk(torch.softmax(logits, dim=-1, dtype=torch.float), self.top_k, dim=-1)
        return logits, (top / top.sum(-1, keepdim=True)).to(hidden_states.dtype), idx


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_bfloat16_mixed_training_step_compiles_and_checks():
    """A bfloat16 block whose router keeps float32 islands: the mixed precision gradient program
    compiles, passes its first call checks (moe_experts and moe_experts_grad against float64) and
    repeats bitwise."""
    from truestar.compiler import compile_program
    from truestar.ir.autodiff import grad
    model, args = _model(E=6, k=2)
    model.moe.gate.__class__ = _Float32Router
    model = model.to("cuda", torch.bfloat16)
    x = args[0].to("cuda", torch.bfloat16)
    prog = ir.import_module(model, (x,))
    names = [v.name for v in prog.params if v.name in dict(model.named_parameters())]
    step = grad(prog, wrt=[prog.inputs[0].name] + names, of=[0], seed="input")
    cp = compile_program(step, "cuda", "bfloat16", allow_tf32=False, mixed=True)
    cot = torch.randn_like(x)
    a, b = cp([x, cot]), cp([x, cot])
    assert all(torch.equal(p, q) for p, q in zip(a, b))


# ----------------------------------------------------------------------------- float32 on Truestar's own grouped kernels (2026-11-28)

_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _f32_cuda(T, E, H, inter, k, seed=0):
    return [t.cuda().float() if t.is_floating_point() else t.cuda() for t in _routed_args(T, E, H, inter, k, seed)]


def test_float32_takes_truestars_own_kernels_by_default(monkeypatch):
    """Every dtype the kernels take runs the tiles method, float32 included; the cuBLAS segments
    form runs only when the environment asks for it (the benchmark baseline)."""
    from truestar.moe import routed as R
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        for T in (1, 512, 8192):
            assert R.method(dt, T, 2, 8, 64, 32) == "tiles"
    monkeypatch.setenv("TRUESTAR_MOE_METHOD", "segments")
    assert R.method(torch.float32, 512, 2, 8, 64, 32) == "segments"


def test_float32_reduction_block_does_not_depend_on_the_batch():
    """BK (the order of each dot product) is a function of the dtype and the float32 precision only."""
    from truestar.moe import routed as R
    for tf32 in (False, True):
        bks = {(c["BK"], c["wg"]["BK"]) for c in (R.config(torch.float32, T, k, E, 1024, 3584, tf32)
                                                   for T in (1, 7, 203, 8192) for k in (1, 8) for E in (2, 64))}
        assert len(bks) == 1, (tf32, bks)


@_cuda
@pytest.mark.parametrize("tf32", [False, True])
def test_cuda_float32_routed_makes_no_host_sync(tf32, monkeypatch):
    """Forward and backward in float32 never read the device back (the expert offsets stay on it)."""
    from truestar.moe import routed as R
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    x, idx, w, gu, dn = _f32_cuda(203, 9, 72, 40, 3)
    dout = torch.randn_like(x)
    torch.cuda.set_sync_debug_mode("error")
    try:
        out, _bad, saved = R.forward(x, idx, w, gu, dn, "silu", save=True, tf32=tf32)
        R.backward(dout, x, idx, w, gu, dn, "silu", saved, tf32)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert saved.method == "tiles" and out.shape == x.shape


@_cuda
@pytest.mark.parametrize("tf32", [False, True])
def test_cuda_float32_token_bits_do_not_depend_on_the_batch(tf32, monkeypatch):
    """A token's output row, its dx row and its dw row are bitwise the same whether it runs alone,
    in a small batch or in the full one (batches on both sides of every tile size rule)."""
    from truestar.moe import routed as R
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    x, idx, w, gu, dn = _f32_cuda(1031, 6, 200, 136, 2)
    dout = torch.randn(1031, 200, generator=torch.Generator().manual_seed(7)).cuda()

    def run(sel):
        a = (x[sel].contiguous(), idx[sel].contiguous(), w[sel].contiguous())
        out, _bad, saved = R.forward(*a, gu, dn, "gelu", save=True, tf32=tf32)
        dx, dw, _dgu, _ddn = R.backward(dout[sel].contiguous(), *a, gu, dn, "gelu", saved, tf32)
        return out, dx, dw

    full = run(slice(None))
    for sel in (slice(0, 1), slice(5, 42), slice(0, 300), slice(1, None, 3), slice(1030, 1031)):
        part = run(sel)
        for nm, p, f in zip(("out", "dx", "dw"), part, full):
            assert torch.equal(p, f[sel]), (nm, sel)


@_cuda
@pytest.mark.parametrize("tf32", [False, True])
def test_cuda_float32_routed_records_into_a_cuda_graph(tf32, monkeypatch):
    """The float32 forward is captured into a CUDA graph and replayed on other inputs and another
    routing: bitwise the direct call."""
    from truestar.moe import routed as R
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    x, idx, w, gu, dn = _f32_cuda(203, 9, 72, 40, 3)
    x2, idx2, w2, _, _ = _f32_cuda(203, 9, 72, 40, 3, seed=11)
    assert not torch.equal(idx, idx2)
    xs, ids, ws = x.clone(), idx.clone(), w.clone()
    R.forward(xs, ids, ws, gu, dn, "silu", tf32=tf32)          # compile outside the capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out, bad, _ = R.forward(xs, ids, ws, gu, dn, "silu", tf32=tf32)
    for a, b, c in ((x2, idx2, w2), (x, idx, w)):
        xs.copy_(a)
        ids.copy_(b)
        ws.copy_(c)
        g.replay()
        want = R.forward(a, b, c, gu, dn, "silu", tf32=tf32)[0]
        assert torch.equal(out, want) and not bool(bad)


@_cuda
def test_cuda_float32_tf32_routed_matches_float64_and_is_bitwise(monkeypatch):
    """With TF32 allowed: forward and every gradient within the TF32 tolerance of the float64
    definition, two runs bitwise equal, and (on a GPU with TF32) not the strict float32 bits."""
    from truestar.ir.moe_ops import definition
    from truestar.moe import routed as R
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    x, idx, w, gu, dn = _routed_args(203, 9, 72, 40, 3)
    idx[:, 0] = torch.where(idx[:, 0] == 8, torch.zeros_like(idx[:, 0]), idx[:, 0])  # expert 8: few rows
    dout = torch.randn(203, 72, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    leaves = [t.clone().requires_grad_(True) for t in (x, w, gu, dn)]
    ref = definition(leaves[0], idx, leaves[1], leaves[2], leaves[3], "silu")
    ref.backward(dout)
    c = [t.cuda().float() for t in (x, w, gu, dn)]

    def run(tf32):
        out, _bad, saved = R.forward(c[0], idx.cuda(), c[1], c[2], c[3], "silu", save=True, tf32=tf32)
        return [out] + list(R.backward(dout.cuda().float(), c[0], idx.cuda(), c[1], c[2], c[3], "silu", saved, tf32))

    a, b, strict = run(True), run(True), run(False)
    assert all(torch.equal(p, q) for p, q in zip(a, b))
    bound = X.tolerance(torch.float32, 72, 40, 3 * 203, tf32=True)
    for got, want in zip(a, [ref.detach()] + [t.grad for t in leaves]):
        assert (got.double().cpu() - want).abs().max() <= bound * max(1.0, want.abs().max().item())
    if torch.cuda.get_device_capability()[0] >= 8:
        assert not torch.equal(a[0], strict[0])


@_cuda
def test_cuda_eager_float32_follows_the_tf32_policy_reader(monkeypatch):
    """An eager float32 call reads PyTorch's matmul precision the way compiled programs do
    (compiler.runtime.torch_allows_tf32), also after the two PyTorch APIs were mixed (where
    torch.get_float32_matmul_precision itself raises)."""
    from truestar.moe import routed as R
    m = torch.backends.cuda.matmul
    if not hasattr(m, "fp32_precision"):
        pytest.skip("torch without fp32_precision")
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    x, idx, w, gu, dn = _f32_cuda(64, 4, 72, 40, 2)
    saved = (m.allow_tf32, torch.get_float32_matmul_precision(), m.fp32_precision)
    try:
        for prec, tf32 in (("tf32", True), ("ieee", False)):
            m.fp32_precision = prec
            # below sm_80 there are no TF32 units: the products stay strict float32 (routed.fma_only)
            assert R._tf32_allowed(x) is (tf32 and not R.fma_only(x.device))
            got = R.routed_experts(x, idx, w, gu, dn, "silu")
            assert torch.equal(got, R.forward(x, idx, w, gu, dn, "silu", tf32=tf32)[0])
    finally:
        torch.set_float32_matmul_precision(saved[1])
        m.allow_tf32 = saved[0]
        m.fp32_precision = saved[2]


@_cuda
def test_cuda_compiled_grad_reuses_the_forward_buffers(monkeypatch):
    """A gradient program holds moe_experts and moe_experts_grad on the same operands: the routed
    forward runs once per call and the backward reads its buffers (before 2026-11-28 it ran twice)."""
    from truestar.compiler import compile_program
    from truestar.ir.autodiff import grad
    from truestar.moe import routed as R
    monkeypatch.delenv("TRUESTAR_MOE_METHOD", raising=False)
    model, args = _model(E=6, k=2)
    prog = ir.import_module(model, args)
    names = [v.name for v in prog.params if v.name in dict(model.named_parameters())]
    step = grad(prog, wrt=names, of=[0], seed="input")
    cot = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(3))
    dargs = [args[0].cuda(), cot.cuda()]
    want = compile_program(step, "cuda", "float32", allow_tf32=False, verify="off")(dargs)
    calls = []
    real = R.forward
    monkeypatch.setattr(R, "forward", lambda *a, **kw: (calls.append(kw.get("save")), real(*a, **kw))[1])
    cp = compile_program(step, "cuda", "float32", allow_tf32=False, verify="off")
    got = cp(dargs)
    assert calls == [True], calls
    assert all(torch.equal(p, q) for p, q in zip(got, want))



# ----------------------------------------------------------------------------- other expert layouts (coverage 3)
# The layouts of transformers 5.24 beyond the plain one, written here as small modules with the
# library's flags (is_transposed, has_bias, has_gate) and eager loops: gpt-oss (transposed weights
# with biases, interleaved gate and up, a clamped SwiGLU of its own) and Nemotron H (no gate,
# ReLU squared, accumulated in the routing weights' dtype).


class TinyGptOssExperts(nn.Module):
    """[E, H, 2I] and [E, I, H] with biases, gate and up interleaved, a clamped SwiGLU."""

    is_transposed, has_bias, is_concatenated = True, True, False

    def __init__(self, E, H, inter, limit=0.7):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, H, 2 * inter) * 0.4)
        self.gate_up_proj_bias = nn.Parameter(torch.randn(E, 2 * inter) * 0.2)
        self.down_proj = nn.Parameter(torch.randn(E, inter, H) * 0.4)
        self.down_proj_bias = nn.Parameter(torch.randn(E, H) * 0.2)
        self.limit, self.alpha = limit, 1.702

    def _apply_gate(self, gate_up):
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = gate.clamp(min=None, max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        return (up + 1) * (gate * torch.sigmoid(gate * self.alpha))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in range(self.gate_up_proj.shape[0]):
            pos, tok = torch.where((top_k_index == e).t())
            if tok.numel() == 0:
                continue
            h = self._apply_gate(hidden_states[tok] @ self.gate_up_proj[e] + self.gate_up_proj_bias[e])
            y = (h @ self.down_proj[e] + self.down_proj_bias[e]) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out


class _TinyUngatedWeights(nn.Module):
    has_gate = False

    def __init__(self, E, H, inter):
        super().__init__()
        self.up_proj = nn.Parameter(torch.randn(E, inter, H) * 0.4)
        self.down_proj = nn.Parameter(torch.randn(E, H, inter) * 0.4)
        self.act_fn = _relu2


class TinyUngatedExperts(_TinyUngatedWeights):
    """up_proj [E, I, H], down_proj [E, H, I], act(up x) with no gate (Nemotron H)."""

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        for e in range(self.up_proj.shape[0]):
            pos, tok = torch.where((top_k_index == e).t())
            if tok.numel() == 0:
                continue
            y = F.linear(self.act_fn(F.linear(hidden_states[tok], self.up_proj[e])), self.down_proj[e])
            out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
        return out.to(hidden_states.dtype)


def _relu2(x):
    return torch.relu(x) ** 2


def _layout_model(experts_cls, seed=0):
    torch.manual_seed(seed)
    model = TinyMoeModel()
    model.moe.experts = experts_cls(4, 16, 8)
    return model.eval(), (torch.randn(2, 5, 16),)


@pytest.mark.parametrize("cls", [TinyGptOssExperts, TinyUngatedExperts])
def test_other_expert_layouts_import_and_match_float64(cls):
    """Before coverage 3 both were refused with TS940 (transposed, biases, own gate; no gate_up_proj)."""
    model, args = _layout_model(cls)
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    prog = ir.import_module(m64, a64)
    with torch.no_grad():
        want = m64(*a64)
    got = ir.run(prog, *a64)
    got = got[0] if isinstance(got, (list, tuple)) else got
    assert (got - want).abs().max() <= 1e-13 * want.abs().max()
    assert "forward" not in m64.moe.experts.__dict__      # restored after the export


@pytest.mark.parametrize("cls", [TinyGptOssExperts, TinyUngatedExperts])
def test_other_expert_layouts_gradients_match_eager_float64(cls):
    from truestar.ir.autodiff import grad
    model, args = _layout_model(cls, seed=2)
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    prog = ir.import_module(m64, a64)
    sd = dict(m64.named_parameters())
    names = [v.name for v in prog.params if v.name in sd]
    assert any(n.startswith("moe.experts.") for n in names)
    step = grad(prog, wrt=names, of=[0], seed="input")
    cot = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    got = ir.run(step, *a64, cot)
    g = dict(zip(names, got[len(prog.outputs):]))
    m64(*a64).backward(cot)
    for nm in names:
        assert (g[nm] - sd[nm].grad).abs().max() <= 1e-12 * max(1.0, sd[nm].grad.abs().max().item()), nm


def test_other_layouts_keep_their_eager_forward_under_use_grouped():
    """grouped_experts covers the plain layout only; the others run their own eager loop."""
    model, args = _layout_model(TinyGptOssExperts)
    with torch.no_grad():
        want = model(*args)
        assert use_grouped(model) == []
        got = model(*args)
        restore(model)
    assert torch.equal(got, want)


def test_layout_refusals_name_the_reason():
    from truestar.ir.refusals import check_module

    def refused(cls, mutate):
        model, _ = _layout_model(cls)
        mutate(model.moe.experts)
        with pytest.raises(UnsupportedOpError) as err:
            check_module(model, "tiny")
        assert err.value.code == "TS940"
        return str(err.value)

    def interleaved_default_gate(e):
        e.has_gate, e.is_concatenated = True, False
        e.gate_up_proj = nn.Parameter(torch.zeros(4, 16, 16))
        e.down_proj = nn.Parameter(torch.zeros(4, 16, 8))

    assert "norm after each expert" in refused(TinyUngatedExperts, lambda e: setattr(e, "has_post_expert_norm", True))
    assert "biases that are not" in refused(
        TinyGptOssExperts, lambda e: setattr(e, "down_proj_bias", nn.Parameter(torch.zeros(4, 3))))
    assert "interleaved" in refused(TinyUngatedExperts, interleaved_default_gate)
    assert "not [E, I, H] and [E, H, I]" in refused(
        TinyUngatedExperts, lambda e: setattr(e, "down_proj", nn.Parameter(torch.zeros(4, 16, 3))))


def _llama4():
    pytest.importorskip("transformers")
    from truestar import testing_hf
    if "llama4_text" not in testing_hf.available(getattr(testing_hf, "IMPORTED_2026", {})):
        pytest.skip("this transformers has no Llama 4")
    return testing_hf.build("llama4_text")


def test_llama4_dense_block_is_bitwise_its_own_forward_and_imports():
    """Llama 4's dense experts: the block runs every expert on every token. Its own forward leaves
    torch.export an unprovable guard for a symbolic batch; the lowered block (explicit shapes) is
    bit for bit equal to it in float64 and imports with a symbolic batch."""
    from truestar.moe import coverage
    model, args = _llama4()
    m64 = copy.deepcopy(model).double()
    block = m64.model.model.layers[1].feed_forward   # layer 0 is dense
    x = torch.randn(11, block.hidden_dim, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        want = block(x)[0]
        with lowered(m64):
            assert "forward" in block.__dict__
            got = block(x)[0]
    assert "forward" not in block.__dict__ and torch.equal(got, want)
    covered, refused = coverage.scan(m64)
    assert "model.model.layers.1.feed_forward.experts" in covered
    B = torch.export.Dim("B", min=1, max=64)
    prog = ir.import_module(m64, tuple(args), dynamic_shapes=({0: B},))
    assert "B" in prog.symbols


def test_a_dense_block_with_a_replaced_forward_stays_refused():
    from truestar.ir.refusals import check_module
    model, _ = _llama4()
    block = model.model.model.layers[1].feed_forward
    block.forward = lambda h: (h, None)
    with pytest.raises(UnsupportedOpError, match="block's forward is replaced") as err:
        check_module(model, "llama4")
    assert err.value.code == "TS943"        # hf525x: a forward the lowering does not know


@pytest.mark.slow
def test_many_experts_compile_on_the_cpu():
    """256 experts (Kimi Linear, DeepSeek V3): the running sum over experts was inlined into one
    expression 256 levels deep, which Python refuses to parse ("too many nested parentheses")."""
    from truestar.compiler import compile_program
    model, args = _model(E=256, inter=2)
    model.moe.experts.act_fn = nn.Tanh()      # not a routed activation: the static form
    prog = ir.import_module(model, args)
    # compile_program writes and loads every kernel's source, where the 256 deep expression failed
    # to parse. Its first call is not run at 256: numba compiling those kernels took 330 s (Python
    # 3.10) to over the 600 s cap (3.12) on the public CI repro; the values are checked at 24 experts.
    cp = compile_program(prog, "cpu", "float32")
    assert not cp.report.fallbacks
    model, args = _model(E=24, inter=2)
    model.moe.experts.act_fn = nn.Tanh()
    prog = ir.import_module(model, args)
    cp = compile_program(prog, "cpu", "float32")
    out = cp(list(args))[0]
    want = ir.run(prog, *args)
    want = want[0] if isinstance(want, (list, tuple)) else want
    assert (out.double() - want).abs().max() <= 1e-5 * want.abs().max()
    assert not cp.report.fallbacks


def test_the_stored_partial_sums_keep_the_bits():
    x, idx, w, gu, dn = _expert_args(T=9, E=70, H=16, inter=4, dtype=torch.float32)
    act = nn.SiLU()
    plain = None
    for e in range(70):
        hit = idx == e
        we = torch.where(hit, w, torch.zeros_like(w)).sum(-1, keepdim=True)
        y = X._apply(x, gu[e], dn[e], act)
        c = torch.where(hit.any(-1, keepdim=True), y * we, torch.zeros_like(y))
        plain = c if plain is None else plain + c
    assert torch.equal(X.static_experts(x, idx, w, gu, dn, act), plain)


def test_kimi_full_attention_is_not_taken_for_linear_attention():
    from truestar.ir.refusals import classify
    assert classify("transformers.models.kimi_linear.modeling_kimi_linear.KimiLinearAttention") is None
    assert classify("my_project.KimiLinearAttention") == "linear"       # a look alike stays refused
    assert classify("transformers.models.kimi_linear.modeling_kimi_linear.KimiLinearDeltaAttention") == "linear"


def test_the_routed_op_is_used_for_the_plain_layout_only():
    """moe_experts reads gate_up_proj as [E, 2I, H] and knows no biases. A transposed module with a
    SiLU gate would be a shape error there; one of the plain shapes with biases would run, without
    its biases and without a word. Only the plain layout gets the routed op."""
    class Biased(_TinyExpertWeights):
        has_bias = True

        def __init__(self, E, H, inter):
            super().__init__(E, H, inter)
            self.gate_up_proj_bias = nn.Parameter(torch.randn(E, 2 * inter) * 0.5)
            self.down_proj_bias = nn.Parameter(torch.randn(E, H) * 0.5)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            for e in range(self.gate_up_proj.shape[0]):
                pos, tok = torch.where((top_k_index == e).t())
                if tok.numel() == 0:
                    continue
                h = F.linear(hidden_states[tok], self.gate_up_proj[e], self.gate_up_proj_bias[e])
                gate, up = h.chunk(2, dim=-1)
                y = F.linear(self.act_fn(gate) * up, self.down_proj[e], self.down_proj_bias[e])
                out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
            return out
    torch.manual_seed(6)
    biased = TinyMoeModel()
    biased.moe.experts = Biased(4, 16, 8)
    b64, x64 = biased.eval().double(), (torch.randn(2, 5, 16, dtype=torch.float64),)
    prog = ir.import_module(b64, x64)
    assert "moe_experts" not in _ops(prog)
    with torch.no_grad():
        want = b64(*x64)
    assert (ir.run(prog, *x64)[0] - want).abs().max() <= 1e-13 * want.abs().max()

    class Transposed(_TinyExpertWeights):
        is_transposed = True

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            for e in range(self.gate_up_proj.shape[0]):
                pos, tok = torch.where((top_k_index == e).t())
                if tok.numel() == 0:
                    continue
                gate, up = (hidden_states[tok] @ self.gate_up_proj[e]).chunk(2, dim=-1)
                y = ((self.act_fn(gate) * up) @ self.down_proj[e]) * top_k_weights[tok, pos, None]
                out.index_add_(0, tok, y.to(out.dtype))
            return out
    torch.manual_seed(5)
    model = TinyMoeModel()
    model.moe.experts = Transposed(4, 16, 8)
    model.moe.experts.down_proj = nn.Parameter(torch.randn(4, 8, 16) * 0.2)
    m64, a64 = model.eval().double(), (torch.randn(2, 5, 16, dtype=torch.float64),)
    prog = ir.import_module(m64, a64)
    assert "moe_experts" not in _ops(prog)
    with torch.no_grad():
        want = m64(*a64)
    assert (ir.run(prog, *a64)[0] - want).abs().max() <= 1e-13 * want.abs().max()
    plain, args = _model()
    assert _ops(ir.import_module(plain, args)).count("moe_experts") == 1


# ----------------------------------------------------------------------------- norms after each expert (hf525)


class _ExpertRMSNorm(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.weight = nn.Parameter(1.0 + 0.3 * torch.randn(H))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class TinyPostNormExperts(_TinyUngatedWeights):
    """The ungated layout with a norm after each expert, declared as transformers declares it
    (``has_post_expert_norm``, Muse Spark): down, then the norm, then the routing weight."""

    has_post_expert_norm = True

    def __init__(self, E, H, inter):
        super().__init__(E, H, inter)
        self.post_expert_norm = _ExpertRMSNorm(H)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        for e in range(self.up_proj.shape[0]):
            pos, tok = torch.where((top_k_index == e).t())
            if tok.numel() == 0:
                continue
            y = F.linear(self.act_fn(F.linear(hidden_states[tok], self.up_proj[e])), self.down_proj[e])
            y = self.post_expert_norm(y)
            out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
        return out.to(hidden_states.dtype)


def _dispatching(cls):
    """A stand in for transformers' ``use_experts_implementation``: the class forward replaced by one
    that wraps it (``functools.wraps``), the form the MoE scan reads."""
    import functools
    own = cls.forward

    @functools.wraps(own)
    def forward(self, *args, **kwargs):
        return own(self, *args, **kwargs)
    cls.forward = forward
    return cls


@_dispatching
class TinyDispatchedExperts(TinyUngatedExperts):
    pass


class TinyWrappingExperts(TinyDispatchedExperts):
    """A subclass that adds a step of its own around the dispatched experts forward (as Ergo's
    per expert norm does): the static form would run the parent's forward without it."""

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return 2.0 * super().forward(hidden_states, top_k_index, top_k_weights)


@pytest.mark.parametrize("cls", [TinyPostNormExperts])
def test_post_expert_norm_and_dispatched_experts_import_and_match_float64(cls):
    """hf525: a declared norm after each expert was refused (TS940); it is lowered into the static
    form, between the down projection and the routing weight."""
    model, args = _layout_model(cls, seed=4)
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    prog = ir.import_module(m64, a64)
    with torch.no_grad():
        want = m64(*a64)
    got = ir.run(prog, *a64)
    got = got[0] if isinstance(got, (list, tuple)) else got
    assert (got - want).abs().max() <= 1e-13 * want.abs().max()


def test_a_subclass_wrapping_the_experts_forward_is_refused_not_lowered_without_its_steps():
    """hf525: Ergo's experts subclass the dispatched class and add a norm per expert in their own
    forward; the scan took the parent's layout and the import dropped the norm (0.77 off float64, no
    refusal). A wrapping subclass outside PER_EXPERT_NORM is refused with the reason. hf525x: refused
    with TS943 whatever the parent (a hand made dispatch stand in is not transformers' dispatch either,
    so TinyDispatchedExperts is refused too)."""
    from truestar.ir.refusals import check_module
    for cls, words in ((TinyWrappingExperts, "TinyWrappingExperts has a forward of its own"),
                       (TinyDispatchedExperts, "TinyDispatchedExperts has a forward of its own")):
        model, _ = _layout_model(cls)
        with pytest.raises(UnsupportedOpError) as err:
            check_module(model, "tiny")
        assert err.value.code == "TS943", str(err.value)
        assert words in str(err.value)


def test_stable_topk_results_are_contiguous_like_torch_topk():
    """torch.topk returns contiguous values and indices, and models view them flat (DeepSeek V2's
    ``topk_idx.view(-1)``); under stable_topk the same code must run (cov80: was a narrowed view)."""
    from truestar.moe import stable_topk
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    want = torch.topk(x, 3, dim=-1)
    with stable_topk():
        got = torch.topk(x, 3, dim=-1)
        flat = got.indices.view(-1)
    assert got.values.is_contiguous() and got.indices.is_contiguous()
    assert torch.equal(flat, want.indices.view(-1)) and torch.equal(got.values, want.values)
