"""Model layouts of older transformers releases that Truestar now imports (compat matrix rows 2 to 4,
transformers 4.57.6 and 5.0.0; the end to end proof is tests/test_hf_models.py on those rows).

Each case here runs without the old transformers: the stand in classes carry the class and module
names the coverage rules match, and their forwards are written here from the layouts' definitions.
A stand in's forward also carries the module and qualified name of the class body it stands for
(``_as_class_body``): the MoE lowering reads only a forward written in its own class body (TS943,
moe/known.py), which the real 4.x classes are (``test_the_real_4x_classes_...`` with transformers 4.57.6).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from truestar import ir
from truestar.ir import hf_masks
from truestar.moe import coverage


# ---- empty slice_scatter: SigLIP2 before 5.24 copies into rows [n:] of an n row buffer ------------

class _EmptyTail(nn.Module):
    def forward(self, x, extra):
        buf = torch.zeros(x.shape[0], x.shape[1], dtype=x.dtype)
        buf[: x.shape[0]] = x * 2.0
        buf[x.shape[0]:] = extra[: 0]          # writes nothing
        return buf + 1.0


def test_an_empty_slice_scatter_compiles_on_the_cpu_with_no_fallback():
    pytest.importorskip("numba")
    from truestar.compiler import compile_program
    x, extra = torch.randn(4, 8, dtype=torch.float64), torch.randn(3, 8, dtype=torch.float64)
    prog = ir.import_module(_EmptyTail(), (x, extra))
    assert any(n.op == "slice_scatter" for n in prog.nodes)
    cp = compile_program(prog, "cpu", "float32")
    out = cp([x.float(), extra.float()])[0]
    assert torch.equal(out.double(), _EmptyTail()(x.float(), extra.float()).double())
    assert not cp.report.fallbacks, [f.get("reason") for f in cp.report.fallbacks]


# ---- the linear attention mask picked by shapes (Qwen3 Next before 5.24) --------------------------

def test_the_linear_attention_mask_is_decided_by_shapes():
    pick = hf_masks._linear_attn_mask
    mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    assert pick(None, mask, torch.arange(4)) is mask                 # prefill from position 0
    assert pick(None, mask, torch.arange(3, 4)) is None              # one token: never padding
    assert pick(None, mask, torch.arange(2, 4)) is None              # continues a cache
    assert pick(None, None, torch.arange(4)) is None
    assert pick(None, mask[:, None, None, :], torch.arange(4)) is None   # a 4D mask is not a padding mask


def test_the_traceable_mask_is_installed_only_on_the_listed_class_and_restored():
    cls = type("Qwen3NextModel", (nn.Module,), {"_update_linear_attn_mask": lambda self, a, c: "own",
                                                 "forward": lambda self, x: x})
    cls.__module__ = hf_masks.LINEAR_MASK_CLASSES["Qwen3NextModel"]
    other = type("OtherModel", (cls,), {})
    m, o = cls(), other()
    with hf_masks.traceable_linear_masks(nn.ModuleList([m, o])) as names:
        assert names == ["Qwen3NextModel"]
        assert m._update_linear_attn_mask(None, torch.arange(1)) is None
        assert o._update_linear_attn_mask(None, None) == "own"
    assert m._update_linear_attn_mask(None, None) == "own"


def _as_class_body(cls):
    """Give the stand in's forward the module and qualified name a forward written in the class body
    of ``cls`` has (the real class's), so it is read as the class's own forward (TS943)."""
    f = cls.__dict__["forward"]
    f.__module__, f.__qualname__ = cls.__module__, f"{cls.__qualname__}.forward"
    return cls


# ---- gpt-oss experts as transformers 4.x stores them -------------------------------------------

E, H, I_, K = 4, 8, 6, 2


def _legacy_experts_class():
    def forward(self, hidden_states, router_indices=None, routing_weights=None):
        # the 4.x definition: every routed expert on its tokens, weighted by its dense score
        b = hidden_states.shape[0]
        x = hidden_states.reshape(-1, self.hidden_size)
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            tok = (router_indices == e).any(-1).nonzero().flatten()
            h = x[tok] @ self.gate_up_proj[e] + self.gate_up_proj_bias[e]
            g = h[..., ::2].clamp(max=self.limit)
            u = h[..., 1::2].clamp(min=-self.limit, max=self.limit)
            y = ((u + 1) * (g * torch.sigmoid(g * self.alpha))) @ self.down_proj[e] + self.down_proj_bias[e]
            out = out.index_add(0, tok, y * routing_weights[tok, e, None])
        return out.view(b, -1, self.hidden_size)

    def init(self):
        nn.Module.__init__(self)
        self.num_experts, self.hidden_size, self.alpha, self.limit = E, H, 1.702, 7.0
        self.gate_up_proj = nn.Parameter(torch.randn(E, H, 2 * I_) * 0.3)
        self.gate_up_proj_bias = nn.Parameter(torch.randn(E, 2 * I_) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(E, I_, H) * 0.3)
        self.down_proj_bias = nn.Parameter(torch.randn(E, H) * 0.1)

    cls = type("GptOssExperts", (nn.Module,), {"__init__": init, "forward": forward})
    cls.__module__ = coverage._LEGACY_GPTOSS[1]
    return _as_class_body(cls)


class _LegacyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(H, E)
        self.experts = _legacy_experts_class()()

    def forward(self, hidden_states):
        logits = self.router(hidden_states.reshape(-1, H))
        top, idx = torch.topk(logits, K, dim=-1)
        scores = torch.zeros_like(logits).scatter(1, idx, torch.softmax(top, dim=1))
        return self.experts(hidden_states, router_indices=idx, routing_weights=scores)


def test_legacy_gpt_oss_experts_are_covered_and_import_to_the_float64_model():
    torch.manual_seed(0)
    block = _LegacyBlock().double()
    covered, _ = coverage.scan(block)          # outside lowered() the block is still named as not lowered
    assert covered == ["experts"] and coverage.experts_reason(block.experts) is None
    x = torch.randn(2, 5, H, dtype=torch.float64)
    prog = ir.import_module(block, (x,))
    got = ir.run(prog, x)
    got = got[0] if isinstance(got, (list, tuple)) else got
    want = block(x)
    assert (got - want).abs().max().item() <= 1e-12 * want.abs().max().item()


def test_the_5x_gpt_oss_experts_are_not_taken_for_the_legacy_layout():
    cls = _legacy_experts_class()
    cls._apply_gate = lambda self, h: h       # 5.x declares its gate as a method
    assert not coverage._is_legacy_gptoss(cls())


# ---- Qwen3 Next as transformers 4.x writes it ------------------------------------

class _MLP(nn.Module):
    def __init__(self, inter):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(H, inter, bias=False), nn.Linear(H, inter, bias=False)
        self.down_proj = nn.Linear(inter, H, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def _legacy_block_class():
    def init(self, norm):
        nn.Module.__init__(self)
        self.num_experts, self.top_k, self.norm_topk_prob = E, K, norm
        self.gate = nn.Linear(H, E, bias=False)
        self.experts = nn.ModuleList([_MLP(I_) for _ in range(E)])
        self.shared_expert, self.shared_expert_gate = _MLP(2 * I_), nn.Linear(H, 1, bias=False)

    def forward(self, hidden_states):
        # the 4.x definition: route in the block, run each routed expert on its tokens, add the gated shared one
        b, s, h = hidden_states.shape
        x = hidden_states.view(-1, h)
        logits = self.gate(x)
        w, idx = torch.topk(torch.softmax(logits, dim=1, dtype=torch.float), self.top_k, dim=-1)
        if self.norm_topk_prob:
            w = w / w.sum(dim=-1, keepdim=True)
        w = w.to(x.dtype)
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            tok, slot = (idx == e).nonzero(as_tuple=True)
            out = out.index_add(0, tok, self.experts[e](x[tok]) * w[tok, slot, None])
        out = out + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return out.reshape(b, s, h), logits

    cls = type("Qwen3NextSparseMoeBlock", (nn.Module,), {"__init__": init, "forward": forward})
    cls.__module__ = coverage.LEGACY_BLOCKS["Qwen3NextSparseMoeBlock"]
    return _as_class_body(cls)


class _Holder(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.mlp = block

    def forward(self, x):
        return self.mlp(x)[0]


@pytest.mark.parametrize("norm", [True, False])
def test_the_4x_qwen3_next_moe_block_imports_to_the_float64_model(norm):
    torch.manual_seed(1)
    model = _Holder(_legacy_block_class()(norm)).double()
    assert coverage.scan(model)[0] == ["mlp"]
    x = torch.randn(2, 5, H, dtype=torch.float64)
    prog = ir.import_module(model, (x,))
    got = ir.run(prog, x)
    got = got[0] if isinstance(got, (list, tuple)) else got
    want = model(x)
    # the block routes in float32 by definition (softmax dtype=torch.float); the float64 reference runs
    # that softmax in float64, so the two differ by the float32 rounding of the routing weights (2^-24)
    assert (got - want).abs().max().item() <= 1e-6 * want.abs().max().item()


def test_a_stand_in_whose_forward_is_not_its_class_body_is_refused_ts943():
    """The rule the stand ins meet: the same classes with the forward left as written in this file
    (module tests, qualified name of the helper) are refused, not lowered by their names alone."""
    from truestar.ir.refusals import check_module
    for make, holder in ((_legacy_experts_class, None), (_legacy_block_class, True)):
        cls = make()
        f = cls.__dict__["forward"]
        f.__module__, f.__qualname__ = __name__, "elsewhere.forward"
        m = _Holder(cls(holder)) if holder is not None else _LegacyBlockOf(cls)
        assert coverage.scan(m)[0] == []
        with pytest.raises(Exception) as err:
            check_module(m, "standin")
        assert "[TS943]" in str(err.value)


class _LegacyBlockOf(_LegacyBlock):
    def __init__(self, cls):
        nn.Module.__init__(self)
        self.router = nn.Linear(H, E)
        self.experts = cls()


def _real_4x(module, cls_name):
    mod = pytest.importorskip(module)
    import transformers
    if not transformers.__version__.startswith("4."):
        pytest.skip(f"transformers {transformers.__version__}: the 4.x classes are the stand ins here")
    return mod, getattr(mod, cls_name)


def _planted(cls):
    class Planted(cls):
        def forward(self, *a, **kw):
            out = super().forward(*a, **kw)
            return (out[0] * 2.0,) + tuple(out[1:]) if isinstance(out, tuple) else out * 2.0
    # the same name and module as the class it extends, so the name rules match it as that class
    Planted.__name__, Planted.__qualname__, Planted.__module__ = cls.__name__, cls.__qualname__, cls.__module__
    return Planted


def test_the_real_4x_classes_are_covered_checked_in_float64_and_a_planted_subclass_is_refused():
    """With transformers 4.57.6 (compat rows 2 and 4): the real 4.x gpt-oss experts and Qwen3 Next MoE
    block pass TS943 (forwards in their class bodies) and the TS944 float64 check, import to the
    float64 model, and a subclass adding a step is refused TS943."""
    from truestar.ir.refusals import check_module
    from truestar.moe.known import float64_reason, forward_reason
    go, Experts = _real_4x("transformers.models.gpt_oss.modeling_gpt_oss", "GptOssExperts")
    from transformers import GptOssConfig
    cfg = GptOssConfig(hidden_size=H, intermediate_size=I_, num_local_experts=E, num_experts_per_tok=K)
    torch.manual_seed(3)
    ex = Experts(cfg)
    with torch.no_grad():
        for p in ex.parameters():
            p.normal_(0, 0.3)
    assert coverage._is_legacy_gptoss(ex) and forward_reason(ex) is None
    lay, why = coverage.layout(ex)
    assert why is None and float64_reason(ex, lay) is None
    block = _LegacyBlockOf(lambda: ex).double()
    assert coverage.scan(block)[0] == ["experts"]
    x = torch.randn(2, 5, H, dtype=torch.float64)
    got = ir.run(ir.import_module(block, (x,)), x)
    got = got[0] if isinstance(got, (list, tuple)) else got
    want = block(x)
    assert (got - want).abs().max().item() <= 1e-12 * want.abs().max().item()
    bad = _LegacyBlockOf(lambda: _planted(Experts)(cfg)).double()
    with pytest.raises(Exception, match=r"\[TS943\]"):
        check_module(bad, "planted")

    qn, Block = _real_4x("transformers.models.qwen3_next.modeling_qwen3_next", "Qwen3NextSparseMoeBlock")
    from transformers import Qwen3NextConfig
    qcfg = Qwen3NextConfig(hidden_size=H, moe_intermediate_size=I_, shared_expert_intermediate_size=2 * I_,
                           num_experts=E, num_experts_per_tok=K, norm_topk_prob=True)
    torch.manual_seed(4)
    model = _Holder(Block(qcfg)).double()
    assert coverage._legacy_block_reason(model.mlp) is None
    assert coverage.scan(model)[0] == ["mlp"]
    got = ir.run(ir.import_module(model, (x,)), x)
    got = got[0] if isinstance(got, (list, tuple)) else got
    want = model(x)
    assert (got - want).abs().max().item() <= 1e-6 * want.abs().max().item()   # float32 routing, as above
    with pytest.raises(Exception, match=r"\[TS943\]"):
        check_module(_Holder(_planted(Block)(qcfg)).double(), "planted")


def test_a_layer_holding_the_delta_rule_function_gets_the_lowering_inside_lowered_only():
    import sys
    import types
    from truestar.ir import hf_linattn

    name = "truestar_test_fake_qwen3_next_module"
    mod = types.ModuleType(name)

    def torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None,
                                     output_final_state=False, use_qk_l2norm_in_kernel=False):
        raise AssertionError("the original runs only outside lowered()")

    mod.torch_chunk_gated_delta_rule = torch_chunk_gated_delta_rule
    layer_cls = type("Qwen3NextGatedDeltaNet", (nn.Module,), {"forward": lambda self, x: x})
    layer_cls.__module__ = name
    sys.modules[name] = mod
    try:
        layer = layer_cls()
        layer.chunk_gated_delta_rule = mod.torch_chunk_gated_delta_rule     # as 4.57 does at construction
        with hf_linattn.lowered(nn.ModuleList([layer])):
            assert layer.chunk_gated_delta_rule is hf_linattn.REPLACEMENTS[hf_linattn.GDN_FN]
            assert mod.torch_chunk_gated_delta_rule is hf_linattn.REPLACEMENTS[hf_linattn.GDN_FN]
        assert layer.chunk_gated_delta_rule is torch_chunk_gated_delta_rule
        assert mod.torch_chunk_gated_delta_rule is torch_chunk_gated_delta_rule
    finally:
        del sys.modules[name]
