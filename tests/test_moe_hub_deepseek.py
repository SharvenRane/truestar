"""DeepSeek V2's MoE block as its Hub code writes it (cov80, 2026-12-08: DeepSeek OCR, the
``deepseek_vl_v2`` row of the HF top 80): a router module returning (indices, weights, aux), a list
of MLP experts dispatched by a sort of the routes and a loop over the counts, a shared expert. The
stand in below is written here with that call form; ``truestar.moe.lowered`` replaces the dispatch
by the static form (coverage._legacy_deepseek_forward). Fail before: TS940."""

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.moe import coverage

E, H, I_, K = 4, 8, 6, 2
HUB_MODULE = "transformers_modules.example_rev.modeling_deepseekv2"


class _Cfg:
    n_routed_experts, num_experts_per_tok, n_shared_experts = E, K, 1


class _MLP(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(H, inner, bias=False), nn.Linear(H, inner, bias=False)
        self.down_proj = nn.Linear(inner, H, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class MoEGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.top_k = K
        self.weight = nn.Parameter(torch.randn(E, H))

    def forward(self, hidden):
        x = hidden.reshape(-1, hidden.shape[-1])
        probs = torch.softmax(nn.functional.linear(x, self.weight), dim=-1)
        w, idx = torch.topk(probs, self.top_k, dim=-1, sorted=False)
        return idx, w * 1.5, None


def _block_class():
    def init(self, ep_size=1):
        nn.Module.__init__(self)
        self.config, self.ep_size = _Cfg(), ep_size
        self.experts = nn.ModuleList([_MLP(I_) for _ in range(E)])
        self.gate = MoEGate()
        self.shared_experts = _MLP(I_)

    def forward(self, hidden_states):
        # the Hub definition's call form: route, sort the routes by expert, run each expert on its
        # run of tokens, put the outputs back, weight and sum each token's routes, add the shared one
        shape = hidden_states.shape
        idx, w, _ = self.gate(hidden_states)
        x = hidden_states.view(-1, shape[-1])
        order = idx.view(-1).argsort()
        rows = x[order // idx.shape[1]]
        counts = torch.bincount(idx.view(-1), minlength=E).tolist()
        outs, at = [], 0
        for e, n in enumerate(counts):
            if n:
                outs.append(self.experts[e](rows[at:at + n]))
            at += n
        back = torch.empty_like(rows)
        back[order] = torch.cat(outs)
        y = (back.view(*idx.shape, -1).to(w.dtype) * w.unsqueeze(-1)).sum(1).to(x.dtype).view(*shape)
        return y + self.shared_experts(hidden_states)

    cls = type("DeepseekV2MoE", (nn.Module,), {"__init__": init, "forward": forward})
    cls.__module__ = HUB_MODULE
    f = cls.__dict__["forward"]
    f.__module__, f.__qualname__ = cls.__module__, f"{cls.__qualname__}.forward"
    return cls


class _Holder(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.mlp = block

    def forward(self, x):
        return self.mlp(x)


def test_the_hub_deepseek_v2_moe_block_imports_to_the_float64_model():
    torch.manual_seed(2)
    model = _Holder(_block_class()()).double().eval()
    assert coverage.scan(model)[0] == ["mlp"]
    for seed in (3, 4):
        x = torch.randn(2, 5, H, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        prog = ir.import_module(model, (x,))
        got = ir.run(prog, x)
        got = got[0] if isinstance(got, (list, tuple)) else got
        with torch.no_grad():
            want = model(x)
        assert (got - want).abs().max() <= 1e-13 * want.abs().max()


@pytest.mark.parametrize("why", ["training", "ep_size", "module"])
def test_the_hub_block_is_refused_outside_what_the_static_form_writes(why):
    cls = _block_class()
    if why == "module":
        cls.__module__ = "my_models.modeling_deepseekv2"     # not Hub code: the name alone is not enough
    block = cls(ep_size=2 if why == "ep_size" else 1)
    model = _Holder(block).double()
    model.train(why == "training")
    covered, refused = coverage.scan(model)
    assert covered == [] and "mlp" in refused
    x = torch.randn(2, 5, H, dtype=torch.float64)
    with pytest.raises(Exception) as e:
        ir.import_module(model, (x,))
    assert getattr(e.value, "code", None) == "TS940" or "TS940" in str(e.value)
