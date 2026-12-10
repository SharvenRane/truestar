"""hf525x: an experts module whose forward is not the implementation the MoE lowering reads is refused
(TS943), and the static form is checked against the module's own forward in float64 before an import
uses it (TS944). Before, a subclass that added a step around its parent's forward imported without that
step: 0.47 and 0.54 of the output off float64, no refusal (REVIEW_03 R21-H3, reviewer 13's probes are
the first test here). Planted subclasses cover every layout style the lowering knows; clean ones still
import and match float64."""
import copy

import pytest
import torch
import torch.nn as nn

from truestar import ir
from truestar.ir.core import UnsupportedOpError

import test_moe as T


class _Known:
    """truestar.moe.known, imported when a test runs (it does not exist before hf525x)."""

    def __getattr__(self, name):
        from truestar.moe import known as K
        return getattr(K, name)


known = _Known()


def _import_or_refuse(model, args):
    """(code, relative error): the import's refusal code, or None and its error against float64."""
    m64 = copy.deepcopy(model).double()
    a64 = tuple(a.double() for a in args)
    try:
        prog = ir.import_module(m64, a64)
    except UnsupportedOpError as e:
        return getattr(e, "code", "?"), None
    with torch.no_grad():
        want = m64(*a64)
    got = ir.run(prog, *a64)
    got = got[0] if isinstance(got, (list, tuple)) else got
    return None, float((got - want).abs().max() / want.abs().max())


def _model(cls, seed=4):
    torch.manual_seed(seed)
    model = T.TinyMoeModel()
    model.moe.experts = cls(4, 16, 8)
    return model.eval(), (torch.randn(2, 5, 16),)


# ----------------------------------------------------------------------------- reviewer 13's probes


class TinyScaledUngatedExperts(T.TinyUngatedExperts):
    """A subclass of an experts class whose forward is NOT a dispatch wrapper, adding a step."""

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return 2.0 * super().forward(hidden_states, top_k_index, top_k_weights)


class TinyScaledPostNormExperts(T.TinyPostNormExperts):
    def forward(self, hidden_states, top_k_index, top_k_weights):
        return 2.0 * super().forward(hidden_states, top_k_index, top_k_weights)


@pytest.mark.parametrize("cls", [TinyScaledUngatedExperts, TinyScaledPostNormExperts])
def test_reviewer_probe_a_subclass_step_is_refused(cls):
    code, err = _import_or_refuse(*_model(cls))
    assert code == "TS943", f"imported without the subclass step: relative error {err}, no refusal"


# ----------------------------------------------------------------------------- planted subclasses, one per layout style


def _plant(base):
    """A subclass of ``base`` that adds one step around its parent's forward."""
    class Planted(base):
        def forward(self, hidden_states, top_k_index, top_k_weights):
            return super().forward(hidden_states, top_k_index, top_k_weights) + 0.5 * hidden_states
    Planted.__name__ = Planted.__qualname__ = f"Planted{base.__name__}"
    return Planted


@pytest.mark.parametrize("base", [T.TinyExperts, T.TinyGptOssExperts, T.TinyUngatedExperts, T.TinyPostNormExperts])
def test_planted_subclass_of_every_layout_is_refused_ts943(base):
    model, args = _model(_plant(base))
    code, err = _import_or_refuse(model, args)
    assert code == "TS943", (code, err)
    from truestar.ir.refusals import check_module
    with pytest.raises(UnsupportedOpError, match=r"\[TS943\].*has a forward of its own"):
        check_module(model, "tiny")


def test_a_forward_patched_on_the_class_or_the_instance_is_refused_ts943():
    class Patched(T._TinyExpertWeights):
        pass

    def forward(self, hidden_states, top_k_index, top_k_weights):     # not written in the class body
        return 3.0 * T.TinyExperts.forward(self, hidden_states, top_k_index, top_k_weights)
    Patched.forward = forward
    code, _ = _import_or_refuse(*_model(Patched))
    assert code == "TS943"

    model, args = _model(T.TinyExperts)
    ex = model.moe.experts
    ex.forward = lambda h, i, w: 3.0 * T.TinyExperts.forward(ex, h, i, w)
    with pytest.raises(UnsupportedOpError, match=r"\[TS943\].*replaced on the instance"):
        ir.import_module(model, args)


# ----------------------------------------------------------------------------- what (1) cannot see: the float64 check


class OneForwardWithAStep(T._TinyExpertWeights):
    """A single forward (no subclassing, so TS943 passes it) with a step the layout does not declare."""

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in range(self.gate_up_proj.shape[0]):
            pos, tok = torch.where((top_k_index == e).t())
            if tok.numel() == 0:
                continue
            gate, up = nn.functional.linear(hidden_states[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            y = nn.functional.linear(self.act_fn(gate) * up, self.down_proj[e]).clamp(-0.05, 0.05)
            out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
        return out


def test_a_step_inside_a_single_forward_is_refused_by_the_float64_check_ts944():
    code, err = _import_or_refuse(*_model(OneForwardWithAStep))
    assert code == "TS944", (code, err)
    from truestar.ir.refusals import check_module
    with pytest.raises(UnsupportedOpError, match=r"\[TS944\].*differs from OneForwardWithAStep.forward in float64"):
        check_module(_model(OneForwardWithAStep)[0], "tiny")


class OneForwardWithAScalarStep(T._TinyExpertWeights):
    """A single forward that clamps by a non tensor attribute, ``cap``: with a huge cap the clamp does
    nothing and the static form matches; with a small one it does not."""

    def __init__(self, E, H, inter, cap=1e30):
        super().__init__(E, H, inter)
        self.cap = cap

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in range(self.gate_up_proj.shape[0]):
            pos, tok = torch.where((top_k_index == e).t())
            if tok.numel() == 0:
                continue
            gate, up = nn.functional.linear(hidden_states[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            y = nn.functional.linear(self.act_fn(gate) * up, self.down_proj[e]).clamp(-self.cap, self.cap)
            out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
        return out


def test_the_cached_verdict_is_keyed_by_scalar_attributes_r21_l7():
    """R21-L7: two instances of one class differing only in a scalar the forward reads (a clamp limit)
    shared the first verdict: a clean first instance let the second import with the wrong math. Now the
    second is checked on its own and refused (TS944); a third with the first one's value is a cache hit."""
    known.clear_cache()
    assert _import_or_refuse(*_model(OneForwardWithAScalarStep))[0] is None
    tight = lambda E, H, inter: OneForwardWithAScalarStep(E, H, inter, cap=0.05)  # noqa: E731
    code, err = _import_or_refuse(*_model(tight))
    assert code == "TS944", (code, err)
    assert known.stats["checks"] == 2
    _import_or_refuse(*_model(OneForwardWithAScalarStep, seed=5))
    assert known.stats["checks"] == 2 and known.stats["hits"] >= 1


@pytest.mark.parametrize("cls", [T.TinyExperts, T.TinyGptOssExperts, T.TinyUngatedExperts, T.TinyPostNormExperts])
def test_clean_layouts_still_import_and_match_float64_and_the_check_is_cached(cls):
    known.clear_cache()
    code, err = _import_or_refuse(*_model(cls))
    assert code is None and err <= 1e-13, (code, err)
    assert known.stats["checks"] == 1             # one check per class and layout in this process
    _import_or_refuse(*_model(cls, seed=5))
    assert known.stats["checks"] == 1 and known.stats["hits"] >= 1


# ----------------------------------------------------------------------------- transformers' own classes


def _tf_moe():
    moe = pytest.importorskip("transformers.integrations.moe")
    import inspect
    if not hasattr(moe, "use_experts_implementation") or             "has_gate" not in inspect.signature(moe.use_experts_implementation).parameters:
        pytest.skip("transformers without use_experts_implementation(has_gate=...) (before 5.24)")
    return moe


class _Cfg:
    _experts_implementation = "eager"


def _dispatched(step: bool):
    """An experts class decorated by transformers' own dispatch, its forward written in its body;
    ``step`` adds a clamp the layout does not declare (inside the forward the dispatch wraps)."""
    moe = _tf_moe()

    @moe.use_experts_implementation(has_gate=False)
    class TfDispatchedExperts(T._TinyUngatedWeights):
        def __init__(self, config):
            super().__init__(4, 16, 8)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
            for e in range(self.up_proj.shape[0]):
                pos, tok = torch.where((top_k_index == e).t())
                if tok.numel() == 0:
                    continue
                y = nn.functional.linear(self.act_fn(nn.functional.linear(hidden_states[tok], self.up_proj[e])),
                                         self.down_proj[e])
                if step:
                    y = y.clamp(-0.05, 0.05)
                out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
            return out.to(hidden_states.dtype)
    return TfDispatchedExperts


def _with(experts, seed=4):
    torch.manual_seed(seed)
    model = T.TinyMoeModel()
    model.moe.experts = experts
    return model.eval(), (torch.randn(2, 5, 16),)


def test_transformers_dispatch_clean_imports_planted_subclass_ts943_inner_step_ts944():
    clean = _dispatched(False)
    code, err = _import_or_refuse(*_with(clean(_Cfg())))
    assert code is None and err <= 1e-13, (code, err)
    code, _ = _import_or_refuse(*_with(_plant(clean)(_Cfg())))
    assert code == "TS943"
    code, _ = _import_or_refuse(*_with(_dispatched(True)(_Cfg())))
    assert code == "TS944"


def _filled(ex):
    with torch.no_grad():
        for name, p in ex.named_parameters():
            p.copy_((1.0 if "norm" in name else 0.0) + 0.3 * torch.randn(p.shape))
    return ex


def _real_and_planted(cls, cfg):
    """(a transformers experts instance, the same weights in a planted subclass of its class)."""
    ex = _filled(cls(cfg))
    p = _plant(cls)(cfg)
    p.load_state_dict(ex.state_dict())
    return ex, p


def test_real_mixtral_experts_import_and_a_planted_subclass_is_refused():
    mm = pytest.importorskip("transformers.models.mixtral.modeling_mixtral")
    from transformers import MixtralConfig
    cfg = MixtralConfig(hidden_size=16, intermediate_size=8, num_local_experts=4, num_experts_per_tok=2)
    cfg._experts_implementation = "eager"      # as from_pretrained sets it (5.0 has no default)
    if not hasattr(mm, "MixtralExperts") or not hasattr(mm.MixtralExperts(cfg), "gate_up_proj"):
        pytest.skip("this transformers stores Mixtral experts per module")
    ex, planted = _real_and_planted(mm.MixtralExperts, cfg)
    code, err = _import_or_refuse(*_with(ex))
    assert code is None and err <= 1e-13, (code, err)
    code, _ = _import_or_refuse(*_with(planted))
    assert code == "TS943"


def test_real_ergo_experts_import_and_a_planted_subclass_is_refused():
    me = pytest.importorskip("transformers.models.ergo.modeling_ergo")
    cfg = me.ErgoConfig(hidden_size=16, moe_intermediate_size=8, num_experts=4)
    ex, planted = _real_and_planted(me.ErgoExperts, cfg)
    code, err = _import_or_refuse(*_with(ex))
    # Ergo is listed (PER_EXPERT_NORM): on transformers 5.25 a subclass whose forward runs over the decorated
    # ErgoExpertProjections, from 5.26 the decorated class itself (has_post_expert_norm=True and its own
    # _apply_post_expert_norm); a planted forward over either is refused. Its norm runs in float32 by design
    # (``.float()`` in the class), on both sides, so the import meets the eager float64 copy to float32 rounding
    assert code is None and err <= 1e-6, (code, err)
    code, _ = _import_or_refuse(*_with(planted))
    assert code == "TS943"


# ----------------------------------------------------------------------------- the same class of bug in recurrent layers


class ScaledRNN(nn.RNN):
    def forward(self, x, hx=None):
        out, h = super().forward(x, hx)
        return 2.0 * out, h


class _Seq(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[0]


def test_a_recurrent_subclass_with_its_own_forward_keeps_its_step_over_a_symbolic_length():
    """Over a symbolic length the import swapped every torch.nn.RNN for one rnn_seq call, a subclass's
    own forward included, dropping its steps (the same class of bug). Now it is traced as written:
    correct or refused."""
    torch.manual_seed(0)
    model = _Seq(ScaledRNN(8, 16, batch_first=True)).eval().double()
    x = torch.randn(3, 5, 8, dtype=torch.float64)
    T_ = torch.export.Dim("T", min=2, max=64)
    try:
        prog = ir.import_module(model, (x,), dynamic_shapes=({1: T_},))
    except Exception:  # noqa: BLE001  (refused: by Truestar, or torch.export fixing the length)
        return
    for t in (5, 7):
        xi = torch.randn(3, t, 8, dtype=torch.float64)
        got = ir.run(prog, xi)[0]
        with torch.no_grad():
            want = model(xi)
        assert float((got - want).abs().max()) <= 1e-12 * float(want.abs().max())
