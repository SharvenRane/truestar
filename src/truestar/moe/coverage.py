"""Which mixture of experts layers Truestar lowers, and the precise refusal for the rest.

A routed MoE block in transformers 5.24 (Mixtral, Qwen3 MoE, OLMoE, DeepSeek V2 and V3, Dots1,
FlexOlmo and the other families written the same way) is a router child that returns
``(logits, weights, indices)`` and an experts child ``experts(hidden [T, H], indices [T, k],
weights [T, k])`` holding ``gate_up_proj [E, 2I, H]`` and ``down_proj [E, H, I]``. The block may
add a shared expert (DeepSeek) next to the routed ones.

An experts module is covered when all of these hold, checked on the instance:

* 3D ``gate_up_proj`` (``up_proj`` without a gate) and ``down_proj`` of matching E, H and I, as
  stored or transposed, with or without biases per expert (``layout``);
* the default gate ``act(gate) * up`` with a callable ``act_fn``, or the module's own
  ``_apply_gate`` (gpt-oss's clamped SwiGLU);
* or Llama 4's dense block (``DENSE_EXPERTS``);
* an optional norm after each expert: the module's own ``post_expert_norm`` when the class declares
  ``has_post_expert_norm`` (Muse Spark), or an RMSNorm with one weight row per expert in a class
  listed in ``PER_EXPERT_NORM`` (Ergo: a subclass over the decorated projections in transformers
  5.25, the decorated class itself with ``has_post_expert_norm`` from 5.26). Any other subclass that
  replaces the experts forward with steps of its own is refused: the static form would run the
  parent's forward without them.

Lowering is per instance: ``lowered(model)`` replaces each covered experts module's forward by one
``torch.ops.truestar.moe_experts`` call (the IR op ``moe_experts``, run routed when compiled; the
static form experts.static_experts when the activation is not one of routed.ACTS) for the duration
of an export, and tells the refusal rule
(ir/refusals.py) which module paths and classes it has lowered. The router is imported as written:
its ``topk`` becomes the IR's ``topk``, a stable sort (routing.TIE_RULE). Anything MoE shaped that
is not covered keeps TS940, with the reason (``reason_for``). ``use_grouped(model)`` is the eager
counterpart: the experts run ``grouped_experts`` and every router's ``torch.topk`` follows the tie
rule, so the same inputs pick the same experts on every device.
"""

from __future__ import annotations

import contextlib
import threading
import types
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .experts import grouped_experts, static_experts, static_experts_fn
from .routed import act_name
from .routing import stable_topk

_state = threading.local()


def _default_gate(experts: torch.nn.Module) -> bool:
    gate = getattr(type(experts), "_apply_gate", None)
    return gate is None or getattr(gate, "__name__", "") == "_default_apply_gate"


# Dense experts: Llama 4's block scales each token by its router's sigmoid score per expert (zero
# for unrouted experts), runs every expert on every token with one batched matmul and sums over the
# experts. It has no data dependent gather, but its ``view(E, -1, H)`` and ``reshape(E, -1, H)``
# of the flattened tokens leave torch.export a guard it cannot prove for a symbolic batch
# (``6*B*Min(32, 192*B) == 192*B``). ``lowered`` runs the block with the same ops on the same
# values, written with explicit [E, T, H] shapes (an expand in place of ``repeat``): bit for bit
# equal to the block's own forward in float64 (tests/test_moe.py). Accepted only for the listed
# classes of their transformers module, with their own forward and router.
DENSE_EXPERTS = {"Llama4TextExperts": "Llama4TextMoe"}
_DENSE_MODULE = "transformers.models.llama4.modeling_llama4"


def _dense_reason(m: torch.nn.Module, block: Optional[torch.nn.Module] = None) -> Optional[str]:
    import inspect
    cls = type(m)
    if cls.__name__ not in DENSE_EXPERTS or cls.__module__ != _DENSE_MODULE:
        return "not a dense experts class"
    if "forward" in m.__dict__:
        return "[TS943] its forward is replaced on the instance"
    params = list(inspect.signature(cls.forward).parameters)
    if params != ["self", "hidden_states"]:
        return f"{cls.__name__}.forward takes {params[1:]}, not the dense (hidden_states) form"
    gu, dn = getattr(m, "gate_up_proj", None), getattr(m, "down_proj", None)
    if not (isinstance(gu, torch.Tensor) and isinstance(dn, torch.Tensor) and gu.dim() == 3 and dn.dim() == 3
            and dn.shape[0] == gu.shape[0] and gu.shape[2] == 2 * dn.shape[1] and dn.shape[2] == gu.shape[1]):
        return "its expert weights are not [E, H, 2I] and [E, I, H] stacks"
    if not callable(getattr(m, "act_fn", None)):
        return "its experts have no act_fn"
    if block is not None:
        if type(block).__name__ != DENSE_EXPERTS[cls.__name__] or type(block).__module__ != _DENSE_MODULE:
            return f"its block is {type(block).__name__}, not {DENSE_EXPERTS[cls.__name__]}"
        from .known import forward_reason
        why = forward_reason(block)
        if why is not None:
            return why.replace("[TS943] its forward", "[TS943] its block's forward")
        if getattr(block, "experts", None) is not m:
            return "its block does not hold these experts as .experts"
        if not all(hasattr(block, a) for a in ("router", "shared_expert", "hidden_dim")):
            return "its block has no router, shared_expert or hidden_dim"
    return None


def is_dense(m: torch.nn.Module) -> bool:
    """True for a dense experts class (DENSE_EXPERTS), its block not checked."""
    return _dense_reason(m) is None


def _dense_block_forward(self, hidden_states):
    """Llama 4's block forward with explicit [E, T, H] shapes (see DENSE_EXPERTS)."""
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    router_scores, router_logits = self.router(hidden_states)
    ex = self.experts
    E, T, H = router_scores.shape[1], hidden_states.shape[0], hidden_states.shape[1]
    routed_in = hidden_states.unsqueeze(0).expand(E, T, H) * router_scores.transpose(0, 1).unsqueeze(-1)
    gate, up = torch.bmm(routed_in, ex.gate_up_proj).chunk(2, dim=-1)
    routed_out = torch.bmm(up * ex.act_fn(gate), ex.down_proj)
    out = self.shared_expert(hidden_states)
    return out + routed_out.sum(dim=0), router_logits


# transformers 4.x gpt-oss experts: weights stored [E, H, 2I] and [E, I, H] with per expert biases,
# the gate and up halves interleaved, and the clamped SwiGLU written inline in the class forward
# (no ``_apply_gate``, no ``is_transposed`` flag); the class forward takes the router's dense
# [T, E] scores as ``routing_weights``. Lowered with the same ops in the same order (``_legacy_glu``).
_LEGACY_GPTOSS = ("GptOssExperts", "transformers.models.gpt_oss.modeling_gpt_oss")


def _is_legacy_gptoss(m: torch.nn.Module) -> bool:
    cls = type(m)
    return ((cls.__name__, cls.__module__) == _LEGACY_GPTOSS and getattr(cls, "_apply_gate", None) is None
            and isinstance(getattr(m, "alpha", None), float) and isinstance(getattr(m, "limit", None), float))


def _legacy_glu(m: torch.nn.Module, h: torch.Tensor) -> torch.Tensor:
    """The 4.x gpt-oss gate on one expert's [T, 2I] projection, in the class's own op order."""
    gate, up = h[..., ::2], h[..., 1::2]
    gate = gate.clamp(min=None, max=m.limit)
    up = up.clamp(min=-m.limit, max=m.limit)
    return (up + 1) * (gate * torch.sigmoid(gate * m.alpha))


# Subclasses of a ``use_experts_implementation`` experts class that keep the parent's projections and
# add an RMSNorm with its own weight row per expert, after each route's down projection and before
# the routing weight (class -> transformers module). Each route is normed on its own; the class's
# forward writes that as one row per route. Ergo: ``post_expert_norm.weight [E, H]`` in float32, the
# norm computed in float32 and cast back to the projections' dtype, the routes summed in float32.
PER_EXPERT_NORM = {"ErgoExperts": "transformers.models.ergo.modeling_ergo"}


def _decorated_forward(f) -> bool:
    """True for the forward ``use_experts_implementation`` installs (it wraps the class's own)."""
    return getattr(f, "__wrapped__", None) is not None and getattr(f, "__name__", "") == "forward"


def _post_norm(m: torch.nn.Module, E: int, H: int) -> Tuple[Optional[str], Optional[str]]:
    """(kind, None): the norm after each expert ("module", "per_expert" or "" for none), or
    (None, why not) for an experts class whose forward adds steps the lowering does not know."""
    cls = type(m)
    own = cls.__dict__.get("forward")
    wrapped = own is not None and not _decorated_forward(own) and any(
        _decorated_forward(b.__dict__.get("forward")) for b in cls.__mro__[1:])
    if wrapped:
        norm = getattr(m, "post_expert_norm", None)
        w = getattr(norm, "weight", None)
        if (PER_EXPERT_NORM.get(cls.__name__) == cls.__module__ and isinstance(w, torch.Tensor)
                and tuple(w.shape) == (E, H) and isinstance(getattr(norm, "eps", None), float)):
            return "per_expert", None
        return None, (f"its experts class {cls.__name__} replaces the experts forward with steps of its own, "
                      "which the lowering does not read")
    if getattr(m, "has_post_expert_norm", False):
        norm = getattr(m, "post_expert_norm", None)
        if not isinstance(norm, torch.nn.Module):
            return None, "its experts apply a norm after each expert, but have no post_expert_norm module"
        # transformers 5.26 and later (row 05-21): the decorator's flag reaches the class's
        # ``_apply_post_expert_norm(proj_out, expert_ids)``, and Ergo's experts class is the decorated
        # class itself with its RMSNorm of one weight row per expert, read with the route's expert id
        w = getattr(norm, "weight", None)
        if (PER_EXPERT_NORM.get(cls.__name__) == cls.__module__ and isinstance(w, torch.Tensor)
                and tuple(w.shape) == (E, H) and isinstance(getattr(norm, "eps", None), float)):
            return "per_expert", None
        return "module", None
    return "", None


def layout(m: torch.nn.Module) -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    """(layout, None) when ``m`` is an experts module the static form lowers, else (None, why not).

    The layouts of transformers 5.24 (its ``use_experts_implementation`` flags, read from the
    instance): weights ``[E, out, in]`` or transposed ``[E, in, out]``; a gate and up projection
    stacked in ``gate_up_proj`` gated by the module's ``_apply_gate`` (the default ``act(gate) * up``
    on the concatenated halves, or the module's own, such as gpt-oss's clamped SwiGLU on interleaved
    halves), or no gate (``up_proj`` then ``act_fn``, Nemotron H); optional biases per expert."""
    has_gate = getattr(m, "has_gate", True)
    legacy = _is_legacy_gptoss(m)
    tr = legacy or bool(getattr(m, "is_transposed", False))
    first = "gate_up_proj" if has_gate else "up_proj"
    gu, dn = getattr(m, first, None), getattr(m, "down_proj", None)
    if not (isinstance(gu, torch.Tensor) and isinstance(dn, torch.Tensor)):
        return None, (f"its experts are not stored as stacked {first} and down_proj tensors (per expert "
                      "modules or another layout)")
    if gu.dim() != 3 or dn.dim() != 3:
        return None, (f"its expert weights are not 3D stacks ({first} {tuple(gu.shape)}, down_proj "
                      f"{tuple(dn.shape)})")
    E = gu.shape[0]
    if tr:
        H, G = gu.shape[1], gu.shape[2]
        inter, H2 = dn.shape[1], dn.shape[2]
        want = "[E, H, 2I] and [E, I, H] (stored transposed)" if has_gate else "[E, H, I] and [E, I, H] (transposed)"
    else:
        G, H = gu.shape[1], gu.shape[2]
        H2, inter = dn.shape[1], dn.shape[2]
        want = "[E, 2I, H] and [E, H, I]" if has_gate else "[E, I, H] and [E, H, I]"
    if dn.shape[0] != E or H2 != H or G != (2 * inter if has_gate else inter):
        return None, f"{first} {tuple(gu.shape)} and down_proj {tuple(dn.shape)} are not {want}"
    biases = (getattr(m, f"{first}_bias", None), getattr(m, "down_proj_bias", None))
    if getattr(m, "has_bias", False) or any(b is not None for b in biases):
        if not (isinstance(biases[0], torch.Tensor) and isinstance(biases[1], torch.Tensor)
                and tuple(biases[0].shape) == (E, G) and tuple(biases[1].shape) == (E, H)):
            return None, (f"its experts have biases that are not {first}_bias [E, {G}] and down_proj_bias "
                          f"[E, {H}]")
    else:
        biases = (None, None)
    default = _default_gate(m) and not legacy
    if has_gate and default and not getattr(m, "is_concatenated", True):
        return None, "its gate and up halves are interleaved but its gate is the default chunk in two"
    if (not has_gate or default) and not callable(getattr(m, "act_fn", None)):
        return None, "its experts have no act_fn"
    post, why = _post_norm(m, E, H)
    if post is None:
        return None, why
    return {"gate": has_gate, "transposed": tr, "first": first, "biases": biases is not None and biases[0] is not None,
            "default_gate": has_gate and default, "experts": E, "legacy_gptoss": legacy, "post_norm": post}, None


def experts_reason(m: torch.nn.Module, check: bool = False) -> Optional[str]:
    """None when ``m`` is an experts module Truestar lowers, else why not (one sentence). A reason
    that starts ``[TS943]`` or ``[TS944]`` is raised with that code (ir/refusals.py). ``check``: also
    run the float64 check of the static form (moe/known.py; cached)."""
    from .known import float64_reason, forward_reason
    cls = type(m)
    # listed: the 5.25 layout, a subclass with its own forward over the decorated projections; from
    # 5.26 the listed class is decorated itself (has_post_expert_norm) and has one forward
    listed = PER_EXPERT_NORM.get(cls.__name__) == cls.__module__ and not getattr(m, "has_post_expert_norm", False)
    why = forward_reason(m, listed=listed)
    if why is not None:
        return why
    if cls.__name__ in DENSE_EXPERTS:
        return _dense_reason(m)
    lay, why = layout(m)
    if why is None and check:
        why = float64_reason(m, lay)
    return why


def _grouped_ok(m: torch.nn.Module) -> bool:
    """The grouped eager form (``grouped_experts``) covers the plain layout only: [E, 2I, H] and
    [E, H, I], the default gate, no biases."""
    lay, _ = layout(m)
    return (lay is not None and lay["gate"] and lay["default_gate"] and not lay["transposed"] and not lay["biases"]
            and not lay["post_norm"])


def _is_moe_class(name: str) -> bool:
    from ..ir.refusals import classify
    return classify(name) == "moe"


def _capacity(m: torch.nn.Module) -> bool:
    return any(hasattr(m, a) for a in ("expert_capacity", "capacity_factor"))


def scan(model: torch.nn.Module) -> Tuple[List[str], Dict[str, str]]:
    """(paths of covered experts modules, {path: reason} for every MoE layer that is not covered).

    A covered experts module that is not lifted by an active ``lowered`` context is also reported
    under its block's path, with the reason that the export did not run inside ``lowered``.

    Args:
        model: the module to scan; it is not changed.
    """
    covered, refused = [], {}
    mods = dict(model.named_modules())
    for path, m in mods.items():
        if _capacity(m):
            refused[path] = ("expert capacity dropping: tokens over an expert's capacity are dropped, which "
                             "the lowering does not express")
            continue
        if type(m).__name__ in LEGACY_BLOCKS:
            why = _legacy_block_reason(m)
            if why is None:
                covered.append(path)
            else:
                refused[path] = why
            continue
        if hasattr(m, "gate_up_proj") or (type(m).__name__.endswith("Experts") and _is_moe_class(type(m).__name__)):
            why = experts_reason(m, check=True)
            if why is None and type(m).__name__ in DENSE_EXPERTS:     # the block must be its own too
                why = _dense_reason(m, mods.get(path.rsplit(".", 1)[0] if "." in path else ""))
            if why is None:
                covered.append(path)
            else:
                refused[path] = why
    lifted = lifted_paths() or set()
    for c in covered:
        if c not in lifted:     # covered, but this export does not run the static form
            parent = c if type(mods[c]).__name__ in LEGACY_BLOCKS else (c.rsplit(".", 1)[0] if "." in c else "")
            refused.setdefault(parent, "its experts are covered by truestar.moe, but this export did not run inside "
                                       "truestar.moe.lowered(model) (ir.import_module does)")
    return covered, refused


def lifted_paths() -> Optional[set]:
    """Module paths whose MoE refusal is lifted by an active ``lowered`` context (None outside one)."""
    return getattr(_state, "paths", None)


def lifted_classes() -> Optional[set]:
    """Module classes whose MoE refusal an active ``lowered`` context lifts (None outside one)."""
    return getattr(_state, "classes", None)


def reason_for(path: str) -> Optional[str]:
    """Why the MoE lowering did not cover a module, when it recorded a reason.

    Args:
        path: the module path.

    Returns:
        The reason, or None.
    """
    reasons = getattr(_state, "reasons", None) or {}
    return reasons.get(path)


def _norm(path: str) -> str:
    """torch.export's module stack path (``L['self'].model.layers[0].mlp`` or ``model.layers.0.mlp``)
    as a named_modules path."""
    p = path.replace("L['self'].", "").replace("L['self']", "")
    for a, b in (("['", "."), ("']", ""), ("[", "."), ("]", "")):
        p = p.replace(a, b)
    return p.strip(".")


def is_lifted(path: str) -> bool:
    """True when an active ``lowered`` context lowered the MoE layer at ``path``."""
    paths = lifted_paths()
    return paths is not None and _norm(path) in paths


def _expert(m: torch.nn.Module, lay: Dict[str, object]):
    """apply(x, e): expert e of ``m`` on every token, with the layout's own ops in eager's order."""
    first = getattr(m, lay["first"])
    b1 = getattr(m, f"{lay['first']}_bias", None) if lay["biases"] else None
    b2 = getattr(m, "down_proj_bias", None) if lay["biases"] else None

    def lin(h, w):
        return h @ w if lay["transposed"] else F.linear(h, w)

    def apply(x, e):
        h = lin(x, first[e])
        if b1 is not None:
            h = h + b1[e]
        if not lay["gate"]:
            h = m.act_fn(h)
        elif lay["default_gate"]:       # a class of the user's own has no _apply_gate
            gate, up = h.chunk(2, dim=-1)
            h = m.act_fn(gate) * up
        elif lay.get("legacy_gptoss"):
            h = _legacy_glu(m, h)
        else:
            h = m._apply_gate(h)
        y = lin(h, m.down_proj[e])
        if b2 is not None:
            y = y + b2[e]
        if lay["post_norm"] == "module":
            y = m.post_expert_norm(y)
        elif lay["post_norm"] == "per_expert":
            norm = m.post_expert_norm
            y = (F.rms_norm(y.float(), (y.shape[-1],), eps=norm.eps) * norm.weight[e]).to(y.dtype)
        return y
    return apply


def _static_forward(self, hidden_states, top_k_index, top_k_weights):
    """Inside ``lowered``: one ``torch.ops.truestar.moe_experts`` node (the IR's routed
    ``moe_experts``) for the plain layout when the activation is one the routed kernels know, else
    the static form of the layout the instance declares."""
    act = self.__dict__.get("_truestar_act")      # found by value in lowered(), before the export
    if act is not None and hidden_states.dim() == 2:
        from . import torch_op  # noqa: F401  (registers torch.ops.truestar.moe_experts)
        return torch.ops.truestar.moe_experts(hidden_states, top_k_index, top_k_weights, self.gate_up_proj,
                                              self.down_proj, act)
    lay, why = layout(self)
    if lay is None:   # changed after the scan (a test mutates a module inside the context)
        raise ValueError(f"[TS940] {type(self).__name__}: {why}")
    if _grouped_ok(self):
        return static_experts(hidden_states, top_k_index, top_k_weights, self.gate_up_proj, self.down_proj,
                              self.act_fn)
    # Nemotron H and Ergo accumulate in the routing weights' dtype and cast at the end; the others in x's
    acc = top_k_weights.dtype if not lay["gate"] or lay["post_norm"] == "per_expert" else None
    out = static_experts_fn(hidden_states, top_k_index, top_k_weights, lay["experts"], _expert(self, lay), acc)
    return out.to(hidden_states.dtype)


def _legacy_gptoss_forward(self, hidden_states, router_indices=None, routing_weights=None):
    """Inside ``lowered``, for the 4.x gpt-oss experts: the class's call form (tokens possibly
    [B, S, H], the router's dense [T, E] scores) mapped onto the static form. The weight of a routed
    expert is its entry of the dense scores, read with a gather (exact)."""
    lay, why = layout(self)
    if lay is None:
        raise ValueError(f"[TS940] {type(self).__name__}: {why}")
    batch = hidden_states.shape[0]
    x = hidden_states.reshape(-1, self.hidden_size)
    w = routing_weights.gather(1, router_indices)
    out = static_experts_fn(x, router_indices, w, lay["experts"], _expert(self, lay))
    return out.to(hidden_states.dtype).view(batch, -1, self.hidden_size)


# transformers 4.x MoE blocks that hold their experts as a list of MLP modules and route in the
# block's own forward (softmax in float32, top k, optional renormalization, a sigmoid gated shared
# expert). ``_legacy_block_forward`` runs the same ops in the same order, with the per expert loop
# over the tokens each expert got replaced by the static form (every expert on every token, the
# unrouted ones adding an exact zero), which torch.export traces without a data dependent size.
# DeepSeek V2's MoE as its Hub code writes it (DeepSeek V2, V2.5, VL2 and OCR, modeling_deepseek or
# modeling_deepseekv2 under transformers_modules): a MoEGate router returning (indices, weights,
# aux), a list of MLP experts dispatched by moe_infer (a sort of the routes and a Python loop over
# the counts), a shared expert added after. ``_legacy_deepseek_forward`` keeps the router as written
# and replaces moe_infer by the static form. Listed as "hub:" and the code file names it ships in.
LEGACY_BLOCKS = {"Qwen3NextSparseMoeBlock": "transformers.models.qwen3_next.modeling_qwen3_next",
                 "DeepseekV2MoE": "hub:modeling_deepseek,modeling_deepseekv2"}


def _listed_block(cls: type) -> bool:
    want = LEGACY_BLOCKS.get(cls.__name__)
    if want is None:
        return False
    if want.startswith("hub:"):     # Hub code: transformers_modules.<repo or revision>.<file>
        mod = cls.__module__
        return mod.startswith("transformers_modules.") and mod.rsplit(".", 1)[-1] in want[4:].split(",")
    return want == cls.__module__


def _deepseek_hub_reason(b: torch.nn.Module) -> Optional[str]:
    if b.training:
        return "in training mode its block adds an auxiliary loss through the routing, which the static form does not"
    if getattr(b, "ep_size", 1) != 1:
        return "its experts are split across ranks (ep_size > 1)"
    ex, gate, cfg = getattr(b, "experts", None), getattr(b, "gate", None), getattr(b, "config", None)
    n = getattr(cfg, "n_routed_experts", None)
    if not isinstance(ex, torch.nn.ModuleList) or len(ex) != n or any(e is None for e in ex):
        return "its experts are not a full list of n_routed_experts modules"
    if type(gate).__name__ != "MoEGate" or not isinstance(getattr(gate, "top_k", None), int):
        return "its router is not a MoEGate with an integer top_k"
    if (getattr(cfg, "n_shared_experts", None) is not None) != hasattr(b, "shared_experts"):
        return "its shared expert does not match n_shared_experts"
    return None


def _legacy_block_reason(b: torch.nn.Module) -> Optional[str]:
    cls = type(b)
    if not _listed_block(cls):
        return "not a listed 4.x MoE block"
    from .known import forward_reason
    why = forward_reason(b)
    if why is not None:
        return why
    if cls.__name__ == "DeepseekV2MoE":
        return _deepseek_hub_reason(b)
    ex = getattr(b, "experts", None)
    if not isinstance(ex, torch.nn.ModuleList) or len(ex) != getattr(b, "num_experts", -1):
        return "its experts are not a list of num_experts modules"
    if not isinstance(getattr(b, "gate", None), torch.nn.Linear) or not isinstance(getattr(b, "top_k", None), int):
        return "its router is not a gate Linear with an integer top_k"
    if not all(hasattr(b, a) for a in ("norm_topk_prob", "shared_expert", "shared_expert_gate")):
        return "its block has no norm_topk_prob, shared_expert or shared_expert_gate"
    return None


def _legacy_block_forward(self, hidden_states):
    batch, seq, hdim = hidden_states.shape
    x = hidden_states.view(-1, hdim)
    logits = self.gate(x)
    probs = F.softmax(logits, dim=1, dtype=torch.float)
    w, idx = torch.topk(probs, self.top_k, dim=-1)
    if self.norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True)
    w = w.to(x.dtype)
    out = static_experts_fn(x, idx, w, len(self.experts), lambda t, e: self.experts[e](t))
    shared = torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
    return (out + shared).reshape(batch, seq, hdim), logits


def _legacy_deepseek_forward(self, hidden_states):
    """DeepSeek V2's Hub MoE block in eval: the router as written, then moe_infer's sum over each
    token's routes (expert outputs weighted in the weights' dtype) in the static form, then the
    shared expert."""
    shape = hidden_states.shape
    idx, w, _ = self.gate(hidden_states)
    x = hidden_states.view(-1, shape[-1])
    y = static_experts_fn(x, idx, w, len(self.experts), lambda t, e: self.experts[e](t), w.dtype)
    y = y.to(x.dtype).view(*shape)
    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(hidden_states)
    return y


def _grouped_forward(self, hidden_states, top_k_index, top_k_weights):
    return grouped_experts(hidden_states, top_k_index, top_k_weights, self.gate_up_proj, self.down_proj, self.act_fn,
                           name=getattr(self, "_truestar_path", "experts"))


@contextlib.contextmanager
def lowered(model: torch.nn.Module) -> Iterator[Dict[str, object]]:
    """Lower every covered experts module of ``model`` to the static form while the block runs, and
    lift TS940 for those blocks (paths and classes). Restores the modules on exit.

    Args:
        model: the module whose covered experts are lowered; their ``forward`` is replaced in place
            for the duration of the block.

    Yields:
        ``{"lowered": covered paths, "refused": {path: reason}}``.
    """
    covered, refused = scan(model)
    mods = dict(model.named_modules())
    paths, classes = set(), set()
    for c in covered:
        if type(mods[c]).__name__ in LEGACY_BLOCKS:     # the block itself, router and experts inside it
            paths.add(c)
            classes.add(type(mods[c]).__name__)
            continue
        parent = c.rsplit(".", 1)[0] if "." in c else ""
        block = mods[parent]
        paths.add(c)
        paths.add(parent)
        classes.add(type(mods[c]).__name__)
        if _is_moe_class(type(block).__name__):
            classes.add(type(block).__name__)
        for name, child in block.named_children():   # the router and any other MoE named sibling
            if _is_moe_class(type(child).__name__) and name != "shared_experts":
                p = f"{parent}.{name}" if parent else name
                if p not in refused:
                    paths.add(p)
                    classes.add(type(child).__name__)
    refused = {p: r for p, r in refused.items() if p not in paths}
    saved = []
    for c in covered:
        m = mods[c]
        if type(m).__name__ in LEGACY_BLOCKS:
            saved.append((m, m.__dict__.get("forward")))
            f = _legacy_deepseek_forward if type(m).__name__ == "DeepseekV2MoE" else _legacy_block_forward
            m.forward = types.MethodType(f, m)
            continue
        if _is_legacy_gptoss(m):
            saved.append((m, m.__dict__.get("forward")))
            m.__dict__["_truestar_act"] = None
            m.forward = types.MethodType(_legacy_gptoss_forward, m)
            continue
        if is_dense(m):     # Llama 4: the block runs with explicit shapes, the experts unchanged
            parent = c.rsplit(".", 1)[0] if "." in c else ""
            m = mods[parent]
            saved.append((m, m.__dict__.get("forward")))
            m.forward = types.MethodType(_dense_block_forward, m)
            continue
        saved.append((m, m.__dict__.get("forward")))
        # the routed op reads [E, 2I, H] and [E, H, I] with the default gate and no biases
        m.__dict__["_truestar_act"] = act_name(m.act_fn) if _grouped_ok(m) else None

        m.forward = types.MethodType(_static_forward, m)    # a bound method: deepcopy rebinds it
    prev = (lifted_paths(), lifted_classes(), getattr(_state, "reasons", None))
    _state.paths = (prev[0] or set()) | paths
    _state.classes = (prev[1] or set()) | classes
    _state.reasons = {**(prev[2] or {}), **refused}
    try:
        yield {"lowered": covered, "refused": refused}
    finally:
        _state.paths, _state.classes, _state.reasons = prev
        for m, f in saved:
            m.__dict__.pop("_truestar_act", None)
            if f is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = f


def use_grouped(model: torch.nn.Module) -> List[str]:
    """Eager: run every covered experts module with ``grouped_experts`` and every MoE router's topk
    under the tie rule. Returns the experts paths. Undo with ``restore(model)``.

    Args:
        model: the module; the covered experts and their blocks get a new ``forward`` in place.
    """
    covered, _ = scan(model)
    mods = dict(model.named_modules())
    covered = [c for c in covered if _grouped_ok(mods[c])]   # other layouts keep their eager forward
    for c in covered:
        m = mods[c]

        m.__dict__["_truestar_saved_forward"] = m.__dict__.get("forward")
        m._truestar_path = c
        m.forward = types.MethodType(_grouped_forward, m)
        parent = c.rsplit(".", 1)[0] if "." in c else ""
        block = mods[parent]
        if "_truestar_saved_forward" not in block.__dict__:
            orig = block.forward

            def bfwd(*a, _orig=orig, **kw):
                with stable_topk():
                    return _orig(*a, **kw)

            block.__dict__["_truestar_saved_forward"] = block.__dict__.get("forward")
            block.forward = bfwd
    return covered


def restore(model: torch.nn.Module) -> None:
    """Undo ``use_grouped``: put back the ``forward`` every patched module had before.

    Args:
        model: the module passed to ``use_grouped``.
    """
    for m in model.modules():
        if "_truestar_saved_forward" in m.__dict__:
            f = m.__dict__.pop("_truestar_saved_forward")
            if f is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = f
