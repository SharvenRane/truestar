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
* or Llama 4's dense block (``DENSE_EXPERTS``).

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
        return "its forward is replaced on the instance"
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
        if "forward" in block.__dict__ or getattr(block, "experts", None) is not m:
            return "its block's forward is replaced or does not hold these experts as .experts"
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


def layout(m: torch.nn.Module) -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    """(layout, None) when ``m`` is an experts module the static form lowers, else (None, why not).

    The layouts of transformers 5.24 (its ``use_experts_implementation`` flags, read from the
    instance): weights ``[E, out, in]`` or transposed ``[E, in, out]``; a gate and up projection
    stacked in ``gate_up_proj`` gated by the module's ``_apply_gate`` (the default ``act(gate) * up``
    on the concatenated halves, or the module's own, such as gpt-oss's clamped SwiGLU on interleaved
    halves), or no gate (``up_proj`` then ``act_fn``, Nemotron H); optional biases per expert."""
    has_gate = getattr(m, "has_gate", True)
    tr = bool(getattr(m, "is_transposed", False))
    if getattr(m, "has_post_expert_norm", False):
        return None, "its experts apply a norm after each expert, which the lowering does not express"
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
    default = _default_gate(m)
    if has_gate and default and not getattr(m, "is_concatenated", True):
        return None, "its gate and up halves are interleaved but its gate is the default chunk in two"
    if (not has_gate or default) and not callable(getattr(m, "act_fn", None)):
        return None, "its experts have no act_fn"
    return {"gate": has_gate, "transposed": tr, "first": first, "biases": biases is not None and biases[0] is not None,
            "default_gate": has_gate and default, "experts": E}, None


def experts_reason(m: torch.nn.Module) -> Optional[str]:
    """None when ``m`` is an experts module Truestar lowers, else why not (one sentence)."""
    if type(m).__name__ in DENSE_EXPERTS:
        return _dense_reason(m)
    return layout(m)[1]


def _grouped_ok(m: torch.nn.Module) -> bool:
    """The grouped eager form (``grouped_experts``) covers the plain layout only: [E, 2I, H] and
    [E, H, I], the default gate, no biases."""
    lay, _ = layout(m)
    return lay is not None and lay["gate"] and lay["default_gate"] and not lay["transposed"] and not lay["biases"]


def _is_moe_class(name: str) -> bool:
    from ..ir.refusals import classify
    return classify(name) == "moe"


def _capacity(m: torch.nn.Module) -> bool:
    return any(hasattr(m, a) for a in ("expert_capacity", "capacity_factor"))


def scan(model: torch.nn.Module) -> Tuple[List[str], Dict[str, str]]:
    """(paths of covered experts modules, {path: reason} for every MoE layer that is not covered)."""
    covered, refused = [], {}
    mods = dict(model.named_modules())
    for path, m in mods.items():
        if _capacity(m):
            refused[path] = ("expert capacity dropping: tokens over an expert's capacity are dropped, which "
                             "the lowering does not express")
            continue
        if hasattr(m, "gate_up_proj") or (type(m).__name__.endswith("Experts") and _is_moe_class(type(m).__name__)):
            why = experts_reason(m)
            if why is None and type(m).__name__ in DENSE_EXPERTS:     # the block must be its own too
                why = _dense_reason(m, mods.get(path.rsplit(".", 1)[0] if "." in path else ""))
            if why is None:
                covered.append(path)
            else:
                refused[path] = why
    lifted = lifted_paths() or set()
    for c in covered:
        if c not in lifted:     # covered, but this export does not run the static form
            parent = c.rsplit(".", 1)[0] if "." in c else ""
            refused.setdefault(parent, "its experts are covered by truestar.moe, but this export did not run inside "
                                       "truestar.moe.lowered(model) (ir.import_module does)")
    return covered, refused


def lifted_paths() -> Optional[set]:
    """Module paths whose MoE refusal is lifted by an active ``lowered`` context (None outside one)."""
    return getattr(_state, "paths", None)


def lifted_classes() -> Optional[set]:
    return getattr(_state, "classes", None)


def reason_for(path: str) -> Optional[str]:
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
        else:
            h = m._apply_gate(h)
        y = lin(h, m.down_proj[e])
        if b2 is not None:
            y = y + b2[e]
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
    if lay["gate"] and lay["default_gate"] and not lay["transposed"] and not lay["biases"]:
        return static_experts(hidden_states, top_k_index, top_k_weights, self.gate_up_proj, self.down_proj,
                              self.act_fn)
    # Nemotron H accumulates in the routing weights' dtype and casts at the end; the others in x's
    acc = top_k_weights.dtype if not lay["gate"] else None
    out = static_experts_fn(hidden_states, top_k_index, top_k_weights, lay["experts"], _expert(self, lay), acc)
    return out.to(hidden_states.dtype)


def _grouped_forward(self, hidden_states, top_k_index, top_k_weights):
    return grouped_experts(hidden_states, top_k_index, top_k_weights, self.gate_up_proj, self.down_proj, self.act_fn,
                           name=getattr(self, "_truestar_path", "experts"))


@contextlib.contextmanager
def lowered(model: torch.nn.Module) -> Iterator[Dict[str, object]]:
    """Lower every covered experts module of ``model`` to the static form while the block runs, and
    lift TS940 for those blocks (paths and classes). Restores the modules on exit."""
    covered, refused = scan(model)
    mods = dict(model.named_modules())
    paths, classes = set(), set()
    for c in covered:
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
    under the tie rule. Returns the experts paths. Undo with ``restore(model)``."""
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
    for m in model.modules():
        if "_truestar_saved_forward" in m.__dict__:
            f = m.__dict__.pop("_truestar_saved_forward")
            if f is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = f
