"""Importer lowerings of Hugging Face Mamba 2 SSD and Gated DeltaNet layers (pain row P60).

These layers used to be refused by name (TS941, TS942, ir/refusals.py). Their projections, causal
convolution, gates and norms are ordinary ops the importer already takes; only the chunked
recurrence was missing. In transformers 5 each layer computes that recurrence by calling one module
level function: ``mamba2_chunk_scan`` (Mamba 2 SSD) or ``torch_chunk_gated_delta_rule`` (Gated
DeltaNet). ``lowered(model)`` replaces that function, for the duration of torch.export only, by a
function written here from the same definition that computes the recurrence with
``torch.ops.truestar.linear_attention`` and everything around it (the time step softplus and clamp,
the B and C group repeat, the D skip, the l2 norm of q and k, the head repeat) with the same torch
ops in the same order as transformers. The exported graph then has one ``linear_attention`` node per
layer, which the importer turns into the IR op of linattn_ops.py: float64 reference = the sequential
recurrence, compiled = the kernels of truestar.linattn.

What is lowered (``SPECS``) is what was measured end to end (tests/test_hf_models.py,
scripts/bench_linattn_import.py): Mamba 2, Falcon H1, Bamba, Zamba 2 and Nemotron H (SSD), Qwen3.5
and Qwen3 Next (Gated DeltaNet) and Kimi Linear (Kimi Delta Attention), on transformers 5.24.
Everything else stays refused with a precise reason:

* a layer class with no entry here (lightning attention, mLSTM, the layers of Qwen3.5 MoE and
  Granite 4 hybrids, which were not measured);
* a transformers whose module has no such function (4.x computes the scan inline in the layer);
* TS1150 at export time: a call the lowering does not cover (a one step update with a per channel
  decay, which no lowered layer makes).

Generation with a cache (docs/LINEAR_ATTENTION.md section 13) is lowered too: a call with an
initial recurrent state or a request for the final state becomes
``torch.ops.truestar.linear_attention_state`` (two results, the output and the state after the last
step), and the one token functions the layers call when they hold a state
(``mamba2_selective_state_update``, ``torch_recurrent_gated_delta_rule``) are replaced the same
way, so a decode step is the same verified recurrence with T = 1. Mamba 2 keeps its state as
``[B, H, head_dim, state_size]``, the transpose of the op's ``[B, H, dk, dv]``: the lowering
transposes it on the way in and out. ``truestar.ir.hf_cache`` exports the model with its cache as
tensor inputs and outputs.

The replacement is installed in the transformers module only inside ``lowered`` and restored on
exit, also on an error; it is not thread safe (two threads exporting the same family at once share
the module function).
"""

from __future__ import annotations

import contextlib
import sys
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .core import UnsupportedOpError

SSD_FN = "mamba2_chunk_scan"
GDN_FN = "torch_chunk_gated_delta_rule"
KDA_FN = "chunk_kimi_delta_attention"
# the one token functions a layer calls instead when its cache holds a recurrent state
SSD_STEP_FN = "mamba2_selective_state_update"
GDN_STEP_FN = "torch_recurrent_gated_delta_rule"

# class name: (module function it calls for the chunked recurrence, the parameters that function
# must take, so a changed signature is refused instead of silently mis-mapped)
SPECS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "Mamba2Mixer": (SSD_FN, ("hidden_states", "dt", "A", "B", "C", "chunk_size", "D", "dt_bias",
                             "initial_states", "dt_softplus", "dt_limit", "return_final_states")),
    "FalconH1Mixer": (SSD_FN, ()),
    "BambaMixer": (SSD_FN, ()),
    "Zamba2MambaMixer": (SSD_FN, ()),
    "Qwen3_5GatedDeltaNet": (GDN_FN, ("query", "key", "value", "g", "beta", "chunk_size", "initial_state",
                                      "output_final_state", "use_qk_l2norm_in_kernel")),
    # Kimi Delta Attention (Kimi Linear): the delta rule with one log decay per key channel
    "KimiLinearDeltaAttention": (KDA_FN, ("query", "key", "value", "g", "beta", "chunk_size", "initial_state",
                                          "output_final_state", "use_qk_l2norm_in_kernel")),
}
# the same module function in other families (Nemotron H's SSD, Qwen3 Next's Gated DeltaNet; each
# module's own copy is replaced, and its signature checked)
for _c in ("FalconH1Mixer", "BambaMixer", "Zamba2MambaMixer", "NemotronHMamba2Mixer"):
    SPECS[_c] = (SSD_FN, SPECS["Mamba2Mixer"][1])
SPECS["Qwen3NextGatedDeltaNet"] = (GDN_FN, SPECS["Qwen3_5GatedDeltaNet"][1])
SPECS["Qwen3_5MoeGatedDeltaNet"] = (GDN_FN, SPECS["Qwen3_5GatedDeltaNet"][1])     # the same layer in Qwen3.5 MoE


# class name: (the one token function, the parameters it must take). A layer whose module lacks it
# keeps its own code for that call.
STEP_SPECS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "Qwen3_5GatedDeltaNet": (GDN_STEP_FN, ("query", "key", "value", "g", "beta", "initial_state",
                                           "output_final_state", "use_qk_l2norm_in_kernel")),
}
STEP_SPECS["Qwen3_5MoeGatedDeltaNet"] = STEP_SPECS["Qwen3_5GatedDeltaNet"]
for _c in ("Mamba2Mixer", "FalconH1Mixer", "BambaMixer", "Zamba2MambaMixer"):
    STEP_SPECS[_c] = (SSD_STEP_FN, ("state", "hidden_states", "dt", "A", "B", "C", "D", "dt_bias", "dt_softplus",
                                    "z"))


def _refuse(fn: str, what: str):
    err = UnsupportedOpError(
        f"[TS1150] truestar.ir lowers transformers' {fn} to linear_attention, but not this call: {what}. "
        "Keep the layer in PyTorch.")
    err.code = "TS1150"
    raise err


def _op():
    from ..linattn import torch_op  # noqa: F401  (registers torch.ops.truestar.linear_attention)
    return torch.ops.truestar.linear_attention


def _state_op():
    from ..linattn import torch_op  # noqa: F401  (registers torch.ops.truestar.linear_attention_state)
    return torch.ops.truestar.linear_attention_state


def ssd_chunk_scan(hidden_states, dt, A, B, C, chunk_size=None, D=None, dt_bias=None, initial_states=None,
                   dt_softplus=False, dt_limit=(0.0, float("inf")), return_final_states=False, **kwargs):
    """transformers' ``mamba2_chunk_scan`` with the scan as ``linear_attention`` (rule add, scalar
    decay): q = C, k = B, v = dt x, g = dt A per head, then the D skip. Every op before and after
    the scan, its dtype and its order, is transformers' own (the chunk size and the extra keyword
    arguments do not change the result there either).

    With ``initial_states`` or ``return_final_states`` (a cache) the scan is
    ``linear_attention_state``. transformers' state is ``[B, H, head_dim, state_size]``, the
    transpose of the op's ``[B, H, dk = state_size, dv = head_dim]``, and enters before the first
    step's decay, as the op's ``s0`` does."""
    num_heads, num_groups = hidden_states.shape[2], B.shape[2]
    if dt_bias is not None:
        dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1])
    hidden_states = hidden_states.float()
    B = B.float().repeat_interleave(num_heads // num_groups, dim=2, output_size=num_heads)
    C = C.float().repeat_interleave(num_heads // num_groups, dim=2, output_size=num_heads)
    D_residual = None if D is None else D[..., None] * hidden_states
    v = hidden_states * dt[..., None].float()
    g = A.to(v.dtype) * dt.float()
    if initial_states is None and not return_final_states:
        out = _op()(C, B, v, g, None, "add", 1.0)
        return out if D_residual is None else out + D_residual
    s0 = None if initial_states is None else initial_states.to(v.dtype).transpose(-1, -2)
    out, state = _state_op()(C, B, v, g, None, s0, "add", 1.0)
    if D_residual is not None:
        out = out + D_residual
    return (out, state.transpose(-1, -2)) if return_final_states else out


def ssd_state_update(state, hidden_states, dt, A, B, C, D=None, dt_bias=None, dt_softplus=False, z=None,
                     **kwargs):
    """transformers' ``mamba2_selective_state_update`` (one token from a recurrent state) as
    ``linear_attention_state`` with T = 1: q = C, k = B, v = dt x, g = dt A, s0 = the state
    transposed. Like transformers' function it writes the new state into ``state`` and returns the
    output ``[B, H, head_dim]`` with the D skip (and the z gate when given).

    The layers pass dt as ``[B, H, head_dim]`` and A as ``[H, head_dim, state_size]``, both one
    value per head expanded, so ``dt A`` is one log decay per head: the op's scalar decay, read
    here at channel 0. An A of another layout is refused (TS1150)."""
    batch_size, num_heads, head_dim = hidden_states.shape
    num_groups = B.shape[1]
    if A.dim() != 3 or dt.dim() != 3:
        _refuse(SSD_STEP_FN, f"dt of shape {tuple(dt.shape)} and A of shape {tuple(A.shape)}, not one value per "
                             "head expanded to [B, H, head_dim] and [H, head_dim, state_size]")
    if dt_bias is not None:
        dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    x = hidden_states.float()
    v = (x * dt.float())[:, None]                                            # [B, 1, H, head_dim]
    g = (dt[..., 0].float() * A[:, 0, 0].float())[:, None]                   # [B, 1, H]
    k = B.float().repeat_interleave(num_heads // num_groups, dim=1, output_size=num_heads)[:, None]
    q = C.float().repeat_interleave(num_heads // num_groups, dim=1, output_size=num_heads)[:, None]
    out, new = _state_op()(q, k, v, g, None, state.to(v.dtype).transpose(-1, -2), "add", 1.0)
    state.copy_(new.transpose(-1, -2).to(state.dtype))
    out = out[:, 0]
    if D is not None:
        out = out + x * D
    if z is not None:
        out = out * F.silu(z)
    return out.to(hidden_states.dtype)


def _l2norm(x, eps: float = 1e-6):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def gdn_chunk(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=False, **kwargs):
    """transformers' ``torch_chunk_gated_delta_rule`` as ``linear_attention`` (rule delta, scalar
    decay g, write strength beta, scale 1/sqrt(dk)), with its head repeat, float32 casts and l2
    norm of q and k. With ``initial_state`` or ``output_final_state`` (a cache) it is
    ``linear_attention_state``; transformers' state is the op's ``[B, H, dk, dv]`` in float32."""
    initial_dtype = query.dtype
    num_k_heads, num_v_heads = key.shape[2], value.shape[2]
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)
    query, key, value, beta, g = (x.to(torch.float32) for x in (query, key, value, beta, g))
    if use_qk_l2norm_in_kernel:
        query, key = _l2norm(query), _l2norm(key)
    scale = query.shape[-1] ** -0.5
    if initial_state is None and not output_final_state:
        return _op()(query, key, value, g, beta, "delta", scale).to(initial_dtype), None
    s0 = None if initial_state is None else initial_state.to(value.dtype)
    out, state = _state_op()(query, key, value, g, beta, s0, "delta", scale)
    return out.to(initial_dtype), (state if output_final_state else None)


def kda_chunk(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=False, **kwargs):
    """transformers' ``chunk_kimi_delta_attention`` as ``linear_attention`` (rule delta, one log
    decay per key channel g [B, T, H, dk], write strength beta, scale 1/sqrt(dk)), with its float32
    casts and its own l2 norm (x / sqrt(sum x^2 + eps), not the rsqrt form of Gated DeltaNet)."""
    if initial_state is not None:
        _refuse(KDA_FN, "an initial recurrent state")
    if output_final_state:
        _refuse(KDA_FN, "a request for the final recurrent state")
    initial_dtype = query.dtype
    query, key, value, beta, g = (x.to(torch.float32) for x in (query, key, value, beta, g))
    if use_qk_l2norm_in_kernel:
        query = query / torch.sqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key / torch.sqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
    out = _op()(query, key, value, g, beta, "delta", query.shape[-1] ** -0.5)
    return out.to(initial_dtype), None


def gdn_step(query, key, value, g, beta, initial_state=None, output_final_state=False,
             use_qk_l2norm_in_kernel=False, **kwargs):
    """transformers' ``torch_recurrent_gated_delta_rule`` (the token by token form a layer calls for
    one token from a state): the same recurrence, so the same lowering."""
    return gdn_chunk(query, key, value, g, beta, initial_state=initial_state,
                     output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


REPLACEMENTS = {SSD_FN: ssd_chunk_scan, GDN_FN: gdn_chunk, KDA_FN: kda_chunk, SSD_STEP_FN: ssd_state_update,
                GDN_STEP_FN: gdn_step}


def unlowered_reason(module: torch.nn.Module) -> Optional[str]:
    """None when ``lowered`` covers this layer, else why not (used in the refusal message)."""
    import inspect
    cls = type(module).__name__
    spec = SPECS.get(cls)
    if spec is None:
        return (f"Truestar has no lowering of {cls} (lowered: {', '.join(sorted(SPECS))}; "
                "truestar.ir.hf_linattn)")
    fn, params = spec
    mod = sys.modules.get(type(module).__module__)
    target = getattr(mod, fn, None)
    if target is None:
        ver = getattr(sys.modules.get("transformers"), "__version__", "?")
        return (f"{cls} in transformers {ver} has no module function {fn} to lower (the lowering targets the "
                "transformers 5 layout, measured on 5.24)")
    have = set(inspect.signature(target).parameters)
    missing = [p for p in params if p not in have]
    if missing:
        return f"{type(module).__module__}.{fn} no longer takes {missing}; the lowering would mis-map it"
    return None


def lowerable(model: torch.nn.Module) -> List[Tuple[str, str]]:
    """(path, class) of the layers ``lowered`` replaces in ``model``."""
    return [(p, type(m).__name__) for p, m in model.named_modules()
            if type(m).__name__ in SPECS and unlowered_reason(m) is None]


@contextlib.contextmanager
def lowered(model: torch.nn.Module) -> Iterator[List[Tuple[str, str]]]:
    """Install the replacements for every lowerable layer of ``model``; yields their (path, class)."""
    import inspect
    layers = lowerable(model)
    saved = {}
    for _, m in model.named_modules():
        cls = type(m).__name__
        if cls in SPECS and unlowered_reason(m) is None:
            mod = sys.modules[type(m).__module__]
            fn = SPECS[cls][0]
            saved.setdefault((mod, fn), getattr(mod, fn))
            # the one token function, when this transformers has it with the parameters mapped here
            step, params = STEP_SPECS.get(cls, (None, ()))
            target = getattr(mod, step, None) if step else None
            if target is not None and all(p in inspect.signature(target).parameters for p in params):
                saved.setdefault((mod, step), target)
    try:
        for (mod, fn) in saved:
            setattr(mod, fn, REPLACEMENTS[fn])
        yield layers
    finally:
        for (mod, fn), old in saved.items():
            setattr(mod, fn, old)


def _register() -> None:
    from ..linattn import coverage
    for cls in SPECS:
        if cls in coverage.LAYERS:
            coverage.register_lowering(cls, REPLACEMENTS[SPECS[cls][0]])


_register()
