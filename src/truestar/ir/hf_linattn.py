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
* TS1150 at export time: a call the lowering does not cover (a one token SSD update whose decay is
  not one value per head, a Kimi Delta call whose decay is not one per key channel).

Generation with a cache (docs/LINEAR_ATTENTION.md section 13) is lowered too: a call with an
initial recurrent state or a request for the final state becomes
``torch.ops.truestar.linear_attention_state`` (two results, the output and the state after the last
step), and the one token functions the layers call when they hold a state
(``mamba2_selective_state_update``, ``torch_recurrent_gated_delta_rule``) are replaced the same
way, so a decode step is the same verified recurrence with T = 1. Kimi Delta Attention (Kimi Linear,
GLM 5 next) takes its per key channel decay through the same state op, its chunked and token by token
functions both (``recurrent_kimi_delta_attention``; row 05-21). Mamba 2 keeps its state as
``[B, H, head_dim, state_size]``, the transpose of the op's ``[B, H, dk, dv]``: the lowering
transposes it on the way in and out. ``truestar.ir.hf_cache`` exports the model with its cache as
tensor inputs and outputs.

The replacement is installed in the transformers module only inside ``lowered`` and restored on
exit, also on an error, and ``lowered`` nests (each level restores what it found); it is not thread safe (two threads exporting the same family at once share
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
KDA_STEP_FN = "recurrent_kimi_delta_attention"
# the short causal convolution before the recurrence: the prompt or a chunk (after the cache's
# update_conv_state) and the one token update from the convolution state
CONV_FN = "causal_conv1d_fn"
CONV_STEP_FN = "causal_conv1d_update"
CONV_PARAMS = {CONV_FN: ("hidden_states", "weight", "bias", "activation"),
               CONV_STEP_FN: ("hidden_states", "conv_state", "weight", "bias", "activation")}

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
# import03 (2026-11-30): Qwen4 exp's Gated DeltaNet and GLM 5 next's Kimi delta attention call the same
# module functions with the same parameters (transformers 5.24); the float64 match is measured by
# scripts/hf_top_coverage.py
SPECS["Qwen4ExpTextGatedDeltaNet"] = (GDN_FN, SPECS["Qwen3_5GatedDeltaNet"][1])
# row 05-21: Qwen4 and Qwen4 MoE (transformers 5.26) call the same Gated DeltaNet functions
for _c in ("Qwen4TextGatedDeltaNet", "Qwen4MoeTextGatedDeltaNet"):
    SPECS[_c] = (GDN_FN, SPECS["Qwen3_5GatedDeltaNet"][1])
SPECS["Glm5NextTextLinearAttention"] = (KDA_FN, SPECS["KimiLinearDeltaAttention"][1])
# row 05-21: Bailing Hybrid (Ling 3.0 and 3.1) calls its own copy of the Kimi Delta functions, the
# decay from its forget gate (one log decay per key channel)
SPECS["BailingHybridDeltaAttention"] = (KDA_FN, SPECS["KimiLinearDeltaAttention"][1])


# class name: (the one token function, the parameters it must take). A layer whose module lacks it
# keeps its own code for that call.
STEP_SPECS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "Qwen3_5GatedDeltaNet": (GDN_STEP_FN, ("query", "key", "value", "g", "beta", "initial_state",
                                           "output_final_state", "use_qk_l2norm_in_kernel")),
}
STEP_SPECS["Qwen3_5MoeGatedDeltaNet"] = STEP_SPECS["Qwen3_5GatedDeltaNet"]
STEP_SPECS["Qwen3NextGatedDeltaNet"] = STEP_SPECS["Qwen3_5GatedDeltaNet"]
STEP_SPECS["Qwen4TextGatedDeltaNet"] = STEP_SPECS["Qwen3_5GatedDeltaNet"]
STEP_SPECS["Qwen4MoeTextGatedDeltaNet"] = STEP_SPECS["Qwen3_5GatedDeltaNet"]
# Kimi Delta Attention (row 05-21): the token by token function with a state, per key channel decay
STEP_SPECS["KimiLinearDeltaAttention"] = (KDA_STEP_FN, ("query", "key", "value", "g", "beta", "initial_state",
                                                        "output_final_state", "use_qk_l2norm_in_kernel"))
STEP_SPECS["Glm5NextTextLinearAttention"] = STEP_SPECS["KimiLinearDeltaAttention"]
STEP_SPECS["BailingHybridDeltaAttention"] = STEP_SPECS["KimiLinearDeltaAttention"]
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


# ----------------------------------------------------------------------------- the anchored decode
# In decode mode "trainer" (truestar.ir.hf_cache.import_decoder) every call with a recurrent state
# becomes ``torch.ops.truestar.linear_attention_anchored``: the cache's recurrent state holds the
# state at the last chunk boundary, and the tail and its length per row travel as extra tensors of
# the prefill and step programs. One frame per exported forward: ``inputs`` are the (tail, length)
# pairs of the recurrent layers in call order (None: a prompt, every layer starts from zeros), and
# each call appends its new pair to ``outputs`` (truestar/linattn/anchored.py, section 15 of
# docs/LINEAR_ATTENTION.md).
_ANCHOR_STACK: List[Dict[str, list]] = []


@contextlib.contextmanager
def anchored_frame(inputs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]]) -> Iterator[Dict[str, list]]:
    """Inside: the cached lowerings run the anchored decode, taking each layer's (tail, length) from
    ``inputs`` in call order (None: zeros, a prompt) and appending the new pair to the frame's
    ``outputs``."""
    frame = {"inputs": None if inputs is None else list(inputs), "outputs": [], "taken": 0}
    _ANCHOR_STACK.append(frame)
    try:
        yield frame
    finally:
        _ANCHOR_STACK.pop()


def _anchored_op():
    from ..linattn import torch_op  # noqa: F401  (registers torch.ops.truestar.linear_attention_anchored)
    return torch.ops.truestar.linear_attention_anchored


def _state_call(fn, q, k, v, g, beta, s0, rule, scale):
    """(o, the state to keep in the cache) of a call with a recurrent state: ``linear_attention_state``,
    or inside ``anchored_frame`` the anchored decode (the kept state is then the boundary state)."""
    if not _ANCHOR_STACK:
        return _state_op()(q, k, v, g, beta, s0, rule, scale)
    from ..linattn.anchored import tail_shape
    frame = _ANCHOR_STACK[-1]
    Bn, _, H, dk = q.shape
    dv = v.shape[-1]
    C, TW = tail_shape(dk, dv)
    if frame["inputs"] is None:
        if s0 is not None:
            _refuse(fn, "a prompt from a recurrent state in the anchored decode (a prompt starts from an empty cache)")
        sd = torch.float64 if v.dtype == torch.float64 else torch.float32
        s0 = q.new_zeros((Bn, H, dk, dv), dtype=sd)
        tail = q.new_zeros((Bn, H, C, TW), dtype=sd)
        n = q.new_zeros((Bn,), dtype=torch.int32)
    else:
        if s0 is None or frame["taken"] >= len(frame["inputs"]):
            _refuse(fn, "a recurrent layer call without its anchored state (the cache's tails do not match its "
                        "recurrent layers)")
        tail, n = frame["inputs"][frame["taken"]]
        frame["taken"] += 1
    o, sb, tail2, n2 = _anchored_op()(q, k, v, g, beta, s0, tail, n, rule, scale)
    frame["outputs"].append((tail2, n2))
    return o, sb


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
    out, state = _state_call(SSD_FN, C, B, v, g, None, s0, "add", 1.0)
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
    out, new = _state_call(SSD_STEP_FN, q, k, v, g, None, state.to(v.dtype).transpose(-1, -2), "add", 1.0)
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
    out, state = _state_call(GDN_FN, query, key, value, g, beta, s0, "delta", scale)
    return out.to(initial_dtype), (state if output_final_state else None)


def kda_chunk(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=False, **kwargs):
    """transformers' ``chunk_kimi_delta_attention`` as ``linear_attention`` (rule delta, one log
    decay per key channel g [B, T, H, dk], write strength beta, scale 1/sqrt(dk)), with its float32
    casts and its own l2 norm (x / sqrt(sum x^2 + eps), not the rsqrt form of Gated DeltaNet).

    With ``initial_state`` or ``output_final_state`` (a cache) it is ``linear_attention_state`` with
    the per channel decay; transformers' state is the op's ``[B, H, dk, dv]`` in float32 and enters
    before the first step's decay, as the op's ``s0`` does (row 05-21)."""
    if g is None or g.dim() != 4 or g.shape[-1] != key.shape[-1]:
        _refuse(KDA_FN, f"a decay of shape {None if g is None else tuple(g.shape)}, not one log decay per key "
                        "channel [B, T, H, dk]")
    initial_dtype = query.dtype
    query, key, value, beta, g = (x.to(torch.float32) for x in (query, key, value, beta, g))
    if use_qk_l2norm_in_kernel:
        query = query / torch.sqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key / torch.sqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
    scale = query.shape[-1] ** -0.5
    if initial_state is None and not output_final_state:
        return _op()(query, key, value, g, beta, "delta", scale).to(initial_dtype), None
    s0 = None if initial_state is None else initial_state.to(value.dtype)
    out, state = _state_call(KDA_FN, query, key, value, g, beta, s0, "delta", scale)
    return out.to(initial_dtype), (state if output_final_state else None)


def kda_step(query, key, value, g, beta, initial_state=None, output_final_state=False,
             use_qk_l2norm_in_kernel=False, **kwargs):
    """transformers' ``recurrent_kimi_delta_attention`` (the token by token form a Kimi Delta layer
    calls for one token from a state, and for the last tokens of a prompt whose intermediate states
    a cache keeps): the same recurrence, so the same lowering (row 05-21)."""
    return kda_chunk(query, key, value, g, beta, initial_state=initial_state,
                     output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


def gdn_step(query, key, value, g, beta, initial_state=None, output_final_state=False,
             use_qk_l2norm_in_kernel=False, **kwargs):
    """transformers' ``torch_recurrent_gated_delta_rule`` (the token by token form a layer calls for
    one token from a state): the same recurrence, so the same lowering."""
    return gdn_chunk(query, key, value, g, beta, initial_state=initial_state,
                     output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)


# ----------------------------------------------------------------------------- the short causal convolution
# Every lowered layer runs a depthwise causal convolution over its mixed projections. transformers
# writes three calls of it: without a cache ``causal_conv1d_fn`` (pad K - 1 zeros, conv1d, slice,
# activation); with a cache, for a prompt or a chunk, the cache's ``update_conv_state`` (pad or
# concatenate the state, copy the tail into the cache) followed by ``causal_conv1d_fn`` and a slice;
# for one token ``causal_conv1d_update`` (concatenate, copy the tail into the state, conv1d, slice,
# activation). Each becomes one ``torch.ops.truestar.causal_conv_state``: the convolution from the
# state (or zeros) and the new state as the op's second result. For the chunk call the cache's
# update is replaced during the export by one that only records which state the next convolution of
# that same tensor starts from and writes; the convolution then writes the state. A recorded update
# that no convolution consumes is refused (TS1150) at the end of the export, never left stale.

# One frame per active ``lowered`` (they nest: an export inside an export, review 03 L3): the
# updates recorded in that frame, and the update_conv_state that was installed before it.
_PENDING_STACK: List[Dict[int, tuple]] = []
_UPDATE_STACK: List = []


def _conv_op():
    from ..linattn import torch_op  # noqa: F401  (registers torch.ops.truestar.causal_conv_state)
    return torch.ops.truestar.causal_conv_state


def _conv_activation(activation):
    """(the op's activation, a function applied after the op or None)."""
    if activation in (None, ""):
        return "", None
    if activation in ("silu", "swish"):
        return "silu", None
    from transformers.activations import ACT2FN
    return "", ACT2FN[activation]


def conv_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
    """transformers' ``causal_conv1d_fn`` as ``causal_conv_state``: from zeros (no cache), or from
    the state the cache's update recorded for this tensor (a prompt with a cache, or a chunk from a
    state), the new state written into the cache like transformers' update does."""
    entry = None
    for frame in reversed(_PENDING_STACK):
        if id(hidden_states) in frame:
            entry = frame.pop(id(hidden_states))
            break
    if entry is not None and entry[0] is not hidden_states:
        _refuse(CONV_FN, "a convolution input that is not the tensor the cache's update_conv_state returned")
    K = weight.shape[-1]
    act, post = _conv_activation(activation)
    x = hidden_states.to(weight.dtype)
    if entry is None:
        y, _ = _conv_op()(x, None, weight, bias, K - 1, act)
    else:
        _, layer, idx, prev = entry
        state = layer.conv_states[idx]
        y, new = _conv_op()(x, None if prev is None else prev.to(weight.dtype), weight, bias, state.shape[-1], act)
        state.copy_(new.to(state.dtype))
    if post is not None:
        y = post(y)
    return y.to(hidden_states.dtype)


def conv_update(hidden_states, conv_state, weight, bias=None, activation=None, **kwargs):
    """transformers' ``causal_conv1d_update`` (one token, or a few, from the convolution state) as
    ``causal_conv_state``; like transformers' function it writes the new state into ``conv_state``."""
    act, post = _conv_activation(activation)
    y, new = _conv_op()(hidden_states.to(weight.dtype), conv_state.to(weight.dtype), weight, bias,
                        conv_state.shape[-1], act)
    conv_state.copy_(new.to(conv_state.dtype))
    if post is not None:
        y = post(y)
    return y.to(hidden_states.dtype)


def _update_conv_state(self, conv_states, state_idx: int = 0, conv_kernel_size=None, **kwargs):
    """``LinearAttentionLayer.update_conv_state`` during the export: the lazy initialization of the
    state as transformers does it, then a record of the state the next convolution of
    ``conv_states`` starts from (None: zeros, a prompt); returns ``conv_states`` itself, which
    ``conv_fn`` recognizes. A layer that records its past keeps transformers' own update."""
    if getattr(self, "record_past", False):
        return _transformers_update()(self, conv_states, state_idx=state_idx, conv_kernel_size=conv_kernel_size,
                                      **kwargs)
    if not self.is_conv_states_initialized[state_idx]:
        self.lazy_initialization(conv_states=conv_states, state_idx=state_idx, conv_kernel_size=conv_kernel_size)
    prev = self.conv_states[state_idx] if self.has_previous_state[state_idx] else None
    self.has_previous_state[state_idx] = True
    _PENDING_STACK[-1][id(conv_states)] = (conv_states, self, state_idx, prev)
    return conv_states


def _transformers_update():
    """transformers' own update_conv_state: the first one saved that is not ours."""
    return next(f for f in _UPDATE_STACK if f is not _update_conv_state)


def pending_updates() -> int:
    """Recorded convolution state updates not yet consumed, over every active ``lowered``."""
    return sum(len(f) for f in _PENDING_STACK)


REPLACEMENTS = {SSD_FN: ssd_chunk_scan, GDN_FN: gdn_chunk, KDA_FN: kda_chunk, SSD_STEP_FN: ssd_state_update,
                GDN_STEP_FN: gdn_step, KDA_STEP_FN: kda_step, CONV_FN: conv_fn, CONV_STEP_FN: conv_update}


def _params(target) -> set:
    """The parameter names of a module function. transformers 5.25 decorates these functions with
    ``kernels``' ``use_kernel_forward_from_hub``, which turns each into an ``nn.Module`` instance whose
    ``forward(*args, **kwargs)`` calls the function it holds (in its class's closure, cell ``func``);
    the names are read from that function."""
    import inspect
    if isinstance(target, torch.nn.Module):
        fwd = type(target).forward
        cells = dict(zip(fwd.__code__.co_freevars, fwd.__closure__ or ()))
        held = cells.get("func")
        if held is None or not callable(held.cell_contents):
            return set()
        target = held.cell_contents
    try:
        return set(inspect.signature(target).parameters)
    except (TypeError, ValueError):
        return set()


def unlowered_reason(module: torch.nn.Module) -> Optional[str]:
    """None when ``lowered`` covers this layer, else why not (used in the refusal message)."""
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
    have = _params(target)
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
            if target is not None and all(p in _params(target) for p in params):
                saved.setdefault((mod, step), target)
            # the convolution functions, when this module has them with the parameters mapped here
            for conv, params in CONV_PARAMS.items():
                target = getattr(mod, conv, None)
                if target is not None and all(p in _params(target) for p in params):
                    saved.setdefault((mod, conv), target)
    layer_cls = None
    if any(fn == CONV_FN for _, fn in saved):
        cu = sys.modules.get("transformers.cache_utils")
        layer_cls = getattr(cu, "LinearAttentionLayer", None) if cu is not None else None
    # a layer that took the module function into an attribute at construction (transformers 4.57
    # Qwen3 Next: ``self.chunk_gated_delta_rule = ... or torch_chunk_gated_delta_rule``) calls that
    # attribute: it is replaced on the instance too
    originals = {id(old): REPLACEMENTS[fn] for (mod, fn), old in saved.items()}
    held = []
    for _, m in model.named_modules():
        if type(m).__name__ in SPECS:
            for name, v in list(vars(m).items()):
                if callable(v) and id(v) in originals:
                    held.append((m, name, v))
    _PENDING_STACK.append({})
    if layer_cls is not None:
        _UPDATE_STACK.append(layer_cls.__dict__["update_conv_state"])
    try:
        for (mod, fn) in saved:
            setattr(mod, fn, REPLACEMENTS[fn])
        if layer_cls is not None:
            layer_cls.update_conv_state = _update_conv_state
        for m, name, _ in held:
            m.__dict__[name] = originals[id(m.__dict__[name])]
        yield layers
        if _PENDING_STACK[-1]:
            _refuse("update_conv_state", f"{len(_PENDING_STACK[-1])} convolution state update(s) that no "
                                         "causal_conv1d_fn call consumed (the layer's convolution is not the one "
                                         "lowered here)")
    finally:
        _PENDING_STACK.pop()
        for (mod, fn), old in saved.items():
            setattr(mod, fn, old)
        for m, name, old in held:
            m.__dict__[name] = old
        if layer_cls is not None:
            layer_cls.update_conv_state = _UPDATE_STACK.pop()


def _register() -> None:
    from ..linattn import coverage
    for cls in SPECS:
        if cls in coverage.LAYERS:
            coverage.register_lowering(cls, REPLACEMENTS[SPECS[cls][0]])


_register()
