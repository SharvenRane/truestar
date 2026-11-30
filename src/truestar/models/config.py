"""Reading a Hugging Face ``config.json`` into the plan of a native decoder (``DecoderConfig``).

Only the fields that change the math are read; each family's rules are spelled out here, and a
setting this reader does not implement is refused (TS1391, TS1398) instead of being ignored.
Nothing here imports transformers: the folder's ``config.json`` is plain JSON.

Family rules (what transformers computes, read from its modeling files):

* llama, mistral, qwen2, qwen3, phi3: pre norm blocks, RMSNorm ``w * norm(x)`` with the norm in
  float32 (or wider), rotary position embedding in the rotate half layout, gated MLP.
  qwen2 has q, k and v biases; qwen3 normalizes q and k per head (RMSNorm over head_dim) before the
  rotation; phi3 stores q, k, v fused (``qkv_proj``) and gate and up fused (``gate_up_proj``),
  which the loader splits. mistral and phi3 attend in a sliding window when ``sliding_window`` is
  set.
* gemma2, gemma3 (text): RMSNorm ``(1 + w) * norm(x)`` computed in float32, the embedding
  multiplied by sqrt(hidden_size), norms after attention and after the MLP as well as before
  (sandwich), the score scale ``query_pre_attn_scalar ** -0.5``, gelu (tanh) MLP, sliding window
  layers (gemma2: even layers; gemma3: all but every ``sliding_window_pattern``-th, or
  ``layer_types`` when the config lists them). gemma2 caps the attention scores and the logits
  with ``cap * tanh(x / cap)``; gemma3 normalizes q and k per head, and its sliding layers use
  ``rope_local_base_freq`` with plain rotary frequencies. A multimodal ``gemma3`` folder is read
  as its text model (``text_config``); its vision tower is not loaded (TS1520) and image tokens
  are refused at run time (TS1521).
* Mixture of experts (``MoESpec``): mixtral (softmax router, top k renormalized, experts
  ``block_sparse_moe.experts.e.w1/w2/w3``, sliding window like mistral), qwen2_moe (softmax
  router, ``norm_topk_prob``, a shared expert gated by ``sigmoid(shared_expert_gate(x))``, q k v
  biases, dense layers by ``mlp_only_layers`` and ``decoder_sparse_step``), qwen3_moe (qwen3
  attention, softmax router, ``norm_topk_prob``), olmoe (q and k RMSNorm over the whole projection,
  ``clip_qkv``, softmax router), deepseek_v3 (multi head latent attention ``MLASpec`` with the
  interleaved rotary layout, a sigmoid router with ``e_score_correction_bias``, group limited
  choice ``n_group``/``topk_group``, ``routed_scaling_factor``, shared experts, the first
  ``first_k_dense_replace`` layers dense).

Rotary frequencies are computed the way transformers computes them (float32 arithmetic, then the
``rope_scaling`` rule: none, "default", "linear", "llama3", "yarn" or "longrope"). yarn and longrope
also scale cos and sin by an attention factor; longrope switches from the short to the long
factors when the largest position of a call reaches ``original_max_position_embeddings``, as
transformers does. "dynamic" scaling is refused (TS1391).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..codes import CodedError

DENSE = ("llama", "mistral", "qwen2", "qwen3", "phi3", "gemma2", "gemma3_text")
MOE = ("mixtral", "qwen2_moe", "qwen3_moe", "olmoe", "deepseek_v3")
FAMILIES = DENSE + MOE + ("gemma3",)

CODE_FAMILY = "TS1390"
CODE_FEATURE = "TS1391"
CODE_MOE = "TS1398"


class ModelLoadError(CodedError, ValueError):
    """A folder that cannot be built natively; ``code`` is the stable TS code, ``problems`` lists each problem.

    Raised by ``truestar.models.from_pretrained`` and ``truestar.models.decoder_config``. The message is the code and
    summary, then one line for each problem (the first 50), then a ``fix:`` line when there is a suggestion. The
    codes include TS1390 (a model family with no native implementation, or no config.json), TS1391 (a setting that
    is not implemented), TS1392 to TS1394 (weights missing, unexpected or of the wrong shape), TS1397 (not a local
    folder) and TS1398 (an unimplemented mixture of experts setting).

    Args:
        code: the TS code, for example "TS1390".
        summary: one line saying what was refused.
        problems: default (); one line per problem found.
        suggestion: default ""; what to do about it.
    Returns:
        The exception object, with ``code``, ``summary``, ``problems`` and ``suggestion`` as attributes.
    Example:
        from truestar import models

        try:
            models.decoder_config({"model_type": "gpt2"})
        except models.ModelLoadError as e:
            assert e.code == "TS1390" and "gpt2" in e.summary, e
            assert e.problems and str(e).startswith("TS1390:")
        else:
            raise AssertionError("an unsupported family was accepted")
        try:
            models.from_pretrained("meta-llama/Llama-3.2-1B")      # a hub id, not a local folder: nothing is downloaded
        except models.ModelLoadError as e:
            assert e.code == "TS1397", e
        else:
            raise AssertionError("a hub id was accepted")
    """

    def __init__(self, code: str, summary: str, problems: Sequence[str] = (), suggestion: str = ""):
        self.code = code
        self.summary = summary
        self.problems = list(problems)
        self.suggestion = suggestion
        lines = [f"{code}: {summary}"] + [f"  {p}" for p in self.problems[:50]]
        if len(self.problems) > 50:
            lines.append(f"  ... and {len(self.problems) - 50} more")
        if suggestion:
            lines.append(f"  fix: {suggestion}")
        super().__init__("\n".join(lines))

    def to_dict(self):
        """The error as a JSON ready dict.

        Returns:
            dict with "code", "summary", "problems" and "suggestion".
        """
        return {"code": self.code, "summary": self.summary, "problems": self.problems, "suggestion": self.suggestion}


def _mscale(scale: float, m: float = 1.0) -> float:
    return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0


@dataclass(frozen=True)
class RopeSpec:
    """One table of rotary frequencies: ``inv_freq`` (float32 values, as transformers holds them).
    ``long`` picks a longrope scaling's long factors (its short factors otherwise).

    Args:
        base: the rotary base (rope_theta), a float.
        dim: the rotated part of the head, an int (head_dim times partial_rotary_factor).
        scaling: the rope_scaling dict as a tuple of sorted (key, value) pairs, default None (no scaling).
        long: True picks a longrope scaling's long factors, False (default) its short factors.
    """

    base: float
    dim: int                      # the rotated part of the head (head_dim * partial_rotary_factor)
    scaling: Optional[Tuple[Tuple[str, Any], ...]] = None   # the rope_scaling dict, as sorted items
    long: bool = False

    @property
    def kind(self) -> str:
        """The scaling type: the "rope_type" (or "type") of ``scaling``, "default" without scaling."""
        sc = dict(self.scaling or ())
        return sc.get("rope_type", sc.get("type", "default"))

    def attention_factor(self) -> float:
        """The factor transformers multiplies cos and sin by (1 unless yarn or longrope)."""
        sc = dict(self.scaling or ())
        kind = self.kind
        if kind not in ("yarn", "longrope"):
            return 1.0
        if sc.get("attention_factor") is not None:
            return float(sc["attention_factor"])
        factor = float(sc["factor"])
        if kind == "yarn":
            m, mad = sc.get("mscale"), sc.get("mscale_all_dim")
            if m and mad:
                return float(_mscale(factor, float(m)) / _mscale(factor, float(mad)))
            return _mscale(factor)
        orig = float(sc["original_max_position_embeddings"])
        return 1.0 if factor <= 1.0 else math.sqrt(1 + math.log(factor) / math.log(orig))

    def inv_freq(self):
        """float32 [dim / 2], with transformers' formula and float32 arithmetic."""
        import torch

        sc = dict(self.scaling or ())
        kind = self.kind
        if kind == "longrope":
            ext = torch.tensor(list(sc["long_factor" if self.long else "short_factor"]), dtype=torch.float32)
            shape = torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim
            return (1.0 / (ext * self.base ** shape)).to(torch.float32)
        if kind == "yarn":
            dim, base, factor = self.dim, self.base, float(sc["factor"])
            orig = float(sc["original_max_position_embeddings"])
            beta_fast = sc.get("beta_fast") or 32
            beta_slow = sc.get("beta_slow") or 1

            def corr(rot):
                return (dim * math.log(orig / (rot * 2 * math.pi))) / (2 * math.log(base))

            low, high = corr(beta_fast), corr(beta_slow)
            if sc.get("truncate", True):
                low, high = math.floor(low), math.ceil(high)
            low, high = max(low, 0), min(high, dim - 1)
            if low == high:
                high += 0.001
            ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
            pos_freqs = base ** (torch.arange(0, dim, 2).float() / dim)
            extra = 1.0 / pos_freqs
            inter = 1.0 / (factor * pos_freqs)
            keep = 1 - ramp
            return (inter * (1 - keep) + extra * keep).to(torch.float32)
        inv = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim))
        if kind == "linear":
            inv = inv / float(sc["factor"])
        elif kind == "llama3":
            factor = float(sc["factor"])
            low, high = float(sc["low_freq_factor"]), float(sc["high_freq_factor"])
            old = float(sc["original_max_position_embeddings"])
            low_wl, high_wl = old / low, old / high
            wl = 2 * math.pi / inv
            scaled = torch.where(wl > low_wl, inv / factor, inv)
            smooth = (old / wl - low) / (high - low)
            smoothed = (1 - smooth) * scaled / factor + smooth * scaled
            medium = ~(wl < high_wl) * ~(wl > low_wl)
            inv = torch.where(medium, smoothed, scaled)
        return inv.to(torch.float32)


@dataclass(frozen=True)
class MoESpec:
    """A routed mixture of experts block (see the module docstring for each family's rule).

    Args:
        experts: number of routed experts, an int.
        k: experts chosen per token, an int.
        inter: moe_intermediate_size, the hidden size of each routed expert, an int.
        router: "softmax" (default) or "sigmoid" (DeepSeek V3).
        norm_topk: renormalize the chosen weights to sum to one, default False.
        norm_eps: float added to the renormalizing sum, default 0.0 (DeepSeek V3 uses 1e-20).
        route_scale: routed_scaling_factor, a float, default 1.0.
        groups: n_group, an int, default 1.
        topk_groups: topk_group, an int, default 1.
        score_bias: the router has an e_score_correction_bias, default False.
        shared_inter: hidden size of the shared expert, an int, default 0 (no shared expert).
        shared_gate: the shared expert is scaled by sigmoid(shared_expert_gate(x)) (Qwen2 MoE), default False.
        layout: checkpoint naming, "mlp" (default, mlp.experts.e.gate_proj and so on) or "mixtral" (block_sparse_moe with w1, w3, w2).
        shared_name: checkpoint name of the shared expert module, a str, default "shared_expert".
    """

    experts: int
    k: int
    inter: int                    # moe_intermediate_size (each routed expert)
    router: str = "softmax"       # "softmax" or "sigmoid" (DeepSeek V3: plus a score bias and groups)
    norm_topk: bool = False
    norm_eps: float = 0.0         # added to the renormalizing sum (DeepSeek V3: 1e-20)
    route_scale: float = 1.0      # routed_scaling_factor
    groups: int = 1               # n_group
    topk_groups: int = 1          # topk_group
    score_bias: bool = False      # e_score_correction_bias
    shared_inter: int = 0         # 0: no shared expert
    shared_gate: bool = False     # Qwen2 MoE: sigmoid(shared_expert_gate(x)) times the shared expert
    layout: str = "mlp"           # "mlp": mlp.experts.e.{gate,up,down}_proj; "mixtral": block_sparse_moe ... w1/w3/w2
    shared_name: str = "shared_expert"


@dataclass(frozen=True)
class MLASpec:
    """Multi head latent attention (DeepSeek V2/V3): q through a low rank (``q_lora`` > 0) or a
    plain q_proj; one compressed latent ``kv_lora`` plus one shared rotary key of ``rope`` features
    per token, expanded per head by kv_b_proj into ``nope`` key and ``v_dim`` value features.

    Args:
        q_lora: rank of the low rank query projection, an int; 0 means a plain q_proj.
        kv_lora: rank of the compressed key value latent, an int.
        nope: key features per head without rotary, an int.
        rope: rotary key features per token (shared by all heads), an int.
        v_dim: value features per head, an int.
        interleave: the rotary features are stored in pairs, default True.
        bias: the projections have biases, default False.
    """

    q_lora: int
    kv_lora: int
    nope: int
    rope: int
    v_dim: int
    interleave: bool = True
    bias: bool = False


@dataclass(frozen=True)
class DecoderConfig:
    """Everything the native decoder needs, read from config.json (see the module docstring).

    Args:
        family: the config.json model_type, a str.
        vocab: vocabulary size, an int.
        dim: model width, an int.
        depth: number of decoder layers, an int.
        heads: number of query heads, an int.
        kv_heads: number of key value heads, an int that divides heads.
        head_dim: size of one head, an int.
        hidden: MLP hidden size, an int.
        act: MLP activation, "silu", "gelu" or "gelu_tanh".
        eps: norm epsilon, a float.
        norm_kind: "llama" (w * norm(x)) or "gemma" ((1 + w) * norm(x), multiplied in float32).
        qkv_bias: q, k and v projections have biases, a bool.
        o_bias: the output projection has a bias, a bool.
        mlp_bias: the MLP projections have biases, a bool.
        qk_norm: q and k are normalized per head, a bool.
        sandwich: Gemma style norms after attention and after the MLP as well, a bool.
        scale: attention score scale, a float.
        attn_softcap: attention score cap, a float; 0 means none.
        final_softcap: logit cap, a float; 0 means none.
        embed_scale: "none", "model" (sqrt(dim) in the model dtype) or "f32" (sqrt(dim) rounded to float32 first).
        tie: the output head shares the embedding, a bool.
        rot_dim: rotated part of each head, an int.
        rope: the rotary frequencies, a RopeSpec.
        rope_local: the rotary frequencies of sliding layers, a RopeSpec or None.
        windows: per layer, 0 for full causal attention or w > 0 for a sliding window of w keys, a tuple of ints.
        local_rope: per layer, use rope_local, a tuple of bools.
        fused_qkv: the checkpoint stores q, k and v in one tensor (phi3 layout), a bool.
        fused_gate_up: the checkpoint stores gate and up in one tensor, a bool.
        torch_dtype: the float dtype named in config.json, a str.
        qk_norm_full: q and k norms over the whole projection instead of per head (olmoe), default False.
        clip_qkv: q, k and v are clamped to [-c, c] (olmoe), a float, default 0.0 (off).
        rope_long: the long factors' table for longrope, a RopeSpec or None (default).
        rope_switch: longrope uses the long table when max(pos) + 1 exceeds this, an int, default 0.
        rope_att: yarn and longrope multiply cos and sin by this, a float, default 1.0.
        moe: the routed experts block, a MoESpec or None (default).
        moe_layers: per layer, routed experts instead of the dense MLP, a tuple of bools, default empty.
        mla: latent attention, an MLASpec or None (default).
        prefix: checkpoint name prefix of the decoder, a str, default "model.".
        head_name: checkpoint name of the output head, a str, default "lm_head.weight".
        skip_prefixes: stored tensor name prefixes that are not loaded (a vision tower), default empty.
        image_token: multimodal Gemma 3 image token id, an int, default -1 (none); runs holding it are refused (TS1521).
        extra_layers: DeepSeek V3 multi token prediction layers after the last one (not loaded), an int, default 0.
        quant: format of a quantized folder's block linears, a str, default "" (not quantized).
        raw: the config.json dict this was read from, default empty; ignored by comparison and hashing.
    """

    family: str
    vocab: int
    dim: int
    depth: int
    heads: int
    kv_heads: int
    head_dim: int
    hidden: int
    act: str                      # "silu", "gelu", "gelu_tanh"
    eps: float
    norm_kind: str                # "llama": w * norm(x); "gemma": (1 + w) * norm(x), multiplied in float32
    qkv_bias: bool
    o_bias: bool
    mlp_bias: bool
    qk_norm: bool
    sandwich: bool                # gemma: norms after attention and after the MLP too
    scale: float                  # attention score scale
    attn_softcap: float           # 0: none
    final_softcap: float          # 0: none
    embed_scale: str              # "none", "model" (sqrt(dim) in the model dtype), "f32" (rounded to float32 first)
    tie: bool
    rot_dim: int
    rope: RopeSpec
    rope_local: Optional[RopeSpec]
    windows: Tuple[int, ...]      # per layer: 0 is full causal attention, w > 0 a sliding window of w keys
    local_rope: Tuple[bool, ...]  # per layer: use rope_local
    fused_qkv: bool               # phi3 checkpoint layout
    fused_gate_up: bool
    torch_dtype: str
    qk_norm_full: bool = False    # olmoe: q and k norms over the whole projection, not per head
    clip_qkv: float = 0.0         # olmoe: q, k, v clamped to [-c, c]
    rope_long: Optional[RopeSpec] = None   # longrope: the long factors' table
    rope_switch: int = 0          # longrope: the long table is used when max(pos) + 1 > this
    rope_att: float = 1.0         # yarn and longrope: cos and sin times this
    moe: Optional[MoESpec] = None
    moe_layers: Tuple[bool, ...] = ()      # per layer: routed experts (else the dense MLP)
    mla: Optional[MLASpec] = None
    prefix: str = "model."        # checkpoint name prefix of the decoder ("language_model.model." for gemma3)
    head_name: str = "lm_head.weight"
    skip_prefixes: Tuple[str, ...] = ()    # stored tensors not loaded (a vision tower), named in info (TS1520)
    image_token: int = -1         # multimodal Gemma 3: the image token id (refused at run time, TS1521)
    extra_layers: int = 0         # DeepSeek V3: multi token prediction layers after the last one (not loaded)
    quant: str = ""               # a quantized folder: the format of its block linears (truestar.quant.native)
    raw: Dict[str, Any] = field(default_factory=dict, compare=False, hash=False, repr=False)


_ACTS = {"silu": "silu", "swish": "silu", "gelu": "gelu", "gelu_pytorch_tanh": "gelu_tanh", "gelu_tanh": "gelu_tanh",
         "gelu_new": "gelu_tanh"}


def read_config(path: str) -> Dict[str, Any]:
    """The parsed ``config.json`` of the folder ``path`` (or of the file ``path`` itself); raises
    ModelLoadError when there is none.

    Args:
        path: a model folder or the path of a config.json file, a str.
    Returns:
        the parsed config.json as a dict.
    Raises:
        TS1390: there is no config.json at path (a ModelLoadError).
    """
    p = os.path.join(path, "config.json") if os.path.isdir(path) else path
    if not os.path.isfile(p):
        raise ModelLoadError(CODE_FAMILY, f"{path}: no config.json", suggestion="point at a folder written by "
                             "save_pretrained (config.json and the safetensors weights)")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


_ROPE_KINDS = ("default", "linear", "llama3", "yarn", "longrope")
_ROPE_NEEDS = {"linear": ("factor",), "llama3": ("factor", "low_freq_factor", "high_freq_factor",
                                                 "original_max_position_embeddings"),
               "yarn": ("factor", "original_max_position_embeddings"),
               "longrope": ("long_factor", "short_factor", "factor", "original_max_position_embeddings")}


def _frozen(v):
    if isinstance(v, (list, tuple)):
        return tuple(_frozen(x) for x in v)
    return v


def _rope_scaling(raw: Dict[str, Any], problems: List[str], key: str = "rope_scaling"):
    sc = raw.get(key)
    if not sc:
        return None
    sc = dict(sc)
    kind = sc.get("rope_type", sc.get("type", "default"))
    if kind not in _ROPE_KINDS:
        problems.append(f"{key} type {kind!r} is not implemented natively (implemented: {', '.join(_ROPE_KINDS)})")
        return None
    if kind in ("yarn", "longrope"):
        # transformers 5: a top level original_max_position_embeddings wins, else the dict's, else
        # max_position_embeddings; a missing factor is max_position_embeddings / original
        orig = raw.get("original_max_position_embeddings") or sc.get("original_max_position_embeddings") \
            or raw.get("max_position_embeddings")
        if orig:
            sc["original_max_position_embeddings"] = int(orig)
        if sc.get("factor") is None and orig and raw.get("max_position_embeddings"):
            sc["factor"] = float(raw["max_position_embeddings"]) / float(orig)
    for k in _ROPE_NEEDS.get(kind, ()):
        if sc.get(k) is None:
            problems.append(f"{key} type {kind} needs {k!r}")
    if kind not in ("yarn", "longrope") and float(sc.get("attention_factor", 1.0) or 1.0) != 1.0:
        problems.append(f"{key} attention_factor {sc['attention_factor']} is only read for yarn and longrope")
    return tuple(sorted((k, _frozen(v)) for k, v in sc.items() if isinstance(v, (int, float, str, list, tuple))))


def _flat_rope(raw: Dict[str, Any]) -> Dict[str, Any]:
    """config.json with transformers 5's ``rope_parameters`` written back in the 4.x keys this module
    reads: ``rope_theta`` and ``rope_scaling`` (the rest of the dict, when its type is not default),
    and for a per layer type dict (Gemma 3) the full attention entry as those and the sliding one as
    ``rope_local_base_freq``. A key the dict already has in the 4.x form is kept, so an explicit
    ``rope_scaling`` is never hidden. A folder written by transformers 4.x has no
    ``rope_parameters`` and is returned unchanged."""
    rp = raw.get("rope_parameters")
    if not isinstance(rp, dict) or not rp:
        return raw
    out = dict(raw)

    def put(params: Dict[str, Any], theta_key: str, scaling_key: Optional[str]):
        if "rope_theta" in params and theta_key not in raw:
            out[theta_key] = params["rope_theta"]
        if "partial_rotary_factor" in params and "partial_rotary_factor" not in raw:
            out["partial_rotary_factor"] = params["partial_rotary_factor"]
        rest = {k: v for k, v in params.items() if k not in ("rope_theta", "partial_rotary_factor")}
        key = scaling_key or "rope_local_scaling"
        if rest.get("rope_type", rest.get("type", "default")) != "default" and not raw.get(key):
            out[key] = rest

    if all(isinstance(v, dict) for v in rp.values()):
        if "full_attention" in rp:
            put(rp["full_attention"], "rope_theta", "rope_scaling")
        if "sliding_attention" in rp:
            put(rp["sliding_attention"], "rope_local_base_freq", None)
    else:
        put(rp, "rope_theta", "rope_scaling")
    return out


def _moe_spec(fam: str, g, depth: int, problems: List[str]) -> Tuple[Optional[MoESpec], Tuple[bool, ...]]:
    def num(*keys, default=None):
        for k in keys:
            if g(k) is not None:
                return g(k)
        return default

    E = int(num("num_local_experts", "num_experts", "n_routed_experts", default=0) or 0)
    k = int(num("num_experts_per_tok", "num_experts_per_token", default=0) or 0)
    if E <= 0 or k <= 0 or k > E:
        problems.append(f"{CODE_MOE} experts {E} and experts per token {k}: need 1 <= k <= experts")
        return None, tuple(False for _ in range(depth))
    if fam == "mixtral":
        spec = MoESpec(E, k, int(g("intermediate_size")), "softmax", True, layout="mixtral")
        layers = tuple(True for _ in range(depth))
    elif fam in ("qwen2_moe", "qwen3_moe"):
        shared = int(g("shared_expert_intermediate_size") or 0) if fam == "qwen2_moe" else 0
        spec = MoESpec(E, k, int(g("moe_intermediate_size")), "softmax", bool(g("norm_topk_prob", False)),
                       shared_inter=shared, shared_gate=shared > 0)
        only = set(g("mlp_only_layers") or [])
        step = int(g("decoder_sparse_step") or 1)
        layers = tuple(i not in only and (i + 1) % step == 0 for i in range(depth))
    elif fam == "olmoe":
        spec = MoESpec(E, k, int(g("intermediate_size")), "softmax", bool(g("norm_topk_prob", False)))
        layers = tuple(True for _ in range(depth))
    else:   # deepseek_v3
        groups, tg = int(g("n_group") or 1), int(g("topk_group") or 1)
        if E % groups:
            problems.append(f"{CODE_MOE} n_routed_experts {E} is not a multiple of n_group {groups}")
        elif E // groups < 2:
            problems.append(f"{CODE_MOE} groups of {E // groups} experts: the group score sums the 2 best")
        if not 1 <= tg <= groups:
            problems.append(f"{CODE_MOE} topk_group {tg} is outside 1..n_group {groups}")
        if g("topk_method") not in (None, "noaux_tc"):
            problems.append(f"{CODE_MOE} topk_method {g('topk_method')!r} is not implemented (implemented: noaux_tc)")
        if g("scoring_func") not in (None, "sigmoid"):
            problems.append(f"{CODE_MOE} scoring_func {g('scoring_func')!r} is not implemented (implemented: sigmoid)")
        ns = int(g("n_shared_experts") or 0)
        inter = int(g("moe_intermediate_size"))
        spec = MoESpec(E, k, inter, "sigmoid", bool(g("norm_topk_prob", True)), 1e-20,
                       float(g("routed_scaling_factor") or 1.0), groups, tg, True, inter * ns, False,
                       shared_name="shared_experts")
        first = int(g("first_k_dense_replace") or 0)
        layers = tuple(i >= first for i in range(depth))
    return spec, layers   # mixtral's router_jitter_noise is applied in training only, never at inference


def _gemma3_text(raw: Dict[str, Any]) -> Dict[str, Any]:
    tc = dict(raw.get("text_config") or {})
    tc.setdefault("model_type", "gemma3_text")
    if "tie_word_embeddings" in raw and "tie_word_embeddings" not in tc:
        tc["tie_word_embeddings"] = raw["tie_word_embeddings"]
    return tc


def decoder_config(raw: Dict[str, Any]) -> DecoderConfig:
    """The native plan for a config.json dict; TS1390 for another family, TS1391 for a setting
    that is not implemented, TS1398 for a mixture of experts setting that is not.

    Args:
        raw: a parsed config.json, a dict (see read_config).
    Returns:
        the DecoderConfig of the native model.
    Raises:
        TS1390: the model_type is not a native family (a ModelLoadError).
        TS1391: a setting of the config is not implemented natively (a ModelLoadError).
        TS1398: a mixture of experts setting is not implemented natively (a ModelLoadError).
    """
    fam = raw.get("model_type")
    if fam == "gemma3":
        problems = []
        tc = _gemma3_text(raw)
        if tc.get("model_type") != "gemma3_text":
            problems.append(f"text_config model_type {tc.get('model_type')!r} (expected gemma3_text)")
        if tc.get("use_bidirectional_attention"):
            problems.append("use_bidirectional_attention is set (an encoder style Gemma 3)")
        if problems:
            raise ModelLoadError(CODE_FEATURE, "a multimodal Gemma 3 folder the native text model cannot read:",
                                 problems)
        inner = decoder_config(tc)
        tok = raw.get("image_token_index", raw.get("image_token_id", -1))
        return _replace(inner, family="gemma3", prefix="language_model.model.",
                        head_name="language_model.lm_head.weight",
                        skip_prefixes=("vision_tower.", "multi_modal_projector.", "model.vision_tower.",
                                       "model.multi_modal_projector."),
                        image_token=int(tok if tok is not None else -1), raw=dict(raw))
    if fam not in DENSE + MOE:
        raise ModelLoadError(CODE_FAMILY, f"model_type {fam!r} has no native Truestar implementation",
                             [f"native families: {', '.join(FAMILIES)}"],
                             "import the model through truestar.ir.import_module instead")
    problems: List[str] = []
    flat = _flat_rope(raw)
    g = flat.get
    if flat.get("rope_local_scaling"):
        problems.append(f"a rope scaling on the sliding layers ({flat['rope_local_scaling']}) is not implemented")
    dim, heads = int(g("hidden_size")), int(g("num_attention_heads"))
    kv = int(g("num_key_value_heads") or heads)
    hd = int(g("head_dim") or dim // heads)
    depth = int(g("num_hidden_layers"))
    gemma = fam in ("gemma2", "gemma3_text")
    act_name = g("hidden_activation") if gemma and g("hidden_activation") else g("hidden_act", "silu")
    act = _ACTS.get(act_name)
    if act is None:
        problems.append(f"activation {act_name!r} is not implemented (implemented: {', '.join(sorted(_ACTS))})")
        act = "silu"
    mla = None
    if fam == "deepseek_v3":
        mla = MLASpec(int(g("q_lora_rank") or 0), int(g("kv_lora_rank")), int(g("qk_nope_head_dim")),
                      int(g("qk_rope_head_dim")), int(g("v_head_dim")), bool(g("rope_interleave", True)),
                      bool(g("attention_bias", False)))
        kv = heads                                  # keys and values are expanded per head
        hd = mla.nope + mla.rope
    if heads % kv:
        problems.append(f"num_attention_heads {heads} is not a multiple of num_key_value_heads {kv}")
    prf = float(g("partial_rotary_factor", 1.0) or 1.0)
    rot = mla.rope if mla else int(hd * prf)
    if rot % 2 or rot <= 0:
        problems.append(f"the rotated part of the head ({hd} x {prf}) must be a positive even size")
    scaling = _rope_scaling(flat, problems)
    rope = RopeSpec(float(g("rope_theta") or 10000.0), rot, scaling)
    rope_long, switch, att = None, 0, 1.0
    if scaling and rope.kind in ("yarn", "longrope") and not problems:
        att = rope.attention_factor()
        if rope.kind == "longrope":
            rope_long = RopeSpec(rope.base, rot, scaling, long=True)
            switch = int(dict(scaling)["original_max_position_embeddings"])
    rope_local = None
    window = int(g("sliding_window") or 0)
    if fam in ("qwen2", "qwen3", "qwen2_moe", "qwen3_moe"):
        if g("use_sliding_window"):
            problems.append("use_sliding_window is set: Qwen sliding window attention is not implemented natively")
        window = 0
    if fam in ("olmoe", "deepseek_v3"):
        window = 0
    if fam == "gemma2":
        if g("layer_types"):
            sliding = [t == "sliding_attention" for t in g("layer_types")]
        else:
            sliding = [i % 2 == 0 for i in range(depth)]
        windows = tuple(window if s else 0 for s in sliding)
        local = tuple(False for _ in range(depth))
    elif fam == "gemma3_text":
        if g("layer_types"):
            sliding = [t == "sliding_attention" for t in g("layer_types")]
        else:
            pat = int(g("sliding_window_pattern", 6))
            sliding = [bool((i + 1) % pat) for i in range(depth)]
        windows = tuple(window if s else 0 for s in sliding)
        local = tuple(sliding)
        rope_local = RopeSpec(float(g("rope_local_base_freq") or 10000.0), rot, None)
    else:
        windows = tuple(window for _ in range(depth))
        local = tuple(False for _ in range(depth))
    if len(windows) != depth:
        problems.append(f"layer_types lists {len(windows)} layers, num_hidden_layers is {depth}")
    if gemma:
        scale = float(g("query_pre_attn_scalar", hd)) ** -0.5
    else:
        scale = hd ** -0.5
    if mla and scaling and rope.kind != "default":
        # DeepSeek: the score scale times mscale(factor, mscale_all_dim) squared
        sc = dict(scaling)
        if sc.get("mscale_all_dim"):
            m = _mscale(float(sc["factor"]), float(sc["mscale_all_dim"]))
            scale = scale * m * m
    attn_cap = float(g("attn_logit_softcapping") or 0.0) if gemma else 0.0
    final_cap = float(g("final_logit_softcapping") or 0.0) if gemma else 0.0
    if g("mlp_bias") and fam not in ("llama",):
        problems.append("mlp_bias is only read for llama")
    moe, moe_layers = None, tuple(False for _ in range(depth))
    if fam in MOE:
        moe, moe_layers = _moe_spec(fam, g, depth, problems)
    if fam == "qwen2_moe":
        qkv_bias = bool(g("qkv_bias", True))
    elif fam == "qwen2":
        qkv_bias = True
    else:
        qkv_bias = bool(g("attention_bias", False))
    o_bias = bool(g("attention_bias", False)) and fam in ("llama", "mistral", "qwen3", "qwen3_moe", "gemma2",
                                                          "gemma3_text", "olmoe")
    if problems:
        code = CODE_MOE if any(p.startswith(CODE_MOE) for p in problems) else CODE_FEATURE
        raise ModelLoadError(code, f"config.json ({fam}) asks for what the native decoder does not "
                             f"implement ({len(problems)} problem(s)):", problems,
                             "import the model through truestar.ir.import_module instead")
    return DecoderConfig(
        family=fam, vocab=int(g("vocab_size")), dim=dim, depth=depth, heads=heads, kv_heads=kv, head_dim=hd,
        hidden=int(g("intermediate_size")), act=act, eps=float(g("rms_norm_eps", 1e-6)),
        norm_kind="gemma" if gemma else "llama", qkv_bias=qkv_bias, o_bias=o_bias,
        mlp_bias=bool(g("mlp_bias", False)), qk_norm=fam in ("qwen3", "gemma3_text", "qwen3_moe", "olmoe"),
        sandwich=gemma, scale=scale, attn_softcap=attn_cap, final_softcap=final_cap,
        embed_scale="model" if gemma else "none",
        tie=bool(g("tie_word_embeddings", gemma)), rot_dim=rot, rope=rope, rope_local=rope_local,
        windows=windows, local_rope=local, fused_qkv=fam == "phi3", fused_gate_up=fam == "phi3",
        torch_dtype=str(g("torch_dtype") or g("dtype") or "float32"), qk_norm_full=fam == "olmoe",
        clip_qkv=float(g("clip_qkv") or 0.0) if fam == "olmoe" else 0.0, rope_long=rope_long, rope_switch=switch,
        rope_att=att, moe=moe, moe_layers=moe_layers, mla=mla,
        extra_layers=int(g("num_nextn_predict_layers") or 0) if fam == "deepseek_v3" else 0, raw=dict(raw))


def _replace(cfg: DecoderConfig, **kw) -> DecoderConfig:
    import dataclasses

    return dataclasses.replace(cfg, **kw)
