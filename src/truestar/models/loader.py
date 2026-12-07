"""``from_pretrained``: a local Hugging Face folder (config.json plus safetensors, one file or
sharded) built into the native decoder of ``truestar.models.decoder``, without transformers and
without the PyTorch exporter. ``from_hf``: the same from a transformers model object already in
memory (its config and state dict; the weights are copied).

Every checkpoint tensor is matched to a leaf of the native parameter tree before anything is
returned, and every problem is listed at once: a tensor the model needs that the folder lacks
(TS1392), a tensor the folder has that the model does not use (TS1393), a shape that differs
(TS1394). The sharded index is checked by the reader (TS1395). Converting the stored dtype to the
requested one is reported (TS1396, info). A path that is not a local folder is refused (TS1397):
this loader never downloads. A multimodal Gemma 3 folder's vision tower is named and not loaded
(TS1520, info).

A quantized folder (``quantization_config`` in config.json: GPTQ, AWQ or FP8, read by
``truestar.quant.ckpt``) loads as real quantized layers: every attention and dense MLP projection
becomes a ``QuantizedLinear`` whose leaves are the checkpoint's own codes and scales, repacked for
the kernels, never dequantized. The layers must all be quantized in one format; a quantized head,
embedding, expert or latent attention projection, a fused projection or mixed formats are refused
with TS464 and every problem listed (``quant.ckpt.dequantize_state_dict`` gives float weights
for those). The checkpoint's TS465 and TS466 findings are in ``lm.info.findings()``.

Experts are read per expert (``mlp.experts.3.gate_proj.weight``, Mixtral's
``block_sparse_moe.experts.3.w1.weight``) or stacked (transformers 5's in memory
``mlp.experts.gate_up_proj`` [E, 2I, H] and ``mlp.experts.down_proj`` [E, H, I]); each native leaf is
a view of its slice.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..interop import safetensors_np as stnp
from .config import DecoderConfig, ModelLoadError, decoder_config, read_config
from .decoder import DecoderLM

CODE_MISSING, CODE_UNEXPECTED, CODE_SHAPE, CODE_CAST, CODE_NOT_LOCAL = "TS1392", "TS1393", "TS1394", "TS1396", "TS1397"
CODE_VISION = "TS1520"

_DT = {"f64": torch.float64, "f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16,
       "float64": torch.float64, "float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
_SHORT = {torch.float64: "f64", torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}
_ST = {torch.float64: "F64", torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16"}
# names old checkpoints carry that hold no trained value (recomputed from the config)
_IGNORED_SUFFIXES = ("rotary_emb.inv_freq",)

# a slice of a stored tensor: (expert index or None, (row start, row end) or None)
Cut = Tuple[Optional[int], Optional[Tuple[int, int]]]


@dataclass
class LoadInfo:
    """What the load did: the source, counts, conversions (TS1396) and ignored names.

    Args:
        source: where the weights came from, a str.
        family: the model_type, a str.
        dtype: dtype name of the loaded model, a str.
        tensors: number of tensors read, an int, default 0.
        bytes: bytes read, an int, default 0.
        shards: number of weight files, an int, default 1.
        zero_copy: leaves that are views of the memory map, an int, default 0.
        cast: conversions made, a dict such as {"BF16->f32": count} (TS1396), default empty.
        ignored: stored names that were not loaded, a list of str, default empty.
        vision: a multimodal folder's vision tensors (TS1520), a list of str, default empty.
        seconds: load time in seconds, a float, default 0.0.
        quant: a quantized folder's format, a str, default "".
        quant_issues: findings of the quantized import (TS465, TS466), a list, default empty.
        load_check: the float64 check after the load (``truestar.interop.safeload.LoadCheck.as_dict()``:
            file sha256, tensors and values compared, non finite tensors, seconds), a dict, default empty
            (the check was off).
    """

    source: str
    family: str
    dtype: str
    tensors: int = 0
    bytes: int = 0
    shards: int = 1
    zero_copy: int = 0                                   # leaves that are views of the memory map
    cast: Dict[str, int] = field(default_factory=dict)   # "BF16->f32": count  (TS1396)
    ignored: List[str] = field(default_factory=list)
    vision: List[str] = field(default_factory=list)      # a multimodal folder's vision tensors (TS1520)
    seconds: float = 0.0
    quant: str = ""                                      # a quantized folder's format (QuantizedLinear)
    quant_issues: List[Any] = field(default_factory=list)   # its import findings (TS465, TS466)
    load_check: Dict[str, Any] = field(default_factory=dict)  # the float64 check after the load (safeload.LoadCheck)

    def findings(self) -> List[Dict[str, Any]]:
        """The load's notices as report entries.

        Returns:
            list of {"code", "severity", "message"} dicts: TS1396 when weights were converted from the stored
            dtype, TS1520 when vision tensors were left out, and the codes of the quantized import findings.
        """
        out = []
        if self.cast:
            out.append({"code": CODE_CAST, "severity": "info",
                        "message": "weights converted from the stored dtype: " +
                        ", ".join(f"{k} x{v}" for k, v in sorted(self.cast.items()))})
        if self.vision:
            out.append({"code": CODE_VISION, "severity": "info",
                        "message": f"{len(self.vision)} vision tower and projector tensors were not loaded: the "
                                   "native model is the text model (image tokens are refused, TS1521)"})
        for i in self.quant_issues:
            from ..codes import severity
            out.append({"code": i.code, "severity": severity(i.code), "message": i.message})
        return out


def _moe_fields(cfg: DecoderConfig) -> tuple:
    m = cfg.moe
    if m is None:
        return ()
    return (m.experts, m.k, m.inter, m.router, m.norm_topk, m.norm_eps, m.route_scale, m.groups, m.topk_groups,
            m.score_bias, m.shared_inter, m.shared_gate, m.shared_name)


def build_model(cfg: DecoderConfig, dtype: str) -> DecoderLM:
    """The native layer for a config, in ``dtype`` ("f64", "f32", "bf16", "f16").

    Args:
        cfg: the DecoderConfig of the model.
        dtype: "f64", "f32", "bf16" or "f16"; float64 models do their norm and softmax math in float64, the others in float32.
    Returns:
        a DecoderLM layer with no weights yet (call its init for random ones).
    """
    tdt = _DT[dtype]
    up = "f64" if tdt == torch.float64 else "f32"
    scale = 0.0
    if cfg.embed_scale == "model":
        scale = float(torch.tensor(cfg.dim ** 0.5, dtype=tdt))
    elif cfg.embed_scale == "f32":
        scale = float(torch.tensor(cfg.dim ** 0.5, dtype=torch.float32).to(tdt))
    mla = ()
    if cfg.mla is not None:
        a = cfg.mla
        mla = (a.q_lora, a.kv_lora, a.nope, a.rope, a.v_dim, a.interleave, a.bias)
    return DecoderLM(vocab=cfg.vocab, dim=cfg.dim, depth=cfg.depth, heads=cfg.heads, kv_heads=cfg.kv_heads,
                     head_dim=cfg.head_dim, hidden=cfg.hidden, rot=cfg.rot_dim, scale=cfg.scale, windows=cfg.windows,
                     local_rope=cfg.local_rope, act=cfg.act, eps=cfg.eps, norm_kind=cfg.norm_kind,
                     qkv_bias=cfg.qkv_bias, o_bias=cfg.o_bias, mlp_bias=cfg.mlp_bias, qk_norm=cfg.qk_norm,
                     sandwich=cfg.sandwich, attn_softcap=cfg.attn_softcap, final_softcap=cfg.final_softcap,
                     embed_scale=scale, tie=cfg.tie, qk_norm_full=cfg.qk_norm_full, clip_qkv=cfg.clip_qkv,
                     rope_att=cfg.rope_att, rope_switch=cfg.rope_switch, moe=_moe_fields(cfg),
                     moe_layers=cfg.moe_layers if cfg.moe is not None else (), mla=mla,
                     v_dim=cfg.mla.v_dim if cfg.mla is not None else 0, rope_base=cfg.rope.base, upcast=up,
                     dtype=dtype, quant=cfg.quant)


def name_map(cfg: DecoderConfig) -> Dict[str, List[Tuple[str, Cut]]]:
    """Checkpoint name -> [(tree path, cut)]. A fused or stacked tensor maps to several leaves, each
    taking an expert and/or a range of rows. Several checkpoint spellings of the same leaf may be
    listed (per expert or stacked experts); a checkpoint holds one of them.

    Args:
        cfg: the DecoderConfig whose checkpoint names are wanted.
    Returns:
        a dict from checkpoint tensor name to a list of (tree path, cut) pairs; the cut is (expert, (start, stop) rows), each None when the whole tensor is taken.
    """
    out: Dict[str, List[Tuple[str, Cut]]] = {}
    P = cfg.prefix

    def one(src, dst):
        out[src] = [(dst, (None, None))]

    one(P + "embed_tokens.weight", "embed_tokens.w")
    one(P + "norm.weight", "norm.w")
    if not cfg.tie:
        one(cfg.head_name, "lm_head.w")
    q, kv = cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim
    for i in range(cfg.depth):
        s, d = f"{P}layers.{i}.", f"l{i}."
        one(s + "input_layernorm.weight", d + "input_layernorm.w")
        one(s + "post_attention_layernorm.weight", d + "post_attention_layernorm.w")
        if cfg.sandwich:
            one(s + "pre_feedforward_layernorm.weight", d + "pre_feedforward_layernorm.w")
            one(s + "post_feedforward_layernorm.weight", d + "post_feedforward_layernorm.w")
        a, da = s + "self_attn.", d + "self_attn."
        if cfg.mla is not None:
            m = cfg.mla
            names = (["q_a_proj", "q_a_layernorm", "q_b_proj"] if m.q_lora else ["q_proj"]) + \
                ["kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "o_proj"]
            for n in names:
                one(a + f"{n}.weight", da + f"{n}.w")
            if m.bias:
                for n in (["q_a_proj"] if m.q_lora else []) + ["kv_a_proj_with_mqa", "o_proj"]:
                    one(a + f"{n}.bias", da + f"{n}.b")
        else:
            if cfg.fused_qkv:
                out[a + "qkv_proj.weight"] = [(da + "q_proj.w", (None, (0, q))), (da + "k_proj.w", (None, (q, q + kv))),
                                              (da + "v_proj.w", (None, (q + kv, q + 2 * kv)))]
            else:
                for n in "qkv":
                    one(a + f"{n}_proj.weight", da + f"{n}_proj.w")
                    if cfg.qkv_bias:
                        one(a + f"{n}_proj.bias", da + f"{n}_proj.b")
            one(a + "o_proj.weight", da + "o_proj.w")
            if cfg.o_bias:
                one(a + "o_proj.bias", da + "o_proj.b")
            if cfg.qk_norm:
                one(a + "q_norm.weight", da + "q_norm.w")
                one(a + "k_norm.weight", da + "k_norm.w")
        mo, dm = s + "mlp.", d + "mlp."
        if cfg.moe is not None and cfg.moe_layers[i]:
            e_n, inter = cfg.moe.experts, cfg.moe.inter
            for blk in ((mo, s + "block_sparse_moe.") if cfg.moe.layout == "mixtral" else (mo,)):
                one(blk + "gate.weight", dm + "gate.w")
                for e in range(e_n):
                    de = f"{dm}experts.{e}."
                    if cfg.moe.layout == "mixtral" and blk != mo:
                        trio = (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj"))
                    else:
                        trio = (("gate_proj", "gate_proj"), ("up_proj", "up_proj"), ("down_proj", "down_proj"))
                    for src, dst in trio:
                        one(f"{blk}experts.{e}.{src}.weight", de + dst + ".w")
                out[blk + "experts.gate_up_proj"] = [
                    (f"{dm}experts.{e}.{n}.w", (e, r)) for e in range(e_n)
                    for n, r in (("gate_proj", (0, inter)), ("up_proj", (inter, 2 * inter)))]
                out[blk + "experts.down_proj"] = [(f"{dm}experts.{e}.down_proj.w", (e, None)) for e in range(e_n)]
            if cfg.moe.score_bias:
                one(mo + "gate.e_score_correction_bias", dm + "e_score_correction_bias")
            if cfg.moe.shared_inter:
                sh = mo + cfg.moe.shared_name + "."
                for n in ("gate_proj", "up_proj", "down_proj"):
                    one(sh + f"{n}.weight", dm + f"shared.{n}.w")
            if cfg.moe.shared_gate:
                one(mo + "shared_expert_gate.weight", dm + "shared_expert_gate.w")
            continue
        if cfg.fused_gate_up:
            out[mo + "gate_up_proj.weight"] = [(dm + "gate_proj.w", (None, (0, cfg.hidden))),
                                               (dm + "up_proj.w", (None, (cfg.hidden, 2 * cfg.hidden)))]
        else:
            one(mo + "gate_proj.weight", dm + "gate_proj.w")
            one(mo + "up_proj.weight", dm + "up_proj.w")
        one(mo + "down_proj.weight", dm + "down_proj.w")
        if cfg.mlp_bias:
            if cfg.fused_gate_up:
                out[mo + "gate_up_proj.bias"] = [(dm + "gate_proj.b", (None, (0, cfg.hidden))),
                                                 (dm + "up_proj.b", (None, (cfg.hidden, 2 * cfg.hidden)))]
            else:
                one(mo + "gate_proj.bias", dm + "gate_proj.b")
                one(mo + "up_proj.bias", dm + "up_proj.b")
            one(mo + "down_proj.bias", dm + "down_proj.b")
    if cfg.quant:
        _quant_names(cfg, out)
    return out


# one quantized checkpoint linear: the names it may have (a layout's spellings), the native linears
# it fills ((path, rows of the stored weight or None)), and its stored [N, K]
QuantTarget = Tuple[Tuple[str, ...], List[Tuple[str, Optional[Tuple[int, int]]]], int, int]
QUANT_PREFIX = "__quant__."      # the checkpoint view's names of the native packed leaves


def quant_targets(cfg: DecoderConfig) -> List[QuantTarget]:
    """Every linear a quantized folder must hold quantized: the attention projections (a fused
    qkv_proj split by rows), the dense MLP projections (a fused gate_up_proj split by rows), and in
    routed layers every expert's projections and the shared expert's. The router gate stays float.
    Latent attention (MLA) quantizes its projections: q_a_proj and q_b_proj (or q_proj),
    kv_a_proj_with_mqa, kv_b_proj and o_proj; its two norms stay float."""
    P = cfg.prefix
    q, kv = cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim
    out: List[QuantTarget] = []

    def one(srcs, dst, n, k):
        out.append((tuple(srcs), [(dst, None)], n, k))

    for i in range(cfg.depth):
        s, d = f"{P}layers.{i}.", f"l{i}."
        a, da = s + "self_attn.", d + "self_attn."
        if cfg.mla is not None:
            m = cfg.mla
            qk = cfg.heads * (m.nope + m.rope)
            if m.q_lora:
                one([a + "q_a_proj"], da + "q_a_proj", m.q_lora, cfg.dim)
                one([a + "q_b_proj"], da + "q_b_proj", qk, m.q_lora)
            else:
                one([a + "q_proj"], da + "q_proj", qk, cfg.dim)
            one([a + "kv_a_proj_with_mqa"], da + "kv_a_proj_with_mqa", m.kv_lora + m.rope, cfg.dim)
            one([a + "kv_b_proj"], da + "kv_b_proj", cfg.heads * (m.nope + m.v_dim), m.kv_lora)
            one([a + "o_proj"], da + "o_proj", cfg.dim, cfg.heads * m.v_dim)
        elif cfg.fused_qkv:
            out.append(((a + "qkv_proj",), [(da + "q_proj", (0, q)), (da + "k_proj", (q, q + kv)),
                                            (da + "v_proj", (q + kv, q + 2 * kv))], q + 2 * kv, cfg.dim))
        else:
            for n, nn_ in (("q_proj", q), ("k_proj", kv), ("v_proj", kv)):
                one([a + n], da + n, nn_, cfg.dim)
        if cfg.mla is None:
            one([a + "o_proj"], da + "o_proj", cfg.dim, q)
        mo, dm = s + "mlp.", d + "mlp."
        if cfg.moe is not None and cfg.moe_layers[i]:
            m = cfg.moe
            for e in range(m.experts):
                for hf, alt, dst, nn_, kk in (("gate_proj", "w1", "gate_proj", m.inter, cfg.dim),
                                              ("up_proj", "w3", "up_proj", m.inter, cfg.dim),
                                              ("down_proj", "w2", "down_proj", cfg.dim, m.inter)):
                    srcs = [f"{mo}experts.{e}.{hf}"]
                    if m.layout == "mixtral":
                        srcs.append(f"{s}block_sparse_moe.experts.{e}.{alt}")
                    one(srcs, f"{dm}experts.{e}.{dst}", nn_, kk)
            if m.shared_inter:
                sh = mo + m.shared_name + "."
                for n, nn_, kk in (("gate_proj", m.shared_inter, cfg.dim), ("up_proj", m.shared_inter, cfg.dim),
                                   ("down_proj", cfg.dim, m.shared_inter)):
                    one([sh + n], f"{dm}shared.{n}", nn_, kk)
            continue
        if cfg.fused_gate_up:
            out.append(((mo + "gate_up_proj",), [(dm + "gate_proj", (0, cfg.hidden)),
                                                 (dm + "up_proj", (cfg.hidden, 2 * cfg.hidden))],
                        2 * cfg.hidden, cfg.dim))
        else:
            one([mo + "gate_proj"], dm + "gate_proj", cfg.hidden, cfg.dim)
            one([mo + "up_proj"], dm + "up_proj", cfg.hidden, cfg.dim)
        one([mo + "down_proj"], dm + "down_proj", cfg.dim, cfg.hidden)
    return out


def _quant_names(cfg: DecoderConfig, out: Dict[str, List[Tuple[str, Cut]]]) -> None:
    """Replace each quantized linear's ``.weight`` entry by the native packed leaves, which the
    checkpoint view holds under QUANT_PREFIX + native path (a fused projection fills several)."""
    from ..quant import native as QN
    spec, perm = QN.split_spec(cfg.quant)
    for srcs, dsts, n, k in quant_targets(cfg):
        for src in srcs:
            out.pop(src + ".weight", None)
        for dst, rows in dsts:
            nd = n if rows is None else rows[1] - rows[0]
            for leaf in QN.param_layout(spec, nd, k, perm):
                out[f"{QUANT_PREFIX}{dst}.{leaf}"] = [(f"{dst}.{leaf}", (None, None))]


def _leaves(tree, prefix=""):
    for k, v in tree.items():
        if isinstance(v, dict):
            yield from _leaves(v, f"{prefix}{k}.")
        else:
            yield prefix + k, v


def _set(tree, path, value):
    *head, last = path.split(".")
    for h in head:
        tree = tree.setdefault(h, {})
    tree[last] = value


def _cut_shape(shape, cut: Cut):
    e, r = cut
    s = list(shape)
    if e is not None:
        if not s or e >= s[0]:
            return None
        s = s[1:]
    if r is not None:
        if not s or r[1] > s[0]:
            return None
        s[0] = r[1] - r[0]
    return tuple(s)


def _apply_cut(t, cut: Cut):
    e, r = cut
    if e is not None:
        t = t[e]
    if r is not None:
        t = t[r[0]:r[1]]
    return t


def _resolve_prefix(cfg: DecoderConfig, names) -> DecoderConfig:
    """A multimodal Gemma 3 folder written by a newer transformers keeps the text model under
    ``model.language_model.`` (and its head as ``lm_head.weight``)."""
    if cfg.family == "gemma3" and not any(n.startswith(cfg.prefix) for n in names) \
            and any(n.startswith("model.language_model.") for n in names):
        import dataclasses
        return dataclasses.replace(cfg, prefix="model.language_model.", head_name="lm_head.weight")
    return cfg


def load_params(cfg: DecoderConfig, model: DecoderLM, ck, info: LoadInfo, check: bool = True) -> Dict[str, Any]:
    """Read a checkpoint's tensors into the native model's parameter tree.

    Args:
        cfg: the decoder config.
        model: the native model.
        ck: the checkpoint.
        info: the load info, filled in.
        check: check every tensor as it is read.

    Returns:
        The parameters.

    Raises:
        ModelLoadError: when tensors are missing, unexpected, loaded twice or of the wrong shape;
            nothing is loaded then.
    """
    from ..interop import safeload
    lc = safeload.LoadCheck() if check else None
    changed: List[str] = []
    want = dict(_leaves(model.spec))
    nm = name_map(cfg)
    missing, unexpected, shapes, twice = [], [], [], []
    params: Dict[str, Any] = {}
    seen: Dict[str, str] = {}
    extra = tuple(f"{cfg.prefix}layers.{cfg.depth + j}." for j in range(cfg.extra_layers))
    for name in ck.names():
        if name.endswith(_IGNORED_SUFFIXES) or (cfg.tie and name == cfg.head_name) or \
                (extra and name.startswith(extra)):
            info.ignored.append(name)
            continue
        if cfg.skip_prefixes and name.startswith(cfg.skip_prefixes):
            info.vision.append(name)
            continue
        dests = nm.get(name)
        raw = ck[name]
        if dests is None:
            unexpected.append(f"{CODE_UNEXPECTED} {name}: {raw.dtype}{list(raw.shape)} is not used by the native "
                              f"{cfg.family} model")
            continue
        cuts = [_cut_shape(raw.shape, c) for _, c in dests]
        full = [tuple(want[d].shape) for d, _ in dests]
        covered = sum(int(torch.Size(f).numel()) for f in full)
        total = int(torch.Size(tuple(raw.shape)).numel())
        if any(c != f for c, f in zip(cuts, full)) or covered != total:
            if len(dests) == 1:
                shapes.append(f"{CODE_SHAPE} {name}: {list(raw.shape)} stored, {list(full[0])} expected for "
                              f"{dests[0][0]}")
            else:
                shapes.append(f"{CODE_SHAPE} {name}: {list(raw.shape)} stored, the native model splits it into "
                              f"{len(dests)} leaves of {' + '.join(str(list(f)) for f in full[:4])}"
                              f"{' + ...' if len(full) > 4 else ''}")
            for d, _ in dests:
                seen.setdefault(d, name)
            continue
        t = raw.torch()
        if lc is not None:
            safeload.check_checkpoint_tensor(raw, t, lc, changed)
        info.tensors += 1
        info.bytes += raw.nbytes
        for d, c in dests:
            if d in seen:
                twice.append(f"{CODE_UNEXPECTED} {name}: holds {d}, which {seen[d]} already holds")
                continue
            seen[d] = name
            leaf_dt = want[d].dtype
            v = _apply_cut(t, c)
            if v.dtype != leaf_dt:
                key = f"{raw.dtype}->{_SHORT.get(leaf_dt, str(leaf_dt))}"
                info.cast[key] = info.cast.get(key, 0) + 1
                v = v.to(leaf_dt)
            else:
                info.zero_copy += 1
            _set(params, d, v)
    rope_leaves = {"rope.inv": cfg.rope}
    if model.has_long:
        rope_leaves["rope_long.inv"] = cfg.rope_long
    if model.has_local:
        rope_leaves["rope_local.inv"] = cfg.rope_local
    for d, spec in rope_leaves.items():
        _set(params, d, spec.inv_freq())
        seen[d] = "config"
    for d in sorted(set(want) - set(seen)):
        src = [s for s, ds in nm.items() if any(x == d for x, _ in ds)]
        missing.append(f"{CODE_MISSING} {src[0] if src else d}: needed for {d} {list(want[d].shape)}, not in the folder")
    if lc is not None:
        safeload.close_check(lc)
        info.load_check = lc.as_dict()
        if changed:
            raise ModelLoadError(safeload.CODE_CHANGED, f"{ck.source}: the loaded tensors are not the values stored "
                                 f"in the files ({len(changed)} tensor(s), nothing was loaded):", changed,
                                 "the reader or the file is broken: report it with the file's sha256")
        if lc.nonfinite:
            raise ModelLoadError(safeload.CODE_NONFINITE, f"{ck.source} holds NaN or infinity in "
                                 f"{len(lc.nonfinite)} weight tensor(s) (nothing was loaded):", lc.nonfinite,
                                 "use a checkpoint with finite weights, or from_pretrained(..., check=False) "
                                 "to load it anyway")
    problems = missing + unexpected + twice + shapes
    if problems:
        code = CODE_MISSING if missing else CODE_UNEXPECTED if (unexpected or twice) else CODE_SHAPE
        raise ModelLoadError(code, f"{ck.source} does not fit the native {cfg.family} model "
                             f"({len(problems)} problem(s), nothing was loaded):", problems,
                             "check that config.json belongs to these weights")
    return params


def _default_dtype(ck) -> str:
    counts: Dict[str, int] = {}
    for k in ck.names():
        d = ck[k].dtype
        if d in ("F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"):
            counts[d] = counts.get(d, 0) + ck[k].nbytes
    top = max(counts, key=counts.get) if counts else "F32"
    return {"F64": "f64"}.get(top, "f32")


class _QuantView:
    """A checkpoint seen with its quantized linears replaced by their native packed leaves."""

    def __init__(self, ck, held: Dict[str, torch.Tensor], drop, ignored=()):
        self.ck = ck
        self.held = {k: _Held(v) for k, v in held.items()}
        self.drop = set(drop) | set(ignored)
        self.ignored = list(ignored)
        self.source = ck.source
        self.files = ck.files

    def names(self):
        return [n for n in self.ck.names() if n not in self.drop] + list(self.held)

    def __getitem__(self, k):
        return self.held[k] if k in self.held else self.ck[k]


def _quantized(cfg: DecoderConfig, ck, qc: Dict[str, Any], info_issues: List[Any]):
    """(cfg with ``quant`` set, the checkpoint view) for a quantized folder; TS464 (ModelLoadError)
    for a layout the native quantized model does not run, every problem listed."""
    import dataclasses
    from ..quant import ckpt as QC
    from ..quant import native as QN
    problems = []
    names = ck.names()
    keys = [n for n in names if n.rsplit(".", 1)[-1] in ("qweight", "qzeros", "scales", "g_idx",
                                                          "weight_scale", "weight_scale_inv", "input_scale",
                                                          "weight_packed", "weight_shape", "weight_zero_point",
                                                          "weight_g_idx", "SCB", "weight_format")]
    from ..quant.ckpt import HQQ_FIELDS
    hqq = {n[: -len(".W_q")] for n in names if n.endswith(".W_q")}
    nameset = set(names)
    keys += [f"{p}.{f}" for p in hqq for f in HQQ_FIELDS if f"{p}.{f}" in nameset]
    if str(qc.get("quant_method", "")).lower() == "marlin" or str(qc.get("checkpoint_format", "")).lower() == "marlin":
        keys += [n for n in names if n.rsplit(".", 1)[-1] in ("B", "s", "workspace")]
    keys += [n[: -len(".SCB")] + ".weight" for n in names if n.endswith(".SCB")]
    exl2 = {n[: -len(".q_groups")] for n in names if n.endswith(".q_groups")}
    keys += [f"{p}.{f}" for p in exl2 for f in QC.EXL2_FIELDS if f"{p}.{f}" in nameset]
    bnb = {n.split(".weight.quant_state.")[0] for n in names if ".weight.quant_state." in n}
    keys += [n for n in names if any(n == f"{p}.weight" or n.startswith(f"{p}.weight.") for p in bnb)]
    fp8 = [n for n in names if n.endswith(".weight") and ck[n].dtype in ("F8_E4M3", "F8_E5M2")]
    sd = {n: ck[n].torch() for n in dict.fromkeys(keys + fp8)}
    bias = {n[: -len(".bias")] for n in names if n.endswith(".bias")}
    try:
        imp = QC.import_linears(sd, qc)
    except QC.QuantImportError as ex:
        raise ModelLoadError(QC.CODE_UNSUPPORTED, f"{ck.source}: the quantized checkpoint cannot be read exactly",
                             [str(ex).splitlines()[0]]) from None
    imp.weights = QC.unify(imp.weights)
    got = set(imp.weights)
    chosen = []                       # (stored name, native linears, N, K)
    for srcs, dsts, n, k in quant_targets(cfg):
        hit = [s for s in srcs if s in got]
        if not hit:
            problems.append(f"{srcs[0]}: not quantized, but every block linear must be")
            continue
        chosen.append((hit[0], dsts, n, k))
        w = imp.weights[hit[0]]
        if tuple(w.shape) != (n, k):
            problems.append(f"{hit[0]}: [N, K] = {list(w.shape)}, the config gives {[n, k]}")
    used = {c[0] for c in chosen}
    for p in sorted(got - used):
        problems.append(f"{p}: quantized, but the native quantized model keeps this layer in float")
    specs = sorted({w.fmt.spec for w in imp.weights.values()})
    if len(specs) > 1:
        problems.append(f"mixed formats {specs}: one format per model")
    if problems:
        raise ModelLoadError(QC.CODE_UNSUPPORTED, f"{ck.source}: this quantized folder does not load as native "
                             f"quantized layers ({len(problems)} problem(s)):", problems,
                             "load float weights with truestar.quant.ckpt.dequantize_state_dict, or quantize "
                             "the float model with truestar.quant.model.quantize_model")
    perm = any(w.perm is not None for w in imp.weights.values())
    quant = specs[0] + ("+perm" if perm else "")
    held = {}
    try:
        for p, dsts, n, k in chosen:
            w = imp.weights[p]
            if perm and w.perm is None:
                w.perm = torch.arange(w.shape[1])
            for dst, rows in dsts:
                part = w if rows is None else w.rows(*rows)
                QN.param_layout(specs[0], part.shape[0], k, perm)
                for leaf, t in QN.leaves_of(part).items():
                    held[f"{QUANT_PREFIX}{dst}.{leaf}"] = t.contiguous()
    except Exception as ex:   # noqa: BLE001  (a shape or split the kernels do not take)
        raise ModelLoadError(QC.CODE_UNSUPPORTED, f"{ck.source}: {ex}") from None
    info_issues.extend(imp.issues)
    drop = [n for n in imp.consumed if not (n.endswith(".bias") and n[: -len(".bias")] in bias)]
    qcfg = dataclasses.replace(cfg, quant=quant)
    return qcfg, _QuantView(ck, held, drop, _zero_biases(qcfg, ck, got, nameset))


def _zero_biases(cfg: DecoderConfig, ck, quantized, nameset) -> List[str]:
    """The bias tensors of quantized linears that the native model has no bias for and that hold only
    zeros (AutoGPTQ style exporters write one for every linear, TheBloke's GPTQ folders among them):
    adding zero changes no value, so they are left out and listed in ``LoadInfo.ignored``. A bias with
    any nonzero (or NaN) entry is kept, and refused as unused (TS1393), never dropped."""
    nm = name_map(cfg)
    out = []
    for p in sorted(quantized):
        b = f"{p}.bias"
        if b in nameset and b not in nm and not bool(ck[b].torch().detach().ne(0).any()):
            out.append(b)
    return out


def _quant_dtype(raw_dtype) -> str:
    return {"bfloat16": "bf16", "float16": "f16", "float32": "f32"}.get(str(raw_dtype or ""), "f16")


def _build(cfg: DecoderConfig, ck, dtype: Optional[str], executor, t0: float,
           quant_config: Optional[Dict[str, Any]] = None, check: bool = True):
    cfg = _resolve_prefix(cfg, ck.names())
    quant_issues: List[Any] = []
    if quant_config:
        cfg, ck = _quantized(cfg, ck, quant_config, quant_issues)
        if dtype is None:
            dtype = _quant_dtype(cfg.raw.get("torch_dtype"))
    if dtype is None:
        dtype = _default_dtype(ck)
    if dtype not in _DT:
        raise ValueError(f"[TS1801] dtype must be one of f64, f32, bf16, f16, got {dtype!r}")
    dtype = _SHORT[_DT[dtype]]
    model = build_model(cfg, dtype)
    info = LoadInfo(ck.source, cfg.family, dtype, shards=len(ck.files), quant=cfg.quant,
                    quant_issues=quant_issues)
    info.ignored.extend(getattr(ck, "ignored", ()))
    params = load_params(cfg, model, ck, info, check=check)
    info.seconds = time.perf_counter() - t0
    from .runner import PretrainedLM
    return PretrainedLM(model, params, cfg, info, executor)


def from_pretrained(path: str, *, dtype: Optional[str] = None, executor=None, check: bool = True) -> "PretrainedLM":
    """Build the native model of a local Hugging Face folder.

    ``dtype``: "f64", "f32", "bf16", "f16"; None takes the checkpoint's float dtype (F64 files give
    a float64 model, F32 float32; BF16, F16 and FP8 files give float32 unless asked). ``executor``:
    where the compiled programs run (default: the float64 reference interpreter; a
    ``truestar.compiler.CompiledExecutor`` for Truestar kernels). Hub ids are not fetched (TS1397).

    The folder is what ``save_pretrained`` writes: ``config.json`` and the weights as one
    ``model.safetensors``, a sharded ``model.safetensors.index.json``, or a single other
    ``.safetensors`` file. Every tensor is checked against the native model before anything is kept:
    a missing, unexpected or misshapen tensor refuses the whole load (docs/MODELS.md).

    Args:
        path: a local folder (str or path like).
        dtype: keyword, "f64", "f32", "bf16" or "f16"; default None, from the checkpoint as above.
        executor: keyword, the ``Executor`` for the compiled programs; default None, the float64
            reference interpreter.
        check: keyword, the float64 check after the load (``truestar.interop.safeload``): every tensor
            read is compared with an independent read of the file's bytes in float64, NaN and
            infinity are refused, and each file's sha256 is kept in ``lm.info.load_check``; default True.
    Returns:
        A ``PretrainedLM``: ``lm(ids)`` gives logits [B, T, vocab] for int64 ids [B, T];
        ``lm.init_cache(B, S)``, ``lm.step(ids, pos, cache)`` and ``lm.generate(ids, n)`` decode
        through a KV cache. ``lm.model`` is the ``truestar.nn`` layer, ``lm.params`` its tree,
        ``lm.config`` the ``DecoderConfig`` and ``lm.info`` a ``LoadInfo`` (source, family, dtype,
        tensor and byte counts, conversions).
    Raises:
        TS1397 (ModelLoadError): when ``path`` is not a local folder (a Hub id is never downloaded).
        TS1390 (ModelLoadError): when there is no config.json or its model_type has no native implementation.
        TS1391 (ModelLoadError): when config.json asks for a setting the native decoder does not implement.
        TS1398 (ModelLoadError): when a mixture of experts setting is not implemented.
        TS1392 (ModelLoadError): when a tensor the model needs is not in the folder.
        TS1393 (ModelLoadError): when the folder holds a tensor the model does not use.
        TS1394 (ModelLoadError): when a tensor's shape differs from the model's.
        TS1395 (SafetensorsError): when the folder's safetensors files or sharded index are inconsistent.
        TS1980 (ModelLoadError): when the folder holds only pickle weights (``pytorch_model.bin``); they are
            never unpickled here (``truestar convert-weights --allow-pickle`` converts a file you trust).
        TS1982 (ModelLoadError): when a weight holds NaN or infinity (``check=False`` loads it anyway).
        TS1983 (ModelLoadError): when a loaded tensor differs from the file read again in float64.
        TS1106 (ArithProfileError): when the checkpoint declares a reference arithmetic profile
            (docs/ARITH_PROFILE.md); the native model cannot emulate it.
        ValueError: when ``dtype`` is not one of the four names.
    Example:
        import json
        import os
        import tempfile

        import torch
        from truestar import models
        from truestar.interop.safetensors import save_file

        V, D, I, H, KV = 64, 16, 32, 2, 1          # vocab, width, MLP width, heads, key/value heads
        HD = D // H
        folder = tempfile.mkdtemp()
        config = {"model_type": "llama", "vocab_size": V, "hidden_size": D, "intermediate_size": I,
                  "num_hidden_layers": 1, "num_attention_heads": H, "num_key_value_heads": KV,
                  "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "hidden_act": "silu",
                  "tie_word_embeddings": False, "max_position_embeddings": 64}
        with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f)
        g = torch.Generator().manual_seed(0)

        def rnd(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=g) * 0.2

        a, m = "model.layers.0.self_attn.", "model.layers.0.mlp."
        weights = {"model.embed_tokens.weight": rnd(V, D), "model.norm.weight": 1 + rnd(D),
                   "lm_head.weight": rnd(V, D),
                   "model.layers.0.input_layernorm.weight": 1 + rnd(D),
                   "model.layers.0.post_attention_layernorm.weight": 1 + rnd(D),
                   a + "q_proj.weight": rnd(H * HD, D), a + "k_proj.weight": rnd(KV * HD, D),
                   a + "v_proj.weight": rnd(KV * HD, D), a + "o_proj.weight": rnd(D, H * HD),
                   m + "gate_proj.weight": rnd(I, D), m + "up_proj.weight": rnd(I, D),
                   m + "down_proj.weight": rnd(D, I)}
        save_file(weights, os.path.join(folder, "model.safetensors"))

        lm = models.from_pretrained(folder)        # float64 weights give a float64 model
        assert lm.info.family == "llama" and lm.model.dtype == "f64" and lm.info.tensors == len(weights)
        ids = torch.randint(0, V, (2, 5), generator=g)
        logits = lm(ids)
        assert logits.shape == (2, 5, V)
        eager = lm.model(lm.params, ids, torch.arange(5))
        assert torch.allclose(logits, eager, rtol=1e-10, atol=1e-12)
    """
    t0 = time.perf_counter()
    path = os.fspath(path)
    if not os.path.isdir(path):
        raise ModelLoadError(CODE_NOT_LOCAL, f"{path!r} is not a local folder",
                             ["from_pretrained reads a folder written by save_pretrained (config.json and safetensors); "
                              "it never downloads from the Hub"],
                             "download the model yourself (for example huggingface_hub.snapshot_download) and pass "
                             "the folder")
    _refuse_pickle_only(path)
    raw = read_config(path)
    cfg = decoder_config(raw)
    ck = stnp.open_checkpoint(path)
    _refuse_declared_arithmetic(ck, path)
    return _build(cfg, ck, dtype, executor, t0, raw.get("quantization_config"), check)


def _refuse_declared_arithmetic(ck, path: str) -> None:
    """TS1106 when a shard or the index declares a reference arithmetic profile (docs/ARITH_PROFILE.md): the
    native model compiles to Truestar kernels, which cannot emulate it, so it is refused, never dropped."""
    from ..arithprofile import META_KEY, refuse_if_declared

    for meta in [f.metadata for f in ck.files] + [ck.index_metadata]:
        if META_KEY in meta:
            refuse_if_declared(meta, f"truestar.models.from_pretrained({path!r})")


def _refuse_pickle_only(path: str) -> None:
    """TS1980 for a folder whose weights are only pickle files (``pytorch_model.bin`` and the like)."""
    from ..interop.safeload import CODE_PICKLE, PICKLE_SUFFIXES
    names = os.listdir(path)
    if any(n.endswith(".safetensors") or n == stnp.INDEX_NAME for n in names):
        return
    pick = sorted(n for n in names if n.endswith(PICKLE_SUFFIXES) and not n.startswith("training_args"))
    if pick:
        raise ModelLoadError(CODE_PICKLE, f"{path} holds its weights only as pickle files, which Truestar never "
                             f"unpickles (reading a pickle can run code):", pick,
                             "convert each file once where you trust it: truestar convert-weights "
                             f"{pick[0]} model.safetensors --allow-pickle (or download the safetensors version "
                             "of the model)")


class _Held:
    """A state dict tensor seen through the reader's interface (dtype name, shape, nbytes, torch)."""

    def __init__(self, t: torch.Tensor):
        self.t = t
        self.dtype = _ST.get(t.dtype, str(t.dtype))
        self.shape = tuple(t.shape)
        self.nbytes = t.numel() * t.element_size()

    def torch(self):
        return self.t


class _StateDict:
    def __init__(self, sd: Dict[str, torch.Tensor], source: str):
        self.sd = {k: _Held(v.detach().clone()) for k, v in sd.items()}
        self.source = source
        self.files = [source]

    def names(self):
        return list(self.sd)

    def __getitem__(self, k):
        return self.sd[k]


def from_hf(model, dtype: Optional[str] = None, *, executor=None):
    """The native model of a transformers model object in memory: its ``config`` read as
    config.json would be and its state dict loaded with the same checks as ``from_pretrained``
    (the weights are copied, never shared). Any native family (docs/MODELS.md).

    Args:
        model: a transformers model object in memory.
        dtype: "f64", "f32", "bf16", "f16" or a torch.dtype; default None takes the first floating point dtype of the state dict (float32 when there is none).
        executor: where the compiled programs run, default None (the float64 reference interpreter).
    Returns:
        a PretrainedLM.
    Raises:
        TS1390: the model_type is not a native family (a ModelLoadError).
        TS1391: a config setting is not implemented natively (a ModelLoadError).
        TS1392: a tensor the native model needs is missing (a ModelLoadError).
        TS1393: the state dict holds a tensor the native model does not have (a ModelLoadError).
        TS1394: a tensor has the wrong shape (a ModelLoadError).
        ValueError: dtype is not one of f64, f32, bf16, f16.
    """
    t0 = time.perf_counter()
    raw = model.config.to_dict()
    cfg = decoder_config(raw)
    sd = model.state_dict()
    if isinstance(dtype, torch.dtype):
        dtype = _SHORT[dtype]
    if dtype is None:
        floats = [v.dtype for v in sd.values() if v.is_floating_point()]
        dtype = _SHORT.get(floats[0], "f32") if floats else "f32"
    return _build(cfg, _StateDict(sd, f"{type(model).__name__} state dict"), dtype, executor, t0)
