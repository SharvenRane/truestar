"""A Llama style decoder, and a one way importer of Hugging Face weights: names kept for
``truestar.lora`` and older code. Both are the native decoder of ``truestar.models`` (one path):

    from truestar.nn.llama import Llama, from_hf

    net = Llama(vocab=256, dim=64, depth=2, heads=4, kv_heads=2, ffn=128)
    p = net.init(seed=0)                           # random weights from the config, nothing downloaded
    net, p = from_hf(hf_model)                     # or any transformers model of a native family

``Llama(...)`` is a ``truestar.models.DecoderLM`` configured as a Llama (pre norm RMSNorm, rotary
positions in the rotate half layout with the frequencies transformers computes, grouped query
attention, a SwiGLU MLP, an untied or tied head); ``net(p, ids)`` runs positions 0 .. T - 1. The
parameter tree uses the Hugging Face module names (``l0.self_attn.q_proj.w``), so a LoRA target
pattern written for a Hugging Face model selects the same layers here (docs/LORA.md).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from ..models.decoder import DecoderLM


def Llama(vocab: int, dim: int, depth: int, heads: int, kv_heads: int, ffn: int, eps: float = 1e-6,
          base: float = 10000.0, tied: bool = False, dtype: str = "f32") -> DecoderLM:
    """A Llama decoder (``truestar.models.DecoderLM``): ``net(p, ids)``, ids int64 [B, T] to logits
    [B, T, vocab]. Embeddings are drawn N(0, 0.02) by ``net.init``."""
    hd = dim // heads
    return DecoderLM(vocab=vocab, dim=dim, depth=depth, heads=heads, kv_heads=kv_heads, head_dim=hd, hidden=ffn,
                     rot=hd, scale=hd ** -0.5, windows=tuple(0 for _ in range(depth)),
                     local_rope=tuple(False for _ in range(depth)), eps=float(eps), tie=bool(tied),
                     rope_base=float(base), embed_std=0.02, upcast="f64" if dtype == "f64" else "f32", dtype=dtype)


def hf_rope(cfg):
    """(rope theta, rope scaling or None) of a Hugging Face config, on transformers 4.x
    (``rope_theta``, ``rope_scaling``) and 5.x (one ``rope_parameters`` dict, which ``rope_scaling``
    also returns, with the theta inside and type "default" when there is no scaling)."""
    rp = getattr(cfg, "rope_parameters", None)
    theta = getattr(cfg, "rope_theta", None)
    if theta is None and isinstance(rp, dict):
        theta = rp.get("rope_theta")
    rs = getattr(cfg, "rope_scaling", None)
    if isinstance(rs, dict):
        rest = {k: v for k, v in rs.items() if k != "rope_theta"}
        rs = rest if rest.get("rope_type", rest.get("type", "default")) != "default" else None
    return float(10000.0 if theta is None else theta), rs


def from_hf(model, dtype: Optional[torch.dtype] = None) -> Tuple[DecoderLM, Dict[str, Any]]:
    """The native layer and parameter tree of a transformers causal LM of any native family
    (``truestar.models.from_hf``; weights copied, never shared). What the native decoder does not
    implement is refused with its TS code (a ``ValueError``)."""
    from ..models.loader import from_hf as _from_hf

    lm = _from_hf(model, dtype)
    return lm.model, lm.params
