"""Real checkpoints for `truestar serve`: a Hugging Face folder read by Truestar's own loader.

    from truestar.serve.pretrained import load, fetch
    folder = fetch("HuggingFaceTB/SmolLM2-360M")     # huggingface_hub download (weights, config, tokenizer)
    model, tok = load(folder, max_len=512)            # TinyLM with the checkpoint's weights, and its tokenizer

``load`` reads config.json and the safetensors files through ``truestar.models.from_pretrained`` (the
NumPy safetensors reader, every tensor matched to the native parameter tree with missing, unexpected
and shape problems listed at once: TS1392 to TS1395), in float64 (BF16 and F16 widen exactly), and
hands the leaves to the server's step model without a copy. No transformers modeling code runs.

The server's step model is a Llama style decoder (RMSNorm, rotary positions, grouped query attention,
SwiGLU, tied or untied head, optional q/k/v bias). A checkpoint that needs anything else (a rope
scaling, sliding windows, q/k norms, soft caps, an embedding scale, a mixture of experts, latent
attention, another activation or norm) is refused with TS1530, naming every setting at once, never
run with a silent approximation.

Text goes in and out through the folder's ``tokenizer.json`` and the ``tokenizers`` library (a
tokenizer library only; TS1531 when it or the file is missing). Without a tokenizer the server keeps
its byte tokens.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

from .model import ServeConfig, TinyLM

CODE_MODEL, CODE_TOKENIZER = "TS1530", "TS1531"
FILES = ("config.json", "*.safetensors", "model.safetensors.index.json", "tokenizer.json",
         "tokenizer_config.json", "generation_config.json", "LICENSE*", "README.md")


class PretrainedServeError(ValueError):
    """A checkpoint could not be served; the message starts with its TS code.

    Args:
        code: the TS code.
        message: what went wrong.
    """
    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


# ----------------------------------------------------------------------------- tokenizers


class ByteTokenizer:
    """UTF-8 bytes are tokens 0..255 (the random weight presets); other ids print as <|id|>."""

    name = "bytes"
    eos_ids: Tuple[int, ...] = ()

    def encode(self, text: str) -> List[int]:
        """The UTF-8 bytes of ``text`` as token ids.

        Args:
            text: the text.

        Returns:
            One id per byte.
        """
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> bytes:
        """Bytes for token ids; an id of 256 or more becomes ``<|id|>``.

        Args:
            ids: the token ids.

        Returns:
            The bytes.
        """
        out = bytearray()
        for t in ids:
            out += bytes([t]) if t < 256 else f"<|{t}|>".encode()
        return bytes(out)


class TextTokenizer:
    """A ``tokenizer.json`` through the ``tokenizers`` library. ``decode`` returns UTF-8 bytes of the
    text so the server's stop strings and streaming work on bytes as with the byte tokenizer."""

    def __init__(self, path: str, eos_ids: Sequence[int] = ()):
        try:
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover  (the ts env has it)
            raise PretrainedServeError(CODE_TOKENIZER, "text in and out needs the tokenizers library "
                                                       "(pip install tokenizers)") from e
        self.tok = Tokenizer.from_file(path)
        self.name = path
        self.eos_ids = tuple(int(i) for i in eos_ids)

    def encode(self, text: str) -> List[int]:
        """Token ids of ``text`` from the checkpoint's tokenizer.json, with no special tokens added.

        Args:
            text: the text.

        Returns:
            The token ids.
        """
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int]) -> bytes:
        """The UTF-8 bytes of the text for token ids, special tokens kept.

        Args:
            ids: the token ids.

        Returns:
            The bytes.
        """
        return self.tok.decode(list(ids), skip_special_tokens=False).encode("utf-8")


def tokenizer_of(folder: str, required: bool = False):
    """The folder's tokenizer, or the byte tokenizer when it has none (TS1531 when ``required``)."""
    p = os.path.join(folder, "tokenizer.json")
    if not os.path.isfile(p):
        if required:
            raise PretrainedServeError(CODE_TOKENIZER, f"{folder} has no tokenizer.json")
        return ByteTokenizer()
    return TextTokenizer(p, _eos_ids(folder))


def _eos_ids(folder: str) -> Tuple[int, ...]:
    import json

    ids: List[int] = []
    for name in ("generation_config.json", "config.json"):
        p = os.path.join(folder, name)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                v = json.load(f).get("eos_token_id")
            for t in (v if isinstance(v, list) else [v]):
                if isinstance(t, int) and t not in ids:
                    ids.append(t)
    return tuple(ids)


# ----------------------------------------------------------------------------- the model


def _refusals(cfg) -> List[str]:
    """Every setting of a native DecoderConfig the serve step model does not implement."""
    bad = []
    if cfg.moe is not None:
        bad.append("a mixture of experts")
    if cfg.mla is not None:
        bad.append("latent attention (MLA)")
    if cfg.act != "silu":
        bad.append(f"activation {cfg.act!r} (silu only)")
    if cfg.norm_kind != "llama":
        bad.append(f"norm {cfg.norm_kind!r} (w * rms(x) only)")
    for flag, what in ((cfg.o_bias, "an output projection bias"), (cfg.mlp_bias, "MLP biases"),
                       (cfg.qk_norm, "q and k norms"), (cfg.sandwich, "sandwich norms"),
                       (cfg.attn_softcap, "an attention soft cap"), (cfg.final_softcap, "a final soft cap"),
                       (cfg.clip_qkv, "q, k, v clipping"), (cfg.fused_qkv, "a fused qkv checkpoint layout"),
                       (cfg.fused_gate_up, "a fused gate and up checkpoint layout")):
        if flag:
            bad.append(what)
    if cfg.embed_scale != "none":
        bad.append("an embedding scale")
    if any(cfg.windows):
        bad.append("sliding window layers")
    if cfg.rope.kind != "default":
        bad.append(f"rope scaling {cfg.rope.kind!r}")
    if cfg.rot_dim != cfg.head_dim:
        bad.append(f"partial rotary positions ({cfg.rot_dim} of {cfg.head_dim})")
    if abs(cfg.scale - cfg.head_dim ** -0.5) > 1e-12 * cfg.head_dim ** -0.5:
        bad.append(f"attention scale {cfg.scale} (1 / sqrt(head_dim) only)")
    if cfg.heads % cfg.kv_heads:
        bad.append(f"{cfg.heads} query heads over {cfg.kv_heads} KV heads")
    return bad


def load(folder: str, *, max_len: int = 512, block: int = 16, n_blocks: Optional[int] = None,
         max_batch: int = 32, tokenizer: bool = True) -> Tuple[TinyLM, object]:
    """The server's step model with the checkpoint's weights (float64 leaves, no copy) and the
    folder's tokenizer. ``max_len``: positions per sequence (capped by max_position_embeddings);
    ``n_blocks``: KV blocks in the pool (default: ``max_batch`` full length sequences plus one)."""
    from ..models import from_pretrained
    from ..models.config import decoder_config, read_config

    folder = os.fspath(folder)
    plan = decoder_config(read_config(folder))     # refuse from config.json alone, before reading weights
    bad = _refusals(plan)
    if bad:
        raise PretrainedServeError(CODE_MODEL, f"{folder} ({plan.family}) needs what the serve step model does not "
                                               "implement: " + "; ".join(bad))
    lm = from_pretrained(folder, dtype="f64")
    cfg = lm.config
    limit = int(cfg.raw.get("max_position_embeddings") or max_len)
    max_len = min(int(max_len), limit)
    width = -(-max_len // block)
    if n_blocks is None:
        n_blocks = max_batch * width + width
    c = ServeConfig(vocab=cfg.vocab, dim=cfg.dim, heads=cfg.heads, kv_heads=cfg.kv_heads, head_dim=cfg.head_dim,
                    layers=cfg.depth, ffn=cfg.hidden, eps=float(cfg.eps), theta=float(cfg.rope.base), block=block,
                    max_len=max_len, n_blocks=int(n_blocks), tie=bool(cfg.tie), qkv_bias=bool(cfg.qkv_bias),
                    inv_freq=tuple(float(x) for x in cfg.rope.inv_freq().tolist()), name=folder)
    p = lm.params
    w = {"embed": p["embed_tokens"]["w"], "norm": p["norm"]["w"]}
    if not cfg.tie:
        w["head"] = p["lm_head"]["w"]
    for i in range(cfg.depth):
        L = p[f"l{i}"]
        a, m = L["self_attn"], L["mlp"]
        w.update({f"l{i}.n1": L["input_layernorm"]["w"], f"l{i}.n2": L["post_attention_layernorm"]["w"],
                  f"l{i}.q": a["q_proj"]["w"], f"l{i}.k": a["k_proj"]["w"], f"l{i}.v": a["v_proj"]["w"],
                  f"l{i}.o": a["o_proj"]["w"], f"l{i}.gate": m["gate_proj"]["w"], f"l{i}.up": m["up_proj"]["w"],
                  f"l{i}.down": m["down_proj"]["w"]})
        if cfg.qkv_bias:
            w.update({f"l{i}.bq": a["q_proj"]["b"], f"l{i}.bk": a["k_proj"]["b"], f"l{i}.bv": a["v_proj"]["b"]})
    model = TinyLM(c, w)
    del lm, p, w
    tok = tokenizer_of(folder) if tokenizer else ByteTokenizer()
    return model, tok


def fetch(repo_id: str, revision: Optional[str] = None, cache_dir: Optional[str] = None) -> str:
    """Download a Hub model's config, safetensors and tokenizer (huggingface_hub); returns the folder."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, revision=revision, cache_dir=cache_dir, allow_patterns=list(FILES))


__all__ = ["load", "fetch", "tokenizer_of", "ByteTokenizer", "TextTokenizer", "PretrainedServeError"]
