"""The model `truestar serve` runs: a small Llama style decoder built from a config in code.

Weights come from NumPy's PCG64 generator (frozen across NumPy versions), never from a download and
never from torch's generator, whose draws changed between torch releases. The one step program the
server runs is a paged KV cache step in which every token is its own row:

    step(ids [N, 1], pos [N, 1], slots [N, 1], table [N, M], k_pool, v_pool) -> logits [N, V], pools

* each row writes its token's K and V into the shared pool at ``slots`` (all rows of a layer are
  written before any row reads),
* each row gathers its own sequence's cache through its block table row, always ``M`` blocks wide,
  and attends with the mask ``arange(M * block) <= pos``.

A prefill chunk of a sequence is several rows of that sequence; a decode is one row. So one program
serves any mix of prefills, chunks and decodes, and a row's arithmetic never depends on which other
rows share the call: matrix products are per row, the attention of a row runs over the same
``M * block`` slots in the same order, and slots it may not see contribute exact zeros (softmax of a
masked score is 0, and 0 times a finite value adds nothing). That is the property `serve` promises
and checks bit for bit.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ServeConfig:
    """Shape of the serving model (vocab, width, heads, KV heads, layers, FFN size, rotary settings) and of its
    paged KV cache (``block`` tokens per block, ``n_blocks`` in the pool, ``max_len`` per sequence).

    Args:
        vocab: the vocabulary size (default 320: the 256 byte tokens plus 64 more ids).
        dim: the model width (default 64).
        heads: the number of query heads (default 4).
        kv_heads: the number of key and value heads (default 2).
        head_dim: the size of one head (default 16).
        layers: the number of layers (default 2).
        ffn: the width of the feed forward block (default 128).
        eps: the RMSNorm epsilon (default 1e-6).
        theta: the rotary base (default 10000.0).
        block: the tokens per KV block (default 8).
        max_len: the positions per sequence, prompt plus generated (default 128).
        n_blocks: the KV blocks in the pool, shared by all sequences and the prefix cache (default 96).
        seed: the weight seed (default 0).
        tie: True makes the head the embedding (default False).
        qkv_bias: True gives the q, k and v projections a bias (default False).
        inv_freq: the rotary frequencies as float32 values, or None (default) to derive them from ``theta``.
        name: where the weights came from, a checkpoint folder, or "" (default) for generated weights.
    """

    vocab: int = 320          # bytes 0..255 plus 64 more ids
    dim: int = 64
    heads: int = 4
    kv_heads: int = 2
    head_dim: int = 16
    layers: int = 2
    ffn: int = 128
    eps: float = 1e-6
    theta: float = 10000.0
    block: int = 8            # tokens per KV block
    max_len: int = 128        # positions per sequence (prompt plus generated); table width = max_len / block
    n_blocks: int = 96        # KV blocks in the pool, shared by all sequences and the prefix cache
    seed: int = 0             # weight seed
    tie: bool = False         # the head is the embedding (tie_word_embeddings)
    qkv_bias: bool = False    # q, k and v projections carry a bias (Qwen 2)
    inv_freq: Optional[Tuple[float, ...]] = None   # rotary frequencies (float32 values); None: from theta
    name: str = ""            # where the weights came from (a checkpoint folder), "" for PCG64 weights

    @property
    def width(self) -> int:
        """The width of a block table row: ``max_len`` divided by ``block``, rounded up."""
        return -(-self.max_len // self.block)


PRESETS: Dict[str, ServeConfig] = {
    "tiny": ServeConfig(),
    # the decode benchmark's shape (docs/LLM.md): vocab 8192, width 512, 4 layers, 8 query and 2 KV heads
    "bench": ServeConfig(vocab=8192, dim=512, heads=8, kv_heads=2, head_dim=64, layers=4, ffn=1408,
                         block=16, max_len=128, n_blocks=40 * 8 + 8),
}


def config(name_or_cfg, **over) -> ServeConfig:
    """A ServeConfig: the preset named ``name_or_cfg`` ("tiny", "bench") or the config given, with the
    keyword fields in ``over`` replaced.

    "tiny" is a 2 layer decoder of width 64 over 320 ids (byte tokens plus 64 more); "bench" is the decode
    benchmark's shape (vocabulary 8192, width 512, 4 layers). Weights come later, from ``TinyLM(c)``
    (drawn from ``c.seed``) or a checkpoint. An unknown preset name raises KeyError and an unknown field
    TypeError.

    Args:
        name_or_cfg: a preset name, "tiny" or "bench", or a :class:`ServeConfig` to start from.
        **over: :class:`ServeConfig` fields to replace, for example ``max_len=64``, ``n_blocks=32``,
            ``block=8``, ``layers=1`` or ``seed=1``.
    Returns:
        A frozen :class:`ServeConfig` (the preset itself when ``over`` is empty).
    Example:
        from truestar.serve import Engine, Request, ServeError, StepRunner, TinyLM, config

        c = config("tiny", max_len=16)
        assert c.max_len == 16 and c.width == 2 and config("tiny").max_len == 128

        model = TinyLM(c)
        engine = Engine(model, runner=StepRunner(model, "reference"))
        assert len(engine.generate("Hi", max_tokens=3).out) == 3
        try:
            engine.submit(Request(list(b"0123456789"), max_tokens=8))
        except ServeError as e:
            assert e.code == "TS1403"
        else:
            raise AssertionError("a request longer than max_len was accepted")
    """
    c = PRESETS[name_or_cfg] if isinstance(name_or_cfg, str) else name_or_cfg
    return replace(c, **over) if over else c


def make_weights(c: ServeConfig) -> Dict[str, np.ndarray]:
    """float64 weights from PCG64(seed). Linear weights are scaled up (std 1.7 / sqrt(fan in)) so
    attention and the MLP outweigh the embedding and greedy text does not repeat one token."""
    g = np.random.Generator(np.random.PCG64(c.seed))

    def lin(o, i):
        return g.standard_normal((o, i)) * (1.7 / np.sqrt(i))

    w = {"embed": g.standard_normal((c.vocab, c.dim)) * 0.3}
    for l in range(c.layers):
        p = f"l{l}."
        w[p + "n1"] = 1.0 + 0.2 * g.standard_normal(c.dim)
        w[p + "n2"] = 1.0 + 0.2 * g.standard_normal(c.dim)
        w[p + "q"] = lin(c.heads * c.head_dim, c.dim)
        w[p + "k"] = lin(c.kv_heads * c.head_dim, c.dim)
        w[p + "v"] = lin(c.kv_heads * c.head_dim, c.dim)
        w[p + "o"] = lin(c.dim, c.heads * c.head_dim)
        w[p + "gate"] = lin(c.ffn, c.dim)
        w[p + "up"] = lin(c.ffn, c.dim)
        w[p + "down"] = lin(c.dim, c.ffn)
    w["norm"] = 1.0 + 0.2 * g.standard_normal(c.dim)
    w["head"] = lin(c.vocab, c.dim)
    return w


def _rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _half_turn(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class TinyLM(nn.Module):
    """RMSNorm, rotary positions, grouped query attention, SwiGLU, untied head.

    Args:
        c: the ServeConfig that sets the shapes.
        weights: float64 NumPy arrays or torch tensors by name, or None (default) to draw them from PCG64 with
            ``c.seed``.
    """

    NAMES = ("n1", "n2", "q", "k", "v", "o", "gate", "up", "down")
    BIAS = ("bq", "bk", "bv")

    def __init__(self, c: ServeConfig, weights: Optional[Dict[str, np.ndarray]] = None):
        """``weights``: float64 NumPy arrays or torch tensors by name (``embed``, ``norm``, ``head``
        unless ``c.tie``, ``l{i}.{n1, ..., down}`` and with ``c.qkv_bias`` ``l{i}.{bq, bk, bv}``);
        None draws them from PCG64(c.seed). A float64 torch tensor is used without a copy."""
        super().__init__()
        self.c = c
        self.names = self.NAMES + (self.BIAS if c.qkv_bias else ())
        w = make_weights(c) if weights is None else weights

        def f64(v):
            return v.detach().to(torch.float64) if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float64)

        self.embed = nn.Parameter(f64(w["embed"]), requires_grad=False)
        self.norm = nn.Parameter(f64(w["norm"]), requires_grad=False)
        self.head = None if c.tie else nn.Parameter(f64(w["head"]), requires_grad=False)
        self.layer_w = nn.ParameterList()
        for l in range(c.layers):
            for n in self.names:
                self.layer_w.append(nn.Parameter(f64(w[f"l{l}.{n}"]), requires_grad=False))
        if c.inv_freq is not None:
            inv = torch.tensor(c.inv_freq, dtype=torch.float64)
        else:
            inv = 1.0 / (c.theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float64) / c.head_dim))
        self.register_buffer("inv_freq", inv)
        self.fused = False      # token_step through the fused paged attention (import_token_step sets it)

    def lw(self, l):
        """The weights of one layer by name.

        Args:
            l: the layer index, 0 to ``c.layers`` minus 1.
        Returns:
            A dict from name (n1, n2, q, k, v, o, gate, up, down, plus bq, bk, bv with ``qkv_bias``) to the parameter.
        """
        k = len(self.names)
        return dict(zip(self.names, self.layer_w[l * k:(l + 1) * k]))

    @property
    def head_w(self):
        """The output projection weight: the embedding when the head is tied, else the head."""
        return self.embed if self.head is None else self.head

    def _rope(self, pos):
        f = pos.to(self.inv_freq.dtype)[..., None] * self.inv_freq
        e = torch.cat((f, f), dim=-1)
        return e.cos(), e.sin()

    def _layer(self, w, x, cos, sin, attend):
        """x [B, T, D]; cos, sin broadcast against [B, H, T, HD]; ``attend(q, k, v)`` -> [B, H, T, HD]."""
        c = self.c
        b, t, _ = x.shape
        h = _rms(x, w["n1"], c.eps)
        q = F.linear(h, w["q"], w.get("bq")).view(b, t, c.heads, c.head_dim).transpose(1, 2)
        k = F.linear(h, w["k"], w.get("bk")).view(b, t, c.kv_heads, c.head_dim).transpose(1, 2)
        v = F.linear(h, w["v"], w.get("bv")).view(b, t, c.kv_heads, c.head_dim).transpose(1, 2)
        q = q * cos + _half_turn(q) * sin
        k = k * cos + _half_turn(k) * sin
        a = attend(q, k, v)
        x = x + F.linear(a.transpose(1, 2).reshape(b, t, c.heads * c.head_dim), w["o"])
        y = _rms(x, w["n2"], c.eps)
        return x + F.linear(F.silu(F.linear(y, w["gate"])) * F.linear(y, w["up"]), w["down"])

    def token_step(self, ids, pos, slots, table, kp, vp):
        """The server's step; see the module docstring. ids, pos, slots int64 [N, 1]; table [N, M];
        pools [P, L, HKV, HD] (slot major).

        Args:
            ids: int64 token ids, shape [N, 1].
            pos: int64 positions, shape [N, 1].
            slots: int64 pool slots the new keys and values are written to, shape [N, 1].
            table: the block table, shape [N, M].
            kp: the K pool, shape [P, L, HKV, HD].
            vp: the V pool, shape [P, L, HKV, HD].

        Returns:
            A tuple (logits of shape [N, vocab], the updated K pool, the updated V pool).
        """
        c = self.c
        n = ids.shape[0]
        cos, sin = self._rope(pos)                       # [N, 1, HD]
        cos, sin = cos[:, None], sin[:, None]            # [N, 1, 1, HD]
        x = F.embedding(ids, self.embed)                 # [N, 1, D]
        if self.fused:
            return self._fused_step(x, cos, sin, pos, slots, table, kp, vp)
        m = table.shape[1]
        s = m * c.block
        read = (table[:, :, None] * c.block + torch.arange(c.block, device=table.device)[None, None, :]).reshape(n * s)
        keep = (torch.arange(s, device=pos.device)[None, None, :] <= pos[:, :, None])[:, None]   # [N, 1, 1, S]
        flat = slots.reshape(n)
        ks, vs = [], []
        for l in range(c.layers):
            w = self.lw(l)
            state = {}

            def attend(q, k, v, l=l, state=state):
                kpl = kp[:, l].index_copy(0, flat, k.transpose(1, 2).reshape(n, c.kv_heads, c.head_dim))
                vpl = vp[:, l].index_copy(0, flat, v.transpose(1, 2).reshape(n, c.kv_heads, c.head_dim))
                state["k"], state["v"] = kpl, vpl
                kc = kpl.index_select(0, read).view(n, s, c.kv_heads, c.head_dim).transpose(1, 2)
                vc = vpl.index_select(0, read).view(n, s, c.kv_heads, c.head_dim).transpose(1, 2)
                return F.scaled_dot_product_attention(q, kc, vc, attn_mask=keep, enable_gqa=True)

            x = self._layer(w, x, cos, sin, attend)
            ks.append(state["k"])
            vs.append(state["v"])
        logits = F.linear(_rms(x, self.norm, c.eps), self.head_w)
        return logits.reshape(n, c.vocab), torch.stack(ks, 1), torch.stack(vs, 1)

    def _fused_step(self, x, cos, sin, pos, slots, table, kp, vp):
        """The step with the fused paged attention (serve/paged.py). The pools are slot major
        [P, L, HKV, HD]; each layer writes its rows' K and V at flat index slot * L + l of the pools seen
        as [P * L, HKV, HD], so the pools pass from layer to layer as one value that a caller may update
        in place (update=), and each row then attends over its own slots 0 .. pos only."""
        from . import paged  # noqa: F401  (registers torch.ops.truestar.paged_attention)

        c = self.c
        n = x.shape[0]
        lyr = c.layers
        kf = kp.reshape(-1, c.kv_heads, c.head_dim)
        vf = vp.reshape(-1, c.kv_heads, c.head_dim)
        flat = slots.reshape(n) * lyr
        scale = 1.0 / float(c.head_dim) ** 0.5
        for l in range(c.layers):
            w = self.lw(l)

            def attend(q, k, v, l=l):
                nonlocal kf, vf
                at = flat + l
                kf = kf.index_copy(0, at, k.transpose(1, 2).reshape(n, c.kv_heads, c.head_dim))
                vf = vf.index_copy(0, at, v.transpose(1, 2).reshape(n, c.kv_heads, c.head_dim))
                o = torch.ops.truestar.paged_attention(
                    q.reshape(n, c.heads, c.head_dim), kf.reshape(-1, lyr, c.kv_heads, c.head_dim),
                    vf.reshape(-1, lyr, c.kv_heads, c.head_dim), table, pos, l, c.block, scale)
                return o.reshape(n, c.heads, 1, c.head_dim)

            x = self._layer(w, x, cos, sin, attend)
        logits = F.linear(_rms(x, self.norm, c.eps), self.head_w)
        return (logits.reshape(n, c.vocab), kf.reshape(-1, lyr, c.kv_heads, c.head_dim),
                vf.reshape(-1, lyr, c.kv_heads, c.head_dim))

    def full_logits(self, ids):
        """Plain causal forward over ids [B, T] (no cache): the float64 reference.

        Args:
            ids: int64 token ids, shape [B, T].

        Returns:
            The logits, shape [B, T, vocab].
        """
        t = ids.shape[1]
        cos, sin = self._rope(torch.arange(t, device=ids.device))
        x = F.embedding(ids, self.embed)
        for l in range(self.c.layers):
            x = self._layer(self.lw(l), x, cos, sin,
                            lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
        return F.linear(_rms(x, self.norm, self.c.eps), self.head_w)

    def dense_step(self, ids, start: int, kc, vc):
        """Eager baseline step with a dense cache [L, B, HKV, Cap, HD], the way a static batch
        ``generate`` loop runs: ids [B, T] at positions start .. start + T - 1 for every row. The caches
        are written in place; returns logits [B, T, V].

        Args:
            ids: int64 token ids, shape [B, T].
            start: the position of the first column of ``ids``.
            kc: the dense K cache, shape [L, B, HKV, Cap, HD]; written in place.
            vc: the dense V cache, shape [L, B, HKV, Cap, HD]; written in place.

        Returns:
            The logits, shape [B, T, vocab].
        """
        b, t = ids.shape
        pos = torch.arange(start, start + t, device=ids.device)
        cos, sin = self._rope(pos)
        x = F.embedding(ids, self.embed)
        cap = kc.shape[3]
        keep = (torch.arange(cap, device=ids.device)[None, :] <= pos[:, None]).view(1, 1, t, cap)
        for l in range(self.c.layers):
            def attend(q, k, v, l=l):
                kc[l, :, :, start:start + t] = k
                vc[l, :, :, start:start + t] = v
                return F.scaled_dot_product_attention(q, kc[l], vc[l], attn_mask=keep, enable_gqa=True)
            x = self._layer(self.lw(l), x, cos, sin, attend)
        return F.linear(_rms(x, self.norm, self.c.eps), self.head_w)


class _TokenStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids, pos, slots, table, kp, vp):
        return self.m.token_step(ids, pos, slots, table, kp, vp)


def import_token_step(model: TinyLM, max_rows: int = 4096, fused: bool = True):
    """The token step exported with symbolic row count N, table width M and pool size P (float64).
    ``fused``: attention through the fused paged attention op (serve/paged.py); False keeps the
    gather of the whole table width and the masked attention over it (the first design)."""
    from torch.export import Dim

    from truestar import ir

    c = model.c
    N, M, P = Dim("N", min=1, max=max_rows), Dim("M", min=1, max=4096), Dim("P", min=2, max=1 << 22)
    n, m, nb = 3, 2, 6
    ids = torch.zeros(n, 1, dtype=torch.int64)
    pos = torch.arange(n).reshape(n, 1)
    table = torch.arange(n * m).reshape(n, m) % nb
    kp = torch.zeros(nb * c.block, c.layers, c.kv_heads, c.head_dim, dtype=torch.float64)
    if all(p.dtype == torch.float64 for p in model.parameters()):
        mm, was = model, model.fused          # already float64: no copy (a checkpoint can be GBs)
    else:
        mm, was = copy.deepcopy(model).double(), None
    mm.fused = fused
    try:
        return ir.import_module(_TokenStep(mm), (ids, pos, pos.clone() + 1, table, kp, kp.clone()),
                                dynamic_shapes=({0: N}, {0: N}, {0: N}, {0: N, 1: M}, {0: P}, {0: P}),
                                name="serve_token_step")
    finally:
        if was is not None:
            mm.fused = was


def to_hf(model: TinyLM):
    """The same weights as a Hugging Face ``LlamaForCausalLM`` (needs transformers; benchmark only)."""
    import transformers

    c = model.c
    cfg = transformers.LlamaConfig(vocab_size=c.vocab, hidden_size=c.dim, num_hidden_layers=c.layers,
                                   num_attention_heads=c.heads, num_key_value_heads=c.kv_heads,
                                   intermediate_size=c.ffn, rms_norm_eps=c.eps, rope_theta=c.theta,
                                   head_dim=c.head_dim, max_position_embeddings=max(4096, c.max_len),
                                   tie_word_embeddings=c.tie, attention_bias=c.qkv_bias, attn_implementation="sdpa")
    hf = transformers.LlamaForCausalLM(cfg).eval()
    sd = {"model.embed_tokens.weight": model.embed, "model.norm.weight": model.norm, "lm_head.weight": model.head_w}
    names = {"n1": "input_layernorm", "n2": "post_attention_layernorm", "q": "self_attn.q_proj",
             "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj", "gate": "mlp.gate_proj",
             "up": "mlp.up_proj", "down": "mlp.down_proj", "bq": "self_attn.q_proj", "bk": "self_attn.k_proj",
             "bv": "self_attn.v_proj"}
    for l in range(c.layers):
        for mine, theirs in names.items():
            if mine in model.lw(l):
                sd[f"model.layers.{l}.{theirs}." + ("bias" if mine.startswith("b") else "weight")] = model.lw(l)[mine]
    with torch.no_grad():
        own = hf.state_dict()
        for k, v in sd.items():
            own[k].copy_(v.detach().to(own[k].dtype))
    return hf
